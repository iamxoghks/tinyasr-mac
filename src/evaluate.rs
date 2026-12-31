//! Decode through the unmodified, pinned TinyASR engine, including its VAD.
//! CER counts Korean syllables, letters and numbers after NFC normalization.
use crate::{
    assets::{self, TZF, TZF_HASH, VAD, VAD_HASH},
    data::{Dataset, normalized},
    hotwords::Hotwords,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use tinyasr::{Files, Models};

fn distance(reference: &str, decoded: &str) -> usize {
    if reference == decoded {
        0
    } else {
        strsim::levenshtein(reference, decoded)
    }
}
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Score {
    pub errors: usize,
    pub characters: usize,
    pub cer_percent: f64,
    pub empty: usize,
}
#[derive(Default, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub cuts: usize,
    pub seconds: f64,
    pub manifest_sha256: String,
    pub beam: usize,
    pub base: Score,
    pub candidate: Score,
    pub changed: usize,
    pub better: usize,
    pub worse: usize,
}

pub fn load_asr(
    path: &Path,
    sha: &str,
    threads: usize,
    hints: Option<&Hotwords>,
) -> Result<Models> {
    let asr = assets::inflated(path, sha, 64 << 20)?;
    let asr = if let Some(words) = hints.filter(|h| !h.is_empty()) {
        let (data, pieces) = crate::export::deployed_pieces(asr)?;
        let label = if path == Path::new(TZF) {
            "base"
        } else {
            "candidate"
        };
        eprintln!("hotwords {}", words.audit(&pieces, label));
        data
    } else {
        asr
    };
    let vad = assets::inflated(Path::new(VAD), VAD_HASH, 8 << 20)?;
    let mut model = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(anyhow::Error::msg)
    .context("pinned engine rejected the model")?;
    drop((asr, vad));
    ensure!(model.langs() == ["ko"], "expected a Korean-only model");
    model.set_threads(threads);
    Ok(model)
}

impl Score {
    fn add(&mut self, reference: &str, hyp: &str) -> usize {
        let errors = distance(reference, hyp);
        self.errors += errors;
        self.characters += reference.chars().count();
        self.empty += usize::from(hyp.is_empty());
        errors
    }
}

/// Keep only the immutable models shared. Each cut has a fresh stream.
/// Indexed parallel collection preserves manifest order for scoring.
pub fn compare(
    data: &Dataset,
    path: &Path,
    sha: &str,
    show_changes: bool,
    hints: Option<&Hotwords>,
) -> Result<(Comparison, Option<Comparison>)> {
    let threads = if data.cuts.len() == 1 { 2 } else { 1 };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4 / threads)
        .build()?;
    let decode = |path: &Path, sha: &str| -> Result<_> {
        let model = load_asr(path, sha, threads, hints)?;
        let run = |hints: &Hotwords| -> Result<Vec<_>> {
            data.cuts
                .par_iter()
                .map(|cut| {
                    let words = hints.words(&model, &cut.samples()?, tinyasr::DEFAULT_BEAM)?;
                    Ok(normalized(&words.map(|w| w.text).collect::<String>()))
                })
                .collect()
        };
        Ok((run(&Hotwords::default())?, hints.map(run).transpose()?))
    };
    let (base, candidate) =
        pool.install(|| rayon::join(|| decode(Path::new(TZF), TZF_HASH), || decode(path, sha)));
    let ((first, left), (second, right)) = (base?, candidate?);
    let score = |first: Vec<String>, second: Vec<String>| {
        let mut result = Comparison {
            cuts: data.cuts.len(),
            seconds: data.seconds(),
            manifest_sha256: data.manifest_hash.clone(),
            beam: tinyasr::DEFAULT_BEAM,
            ..Comparison::default()
        };
        for (i, ((one, two), cut)) in first.into_iter().zip(second).zip(&data.cuts).enumerate() {
            let reference = normalized(&cut.text);
            let a = result.base.add(&reference, &one);
            let b = result.candidate.add(&reference, &two);
            if one == two {
                continue;
            }
            result.changed += 1;
            if show_changes {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "cut":i+1, "reference":reference,"base":one,"candidate":two,
                        "base_errors":a,"candidate_errors":b
                    })
                );
            }
            result.better += usize::from(b < a);
            result.worse += usize::from(b > a);
        }
        for score in [&mut result.base, &mut result.candidate] {
            score.cer_percent = 100. * score.errors as f64 / score.characters as f64;
        }
        result
    };
    Ok((
        score(first, second),
        left.zip(right).map(|(x, y)| score(x, y)),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn cer_counts_characters_and_is_symmetric(a in "[가-힣a-z0-9]{0,48}", b in "[가-힣a-z0-9]{0,48}") {
            let mut cache: Vec<_> = (0..=a.chars().count()).collect();
            for (j, y) in b.chars().enumerate() {
                let prev = cache.clone();
                cache[0] = j + 1;
                for (i, x) in a.chars().enumerate() {
                    cache[i + 1] =
                        (prev[i] + usize::from(x != y)).min(cache[i].min(prev[i + 1]) + 1);
                }
            }
            prop_assert_eq!(distance(&a, &b), *cache.last().unwrap());
            prop_assert_eq!(distance(&a, &b), distance(&b, &a));
            prop_assert_eq!(distance(&a, &a), 0);
        }
    }
    #[test]
    fn syllable_cer_counts_empty_decoding_and_insertions() {
        assert_eq!(distance("하늘", ""), 2);
        assert_eq!(distance("하늘", "하나늘"), 1);
        assert_eq!(distance("하늘", "오늘"), 1);
        assert_eq!(distance("하늘", &normalized("하 늘 !")), 0);
        assert_eq!(distance("바다", "하늘"), 2);
    }
}
