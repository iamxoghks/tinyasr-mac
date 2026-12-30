//! Decode through the unmodified, pinned TinyASR engine, including its VAD.
//! CER counts Korean syllables, letters and numbers after NFC normalization.
use crate::{
    assets::{self, TZF, TZF_HASH, VAD, VAD_HASH},
    data::{Dataset, normalized},
    hotwords::Hotwords,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tinyasr::{Files, Models};

fn distance(reference: &str, decoded: &str) -> usize {
    let a: Vec<_> = reference.chars().collect();
    let mut d: Vec<_> = (0..=a.len()).collect();
    for (j, b) in decoded.chars().enumerate() {
        let mut diagonal = d[0];
        d[0] = j + 1;
        for (i, ch) in a.iter().enumerate() {
            let above = d[i + 1];
            d[i + 1] = (d[i] + 1)
                .min(above + 1)
                .min(diagonal + usize::from(*ch != b));
            diagonal = above;
        }
    }
    d[a.len()]
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Score {
    pub errors: usize,
    pub characters: usize,
    pub cer_percent: f64,
    pub empty: usize,
}
#[derive(Serialize, Deserialize)]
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

pub fn load_asr(path: &Path, sha: &str) -> Result<Models> {
    let asr = assets::inflated(path, sha, 64 << 20)?;
    let vad = assets::inflated(Path::new(VAD), VAD_HASH, 8 << 20)?;
    let mut model = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(anyhow::Error::msg)
    .context("pinned engine rejected the model")?;
    drop((asr, vad));
    ensure!(model.langs() == ["ko"], "expected a Korean-only model");
    model.set_threads(2);
    Ok(model)
}

fn decode(
    data: &Dataset,
    path: &Path,
    sha: &str,
    hints: &Hotwords,
) -> Result<(Score, Vec<String>)> {
    let model = load_asr(path, sha)?;
    let (mut errors, mut characters, mut empty) = (0, 0, 0);
    let mut hypotheses = Vec::new();
    for cut in &data.cuts {
        let mut stream = hints.stream(&model)?;
        stream.push(&cut.samples()?);
        stream.finish();
        let hypothesis: String = stream.flatten().map(|word| word.text).collect();
        let hyp = normalized(&hypothesis);
        let reference = normalized(&cut.text);
        characters += reference.chars().count();
        errors += distance(&reference, &hyp);
        empty += usize::from(hyp.is_empty());
        hypotheses.push(hyp);
    }
    let cer_percent = 100. * errors as f64 / characters as f64;
    Ok((
        Score {
            errors,
            characters,
            cer_percent,
            empty,
        },
        hypotheses,
    ))
}

pub fn compare(
    data: &Dataset,
    path: &Path,
    sha: &str,
    show_changes: bool,
    hints: &Hotwords,
) -> Result<Comparison> {
    let (base, first) = decode(data, Path::new(TZF), TZF_HASH, hints)?;
    let (candidate, second) = decode(data, path, sha, hints)?;
    let (mut better, mut worse, mut changed) = (0, 0, 0);
    for (i, ((one, two), cut)) in first.iter().zip(second).zip(&data.cuts).enumerate() {
        if one == &two {
            continue;
        }
        changed += 1;
        let reference = normalized(&cut.text);
        let a = distance(&reference, one);
        let b = distance(&reference, &two);
        if show_changes {
            eprintln!(
                "{}",
                serde_json::json!({
                  "cut":i+1, "reference":reference,"base":one,"candidate":two,
                  "base_errors":a,"candidate_errors":b
                })
            );
        }
        better += usize::from(b < a);
        worse += usize::from(b > a);
    }
    Ok(Comparison {
        cuts: data.cuts.len(),
        seconds: data.seconds(),
        manifest_sha256: data.manifest_hash.clone(),
        beam: tinyasr::DEFAULT_BEAM,
        base,
        candidate,
        changed,
        better,
        worse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn syllable_cer_counts_empty_decoding_and_insertions() {
        assert_eq!(distance("하늘", ""), 2);
        assert_eq!(distance("하늘", "하나늘"), 1);
        assert_eq!(distance("하늘", "오늘"), 1);
        assert_eq!(distance("하늘", &normalized("하 늘 !")), 0);
        assert_eq!(distance("바다", "하늘"), 2);
    }
}
