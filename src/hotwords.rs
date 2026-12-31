//! Explicit, in-memory phrase hints. Never log, hash or serialize a user's list.
use anyhow::{Context, Result, ensure};
use std::{fs::File, io::Read, path::Path};
use tinyasr::{Models, Transcription};

// The pinned engine consumes at most MAX_PHRASES * 2 explicit phrases.
const MAX_PHRASES: usize = 64;
const MAX_BYTES: u64 = 64 * 1024;

#[derive(Default)]
pub struct Hotwords {
    phrases: Vec<String>,
    lines: Vec<usize>,
    duplicate_lines: Vec<usize>,
}

// The pinned engine makes the eligibility decision. Only diagnose a line
// that failed it. A fully coverable multi-piece spelling then exceeded 12.
fn rejected(raw: &str, pieces: &[String]) -> &'static str {
    let lower = raw.chars().flat_map(char::to_lowercase).collect::<String>();
    let title = lower
        .split_whitespace()
        .map(|s| {
            let mut chars = s.chars();
            chars
                .next()
                .into_iter()
                .flat_map(char::to_uppercase)
                .chain(chars)
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ");
    let usable = || {
        pieces
            .iter()
            .enumerate()
            .filter(|(i, p)| {
                *i != 0
                    && *i != crate::text::EOU_TOKEN as usize
                    && !p.is_empty()
                    && !p.starts_with('<')
            })
            .map(|(_, p)| p.as_str())
    };
    for v in [raw, &lower, &title] {
        let words = v
            .split_whitespace()
            .map(|w| format!("▁{w}"))
            .collect::<Vec<_>>();
        if words.len() == 1 && usable().any(|p| p == words[0]) {
            return "one_token";
        }
        if words.iter().all(|w| {
            let mut reachable = vec![false; w.len() + 1];
            reachable[0] = true;
            for (i, _) in w.char_indices() {
                if reachable[i] {
                    for p in usable().filter(|p| w[i..].starts_with(*p)) {
                        reachable[i + p.len()] = true;
                    }
                }
            }
            reachable[w.len()]
        }) {
            return "over_12_tokens";
        }
    }
    "not_encodable"
}

pub fn check(file: &Path, run: Option<&str>, strict: bool) -> Result<()> {
    use crate::{assets, train};
    let words = Hotwords::load(Some(file))?;
    let mut ok = true;
    let mut inspect = |path: &Path, sha: &str, label: &str| -> Result<()> {
        let data = assets::inflated(path, sha, 64 << 20)?;
        let (_, pieces) = crate::export::deployed_pieces(data)?;
        let report = words.audit(&pieces, label);
        ok &= report["ignored"] == 0;
        println!("{report}");
        Ok(())
    };
    inspect(Path::new(assets::TZF), assets::TZF_HASH, "base")?;
    if let Some(name) = run {
        let (path, sha) = train::candidate_path(name)?;
        inspect(&path, &sha, "candidate")?;
    }
    ensure!(ok || !strict, "some distinct hotwords cannot be applied");
    Ok(())
}

impl Hotwords {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        ensure!(path.is_file(), "expected a local hotword file");
        let mut raw = String::new();
        File::open(path)
            .context("cannot open hotword file")?
            .take(MAX_BYTES + 1)
            .read_to_string(&mut raw)
            .context("read hotwords as UTF-8")?;
        ensure!(raw.len() as u64 <= MAX_BYTES, "hotword file exceeds 64 KiB");
        let mut phrases = Vec::new();
        let mut lines = Vec::new();
        let mut duplicate_lines = Vec::new();
        for (i, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
            let phrase = crate::data::trim_nfc(line);
            if phrase.is_empty() {
                continue;
            }
            if phrases.contains(&phrase) {
                duplicate_lines.push(i + 1);
                continue;
            }
            ensure!(
                phrase.len() <= 256 && !phrase.chars().any(char::is_control),
                "invalid hotword at line {} (256 bytes maximum, no controls)",
                i + 1
            );
            ensure!(
                phrases.len() < MAX_PHRASES,
                "use at most {MAX_PHRASES} distinct phrases"
            );
            phrases.push(phrase);
            lines.push(i + 1);
        }
        ensure!(!phrases.is_empty(), "empty hotword file");
        Ok(Self {
            phrases,
            lines,
            duplicate_lines,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.phrases.is_empty()
    }

    pub fn audit(&self, pieces: &[String], label: &str) -> serde_json::Value {
        use crate::context::ContextGraph;
        let ids = (0..pieces.len() as u32).collect::<Vec<_>>();
        let mut skipped = Vec::new();
        for (word, line) in self.phrases.iter().zip(&self.lines) {
            if ContextGraph::from_phrases(pieces, &ids, &[word], tinyasr::DEFAULT_CONTEXT_SCORE)
                .is_none()
            {
                skipped.push(serde_json::json!({"line":line,"reason":rejected(word,pieces)}));
            }
        }
        let eligible = self.phrases.len() - skipped.len();
        if eligible == 0 && !self.phrases.is_empty() {
            eprintln!("Warning: {label} has zero eligible hotwords, decoding will be unbiased");
        }
        serde_json::json!({"model":label,"distinct":self.phrases.len(),"eligible":eligible,"ignored":skipped.len(),"skipped":skipped,"duplicate_lines":self.duplicate_lines})
    }

    pub fn stream<'m>(&self, model: &'m Models, beam: usize) -> Result<Transcription<'m>> {
        let mut tx = Transcription::new(model, "ko", beam).map_err(anyhow::Error::msg)?;
        if !self.phrases.is_empty() {
            let phrases: Vec<&str> = self.phrases.iter().map(String::as_str).collect();
            tx.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
        }
        Ok(tx)
    }

    pub fn words<'a>(
        &self,
        model: &'a Models,
        pcm: &[f32],
        beam: usize,
    ) -> Result<impl Iterator<Item = tinyasr::Word> + 'a> {
        let mut stream = self.stream(model, beam)?;
        stream.push(pcm);
        stream.finish();
        Ok(stream.flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::fs;
    use unicode_normalization::UnicodeNormalization;
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn private_phrases_keep_order_without_logging(
            ids in prop::collection::vec(0u8..95,1..180),
            decomposed:bool,
        ) {
            let tmp = tempfile::tempdir().unwrap();
            let file = tmp.path().join("hidden-words.txt");
            let lines = ids
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    let name = format!("하늘{n}");
                    if i % 2 == 0 && decomposed {
                        name.nfd().collect()
                    } else {
                        name
                    }
                })
                .collect::<Vec<String>>();
            fs::write(&file, format!("\u{feff} {}\n", lines.join(" \r\n "))).unwrap();
            let mut expected = Vec::new();
            for id in ids {
                let word = format!("하늘{id}");
                if !expected.contains(&word) {
                    expected.push(word);
                }
            }
            match Hotwords::load(Some(&file)) {
                Ok(hints) => {
                    prop_assert!(expected.len() <= 64);
                    prop_assert_eq!(hints.phrases, expected);
                }
                Err(e) => {
                    prop_assert!(expected.len() > 64);
                    let msg = format!("{e:#}");
                    prop_assert!(!msg.contains("하늘") && !msg.contains("hidden-words"));
                }
            }
        }
    }
    #[test]
    fn private_list_is_bounded_normalized_and_not_echoed() -> Result<()> {
        assert!(Hotwords::load(None)?.phrases.is_empty());
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("local.txt");
        fs::write(&file, "\u{feff} 하늘 \r\n\n하늘\n 가을 밤 ")?;
        assert_eq!(Hotwords::load(Some(&file))?.phrases, ["하늘", "가을 밤"]);
        for bad in [
            "\n".to_owned(),
            "private\0value".into(),
            "private".repeat(50),
            "private".repeat(10000),
            (0..65).map(|n| format!("private{n}\n")).collect(),
        ] {
            fs::write(&file, bad)?;
            let err = Hotwords::load(Some(&file)).err().unwrap();
            assert!(!format!("{err:#}").contains("private"));
        }
        Ok(())
    }
}
