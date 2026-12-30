//! Explicit, in-memory phrase hints. Never log, hash or serialize a user's list.
use anyhow::{Context, Result, ensure};
use std::{fs::File, io::Read, path::Path};
use tinyasr::{Models, Transcription};

// The pinned engine consumes at most MAX_PHRASES * 2 explicit phrases.
const MAX_PHRASES: usize = 64;
const MAX_BYTES: u64 = 64 * 1024;

#[derive(Default)]
pub struct Hotwords(Vec<String>);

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
        for (i, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
            let phrase = crate::data::trim_nfc(line);
            if phrase.is_empty() || phrases.contains(&phrase) {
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
        }
        ensure!(!phrases.is_empty(), "empty hotword file");
        Ok(Self(phrases))
    }

    pub fn stream<'m>(&self, model: &'m Models) -> Result<Transcription<'m>> {
        let mut tx =
            Transcription::new(model, "ko", tinyasr::DEFAULT_BEAM).map_err(anyhow::Error::msg)?;
        if !self.0.is_empty() {
            let phrases: Vec<&str> = self.0.iter().map(String::as_str).collect();
            tx.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
        }
        Ok(tx)
    }

    pub fn words<'a>(
        &self,
        model: &'a Models,
        pcm: &[f32],
    ) -> Result<impl Iterator<Item = tinyasr::Word> + 'a> {
        let mut stream = self.stream(model)?;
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
                    prop_assert_eq!(hints.0, expected);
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
        assert!(Hotwords::load(None)?.0.is_empty());
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("local.txt");
        fs::write(&file, "\u{feff} 하늘 \r\n\n하늘\n 가을 밤 ")?;
        assert_eq!(Hotwords::load(Some(&file))?.0, ["하늘", "가을 밤"]);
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
