// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted TinyASR v5 token mapping to Rust with optional unused Korean syllable rows.
// See NOTICE for upstream source and original copyright notices.
//! Korean v5 mapping. SentencePiece local ids are offset by 32 except for
//! shared punctuation/word boundaries. See train/support/v5tok.py.
use crate::assets::verified_ko;
use anyhow::{Result, ensure};
use sentencepiece_rs::SentencePieceProcessor;
use std::fs;
use unicode_normalization::UnicodeNormalization;

pub const VOCAB: usize = 3104;
pub const FIRST_RESERVED: usize = 23;
pub struct Korean {
    processor: SentencePieceProcessor,
    local: Vec<i32>,
    // Explicit opt-in only. Keep every pre-existing piece and both matrices.
    pub extra: Vec<char>,
    pub pieces: Vec<String>,
}

impl Korean {
    pub fn load() -> Result<Self> {
        verified_ko(
            "config.json",
            "d4d87bd702dad0b57489b71dc7e6467685739e8124254e6124e8324da566a839",
        )?;
        let vocab = verified_ko(
            "tokens.json",
            "3524aa46781f7dcd51ad70badb8485b11f3d7c2d0fadca75b655d47e7a43cbdb",
        )?;
        let file = verified_ko(
            "tokenizer/ko/tokenizer.model",
            "c2bfcf68011db1c05dc62a2fae0fdeb50b75a4c1633788931cdad59ea91b30d4",
        )?;
        let tokens: Vec<String> = serde_json::from_slice(&fs::read(vocab)?)?;
        let processor = SentencePieceProcessor::open(file)?;
        ensure!(
            tokens.len() == VOCAB && processor.model().vocab_size() == VOCAB - 32,
            "wrong language pack"
        );
        let mut local = Vec::with_capacity(VOCAB - 32);
        for id in 0..(VOCAB - 32) {
            let piece = processor.id_to_piece(id)?;
            let shared = tokens[..13].iter().position(|p| p == piece);
            let stored = &tokens[id + 32];
            if let Some(tok) = shared {
                ensure!(*stored == format!("<dup:ko:{piece}>"), "shared id mismatch");
                local.push(tok as i32);
            } else {
                ensure!(stored == piece, "token row mismatch");
                local.push((id + 32) as i32);
            }
        }
        Ok(Self {
            processor,
            local,
            extra: Vec::new(),
            pieces: tokens,
        })
    }

    pub fn with_syllables(mut self, extra: &str) -> Result<Self> {
        for ch in extra.nfc() {
            let index = FIRST_RESERVED + self.extra.len();
            ensure!(
                index < 32 && self.pieces[index] == format!("<reserved{index}>"),
                "only nine verified reserved rows (23..31) are available"
            );
            ensure!(
                ('가'..='힣').contains(&ch) && !self.extra.contains(&ch),
                "expected unique Hangul syllables"
            );
            ensure!(
                !self.pieces.iter().any(|s| s.contains(ch)),
                "syllable {ch} is already present in the vocabulary"
            );
            self.extra.push(ch);
            self.pieces[index] = ch.to_string();
        }
        Ok(self)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        // The shared table has quote ids but the Korean SentencePiece model
        // encodes v5's quote placeholder as unknown. Do not train that id.
        ensure!(
            !text.contains(['«', '»', '"', '%', '$', '&', '+', '/', '№', '€', '£']),
            "unsupported v5 quote or symbol; spell it out as pronounced"
        );
        let pieces = self.processor.encode_to_ids(text)?;
        let surface = if pieces.contains(&self.processor.unk_id()) {
            self.processor.encode(text)?
        } else {
            Vec::new()
        };
        let mut unknown = std::collections::BTreeSet::new();
        let mut ids = Vec::new();
        for (i, id) in pieces.into_iter().enumerate() {
            if self.processor.model().is_unknown(id) {
                // Consecutive unknown syllables may arrive as a single piece.
                for ch in surface[i].chars() {
                    if let Some(j) = self.extra.iter().position(|&c| c == ch) {
                        ids.push((FIRST_RESERVED + j) as i32);
                    } else {
                        unknown.insert(ch);
                    }
                }
                continue;
            }
            ensure!(
                !self.processor.model().is_control(id),
                "control token in transcript"
            );
            ids.push(self.local[id]);
        }
        ensure!(
            unknown.is_empty(),
            "unknown character(s) {unknown:?}; review the transcript or vocabulary"
        );
        ensure!(
            !ids.is_empty() && ids.len() <= 256,
            "use 1–256 transcript tokens per cut"
        );
        Ok(ids)
    }

    /// Only explicit command-line terms are echoed. Never print dataset sentences.
    pub fn audit(&self, words: &[String]) -> Result<()> {
        let mut rejected = 0;
        for term in words {
            let s: String = term.trim().nfc().collect();
            match self.encode(&s) {
                Ok(ids) => println!("{s:?}  {ids:?}"),
                Err(e) => {
                    rejected += 1;
                    println!("{s:?}  {e}");
                }
            }
        }
        ensure!(
            rejected == 0,
            "{rejected} of {} terms cannot be used as labels",
            words.len()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires ko tokenizer"]
    fn reserved_rows_preserve_order_for_unknown_syllable_sequences() -> Result<()> {
        use proptest::prelude::*;
        let stock = Korean::load()?;
        let missing: Vec<_> = ('가'..='힣')
            .filter(|&ch| !stock.pieces.iter().any(|s| s.contains(ch)))
            .take(10)
            .collect();
        assert_eq!(missing.len(), 10);
        let all: String = missing.iter().collect();
        assert!(Korean::load()?.with_syllables(&all).is_err());
        let nfd: String = missing[..9].iter().collect::<String>().nfd().collect();
        let extended = Korean::load()?.with_syllables(&nfd)?;
        assert_eq!(extended.pieces[..23], stock.pieces[..23]);
        assert_eq!(extended.pieces[32..], stock.pieces[32..]);
        assert!(extended.encode(&all).is_err());
        proptest!(|(rows in prop::collection::vec(0usize..9, 1..=258))| {
            let text: String = rows.iter().map(|&i| missing[i]).collect();
            let ids = extended.encode(&text);
            // One word-boundary token, then one row per new syllable.
            if rows.len() < 256 {
                let expected: Vec<_> = std::iter::once(3)
                    .chain(rows.iter().map(|&i| 23 + i as i32)).collect();
                prop_assert_eq!(ids.unwrap(), expected);
            } else {
                prop_assert!(ids.is_err());
            }
        });
        Ok(())
    }

    #[test]
    #[ignore = "requires ko tokenizer"]
    fn optional_syllables_only_use_unassigned_rows() -> Result<()> {
        let stock = Korean::load()?;
        ensure!(stock.encode("윷판").is_err());
        let regular = stock.encode("오늘은 날씨가 참 좋습니다.")?;
        let extra = Korean::load()?.with_syllables("윷")?;
        assert_eq!(extra.encode("오늘은 날씨가 참 좋습니다.")?, regular);
        assert_eq!(
            extra.encode("윷판")?,
            [
                3,
                23,
                extra.pieces.iter().position(|p| p == "판").unwrap() as i32
            ]
        );
        assert_eq!(extra.encode("윷윷")?, [3, 23, 23]);
        assert_eq!(extra.pieces[23], "윷");
        assert_eq!(stock.pieces[23], "<reserved23>");
        assert!(Korean::load()?.with_syllables("윷윷").is_err());
        assert!(Korean::load()?.with_syllables("나").is_err());
        assert!(Korean::load()?.with_syllables("a").is_err());
        Ok(())
    }
}
