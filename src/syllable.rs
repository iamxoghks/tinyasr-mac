//! Optional, deterministic initialization of newly assigned Hangul rows.
//! Donors are existing single-syllable tokens, never other new assignments.
use crate::{
    model::Weights,
    tokens::{FIRST_RESERVED, Korean, VOCAB},
};
use anyhow::{Result, ensure};
use clap::ValueEnum;
use mlx_rs::Array;
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, Default, ValueEnum, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Init {
    #[default]
    Neighbors,
    Reserved,
}

/// Onset, vowel and coda indices for a precomposed Hangul syllable.
pub(crate) fn components(ch: char) -> [u32; 3] {
    let syllable = ch as u32 - '가' as u32;
    [syllable / (21 * 28), syllable / 28 % 21, syllable % 28]
}

fn donors(ch: char, pieces: &[String]) -> Result<[usize; 4]> {
    let [onset, vowel, coda] = components(ch);
    let mut ranked = Vec::new();
    for (index, piece) in pieces.iter().enumerate().skip(32) {
        let mut chars = piece.chars();
        let Some(s @ '가'..='힣') = chars.next() else {
            continue;
        };
        if chars.next().is_some() {
            continue;
        }
        let [o, v, c] = components(s);
        // Prefer the same vowel and onset, then use the final consonant.
        let cost = 4 * u8::from(v != vowel) + 3 * u8::from(o != onset) + 2 * u8::from(c != coda);
        ranked.push((cost, index));
    }
    ensure!(ranked.len() >= 4, "not enough Korean source syllables");
    ranked.sort_unstable();
    Ok(std::array::from_fn(|i| ranked[i].1))
}

impl Init {
    pub fn apply(self, w: &mut Weights, tok: &Korean) -> Result<()> {
        if self == Self::Reserved || tok.extra.is_empty() {
            return Ok(());
        }
        let neighbors = tok
            .extra
            .iter()
            .map(|&c| donors(c, &tok.pieces))
            .collect::<Result<Vec<_>>>()?;
        for (name, width) in [
            ("decoder.embedding.weight", 512),
            ("joiner.output_linear.weight", 512),
            ("joiner.output_linear.bias", 1),
        ] {
            let original = w[name].contiguous()?;
            let data = original.try_as_slice::<f32>()?;
            ensure!(data.len() == VOCAB * width, "invalid syllable matrix");
            let mut initialized = data.to_vec();
            for (i, rows) in neighbors.iter().enumerate() {
                let offset = (FIRST_RESERVED + i) * width;
                let dest = &mut initialized[offset..offset + width];
                dest.fill(0.);
                for row in rows {
                    let start = row * width;
                    for (v, source) in dest.iter_mut().zip(&data[start..start + width]) {
                        *v += 0.25 * source;
                    }
                }
                // Keep the new class conservative relative to its donors. This
                // is an initialization heuristic, not evidence of recognition.
                if width == 1 {
                    dest[0] -= 2.;
                }
            }
            w.insert(
                name.into(),
                Array::from_slice(&initialized, original.shape()),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_hangul_syllable_matches_unicode_decomposition() {
        use unicode_normalization::UnicodeNormalization;
        for ch in '가'..='힣' {
            let [onset, vowel, coda] = components(ch);
            let mut jamo = ch.nfd().map(u32::from);
            assert_eq!(jamo.next(), Some(0x1100 + onset));
            assert_eq!(jamo.next(), Some(0x1161 + vowel));
            assert_eq!(jamo.next(), (coda != 0).then_some(0x11a7 + coda));
            assert_eq!(jamo.next(), None);
        }
    }

    #[test]
    fn decomposition_and_donor_priority_are_deterministic() -> Result<()> {
        assert_eq!(components('가'), [0, 0, 0]);
        assert_eq!(components('힣'), [18, 20, 27]);
        let mut pieces = vec!["윷".to_owned(); 32];
        pieces.extend(["윷판", "아", "융", "유", "윤", "율", "눈"].map(String::from));
        assert_eq!(donors('윷', &pieces)?, [34, 35, 36, 37]);
        Ok(())
    }
}
