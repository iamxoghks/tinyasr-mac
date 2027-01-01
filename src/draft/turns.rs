//! Local evidence for a proposed repair. Use the center of each decoder
//! token, not all the words returned from a padded audio window.
use super::{Decoder, Span, recovery::Plan};
use crate::data::{self, RATE, normalized};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;
use tinyasr::Word;

#[derive(Default)]
pub(super) struct Hearing {
    pub text: String,
    pub times: Vec<(usize, usize)>,
}

pub(super) struct Reader<'a> {
    pub audio: &'a Path,
    pub decoder: &'a Decoder<'a>,
    pub total: usize,
}

#[derive(Serialize)]
pub(super) struct Evidence {
    pub source: &'static str,
    pub checks: usize,
    pub matches: usize,
    pub status: &'static str,
}

impl Hearing {
    fn push(&mut self, word: Word, lo: usize, hi: usize) {
        self.times.extend(std::iter::repeat_n(
            (lo, hi),
            normalized(&word.text).chars().count(),
        ));
        if !word.join && !self.text.is_empty() {
            self.text.push(' ');
        }
        self.text.push_str(&word.text);
    }

    // Drop any joined word that straddles the boundary. A token suffix in
    // the next speaker's audio cannot corroborate a word in this window.
    fn collect(
        words: impl Iterator<Item = Word>,
        window: (usize, usize),
        focus: (usize, usize),
    ) -> Self {
        let (a, b) = window;
        let sample = |t: f32| a + ((f64::from(t) * RATE as f64).round() as usize).min(b - a);
        let mut out = Self::default();
        let mut words = words.peekable();
        while words.peek().is_some() {
            let cursor = (out.text.len(), out.times.len());
            let mut inside = true;
            while let Some(word) = words.next() {
                let (lo, hi) = (sample(word.start), sample(word.end));
                inside &=
                    focus == window || (lo < hi && (focus.0..focus.1).contains(&((lo + hi) / 2)));
                out.push(word, lo, hi);
                if words.peek().is_none_or(|w| !w.join) {
                    break;
                }
            }
            if !inside {
                out.text.truncate(cursor.0);
                out.times.truncate(cursor.1);
            }
        }
        out
    }

    fn supports(&self, target: &Span) -> bool {
        let needle = comparison(&target.text);
        let text = comparison(&self.text);
        let Some(start) = text.find(&needle) else {
            return false;
        };
        if needle.is_empty() || text.rfind(&needle) != Some(start) {
            return false;
        }
        // Only accept whole words, allowing different internal spacing.
        let mut offset = 0;
        let mut begin = false;
        for w in self.text.split_whitespace() {
            begin |= offset == start;
            offset += comparison(w).len();
            if begin && offset == start + needle.len() {
                return true;
            }
        }
        false
    }
}

pub(super) fn comparison(text: &str) -> String {
    // Timing uses the same alphanumeric normalization as recovery. Votes
    // also retain signs, decimal points and percent units found in numbers.
    let mut out = String::new();
    let mut prev_digit = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_alphanumeric()
            || matches!(c, '%' | '％' | '+' | '-' | '−')
            || (c == '.' && prev_digit && chars.peek().is_some_and(char::is_ascii_digit))
        {
            out.extend(c.to_lowercase());
        }
        prev_digit = c.is_ascii_digit();
    }
    out
}

impl Reader<'_> {
    pub fn read(&self, window: (usize, usize), focus: (usize, usize)) -> Result<Hearing> {
        let (a, b) = window;
        let pcm = data::read_window(self.audio, a.try_into()?, Some(b - a))?;
        Ok(Hearing::collect(self.decoder.words(&pcm)?, window, focus))
    }

    fn witnesses(&self, focus: (usize, usize), original: (usize, usize)) -> Result<Vec<Hearing>> {
        self.readings(contexts(focus, original, self.total), Some(focus))
    }

    // For a word between two known cuts, look for both anchors again.
    // Cropping to the target alone would discard the evidence we need.
    pub fn anchored(&self, gap: (usize, usize), original: (usize, usize)) -> Result<Vec<Hearing>> {
        self.readings(
            padded(gap, original, self.total, [2 * RATE, 3 * RATE, 4 * RATE]),
            None,
        )
    }

    // Each set is nested. Read the largest span once, still starting a
    // separate recognition stream at the beginning of every slice.
    fn readings(
        &self,
        windows: Vec<(usize, usize)>,
        focus: Option<(usize, usize)>,
    ) -> Result<Vec<Hearing>> {
        let Some(&(a, b)) = windows.last() else {
            return Ok(Vec::new());
        };
        let pcm = data::read_window(self.audio, a.try_into()?, Some(b - a))?;
        windows
            .into_iter()
            .map(|window| {
                let samples = &pcm[window.0 - a..window.1 - a];
                Ok(Hearing::collect(
                    self.decoder.words(samples)?,
                    window,
                    focus.unwrap_or(window),
                ))
            })
            .collect()
    }

    pub fn confirm(
        &self,
        plan: Plan,
        window: (usize, usize),
        short: bool,
        main: &Hearing,
    ) -> Result<(Plan, Evidence)> {
        let mut evidence = Evidence {
            source: if short { "short_turn" } else { "gap" },
            checks: 0,
            matches: 0,
            status: "no_anchor",
        };
        if let Some(target) = plan.target() {
            let readings = self.witnesses((target.start, target.end), window)?;
            evidence.checks = readings.len();
            evidence.matches = readings.iter().filter(|h| h.supports(target)).count();
            if evidence.matches < 2 {
                evidence.status = "unstable";
                return Ok((Plan::Inspect, evidence));
            }
            evidence.status = "supported";
        } else if matches!(plan, Plan::Unchanged) {
            evidence.status = "unchanged";
        } else if short || window.1 - window.0 <= RATE * 3 {
            let readings = self.witnesses(window, window)?;
            evidence.checks = readings.len();
            let expected = comparison(&main.text);
            if expected.is_empty() {
                evidence.status = "no_text";
            } else {
                evidence.matches = readings
                    .iter()
                    .filter(|h| comparison(&h.text) == expected)
                    .count();
                if evidence.matches < 2 {
                    evidence.status = "unstable";
                }
            }
        }
        Ok((plan, evidence))
    }
}

fn contexts(focus: (usize, usize), original: (usize, usize), total: usize) -> Vec<(usize, usize)> {
    padded(focus, original, total, [RATE / 5, RATE / 2, RATE])
}

fn padded(
    focus: (usize, usize),
    original: (usize, usize),
    total: usize,
    pads: [usize; 3],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for pad in pads {
        let w = (focus.0.saturating_sub(pad), (focus.1 + pad).min(total));
        if w != original && w.1 - w.0 <= data::MAX_SECONDS * RATE && !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(word: &str, from: f32, join: bool) -> Word {
        Word {
            text: word.into(),
            start: from,
            end: from + 0.02,
            join,
        }
    }

    #[test]
    fn padded_words_cannot_leak_across_a_cut() {
        let words = vec![
            token("먼", 0.9, false),
            token("저", 1.1, true),
            token("잠", 1.3, false),
            token("깐", 1.5, true),
            token("뒤", 1.98, false),
            token("에", 2.1, true),
        ];
        let heard = Hearing::collect(
            words.into_iter(),
            (2 * RATE, 5 * RATE),
            (3 * RATE, 4 * RATE),
        );
        assert_eq!(heard.text, "잠깐");
        assert_eq!(heard.times.len(), 2);
        assert!(
            heard
                .times
                .iter()
                .all(|&(a, b)| 3 * RATE <= a && b <= 4 * RATE)
        );
    }

    #[test]
    fn require_unambiguous_whole_words_and_preserve_numeric_meaning() {
        let supports = |text: &str, candidate: &str| {
            Hearing {
                text: text.into(),
                times: Vec::new(),
            }
            .supports(&Span {
                start: 0,
                end: RATE,
                text: candidate.into(),
                retry: false,
            })
        };
        assert!(supports("가을밤 입니다.", "가을 밤"));
        assert!(!supports("가을밤 입니다.", "가을"));
        assert!(!supports("한 번 한 번", "한 번"));
        assert!(!supports("15%", "1.5%"));
        assert!(!supports("1.5%", "-1.5%"));
        assert!(!supports("1.5", "1.5%"));
        assert!(!supports("다른 내용", ""));
    }

    #[test]
    fn padding_is_distinct_bounded_and_does_not_vote_twice_at_eof() {
        assert!(contexts((0, RATE), (0, RATE), RATE).is_empty());
        assert_eq!(contexts((0, RATE), (0, RATE), RATE + 1), [(0, RATE + 1)]);
        let w = contexts((2 * RATE, 3 * RATE), (2 * RATE, 3 * RATE), 6 * RATE);
        let sizes = w.iter().map(|(a, b)| b - a).collect::<Vec<_>>();
        assert_eq!(sizes, [22400, 32000, 48000]);
        assert!(contexts((0, 15 * RATE), (0, 15 * RATE), 16 * RATE).is_empty());
        let wide = padded(
            (RATE, 2 * RATE),
            (0, 4 * RATE),
            5 * RATE,
            [2 * RATE, 3 * RATE, 4 * RATE],
        );
        assert_eq!(wide, [(0, 5 * RATE)]);
    }
}
