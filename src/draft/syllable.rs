//! Recheck an isolated, unassigned burst without a vocabulary of responses.
//! Each vote is from one real audio context and one slight change of rate.
//! These correlated decodes are a stability check, not a probability.
use super::{
    pauses::CHUNK,
    turns::{Evidence, Reader, comparison},
};
use crate::data::{self, RATE};
use anyhow::Result;
use tinyasr::Word;

const PAD: usize = RATE * 2 / 5;
const PADS: [usize; 5] = [RATE / 5, RATE / 4, RATE * 3 / 10, RATE * 7 / 20, PAD];
const RATES: [f64; 3] = [1.05, 1.10, 1.15];
const CHECKS: usize = PADS.len() * RATES.len();
const REQUIRED: usize = CHECKS / 2 + 1;

// A stable decode can be the middle of a much longer non-speech
// sound. Require a drop of at least 6 dB in each adjacent 200 ms.
fn isolated(pcm: &[f32], length: usize) -> bool {
    let side = RATE / 5;
    let power = |s: &[f32]| s.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / s.len() as f64;
    let end = PAD + length;
    let limit = power(&pcm[PAD..end]) / 4.0;
    limit > 0.0 && power(&pcm[PAD - side..PAD]) <= limit && power(&pcm[end..end + side]) <= limit
}

// A quiet vowel may receive low speech scores throughout. Check for
// sustained periodic energy in a 100 ms frame, with the DC offset removed.
// Average four samples before testing lags of about 2.5 to 14 ms at 4 kHz.
fn periodic(core: &[f32]) -> bool {
    const FRAME: usize = RATE / 40;
    let samples: Vec<f64> = core
        .chunks_exact(4)
        .map(|s| s.iter().map(|&x| f64::from(x)).sum::<f64>() / 4.)
        .collect();
    let floor = samples.iter().map(|x| x * x).sum::<f64>() * 0.25 / samples.len() as f64;
    let mut frame = [0.; FRAME];
    samples.windows(FRAME).step_by(FRAME / 5).any(|raw| {
        let mean = raw.iter().sum::<f64>() / FRAME as f64;
        for (x, &s) in frame.iter_mut().zip(raw) {
            *x = s - mean;
        }
        let energy = frame.iter().map(|x| x * x).sum::<f64>();
        if energy <= floor * FRAME as f64
            || frame.windows(2).filter(|s| s[0] <= 0. && s[1] > 0.).count() < 6
        {
            return false;
        }
        (10..=57).any(|lag| {
            let mut product = 0.;
            let mut sum = 0.;
            for (&a, &b) in frame.iter().zip(&frame[lag..]) {
                product += a * b;
                sum += a * a + b * b;
            }
            2. * product >= 0.8 * sum
        })
    })
}

fn faster(input: &[f32], speed: f64, output: &mut Vec<f32>) {
    output.clear();
    let n = (input.len() as f64 / speed) as usize;
    output.extend((0..n).map(|i| {
        let pos = i as f64 * speed;
        let a = pos as usize;
        let b = (a + 1).min(input.len() - 1);
        input[a] + (input[b] - input[a]) * (pos - a as f64) as f32
    }));
}

// An onsetless syllable ending in a nasal can also be a hum or a
// closed-mouth laugh. Without word anchors keep it for listening only.
#[derive(Debug, PartialEq)]
pub(super) enum Finding {
    None,
    Review(char),
    Propose(char),
}

impl Finding {
    fn stable(label: char) -> Self {
        const NULL_ONSET: u32 = 11; // ㅇ
        let [onset, _, coda] = crate::syllable::components(label);
        if onset == NULL_ONSET && matches!(coda, 4 | 16 | 21) {
            // Final ㄴ, ㅁ or ㅇ.
            Self::Review(label)
        } else {
            Self::Propose(label)
        }
    }
}

#[derive(Default)]
struct Votes {
    checks: usize,
    choice: Option<char>,
    matches: usize,
    conflict: bool,
}

impl Votes {
    fn hear(&mut self, words: impl Iterator<Item = Word>, speed: f64, pad: usize, length: usize) {
        self.checks += 1;
        // Ignore a reading wholly in the padding. A later in-burst
        // word still vetoes a multi-token reading.
        let mut tokens = words.enumerate();
        while let Some((index, word)) = tokens.next() {
            if !word.start.is_finite() || !word.end.is_finite() || word.start < 0.0 {
                self.conflict = true;
                return;
            }
            // Project times back to the original samples. A token must overlap
            // the burst, with at most one VAD frame of center quantization.
            let sample = |t: f32| (f64::from(t) * speed * RATE as f64).round() as usize;
            let (a, b) = (sample(word.start), sample(word.end));
            if a >= b
                || a >= pad + length
                || b <= pad
                || !(pad.saturating_sub(CHUNK)..pad + length + CHUNK).contains(&(a + (b - a) / 2))
            {
                continue;
            }
            let label = comparison(&word.text);
            let mut chars = label.chars();
            let Some(c @ '가'..='힣') = chars.next() else {
                self.conflict = true;
                return;
            };
            if index != 0
                || word.join
                || tokens.next().is_some()
                || chars.next().is_some()
                || self.choice.is_some_and(|choice| choice != c)
            {
                self.conflict = true;
                return;
            }
            self.choice = Some(c);
            self.matches += 1;
            return;
        }
    }

    // A late contradiction can still veto a majority. Only reject early.
    fn impossible(&self) -> bool {
        self.conflict || self.matches + (CHECKS - self.checks) < REQUIRED
    }

    fn result(self) -> (Finding, Evidence) {
        // Eight of fifteen implies at least two rates and three different contexts.
        let supported = !self.conflict && self.checks == CHECKS && self.matches >= REQUIRED;
        let finding = self
            .choice
            .filter(|_| supported)
            .map_or(Finding::None, Finding::stable);
        let evidence = Evidence {
            source: "isolated_syllable",
            checks: self.checks,
            matches: self.matches,
            status: if matches!(finding, Finding::Review(_)) {
                "ambiguous_voice"
            } else if supported {
                "supported"
            } else if self.conflict || self.matches > 0 {
                "unstable"
            } else {
                "no_text"
            },
        };
        (finding, evidence)
    }
}

impl Reader<'_> {
    pub fn syllable(&self, core: (usize, usize), weak: bool) -> Result<(Finding, Evidence)> {
        let (a, b) = core;
        let pad = PAD;
        let mut votes = Votes::default();
        if a >= b || a < pad || b > self.total.saturating_sub(pad) {
            return Ok(votes.result());
        }
        let length = b - a;
        // One bounded read and a reusable buffer. Do not promote a syllable
        // through the user's phrase bias, even on a biased long pass.
        let pcm = data::read_window(self.audio, (a - pad).try_into()?, Some(length + 2 * pad))?;
        if !isolated(&pcm, length) || (weak && !periodic(&pcm[pad..pad + length])) {
            let (_, mut evidence) = votes.result();
            evidence.status = "not_isolated";
            return Ok((Finding::None, evidence));
        }
        let mut variant = Vec::with_capacity(pcm.len());
        for p in PADS {
            let raw = &pcm[pad - p..pad + length + p];
            for speed in RATES {
                faster(raw, speed, &mut variant);
                votes.hear(self.decoder.words(&variant)?, speed, p, length);
                if votes.impossible() {
                    return Ok(votes.result());
                }
            }
        }
        Ok(votes.result())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f32) -> Word {
        Word {
            text: text.into(),
            start,
            end: start + 0.1,
            join: false,
        }
    }

    fn hear(v: &mut Votes, w: Option<Word>) {
        v.hear(w.into_iter(), 1.1, RATE / 5, RATE / 4);
    }

    #[test]
    fn a_majority_needs_distinct_contexts_and_survives_no_contradiction() {
        for (n, last, expected) in [
            (8, None, Some('봄')),
            (7, None, None),
            (14, Some(word("섬", 0.2)), None),
            (14, Some(word("봄날", 0.2)), None),
            (14, Some(word("3", 0.2)), None),
            (14, Some(word("섬", 0.5)), Some('봄')),
            (14, Some(word("봄", f32::NAN)), None),
        ] {
            let mut v = Votes::default();
            for i in 0..CHECKS - 1 {
                hear(&mut v, (i < n).then(|| word("봄.", 0.2)));
            }
            hear(&mut v, last);
            assert_eq!(
                v.result().0,
                expected.map_or(Finding::None, Finding::Propose)
            );
        }
    }

    #[test]
    fn repeated_hum_like_sounds_still_need_a_listener() {
        for text in ["완", "얌", "엥"] {
            let mut v = Votes::default();
            for _ in 0..CHECKS {
                hear(&mut v, Some(word(text, 0.2)));
            }
            let (finding, evidence) = v.result();
            assert_eq!(finding, Finding::Review(text.chars().next().unwrap()));
            assert_eq!(evidence.matches, CHECKS);
            assert_eq!(evidence.status, "ambiguous_voice");
        }
        for text in ['솔', '밤', '옥', '위'] {
            assert_eq!(Finding::stable(text), Finding::Propose(text));
        }
    }

    #[test]
    fn a_late_veto_must_not_be_skipped() {
        let mut v = Votes::default();
        for _ in 0..CHECKS - 1 {
            hear(&mut v, Some(word("숲", 0.2)));
            assert!(!v.impossible());
        }
        v.hear(
            [word("숲", 0.2), word("길", 0.3)].into_iter(),
            1.1,
            RATE / 5,
            RATE / 4,
        );
        assert!(v.impossible());
        assert_eq!(v.result().0, Finding::None);
    }

    #[test]
    fn padding_does_not_hide_a_late_contradiction() {
        let mut v = Votes::default();
        for _ in 0..CHECKS - 1 {
            hear(&mut v, Some(word("봄", 0.2)));
        }
        v.hear(
            [word("산", 0.0), word("달", 0.2)].into_iter(),
            1.1,
            RATE / 5,
            RATE / 4,
        );
        assert!(v.impossible());
        assert_eq!(v.result().0, Finding::None);
    }

    #[test]
    fn only_centers_near_the_source_burst_can_count() {
        let mut v = Votes::default();
        for _ in 0..CHECKS - REQUIRED {
            hear(&mut v, Some(word("빛", 0.04)));
            assert!(!v.impossible());
        }
        hear(&mut v, Some(word("빛", 0.48)));
        assert!(v.impossible());
        let (label, info) = v.result();
        assert_eq!(label, Finding::None);
        assert_eq!(info.checks, 8);
        assert_eq!(info.matches, 0);
    }

    #[test]
    fn a_decaying_or_continuous_sound_is_not_an_isolated_turn() {
        let n = RATE / 4;
        let mut pcm = vec![0.; PAD * 2 + n];
        assert!(!isolated(&pcm, n));
        for gain in [0.001, 0.25] {
            pcm.fill(0.);
            pcm[PAD..PAD + n].fill(gain);
            assert!(isolated(&pcm, n));
            pcm[PAD + n..].fill(gain * 0.6);
            assert!(!isolated(&pcm, n));
            pcm.reverse();
            assert!(!isolated(&pcm, n));
        }
    }

    #[test]
    fn weak_bursts_need_sustained_periodic_energy() {
        let mut rng = fastrand::Rng::with_seed(73);
        let mut sound: Vec<_> = (0..RATE / 4).map(|_| rng.f32() - 0.5).collect();
        assert!(!periodic(&sound));
        sound.fill(0.);
        assert!(!periodic(&sound));
        sound.fill(0.75);
        assert!(!periodic(&sound));
        for (i, x) in sound.iter_mut().enumerate() {
            *x += 0.02 * (std::f32::consts::TAU * i as f32 / 120.).sin();
        }
        // A constant level cannot count as acoustic evidence.
        assert!(!periodic(&sound));
        for x in &mut sound {
            *x -= 0.75;
        }
        assert!(periodic(&sound));
    }

    #[test]
    fn changing_rate_reuses_the_buffer_and_preserves_linear_ramps() {
        let mut data = vec![7.; 8];
        faster(&[0., 1., 2., 3., 4., 5.], 1.1, &mut data);
        assert_eq!(data.len(), 5);
        assert!((data[4] - 4.4).abs() < 1e-5);
        faster(&[], 1.1, &mut data);
        assert!(data.is_empty());
    }
}
