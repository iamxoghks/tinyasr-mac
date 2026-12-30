//! A second opinion for otherwise uncovered speech. Never overwrite the draft.
use super::{Span, cut_id, parts, recovery::Recovery};
use crate::{
    assets,
    data::{self, RATE},
    hotwords::Hotwords,
};
use anyhow::Result;
use std::path::Path;
use tinyasr::{Models, Vad, VadState};

const CHUNK: usize = 512;
const BREAK: usize = 25; // 800 ms
const MISSED: usize = 10; // 320 ms

pub(super) struct Scan {
    vad: Vad,
    state: VadState,
    pending: Vec<f32>,
    flags: Vec<bool>,
}

impl Scan {
    pub fn new() -> Result<Self> {
        let vad = assets::inflated(Path::new(assets::VAD), assets::VAD_HASH, 8 << 20)?;
        Ok(Self {
            vad: Vad::from_onnx(&vad).map_err(anyhow::Error::msg)?,
            state: VadState::new(),
            pending: Vec::new(),
            flags: Vec::new(),
        })
    }

    pub fn push(&mut self, pcm: &[f32]) {
        self.pending.extend_from_slice(pcm);
        for samples in self.pending.chunks_exact(CHUNK) {
            let p = self.vad.chunk(&mut self.state, samples);
            let active = self.flags.last().copied().unwrap_or(false);
            self.flags.push(p > 0.5 || (active && p > 0.35));
        }
        self.pending.drain(..self.pending.len() / CHUNK * CHUNK);
    }

    pub fn windows(mut self, clips: &[Span], total: usize) -> Vec<(usize, usize)> {
        if !self.pending.is_empty() {
            let pad = CHUNK - self.pending.len();
            self.push(&vec![0.; pad]);
        }
        windows(&self.flags, clips, total)
    }
}

fn windows(flags: &[bool], clips: &[Span], total: usize) -> Vec<(usize, usize)> {
    // Find pauses without relying on ASR timestamps. At most 400 ms of padding on
    // each side, so adjacent windows cannot overlap. Split very long turns evenly.
    let mut spans = Vec::new();
    let mut start = None;
    let mut end = 0;
    for (i, &voice) in flags.iter().enumerate() {
        if !voice {
            continue;
        }
        if i >= end + BREAK
            && let Some(a) = start.take()
        {
            spans.push((a, end));
        }
        start.get_or_insert(i);
        end = i + 1;
    }
    if let Some(a) = start {
        spans.push((a, end));
    }
    // A run can cross a cut. Inspect nine extra centers on each side. Any
    // ten consecutive hits must then include a center inside this window.
    let index = |x: usize| x.saturating_sub(CHUNK / 2).div_ceil(CHUNK);
    let pad = RATE * 2 / 5;
    spans
        .into_iter()
        .flat_map(|(first, last)| {
            parts(
                (first * CHUNK).saturating_sub(pad),
                (last * CHUNK + pad).min(total),
            )
        })
        .filter(|&(a, b)| {
            let lo = index(a).saturating_sub(MISSED - 1);
            let hi = (index(b) + MISSED - 1).min(total / CHUNK);
            let mut next = clips.partition_point(|c| c.end <= lo * CHUNK + CHUNK / 2);
            let mut missing = 0;
            (lo..hi).any(|i| {
                let center = i * CHUNK + CHUNK / 2;
                while next < clips.len() && clips[next].end <= center {
                    next += 1;
                }
                let covered = clips.get(next).is_some_and(|c| c.start <= center);
                missing = if flags[i] && !covered { missing + 1 } else { 0 };
                missing == MISSED
            })
        })
        .collect()
}

pub(super) fn alternatives<'a>(
    windows: &[(usize, usize)],
    audio: &Path,
    model: &Models,
    hints: &Hotwords,
    clips: &'a [Span],
    group: &'a str,
) -> Result<(Vec<u8>, Recovery<'a>)> {
    let mut recovery = Recovery::new(clips, group);
    let mut out = Vec::new();
    for &(a, b) in windows {
        let pcm = data::read_window(audio, a.try_into()?, Some(b - a))?;
        let mut text = String::new();
        let mut times = Vec::new();
        let sample = |t: f32| a + ((f64::from(t) * RATE as f64).round() as usize).min(b - a);
        for word in hints.words(model, &pcm)? {
            let span = (sample(word.start), sample(word.end));
            times.extend(std::iter::repeat_n(
                span,
                data::normalized(&word.text).chars().count(),
            ));
            if !word.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
        let first = clips.partition_point(|c| c.end <= a);
        let ids: Vec<_> = clips
            .iter()
            .enumerate()
            .skip(first)
            .take_while(|(_, c)| c.start < b)
            .map(|(i, c)| cut_id(group, i, c))
            .collect();
        let decision = recovery.propose(a, b, &text, first..first + ids.len(), &times);
        // Deliberately not a training manifest. Even an empty decode merits a listen.
        serde_json::to_writer(
            &mut out,
            &serde_json::json!({
                "kind":"pause_review", "proposal":decision, "draft_ids":ids, "alternative":text,
                "start":a as f64 / RATE as f64, "duration":(b-a) as f64 / RATE as f64,
                "reviewed":false,
            }),
        )?;
        out.push(b'\n');
    }
    Ok((out, recovery))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn uncovered_centers_match_a_global_scan(
            size in 380usize..=1800, tail in 0usize..CHUNK, seed in any::<u64>()
        ) {
            let total = size * CHUNK - tail;
            let mut rng = fastrand::Rng::with_seed(seed);
            let flags = (0..size).map(|_| rng.usize(..100) < 90).collect::<Vec<_>>();
            let mut clips = Vec::new();
            let mut cursor = 0;
            while cursor < total {
                let start = cursor + rng.usize(0..CHUNK * 25);
                if start >= total {
                    break;
                }
                let end = (start + rng.usize(4000..40000)).min(total);
                clips.push(Span {
                    start,
                    end,
                    text: String::new(),
                    retry: false,
                });
                cursor = end;
            }
            let out = windows(&flags, &clips, total);
            prop_assert!(out.windows(2).all(|pair| pair[0].1 <= pair[1].0));
            prop_assert!(
                out.iter()
                    .all(|&(a, b)| b <= total && (RATE / 4..=12 * RATE).contains(&(b - a)))
            );
            // Independent oracle: slide the threshold across the entire file
            // before partitioning, then check both coverage and false alarms.
            let missing = (0..total / CHUNK)
                .map(|i| {
                    let center = i * CHUNK + CHUNK / 2;
                    flags[i] && !clips.iter().any(|c| (c.start..c.end).contains(&center))
                })
                .collect::<Vec<_>>();
            let mut required = vec![false; missing.len()];
            for (i, w) in missing.windows(MISSED).enumerate() {
                if w.iter().all(|&x| x) {
                    required[i..i + MISSED].fill(true);
                }
            }
            let centers = required
                .iter()
                .enumerate()
                .filter(|(_, v)| **v)
                .map(|(i, _)| i * CHUNK + CHUNK / 2)
                .collect::<Vec<_>>();
            prop_assert!(
                centers
                    .iter()
                    .all(|i| out.iter().any(|&(a, b)| (a..b).contains(i)))
            );
            prop_assert!(
                out.iter()
                    .all(|&(a, b)| centers.iter().any(|i| (a..b).contains(i)))
            );
        }
    }
    #[test]
    fn a_missed_run_may_straddle_any_window_boundary() {
        let total = 24 * RATE;
        let flags = vec![true; total / CHUNK];
        for shift in 0..=MISSED {
            for n in [MISSED - 1, MISSED, MISSED + 1] {
                let start = total / 2 - shift * CHUNK;
                let end = start + n * CHUNK;
                let clip = |start, end| Span {
                    start,
                    end,
                    text: String::new(),
                    retry: false,
                };
                let out = windows(&flags, &[clip(0, start), clip(end, total)], total);
                assert_eq!(out.is_empty(), n < MISSED, "shift {shift} n {n}");
                for i in start / CHUNK..end / CHUNK {
                    let center = i * CHUNK + CHUNK / 2;
                    assert_eq!(
                        out.iter()
                            .filter(|&&(a, b)| (a..b).contains(&center))
                            .count(),
                        usize::from(n >= MISSED),
                        "shift {shift} n {n} chunk {i}"
                    );
                }
            }
        }
    }
    #[test]
    fn only_uncovered_speech_is_offered_and_windows_are_bounded() {
        let mut flags = vec![false; 1000];
        flags[0..20].fill(true);
        flags[45..76].fill(true);
        flags[130..135].fill(true);
        flags[190..].fill(true);
        let clips = [Span {
            start: 0,
            end: 20 * CHUNK,
            text: String::new(),
            retry: false,
        }];
        let total = flags.len() * CHUNK;
        let parts = windows(&flags, &clips, total);
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0], (45 * CHUNK - 6400, 76 * CHUNK + 6400));
        assert!(parts.windows(2).all(|p| p[0].1 <= p[1].0));
        assert!(
            parts
                .iter()
                .all(|&(a, b)| b <= total && (RATE / 4..=12 * RATE).contains(&(b - a)))
        );
        assert!(windows(&[false; 200], &[], 200 * CHUNK).is_empty());
    }
}
