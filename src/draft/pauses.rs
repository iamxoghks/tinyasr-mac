//! A second opinion for otherwise uncovered speech. Never overwrite the draft.
use super::{Span, cut_id};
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
    let mut selected = Vec::new();
    for (first, last) in spans {
        let a = (first * CHUNK).saturating_sub(RATE * 2 / 5);
        let n = (last * CHUNK + RATE * 2 / 5).min(total) - a;
        let count = n.div_ceil(12 * RATE);
        for part in 0..count {
            let left = a + part * n / count;
            let right = a + (part + 1) * n / count;
            let mut missing = 0;
            for (i, &speech) in flags
                .iter()
                .enumerate()
                .take(right / CHUNK)
                .skip(left.div_ceil(CHUNK))
            {
                let center = i * CHUNK + CHUNK / 2;
                let next = clips.partition_point(|c| c.end <= center);
                let covered = clips.get(next).is_some_and(|c| c.start <= center);
                missing = if speech && !covered { missing + 1 } else { 0 };
                if missing == MISSED {
                    selected.push((left, right));
                    break;
                }
            }
        }
    }
    selected
}

pub(super) fn alternatives(
    windows: &[(usize, usize)],
    audio: &Path,
    model: &Models,
    hints: &Hotwords,
    clips: &[Span],
    group: &str,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for &(a, b) in windows {
        let mut stream = hints.stream(model)?;
        stream.push(&data::read_window(audio, a.try_into()?, Some(b - a))?);
        stream.finish();
        let mut text = String::new();
        for word in stream.flatten() {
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
        // Deliberately not a training manifest. Even an empty decode merits a listen.
        serde_json::to_writer(
            &mut out,
            &serde_json::json!({
                "kind":"pause_review", "draft_ids":ids, "alternative":text,
                "start":a as f64 / RATE as f64, "duration":(b-a) as f64 / RATE as f64,
                "reviewed":false,
            }),
        )?;
        out.push(b'\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
