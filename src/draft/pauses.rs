//! A second opinion for otherwise uncovered speech. Never overwrite the draft.
use super::{
    Decoder, Span, cut_id, parts,
    recovery::{Plan, Recovery},
    syllable::Finding,
    turns,
};
use crate::{assets, data::RATE};
use anyhow::Result;
use std::path::Path;
use tinyasr::{Vad, VadState};

pub(super) const CHUNK: usize = 512;
const BREAK: usize = 25; // 800 ms
const MISSED: usize = 10; // 320 ms
const SHORT_MISSED: usize = 5; // 160 ms

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Gaps,
    Conversation,
    Verbatim,
}

pub(super) struct Scan {
    vad: Vad,
    state: VadState,
    pending: Vec<f32>,
    flags: Vec<bool>,
    strong: Option<Vec<bool>>,
}

impl Scan {
    pub fn new(verbatim: bool) -> Result<Self> {
        let vad = assets::inflated(Path::new(assets::VAD), assets::VAD_HASH, 8 << 20)?;
        Ok(Self {
            vad: Vad::from_onnx(&vad).map_err(anyhow::Error::msg)?,
            state: VadState::new(),
            pending: Vec::new(),
            flags: Vec::new(),
            strong: verbatim.then(Vec::new),
        })
    }

    pub fn push(&mut self, pcm: &[f32]) {
        self.pending.extend_from_slice(pcm);
        for samples in self.pending.chunks_exact(CHUNK) {
            let p = self.vad.chunk(&mut self.state, samples);
            let active = self.flags.last().copied().unwrap_or(false);
            self.flags.push(p > 0.5 || (active && p > 0.35));
            if let Some(strong) = &mut self.strong {
                strong.push(p > 0.8);
            }
        }
        self.pending.drain(..self.pending.len() / CHUNK * CHUNK);
    }

    pub fn windows(mut self, clips: &[Span], total: usize, mode: Mode) -> Vec<Window> {
        if !self.pending.is_empty() {
            let pad = CHUNK - self.pending.len();
            self.push(&vec![0.; pad]);
        }
        let mut windows = review_windows(&self.flags, clips, total, mode);
        if let Some(strong) = self.strong {
            for w in &mut windows {
                w.require_voice(&strong);
            }
        }
        windows
    }
}

#[derive(Debug, Copy, Clone)]
pub(super) struct Window {
    start: usize,
    end: usize,
    short: bool,
    burst: Option<Burst>,
}

#[derive(Debug, Copy, Clone)]
struct Burst {
    core: (usize, usize),
    weak: bool,
}

impl Window {
    // A weak VAD tail can complete a run. With less than 128 ms of
    // strong frames, only recheck a longer, periodic sound.
    fn require_voice(&mut self, strong: &[bool]) {
        if let Some(burst) = &mut self.burst {
            let (a, b) = burst.core;
            burst.weak = strong[a / CHUNK..b / CHUNK].iter().filter(|&&v| v).count() < 4;
            if burst.weak && b - a < RATE / 5 {
                self.burst = None;
            }
        }
    }
}

// The short-turn pass only adds disjoint windows. Pauses are evidence for
// a new acoustic context, not for a particular speaker identity.
fn review_windows(flags: &[bool], clips: &[Span], total: usize, mode: Mode) -> Vec<Window> {
    let mut out = windows(flags, clips, total)
        .into_iter()
        .map(|(start, end)| Window {
            start,
            end,
            short: false,
            burst: None,
        })
        .collect::<Vec<_>>();
    if mode == Mode::Gaps {
        return out;
    }
    const TURN_BREAK: usize = 16; // 512 ms
    let mut extra = Vec::new();
    for (first, last) in runs(flags, TURN_BREAK) {
        if (last - first) * CHUNK > 2 * RATE {
            continue;
        }
        let start = (first * CHUNK).saturating_sub(RATE / 4);
        let end = (last * CHUNK + RATE / 4).min(total);
        let i = out.partition_point(|w| w.end <= start);
        if out.get(i).is_some_and(|w| w.start < end) {
            continue;
        }
        if missed(flags, clips, first, last.min(total / CHUNK), SHORT_MISSED) {
            extra.push(Window {
                start,
                end,
                short: true,
                burst: None,
            });
        }
    }
    out.extend(extra);
    out.sort_unstable_by_key(|w| w.start);
    if mode == Mode::Verbatim {
        mark_bursts(flags, clips, total, &mut out);
    }
    out
}

fn mark_bursts(flags: &[bool], clips: &[Span], total: usize, out: &mut [Window]) {
    // A longer review window can contain a brief hesitation. Do not split
    // that window or let multiple unassigned bursts vote for each other.
    let mut bursts = runs(flags, 12)
        .into_iter()
        .filter(|&(a, b)| {
            (SHORT_MISSED..=15).contains(&(b - a))
                && b <= total / CHUNK
                && flags[a..b].iter().all(|&f| f)
        })
        .map(|(a, b)| (a * CHUNK, b * CHUNK))
        .filter(|&(a, b)| {
            let i = clips.partition_point(|c| c.end <= a);
            clips.get(i).is_none_or(|c| c.start >= b)
        })
        .peekable();
    for w in out {
        while bursts.peek().is_some_and(|&(a, _)| a < w.start) {
            bursts.next();
        }
        if let Some(&(a, b)) = bursts.peek()
            && b <= w.end
        {
            bursts.next();
            if bursts.peek().is_none_or(|&(next, _)| next >= w.end) {
                w.burst = Some(Burst {
                    core: (a, b),
                    weak: false,
                });
            }
        }
    }
}

fn missed(flags: &[bool], clips: &[Span], lo: usize, hi: usize, need: usize) -> bool {
    let mut next = clips.partition_point(|c| c.end <= lo * CHUNK + CHUNK / 2);
    let mut missing = 0;
    (lo..hi).any(|i| {
        let center = i * CHUNK + CHUNK / 2;
        while next < clips.len() && clips[next].end <= center {
            next += 1;
        }
        let covered = clips.get(next).is_some_and(|c| c.start <= center);
        missing = if flags[i] && !covered { missing + 1 } else { 0 };
        missing == need
    })
}

fn runs(flags: &[bool], gap: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = None;
    let mut end = 0;
    for (i, &voice) in flags.iter().enumerate() {
        if !voice {
            continue;
        }
        if i >= end + gap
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
    spans
}

fn windows(flags: &[bool], clips: &[Span], total: usize) -> Vec<(usize, usize)> {
    // Find pauses without relying on ASR timestamps. At most 400 ms of padding on
    // each side, so adjacent windows cannot overlap. Split very long turns evenly.
    let spans = runs(flags, BREAK);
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
            missed(flags, clips, lo, hi, MISSED)
        })
        .collect()
}

pub(super) fn alternatives<'a>(
    windows: &[Window],
    audio: &Path,
    decoder: &Decoder<'_>,
    clips: &'a [Span],
    group: &'a str,
    total: usize,
    mode: Mode,
) -> Result<(Vec<u8>, Recovery<'a>)> {
    let conversation = mode != Mode::Gaps;
    let reader = turns::Reader {
        audio,
        decoder,
        total,
    };
    let mut recovery = Recovery::new(clips, group);
    let mut rows = Vec::with_capacity(windows.len());
    let mut pending = Vec::new();
    for &Window {
        start: a,
        end: b,
        short,
        burst,
    } in windows
    {
        let main = reader.read((a, b), (a, b))?;
        let first = clips.partition_point(|c| c.end <= a);
        let ids: Vec<_> = clips
            .iter()
            .enumerate()
            .skip(first)
            .take_while(|(_, c)| c.start < b)
            .map(|(i, c)| cut_id(group, i, c))
            .collect();
        let plan = recovery.plan(
            a,
            b,
            &main.text,
            first..first + ids.len(),
            &main.times,
            conversation,
        );
        let (plan, evidence) = if conversation {
            let (plan, ev) = reader.confirm(plan, (a, b), short, &main)?;
            (plan, Some(ev))
        } else {
            (plan, None)
        };
        let recheck = mode == Mode::Verbatim
            && matches!(plan, Plan::Inspect)
            && (ids.len() >= 2 || burst.is_some());
        let decision = recovery.apply(plan);
        // Deliberately not a training manifest. Even an empty decode merits a listen.
        let mut row = serde_json::json!({
            "kind":"pause_review", "proposal":decision, "draft_ids":ids, "alternative":main.text,
            "start":a as f64 / RATE as f64, "duration":(b-a) as f64 / RATE as f64,
            "reviewed":false,
        });
        if let Some(evidence) = evidence {
            row["evidence"] = serde_json::to_value(evidence)?;
        }
        if recheck {
            pending.push((rows.len(), first..first + ids.len(), main));
        }
        rows.push(row);
    }
    // Existing proposals and IDs take precedence, even in a later window.
    // A phrase from a personal vocabulary should never confirm itself.
    let unbiased = Decoder {
        model: decoder.model,
        hints: &crate::hotwords::Hotwords::default(),
        beam: decoder.beam,
    };
    let verifier = turns::Reader {
        decoder: &unbiased,
        audio,
        total,
    };
    for (index, range, main) in pending {
        let w = windows[index];
        let window = (w.start, w.end);
        let (plan, evidence) = if let Some(result) =
            recovery.anchored(&verifier, range, window, &main)?
        {
            result
        } else if let Some(Burst { core, weak }) = w.burst {
            let i = clips.partition_point(|c| c.end <= core.0);
            if clips.get(i).is_some_and(|c| c.start < core.1) {
                continue;
            }
            let (finding, mut evidence) = verifier.syllable(core, weak)?;
            let plan = match finding {
                Finding::None => Plan::Inspect,
                Finding::Review(c) => {
                    rows[index]["unconfirmed_syllable"] = serde_json::json!(c);
                    Plan::Inspect
                }
                Finding::Propose(c) => recovery.syllable(window, core, c).unwrap_or_else(|| {
                    evidence.status = "no_anchor";
                    Plan::Inspect
                }),
            };
            (plan, evidence)
        } else {
            continue;
        };
        let row = &mut rows[index];
        row["initial_evidence"] = row["evidence"].take();
        row["evidence"] = serde_json::to_value(evidence)?;
        row["proposal"] = serde_json::to_value(recovery.apply(plan))?;
    }
    let mut out = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut out, &row)?;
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

    #[test]
    fn short_uncovered_bursts_need_five_frames_and_a_clear_pause() {
        let mut flags = vec![false; 260];
        flags[0..4].fill(true);
        flags[20..25].fill(true);
        flags[41..46].fill(true);
        flags[80..115].fill(true);
        flags[145..150].fill(true);
        flags[231..236].fill(true);
        let clips = [Span {
            start: 145 * CHUNK,
            end: 150 * CHUNK,
            text: "가".into(),
            retry: false,
        }];
        let total = flags.len() * CHUNK;
        let normal = review_windows(&flags, &clips, total, Mode::Gaps);
        assert_eq!(normal.len(), 1);
        let all = review_windows(&flags, &clips, total, Mode::Conversation);
        assert_eq!(all.len(), 4);
        assert_eq!(all.iter().filter(|w| w.short).count(), 3);
        assert!(all.windows(2).all(|pair| pair[0].end <= pair[1].start));
        assert!(
            all.iter()
                .all(|w| w.end <= total && w.end - w.start >= RATE / 4)
        );
        assert!(
            all.iter()
                .any(|w| w.start == normal[0].start && w.end == normal[0].end && !w.short)
        );
    }

    #[test]
    fn only_a_single_unassigned_burst_may_be_marked() {
        let mut flags = [false; 120];
        flags[14..21].fill(true);
        flags[36..44].fill(true);
        flags[68..77].fill(true);
        flags[114..].fill(true);
        let total = flags.len() * CHUNK - 1;
        let make = |i, j| Window {
            start: i * CHUNK,
            end: j * CHUNK,
            short: false,
            burst: None,
        };
        let mut windows = [make(0, 54), make(54, 90), make(90, 120)];
        mark_bursts(&flags, &[], total, &mut windows);
        assert!(windows[0].burst.is_none());
        assert_eq!(windows[1].burst.unwrap().core, (68 * CHUNK, 77 * CHUNK));
        assert!(windows[2].burst.is_none());
        let mut weak = windows[1];
        let mut strong = [true; 120];
        strong[71..77].fill(false);
        weak.require_voice(&strong);
        assert!(weak.burst.unwrap().weak);
        weak.burst.as_mut().unwrap().core = (68 * CHUNK, 74 * CHUNK);
        weak.require_voice(&strong);
        assert!(weak.burst.is_none());
        strong[76] = true;
        windows[1].require_voice(&strong);
        assert!(!windows[1].burst.unwrap().weak);
        let clips = [Span {
            start: 76 * CHUNK,
            end: 90 * CHUNK,
            text: "하늘".into(),
            retry: false,
        }];
        let mut part = [make(54, 90)];
        mark_bursts(&flags, &clips, total, &mut part);
        assert!(part[0].burst.is_none());
    }

    proptest! {
        #[test]
        fn added_turns_respect_existing_windows_and_partial_last_frames(
            frames in 8usize..2500, tail in 0usize..CHUNK, seed in any::<u64>()
        ) {
            let total = (frames * CHUNK - tail).max(RATE/4);
            let mut rng=fastrand::Rng::with_seed(seed);
            let mut flags=vec![false;frames];
            let mut i=0;
            while i<frames {
                let j=(i+rng.usize(1..=65)).min(frames);
                flags[i..j].fill(true);
                i=j+rng.usize(0..=31);
            }
            let out=review_windows(&flags,&[],total,Mode::Verbatim);
            prop_assert!(out.iter().all(|w| w.end<=total && (RATE/4..=12*RATE).contains(&(w.end-w.start))));
            prop_assert!(out.windows(2).all(|p|p[0].end<=p[1].start));
            prop_assert_eq!(out.iter().filter(|w|!w.short).map(|w|(w.start,w.end)).collect::<Vec<_>>(), windows(&flags,&[],total));
        }
    }
}
