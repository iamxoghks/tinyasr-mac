//! Turn a recording into a review queue. Never treat predictions as gold text.
use crate::{
    assets::{self, hash_file},
    data::{self, MAX_SECONDS, RATE},
    evaluate,
    hotwords::Hotwords,
    train,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::path::{Path, PathBuf};
use tinyasr::Word;

mod outputs;
mod pauses;
mod recovery;
mod syllable;
mod turns;

#[derive(Args)]
pub struct Options {
    /// A local 16 kHz mono WAV; it may contain an entire lecture
    #[arg(long)]
    audio: PathBuf,
    /// Reuse this label for all clips from the same recording session
    #[arg(long)]
    group: String,
    /// New .jsonl file in an existing directory
    #[arg(long)]
    out: PathBuf,
    /// Use a completed candidate instead of the original ko pack
    #[arg(long)]
    run: Option<String>,
    /// Local UTF-8 file of up to 64 phrases, one per line
    #[arg(long, value_name = "FILE")]
    hotwords: Option<PathBuf>,
    /// Beam width for the entire draft, including independent re-decodes
    #[arg(long, default_value_t = tinyasr::DEFAULT_BEAM as u8, value_parser = clap::value_parser!(u8).range(2..=8))]
    beam: u8,
    /// Review short turns and verify proposals with varying audio context
    #[arg(long, requires = "pause_review")]
    conversation: bool,
    /// Also try to restore brief hesitations and isolated Korean syllables
    #[arg(long, requires = "conversation")]
    verbatim: bool,
    /// Write separate suggestions for uncovered speech, without changing the draft
    #[arg(long, value_name = "JSONL")]
    pause_review: Option<PathBuf>,
    /// New, unreviewed manifest with conservative recovery proposals
    #[arg(long, value_name = "JSONL", requires = "pause_review")]
    recover_out: Option<PathBuf>,
}

struct Decoder<'a> {
    model: &'a tinyasr::Models,
    hints: &'a Hotwords,
    beam: usize,
}

impl<'a> Decoder<'a> {
    fn stream(&self) -> Result<tinyasr::Transcription<'a>> {
        self.hints.stream(self.model, self.beam)
    }

    // A separate stream resets both VAD and decoder state at every new window.
    fn words(&self, pcm: &[f32]) -> Result<impl Iterator<Item = Word> + 'a> {
        self.hints.words(self.model, pcm, self.beam)
    }
}

#[derive(Clone)]
struct Span {
    start: usize,
    end: usize,
    text: String,
    retry: bool,
}

/// Prefer a pause or sentence boundary. Split long speech at a word boundary.
/// Adjacent clips share at most the midpoint of a pause. The timestamps are
/// approximate and must be checked, especially before and after a long gap.
fn segments(words: &[Word], total: usize) -> Result<Vec<Span>> {
    ensure!(!words.is_empty(), "no speech decoded");
    let pos = |t: f32| ((f64::from(t) * RATE as f64).round() as usize).min(total);
    let mut result = Vec::new();
    let mut first = 0;
    let mut left = 0;
    let mut text = String::new();
    for (i, word) in words.iter().enumerate() {
        if i > first && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
        let start = pos(words[first].start);
        let end = pos(word.end);
        let mut right = total;
        if let Some(next) = words.get(i + 1) {
            let gap = pos(next.start).saturating_sub(end);
            right = end + gap / 2;
            let pause = gap >= RATE * 3 / 5;
            let sentence =
                end.saturating_sub(start) >= 3 * RATE && word.text.ends_with(['.', '?', '!', '…']);
            let limit = pos(next.end).saturating_sub(start) > 12 * RATE;
            if next.join
                || !(pause || sentence || limit)
                || right.saturating_sub(left) < RATE / 4
                || total - right < RATE / 4
            {
                continue;
            }
        }
        let a = start
            .saturating_sub(RATE / 4)
            .max(left)
            .min(right.saturating_sub(RATE / 4));
        let b = (end + RATE / 4).min(right).max(a + RATE / 4);
        ensure!(
            a >= left && b <= right && b - a <= MAX_SECONDS * RATE,
            "unusable word timing at word {}, split the recording manually",
            i + 1
        );
        result.push(Span {
            start: a,
            end: b,
            text: std::mem::take(&mut text),
            retry: false,
        });
        first = i + 1;
        left = right;
    }
    Ok(result)
}

/// Adjacent, balanced half-open windows. WAV duration fits u32 on this 64-bit target.
fn parts(a: usize, b: usize) -> impl Iterator<Item = (usize, usize)> {
    let n = b - a;
    let count = n.div_ceil(12 * RATE);
    (0..count).map(move |i| (a + i * n / count, a + (i + 1) * n / count))
}

/// Examine only unassigned time; do not replace an existing hypothesis.
fn gaps(clips: &[Span], total: usize) -> Vec<(usize, usize)> {
    let mut windows = Vec::new();
    let mut a = 0;
    for (b, end) in clips
        .iter()
        .map(|c| (c.start, c.end))
        .chain([(total, total)])
    {
        if b.saturating_sub(a) >= 2 * RATE || clips.is_empty() {
            windows.extend(parts(a, b));
        }
        a = end;
    }
    windows
}

/// Speech that disappears in the long pass may decode in isolation. Keep the
/// original samples and flag these rows separately for review.
fn retry_gaps(
    audio: &Path,
    decoder: &Decoder<'_>,
    clips: &mut Vec<Span>,
    total: usize,
) -> Result<()> {
    for (a, b) in gaps(clips, total) {
        let pcm = data::read_window(audio, a.try_into()?, Some(b - a))?;
        if !pcm.iter().any(|v| v.abs() > 1e-5) {
            continue;
        }
        let words: Vec<_> = decoder.words(&pcm)?.collect();
        if !words.is_empty() {
            for mut clip in segments(&words, b - a)? {
                clip.start += a;
                clip.end += a;
                clip.retry = true;
                clips.push(clip);
            }
        }
    }
    clips.sort_unstable_by_key(|c| c.start);
    ensure!(
        !clips.is_empty(),
        "no speech decoded; inspect the recording manually"
    );
    for (a, b) in gaps(clips, total) {
        eprintln!(
            "Untranscribed interval, check {:.2}–{:.2}s",
            a as f64 / RATE as f64,
            b as f64 / RATE as f64
        );
    }
    Ok(())
}

fn destination(path: &Path) -> Result<PathBuf> {
    ensure!(
        path.extension().is_some_and(|e| e == "jsonl") && !path.exists() && !path.is_symlink(),
        "choose a new .jsonl output"
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    ensure!(parent.is_dir(), "output directory not found");
    Ok(parent.join(path.file_name().context("expected an output file")?))
}

fn cut_id(group: &str, i: usize, clip: &Span) -> String {
    let mark = if clip.retry { "-retry" } else { "" };
    format!("{group}{mark}-{:05}", i + 1)
}

// With review enabled the independent VAD scan can precede the decoder
// by one block. Move each allocation once and join before retrying gaps.
fn first_pass(
    audio: &Path,
    review: Option<&mut pauses::Scan>,
    mut decode: impl FnMut(&[f32]),
) -> Result<usize> {
    let Some(scan) = review else {
        return data::stream_wav(audio, |pcm| {
            decode(&pcm);
            Ok(())
        });
    };
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
            data::stream_wav(audio, |pcm| {
                scan.push(&pcm);
                sender
                    .send(pcm)
                    .map_err(|_| anyhow::anyhow!("decoder stopped"))
            })
        })?;
        for pcm in receiver {
            decode(&pcm);
        }
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("speech scan failed"))?
    })
}

pub fn draft(opt: &Options) -> Result<()> {
    let group = data::trim_nfc(&opt.group);
    ensure!(!group.is_empty(), "empty group");
    let audio = data::local_wav(&opt.audio)?;
    let out = destination(&opt.out)?;
    let sidecar = opt.pause_review.as_deref().map(destination).transpose()?;
    let proposed = opt.recover_out.as_deref().map(destination).transpose()?;
    let paths = [Some(&out), sidecar.as_ref(), proposed.as_ref()]
        .into_iter()
        .flatten()
        .map(PathBuf::as_path)
        .collect::<Vec<_>>();
    let outputs = outputs::Outputs::prepare(&paths)?;
    let hints = Hotwords::load(opt.hotwords.as_deref())?;
    let digest = hash_file(&audio)?;
    let model = match &opt.run {
        Some(run) => {
            let (path, sha) = train::candidate_path(run)?;
            evaluate::load_asr(&path, &sha, 4, Some(&hints))?
        }
        None => evaluate::load_asr(Path::new(assets::TZF), assets::TZF_HASH, 4, Some(&hints))?,
    };
    let decoder = Decoder {
        model: &model,
        hints: &hints,
        beam: opt.beam.into(),
    };
    let mut tx = decoder.stream()?;
    let mut review = sidecar
        .as_ref()
        .map(|_| pauses::Scan::new(opt.verbatim))
        .transpose()?;
    let mut words = Vec::new();
    let total = first_pass(&audio, review.as_mut(), |pcm| {
        tx.push(pcm);
        words.extend(tx.by_ref().flatten());
    })?;
    tx.finish();
    words.extend(tx.flatten());
    let mut clips = if words.is_empty() {
        Vec::new()
    } else {
        segments(&words, total)?
    };
    let mode = if opt.verbatim {
        pauses::Mode::Verbatim
    } else if opt.conversation {
        pauses::Mode::Conversation
    } else {
        pauses::Mode::Gaps
    };
    let windows = review
        .map(|s| s.windows(&clips, total, mode))
        .unwrap_or_default();
    retry_gaps(&audio, &decoder, &mut clips, total)?;
    let (suggestions, recovery) =
        pauses::alternatives(&windows, &audio, &decoder, &clips, &group, total, mode)?;
    assets::verify(&audio, &digest)?;
    let manifest = |path: &Path, rows: Vec<(String, &Span)>| -> Result<Vec<u8>> {
        let parent = path.parent().context("missing output parent")?;
        let source = audio
            .strip_prefix(parent)
            .unwrap_or(&audio)
            .to_str()
            .context("audio path must be UTF-8")?;
        let mut bytes = Vec::new();
        let mut previous = 0;
        for (id, clip) in rows {
            ensure!(
                clip.start >= previous
                    && clip.end <= total
                    && (RATE / 4..=MAX_SECONDS * RATE)
                        .contains(&clip.end.saturating_sub(clip.start)),
                "invalid proposed timing; no output was published"
            );
            previous = clip.end;
            serde_json::to_writer(
                &mut bytes,
                &serde_json::json!({
                    "id":id, "group":group, "origin":"draft",
                    "audio":source, "sha256":digest, "reviewed":false,
                    "start":clip.start as f64 / RATE as f64,
                    "duration":(clip.end - clip.start) as f64 / RATE as f64,
                    "text":clip.text,
                }),
            )?;
            bytes.push(b'\n');
        }
        Ok(bytes)
    };
    let bytes = manifest(
        &out,
        clips
            .iter()
            .enumerate()
            .map(|(i, c)| (cut_id(&group, i, c), c))
            .collect(),
    )?;
    let proposed = proposed
        .as_deref()
        .map(|path| manifest(path, recovery.rows()?))
        .transpose()?;
    let mut data = vec![bytes.as_slice()];
    if sidecar.is_some() {
        data.push(&suggestions);
    }
    if let Some(proposal) = &proposed {
        data.push(proposal);
    }
    outputs.publish(&data)?;
    if sidecar.is_some() {
        eprintln!(
            "{} speech windows for separate review, {} proposed repairs. Check timing and text.",
            windows.len(),
            recovery.changes
        );
    }
    eprintln!(
        "{} draft cuts from {:.2}s. Check wording and boundaries before setting reviewed to true.",
        clips.len(),
        total as f64 / RATE as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn windows_partition_the_whole_interval(
            a in 0u32..=u32::MAX, b in 0u32..=u32::MAX
        ) {
            let (a, b) = (a.min(b) as usize, a.max(b) as usize);
            let mut last = a;
            let mut max = 0;
            let mut min = usize::MAX;
            for (left, right) in parts(a, b) {
                prop_assert_eq!(last, left);
                prop_assert!(left < right && right <= b);
                last = right;
                max = max.max(right - left);
                min = min.min(right - left);
            }
            prop_assert_eq!(last, b);
            prop_assert!(max <= 12 * RATE && max.saturating_sub(min) <= 1);
        }

        #[test]
        fn chronological_words_are_never_dropped_or_duplicated(
            durations in prop::collection::vec((10u32..180,0u32..120,any::<bool>()),1..70)
        ) {
            let mut tick = 0u32;
            let words: Vec<_> = durations
                .into_iter()
                .enumerate()
                .map(|(i, (len, gap, stop))| {
                    tick += gap;
                    let start = tick as f32 / 100.;
                    tick += len;
                    Word {
                        start,
                        end: tick as f32 / 100.,
                        text: format!("w{i}{}", if stop { "." } else { "" }),
                        join: false,
                    }
                })
                .collect();
            let total = tick as usize * RATE / 100 + RATE;
            let spans = segments(&words, total).unwrap();
            let text = spans
                .iter()
                .flat_map(|s| s.text.split_whitespace())
                .collect::<Vec<_>>();
            prop_assert_eq!(
                text,
                words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>()
            );
            prop_assert!(spans.windows(2).all(|w| w[0].end <= w[1].start));
            prop_assert!(spans.iter().all(|s| s.end <= total
                && (RATE / 4..=MAX_SECONDS * RATE).contains(&(s.end - s.start))));
            for (a, b) in gaps(&spans, total) {
                prop_assert!(spans.iter().all(|s| b <= s.start || s.end <= a));
            }
        }
    }
    #[test]
    fn long_leading_internal_and_trailing_gaps_do_not_overlap_words() {
        let span = |a: usize, b: usize| Span {
            start: a * RATE,
            end: b * RATE,
            text: "예시".into(),
            retry: false,
        };
        let windows = gaps(&[span(4, 8), span(9, 11), span(36, 39)], 42 * RATE);
        assert_eq!(windows.len(), 5);
        assert_eq!(windows[0], (0, 4 * RATE));
        assert_eq!(windows[1].0, 11 * RATE);
        assert_eq!(windows[3].1, 36 * RATE);
        assert_eq!(windows[4], (39 * RATE, 42 * RATE));
        assert!(windows.iter().all(|(a, b)| b - a <= 12 * RATE));
        assert_eq!(gaps(&[], RATE), [(0, RATE)]);
    }

    #[test]
    fn draft_preserves_words_and_splits_at_pauses_or_length() -> Result<()> {
        let mut words = Vec::new();
        for i in 0..25 {
            let start = i as f32 + if i > 4 { 2.0 } else { 0.0 };
            words.push(Word {
                text: if i == 3 {
                    "하늘.".into()
                } else {
                    format!("말{i}")
                },
                start,
                end: start + 0.96,
                join: false,
            });
        }
        let total = 27 * RATE;
        let clips = segments(&words, total)?;
        assert_eq!(clips.len(), 4);
        assert_eq!(clips[0].text, "말0 말1 말2 하늘.");
        assert_eq!(clips[1].text, "말4");
        assert!(clips.windows(2).all(|w| w[0].end <= w[1].start));
        assert!(
            clips
                .iter()
                .all(|c| c.end <= total && (RATE / 4..=15 * RATE).contains(&(c.end - c.start)))
        );
        assert_eq!(
            clips
                .iter()
                .flat_map(|c| c.text.split_whitespace())
                .collect::<Vec<_>>(),
            words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>()
        );
        assert!(segments(&[], total).is_err());
        Ok(())
    }
}
