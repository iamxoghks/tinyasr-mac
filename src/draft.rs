//! Turn a recording into a review queue. Never treat predictions as gold text.
use crate::{
    assets::{self, hash_file, write_new},
    data::{self, MAX_SECONDS, RATE},
    evaluate, train,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::path::{Path, PathBuf};
use tinyasr::{Transcription, Word};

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
}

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

/// Examine only unassigned time; do not replace an existing hypothesis. Long
/// spans are subdivided evenly so the last window isn't a tiny fragment.
fn gaps(clips: &[Span], total: usize) -> Vec<(usize, usize)> {
    let mut windows = Vec::new();
    let mut a = 0;
    for (b, end) in clips
        .iter()
        .map(|c| (c.start, c.end))
        .chain([(total, total)])
    {
        let n = b.saturating_sub(a);
        if n >= 2 * RATE || clips.is_empty() {
            let count = n.div_ceil(12 * RATE);
            for i in 0..count {
                windows.push((a + i * n / count, a + (i + 1) * n / count));
            }
        }
        a = end;
    }
    windows
}

/// Speech that disappears in the long pass may decode in isolation. Keep the
/// original samples and flag these rows separately for review.
fn retry_gaps(
    audio: &Path,
    model: &tinyasr::Models,
    clips: &mut Vec<Span>,
    total: usize,
) -> Result<()> {
    for (a, b) in gaps(clips, total) {
        let pcm = data::read_window(audio, a.try_into()?, Some(b - a))?;
        if !pcm.iter().any(|v| v.abs() > 1e-5) {
            continue;
        }
        let mut tx =
            Transcription::new(model, "ko", tinyasr::DEFAULT_BEAM).map_err(anyhow::Error::msg)?;
        tx.push(&pcm);
        tx.finish();
        let words: Vec<_> = tx.flatten().collect();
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

pub fn draft(opt: &Options) -> Result<()> {
    let group = opt.group.trim();
    ensure!(!group.is_empty(), "empty group");
    let audio = opt.audio.canonicalize()?;
    ensure!(
        audio.is_file()
            && audio
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("wav")),
        "expected a local WAV file"
    );
    ensure!(
        opt.out.extension().is_some_and(|e| e == "jsonl")
            && !opt.out.exists()
            && !opt.out.is_symlink(),
        "choose a new .jsonl output"
    );
    let parent = opt
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    ensure!(parent.is_dir(), "output directory not found");
    let source = audio
        .strip_prefix(parent)
        .unwrap_or(&audio)
        .to_str()
        .context("audio path must be UTF-8")?;
    let digest = hash_file(&audio)?;
    let model = match &opt.run {
        Some(run) => train::candidate(run)?,
        None => evaluate::load_asr(Path::new(assets::TZF), assets::TZF_HASH)?,
    };
    let mut tx =
        Transcription::new(&model, "ko", tinyasr::DEFAULT_BEAM).map_err(anyhow::Error::msg)?;
    let mut words = Vec::new();
    let total = data::stream_wav(&audio, |pcm| {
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
    retry_gaps(&audio, &model, &mut clips, total)?;
    assets::verify(&audio, &digest)?;
    let mut bytes = Vec::new();
    for (i, clip) in clips.iter().enumerate() {
        let mark = if clip.retry { "-retry" } else { "" };
        serde_json::to_writer(
            &mut bytes,
            &serde_json::json!({
                "id":format!("{group}{mark}-{:05}",i + 1), "group":group,
                "audio":source, "sha256":digest, "reviewed":false,
                "start":clip.start as f64 / RATE as f64,
                "duration":(clip.end - clip.start) as f64 / RATE as f64,
                "text":clip.text,
            }),
        )?;
        bytes.push(b'\n');
    }
    write_new(&opt.out, &bytes)?;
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
