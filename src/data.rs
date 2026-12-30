use crate::{
    assets::{hash_file, sha256},
    tokens::Korean,
};
use anyhow::{Context, Result, bail, ensure};
use hound::{SampleFormat, WavReader};
use serde::{Deserialize, Deserializer, Serialize};
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};
use unicode_normalization::UnicodeNormalization;

pub const RATE: usize = 16000;
pub const MAX_SECONDS: usize = 15;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    audio: PathBuf,
    text: String,
    /// Omitted is allowed for manual references. An explicit null is never a review.
    #[serde(default, deserialize_with = "present_review")]
    reviewed: Option<bool>,
    #[serde(default)]
    origin: Origin,
    id: Option<String>,
    #[serde(default)]
    start: f64,
    duration: Option<f64>,
    /// Same source recording, even when pre-split into different files.
    group: Option<String>,
    sha256: Option<String>,
}

#[derive(Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Origin {
    #[default]
    Manual,
    Draft,
}

fn present_review<'de, D: Deserializer<'de>>(d: D) -> Result<Option<bool>, D::Error> {
    bool::deserialize(d).map(Some)
}

fn identifier(value: &str) -> String {
    value.trim().nfc().collect()
}

impl Row {
    // v0.1 wrote a group-based ID, WAV hash and duration, but no explicit origin.
    fn legacy_draft(&self) -> bool {
        let (Some(id), Some(group)) = (&self.id, &self.group) else {
            return false;
        };
        self.sha256.is_some()
            && self.duration.is_some()
            && identifier(id)
                .strip_prefix(&identifier(group))
                .and_then(|s| s.strip_prefix("-retry-").or_else(|| s.strip_prefix('-')))
                .is_some_and(|s| s.len() >= 5 && s.bytes().all(|c| c.is_ascii_digit()))
    }

    fn check_review(&self) -> Result<()> {
        let draft = self.origin == Origin::Draft || self.legacy_draft();
        ensure!(
            self.reviewed == Some(true) || (!draft && self.reviewed.is_none()),
            "unreviewed draft: listen to the cut, check text and timing, then set reviewed to true"
        );
        Ok(())
    }
}

pub struct Cut {
    audio: PathBuf,
    offset: u32,
    count: usize,
    pub text: String,
    pub tokens: Vec<i32>,
    pub(crate) pcm_hash: String,
}

#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Fingerprints {
    pub source: Vec<String>,
    pub text: Vec<String>,
    pub pcm: Vec<String>,
}

impl Fingerprints {
    pub fn disjoint(&self, other: &Self) -> Result<()> {
        for (what, left, right) in [
            ("group or recording", &self.source, &other.source),
            ("normalized transcript", &self.text, &other.text),
            ("waveform", &self.pcm, &other.pcm),
        ] {
            let index: HashSet<_> = left.iter().collect();
            ensure!(
                !right.iter().any(|v| index.contains(v)),
                "split overlap: {what}"
            );
        }
        Ok(())
    }
}

pub struct Dataset {
    pub cuts: Vec<Cut>,
    pub ids: Fingerprints,
    pub manifest_hash: String,
}

fn samples(seconds: f64) -> Result<u32> {
    let n = (seconds * RATE as f64).round();
    ensure!(seconds >= 0. && n <= u32::MAX as f64, "invalid clip time");
    Ok(n as u32)
}

type Reader = WavReader<BufReader<File>>;

fn open_wav(audio: &Path) -> Result<Reader> {
    let wav = WavReader::open(audio)?;
    let spec = wav.spec();
    ensure!(
        spec.channels == 1 && spec.sample_rate == RATE as u32,
        "expected 16 kHz mono WAV"
    );
    Ok(wav)
}

fn read_pcm(wav: &mut Reader, n: usize) -> Result<Vec<f32>> {
    let spec = wav.spec();
    let pcm: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, bits @ (16 | 24 | 32)) => {
            let scale = 2f32.powi(1 - i32::from(bits));
            wav.samples::<i32>()
                .take(n)
                .map(|x| x.map(|v| v as f32 * scale))
                .collect::<hound::Result<_>>()?
        }
        (SampleFormat::Float, 32) => wav.samples::<f32>().take(n).collect::<hound::Result<_>>()?,
        _ => bail!("expected PCM16/24/32 or float32 WAV"),
    };
    ensure!(
        pcm.len() == n && pcm.iter().all(|v| v.is_finite() && v.abs() <= 2.),
        "invalid or truncated WAV"
    );
    Ok(pcm)
}

pub fn read_window(audio: &Path, offset: u32, count: Option<usize>) -> Result<Vec<f32>> {
    let mut wav = open_wav(audio)?;
    let remaining = wav
        .duration()
        .checked_sub(offset)
        .context("start outside WAV")? as usize;
    let n = count.unwrap_or(remaining);
    ensure!(
        (RATE / 4..=RATE * MAX_SECONDS).contains(&n) && n <= remaining,
        "use a 0.25–{MAX_SECONDS} second segment inside the recording"
    );
    wav.seek(offset)?;
    read_pcm(&mut wav, n)
}

fn read_segment(audio: &Path, offset: u32, count: Option<usize>) -> Result<Vec<f32>> {
    let pcm = read_window(audio, offset, count)?;
    ensure!(pcm.iter().any(|v| v.abs() > 1e-5), "silent segment");
    Ok(pcm)
}

/// The draft pass may read a long recording. Do not keep its PCM in memory.
pub fn stream_wav(audio: &Path, mut push: impl FnMut(&[f32])) -> Result<usize> {
    let mut wav = open_wav(audio)?;
    let total = wav.duration() as usize;
    ensure!(total >= RATE / 4, "audio too short");
    for start in (0..total).step_by(2 * RATE) {
        push(&read_pcm(&mut wav, (total - start).min(2 * RATE))?);
    }
    Ok(total)
}

fn pcm_hash(pcm: &[f32]) -> String {
    let bytes: Vec<_> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
    sha256(&bytes)
}

pub fn normalized(text: &str) -> String {
    text.nfc()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

impl Cut {
    pub fn samples(&self) -> Result<Vec<f32>> {
        let v = read_segment(&self.audio, self.offset, Some(self.count))?;
        ensure!(pcm_hash(&v) == self.pcm_hash, "source changed during run");
        Ok(v)
    }
    pub fn seconds(&self) -> f64 {
        self.count as f64 / RATE as f64
    }
}

impl Dataset {
    /// Resolve relative audio names next to the manifest. Preflight every row
    /// before making the first update. Keep audio out of the long-lived index.
    pub fn open(path: &Path, tokenizer: Option<&Korean>) -> Result<Self> {
        let mut ids = Fingerprints::default();
        let mut cuts = Vec::new();
        let mut names = HashSet::new();
        let mut waveforms = HashSet::new();
        let mut recordings = std::collections::HashMap::new();
        let manifest_hash = hash_file(path)?;
        for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let mut add = || -> Result<()> {
                let row: Row = serde_json::from_str(&line)?;
                row.check_review()?;
                if let Some(id) = row.id {
                    let id = identifier(&id);
                    ensure!(
                        !id.is_empty() && names.insert(id),
                        "missing or duplicate id"
                    );
                }
                let audio = path
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join(row.audio)
                    .canonicalize()?;
                ensure!(
                    audio.is_file()
                        && audio
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav")),
                    "expected a local WAV file"
                );
                let text: String = row.text.trim().nfc().collect();
                let norm = normalized(&text);
                ensure!(
                    !norm.is_empty() && text.len() <= 4096,
                    "missing or overlong transcript"
                );
                let tokens = tokenizer
                    .map(|tok| tok.encode(&text))
                    .transpose()?
                    .unwrap_or_default();
                let offset = samples(row.start)?;
                let count = row.duration.map(samples).transpose()?.map(|s| s as usize);
                let pcm = read_segment(&audio, offset, count)?;
                let pcm_hash = pcm_hash(&pcm);
                ensure!(
                    waveforms.insert(pcm_hash.clone()),
                    "duplicate waveform within split"
                );
                if !recordings.contains_key(&audio) {
                    recordings.insert(audio.clone(), hash_file(&audio)?);
                }
                let digest = &recordings[&audio];
                if let Some(expected) = row.sha256 {
                    ensure!(digest == &expected, "WAV checksum mismatch");
                }
                if let Some(group) = row.group {
                    let group = identifier(&group);
                    ensure!(!group.is_empty(), "empty group");
                    ids.source.push(sha256(group.as_bytes()));
                    // Also match v0.1 reports that stored decomposed macOS input.
                    let decomposed: String = group.nfd().collect();
                    if decomposed != group {
                        ids.source.push(sha256(decomposed.as_bytes()));
                    }
                }
                ids.source.push(digest.clone());
                ids.text.push(sha256(norm.as_bytes()));
                ids.pcm.push(pcm_hash.clone());
                cuts.push(Cut {
                    audio,
                    text,
                    tokens,
                    offset,
                    count: pcm.len(),
                    pcm_hash,
                });
                Ok(())
            };
            add().with_context(|| format!("{} line {}", path.display(), i + 1))?;
        }
        ensure!(!cuts.is_empty(), "empty input");
        ensure!(
            hash_file(path)? == manifest_hash,
            "manifest changed during preflight"
        );
        Ok(Self {
            cuts,
            ids,
            manifest_hash,
        })
    }
    pub fn seconds(&self) -> f64 {
        self.cuts.iter().map(Cut::seconds).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn draft_review_is_explicit_including_v01_rows() {
        let check = |fields: serde_json::Value| {
            let mut row = serde_json::json!({"text":"예시","audio":"clip.wav"});
            row.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            serde_json::from_value::<Row>(row).is_ok_and(|r| r.check_review().is_ok())
        };
        assert!(check(serde_json::json!({})));
        assert!(!check(serde_json::json!({"reviewed":null})));
        assert!(!check(serde_json::json!({"origin":"draft"})));
        assert!(!check(
            serde_json::json!({"origin":"draft","reviewed":false})
        ));
        assert!(check(serde_json::json!({"origin":"draft","reviewed":true})));
        for id in ["session-00001", "session-retry-00022"] {
            assert!(!check(
                serde_json::json!({"group":"session","id":id,"duration":1,"sha256":"hash"})
            ));
        }
    }

    #[test]
    fn group_and_id_use_the_same_unicode_form() {
        assert_eq!(identifier(" 한글 "), identifier("한글"));
    }

    #[test]
    fn cut_limits_and_rechecking_source() {
        let d = tempfile::tempdir().unwrap();
        let wav = d.path().join("test.wav");
        let write = |rate, amplitude| {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&wav, spec).unwrap();
            for i in 0..16000 {
                w.write_sample(if i < 8000 { 0i16 } else { amplitude })
                    .unwrap();
            }
            w.finalize().unwrap();
        };
        write(16000, 16384);
        assert!(read_segment(&wav, 0, Some(8000)).is_err());
        assert!(read_segment(&wav, 10000, Some(7000)).is_err());
        let input = d.path().join("list");
        fs::write(
            &input,
            r#"{"audio":"test.wav","text":"한글","start":0.5,"duration":0.25}"#,
        )
        .unwrap();
        let ds = Dataset::open(&input, None).unwrap();
        assert_eq!(ds.cuts[0].samples().unwrap(), vec![0.5; 4000]);
        let mut pcm = Vec::new();
        assert_eq!(
            stream_wav(&wav, |chunk| pcm.extend_from_slice(chunk)).unwrap(),
            RATE
        );
        assert_eq!(ds.cuts[0].samples().unwrap(), pcm[8000..12000]);
        let mut row: serde_json::Value =
            serde_json::from_slice(&fs::read(&input).unwrap()).unwrap();
        row["reviewed"] = false.into();
        fs::write(&input, row.to_string()).unwrap();
        assert!(Dataset::open(&input, None).is_err());
        row["reviewed"] = true.into();
        fs::write(&input, row.to_string()).unwrap();
        assert!(Dataset::open(&input, None).is_ok());
        write(16000, 123);
        assert!(ds.cuts[0].samples().is_err());
        write(48000, 123);
        assert!(Dataset::open(&input, None).is_err());
    }

    #[test]
    fn leakage_checks_cover_group_text_and_pcm() {
        let ids = Fingerprints {
            source: vec!["group".into()],
            text: vec![normalized("안 녕.")],
            pcm: vec!["hash".into()],
        };
        let mut rhs = Fingerprints::default();
        ids.disjoint(&rhs).unwrap();
        rhs.source.push("group".into());
        assert!(ids.disjoint(&rhs).is_err());
        rhs.source.clear();
        rhs.text.push(normalized("안녕!"));
        assert!(ids.disjoint(&rhs).is_err());
        rhs.text.clear();
        rhs.pcm.push("hash".into());
        assert!(ids.disjoint(&rhs).is_err());
    }
}
