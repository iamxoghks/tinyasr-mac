// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted the TinyASR fine-tuning workflow to a single-process Rust trainer on macOS.
// See NOTICE for upstream source and original copyright notices.
use crate::{
    assets::{self, hash_file, write_new},
    data::{Dataset, Fingerprints},
    evaluate::{self, Comparison},
    export,
    guard::Guard,
    learn::{Forward, Scope, features},
    model::Weights,
    optim::{Adam, accumulate},
    tokens::Korean,
};
use anyhow::{Result, ensure};
use clap::Args;
use mlx_rs::memory;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Args)]
pub struct Inputs {
    /// JSONL with audio, text, optional id, start, duration, group and sha256
    #[arg(long)]
    pub train: PathBuf,
    /// Separate recordings for validation; keep test recordings out of both
    #[arg(long)]
    pub valid: PathBuf,
    /// Explicitly fill up to 9 unused rows with missing Hangul syllables seen in train
    #[arg(long, default_value = "")]
    pub syllables: String,
}

#[derive(Args)]
pub struct Options {
    #[command(flatten)]
    pub data: Inputs,
    /// A fresh subdirectory of runs/
    #[arg(long)]
    pub run: String,
    #[arg(long, value_enum, default_value = "decoder")]
    pub scope: Scope,
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Number of utterances accumulated for each Adam step
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    #[arg(long, default_value_t = 1.0e-5)]
    pub lr: f32,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Serialize, Deserialize)]
struct Scores {
    train_nll_per_token: f64,
    valid_nll_per_token: f64,
}

#[derive(Serialize, Deserialize)]
struct Report {
    experiment: String,
    base_sha256: String,
    extra_syllables: String,
    scope: Scope,
    lr: f32,
    epochs: usize,
    batch: usize,
    seed: u64,
    train_hash: String,
    train_cuts: usize,
    train_seconds: f64,
    trainable: usize,
    steps: usize,
    train_time_s: f64,
    before: Scores,
    after: Scores,
    validation: Comparison,
    safetensors_sha256: String,
    tzf_sha256: String,
    changed_runtime_tensors: usize,
    peak_mlx_bytes: usize,
    sampled_peak_rss_bytes: u64,
    train_ids: Fingerprints,
    valid_ids: Fingerprints,
}

pub fn check(input: &Inputs) -> Result<(Dataset, Dataset, Korean)> {
    let tok = Korean::load()?.with_syllables(&input.syllables)?;
    let train = Dataset::open(&input.train, Some(&tok))?;
    let valid = Dataset::open(&input.valid, Some(&tok))?;
    train.ids.disjoint(&valid.ids)?;
    for (i, ch) in tok.extra.iter().enumerate() {
        let id = (crate::tokens::FIRST_RESERVED + i) as i32;
        ensure!(
            train.cuts.iter().any(|cut| cut.tokens.contains(&id)),
            "extra syllable {ch} is absent from training audio labels"
        );
    }
    eprintln!(
        "train {} ({:.2}s), valid {} ({:.2}s), disjoint",
        train.cuts.len(),
        train.seconds(),
        valid.cuts.len(),
        valid.seconds()
    );
    Ok((train, valid, tok))
}

fn scores(w: &Weights, train: &Dataset, valid: &Dataset) -> Result<Scores> {
    let loss = |set: &Dataset| -> Result<f64> {
        let mut total = 0.;
        let mut tokens = 0;
        for cut in &set.cuts {
            let f = Forward::new(w, features(cut)?, &cut.tokens)?;
            total += f.objective(w, &cut.tokens, None)?.0;
            tokens += cut.tokens.len();
        }
        Ok(total / tokens as f64)
    };
    Ok(Scores {
        train_nll_per_token: loss(train)?,
        valid_nll_per_token: loss(valid)?,
    })
}

pub fn train(opt: &Options, guard: &Guard, device: &str) -> Result<()> {
    ensure!(
        opt.lr > 0. && opt.lr.is_finite() && opt.batch > 0 && opt.epochs > 0,
        "lr, batch and epochs must be positive"
    );
    let (train, valid, tok) = check(&opt.data)?;
    ensure!(
        tok.extra.is_empty() || opt.scope != Scope::Joiner,
        "new syllables also need the decoder embedding, choose decoder, last or full"
    );
    let dir = assets::new_run(&opt.run)?;
    let mut w = export::load()?;
    let trainable: usize = w
        .iter()
        .filter(|(name, _)| opt.scope.trains(name))
        .map(|(_, v)| v.size())
        .sum();
    eprintln!("{device} {:?} – {trainable} parameters", opt.scope);
    let before = scores(&w, &train, &valid)?;
    eprintln!("initial nll/token {}", serde_json::to_string(&before)?);
    let now = Instant::now();
    let mut adam = Adam::default();
    let mut rng = fastrand::Rng::with_seed(opt.seed);
    let mut order: Vec<_> = (0..train.cuts.len()).collect();
    for epoch in 1..=opt.epochs {
        rng.shuffle(&mut order);
        for batch in order.chunks(opt.batch) {
            let mut batch_grad = Weights::new();
            let mut loss = 0.;
            let mut tokens = 0;
            for &i in batch {
                let cut = &train.cuts[i];
                let f = Forward::new(&w, features(cut)?, &cut.tokens)?;
                let (nll, grad) = f.objective(&w, &cut.tokens, Some(opt.scope))?;
                accumulate(&mut batch_grad, grad)?;
                loss += nll;
                tokens += cut.tokens.len();
            }
            let norm = adam.update(&mut w, batch_grad, tokens, opt.lr)?;
            eprintln!(
                "epoch {epoch} step {} batch nll/token {:.5} grad_norm {:.5} MLX peak {:.0} MiB",
                adam.steps,
                loss / tokens as f64,
                norm,
                memory::peak_memory()? as f64 / 1048576.
            );
        }
    }
    let train_time_s = now.elapsed().as_secs_f64();
    let steps = adam.steps;
    drop(adam);
    let after = scores(&w, &train, &valid)?;
    eprintln!("final nll/token {}", serde_json::to_string(&after)?);
    guard.before_save()?;
    let checkpoint = dir.join("model.safetensors");
    let extra_syllables: String = tok.extra.iter().collect();
    export::save_checkpoint(&w, &checkpoint, &extra_syllables)?;
    write_new(
        &dir.join("tokens.json"),
        &serde_json::to_vec_pretty(&tok.pieces)?,
    )?;
    let runtime = dir.join("ko.tzf.gz");
    let (bytes, changed_runtime_tensors) = export::pack(&w, opt.scope, &tok)?;
    ensure!(
        changed_runtime_tensors > 0,
        "no runtime changes survived export"
    );
    export::write_gzip(&runtime, &bytes)?;
    drop((w, bytes));
    memory::clear_cache()?;
    let tzf_sha256 = hash_file(&runtime)?;
    let validation = evaluate::compare(&valid, &runtime, &tzf_sha256, false)?;
    eprintln!("validation {}", serde_json::to_string(&validation)?);
    let report = Report {
        experiment: format!("ko-zapformer-tdt-unpruned-mlx-{device}"),
        base_sha256: assets::BASE.to_owned(),
        extra_syllables,
        scope: opt.scope,
        lr: opt.lr,
        epochs: opt.epochs,
        batch: opt.batch,
        seed: opt.seed,
        train_hash: train.manifest_hash.clone(),
        train_cuts: train.cuts.len(),
        train_seconds: train.seconds(),
        trainable,
        steps,
        train_time_s,
        before,
        after,
        validation,
        safetensors_sha256: hash_file(&checkpoint)?,
        tzf_sha256,
        changed_runtime_tensors,
        peak_mlx_bytes: memory::peak_memory()?,
        sampled_peak_rss_bytes: guard.peak(),
        train_ids: train.ids,
        valid_ids: valid.ids,
    };
    // Only a complete, reloaded run receives a report.
    write_new(
        &dir.join("report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", dir.display());
    Ok(())
}

fn completed(run: &str) -> Result<(PathBuf, Report)> {
    let dir = assets::run_path(run)?;
    let report: Report = serde_json::from_slice(&std::fs::read(dir.join("report.json"))?)?;
    ensure!(
        report.base_sha256 == assets::BASE,
        "unexpected base revision"
    );
    Ok((dir, report))
}

pub fn candidate(run: &str) -> Result<tinyasr::Models> {
    let (dir, report) = completed(run)?;
    evaluate::load_asr(&dir.join("ko.tzf.gz"), &report.tzf_sha256)
}

pub fn test(run: &str, path: &Path, show_changes: bool) -> Result<()> {
    let (dir, report) = completed(run)?;
    let out = dir.join("test.json");
    ensure!(!out.exists(), "this run already has test results");
    let test = Dataset::open(path, None)?;
    report.train_ids.disjoint(&test.ids)?;
    report.valid_ids.disjoint(&test.ids)?;
    let result = evaluate::compare(
        &test,
        &dir.join("ko.tzf.gz"),
        &report.tzf_sha256,
        show_changes,
    )?;
    write_new(&out, &serde_json::to_vec_pretty(&result)?)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
