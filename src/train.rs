// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted the TinyASR fine-tuning workflow to a single-process Rust trainer on macOS.
// See NOTICE for upstream source and original copyright notices.
use crate::{
    assets::{self, hash_file, write_json},
    checkpoint,
    data::{Dataset, Fingerprints},
    evaluate::{self, Comparison},
    export,
    guard::Guard,
    hotwords::Hotwords,
    learn::{CacheStats, EncoderCache, Scope},
    model::Weights,
    optim::{Adam, accumulate},
    qat::Qat,
    selection::{Selection, Trial},
    syllable::Init,
    tokens::Korean,
};
use anyhow::{Context, Result, ensure};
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
    /// Reject partial overlap within train or valid, instead of warning
    #[arg(long)]
    pub strict_overlap: bool,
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
    /// Select by deployed validation CER every N epochs and at completion (0: last only)
    #[arg(long, default_value_t = 1, value_name = "EPOCHS")]
    pub eval_every: usize,
    /// Number of utterances accumulated for each Adam step
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    #[arg(long, default_value_t = 1.0e-5)]
    pub lr: f32,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// In-memory frozen encoder cache, 0 to disable (joiner/decoder only, max 512)
    #[arg(long, default_value_t = 128)]
    pub cache_mib: usize,
    /// Opt in to private, persistent frozen features under runs/ (0..4096 MiB)
    #[arg(long, default_value_t = 0)]
    pub disk_cache_mib: usize,
    /// Simulate the deployed INT4/INT8 weights during training with FP32 Adam
    #[arg(long)]
    pub qat: bool,
    /// Initial values for newly assigned syllables, if any
    #[arg(long, value_enum, default_value = "neighbors")]
    pub syllable_init: Init,
    /// Keep the latest optimizer checkpoint every N steps and on completion (0 disables)
    #[arg(long, default_value_t = 100, value_name = "N")]
    pub save_every: usize,
    /// Read a checkpoint from a previous run. Set --run to a fresh name
    #[arg(long, value_name = "SOURCE_RUN")]
    pub resume: Option<String>,
    /// Pause at this absolute optimizer step and save, without final evaluation
    #[arg(long, value_name = "STEP")]
    pub stop_after: Option<usize>,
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
    #[serde(default)]
    selected_step: usize,
    #[serde(default)]
    eval_every: usize,
    #[serde(default)]
    validation_history: Vec<Trial>,
    train_time_s: f64,
    #[serde(default)]
    encoder_cache: CacheStats,
    #[serde(default)]
    qat_tensors: usize,
    #[serde(default)]
    syllable_init: Option<Init>,
    #[serde(default)]
    resumed_from_step: usize,
    #[serde(default)]
    save_every: usize,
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
    train.check_overlaps("train", input.strict_overlap)?;
    valid.check_overlaps("valid", input.strict_overlap)?;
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

fn scores(
    w: &Weights,
    train: &Dataset,
    valid: &Dataset,
    cache: &mut EncoderCache,
) -> Result<Scores> {
    let mut loss = |set: &Dataset| -> Result<f64> {
        let mut total = 0.;
        let mut tokens = 0;
        for cut in &set.cuts {
            let f = cache.forward(w, cut)?;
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
    let mut cache = EncoderCache::new(opt.scope, opt.cache_mib)?;
    if opt.disk_cache_mib != 0 {
        ensure!(
            opt.scope < Scope::Last,
            "only a frozen encoder supports --disk-cache-mib (joiner or decoder)"
        );
        cache.set_disk(crate::cache::Disk::open(
            device,
            opt.qat,
            opt.disk_cache_mib,
        )?);
    }
    let per_epoch = train.cuts.len().div_ceil(opt.batch);
    let target = per_epoch
        .checked_mul(opt.epochs)
        .context("too many training steps")?;
    let extra_syllables: String = tok.extra.iter().collect();
    let syllable_init = (!tok.extra.is_empty()).then_some(opt.syllable_init);
    let signature = checkpoint::signature((
        device,
        opt.scope,
        opt.batch,
        opt.lr.to_bits(),
        opt.seed,
        opt.qat,
        &extra_syllables,
        syllable_init,
        &train.manifest_hash,
        train.resume_ids(),
        &valid.manifest_hash,
        valid.resume_ids(),
    ))?;
    let mut w = export::load()?;
    let (mut adam, mut selection) = if let Some(source) = &opt.resume {
        checkpoint::load(&assets::run_path(source)?, &signature, opt.scope, &mut w)?
    } else {
        opt.syllable_init.apply(&mut w, &tok)?;
        (Adam::default(), Selection::default())
    };
    if opt.eval_every == 0 {
        selection = Selection::default();
    }
    let resumed_from_step = adam.steps;
    ensure!(
        resumed_from_step <= target,
        "checkpoint exceeds --epochs (total target)"
    );
    if let Some(stop) = opt.stop_after {
        ensure!(
            stop > resumed_from_step && stop < target,
            "choose a stop step after the checkpoint and before the final step"
        );
    }
    let dir = assets::new_run(&opt.run)?;
    let mut writer = checkpoint::Writer::default();
    let qat = Qat::new(opt.qat, &w, opt.scope)?;
    let qat_tensors = qat.count();
    let trainable: usize = w
        .iter()
        .filter(|(name, _)| opt.scope.trains(name))
        .map(|(_, v)| v.size())
        .sum();
    eprintln!("{device} {:?} – {trainable} parameters", opt.scope);
    let before = scores(qat.view(&w)?.as_ref(), &train, &valid, &mut cache)?;
    eprintln!("initial nll/token {}", serde_json::to_string(&before)?);
    // Old checkpoints may predate validation selection. Evaluate a loaded
    // epoch boundary before moving past it if it belongs to this schedule.
    if resumed_from_step > 0
        && opt.eval_every > 0
        && resumed_from_step.is_multiple_of(per_epoch)
        && (resumed_from_step / per_epoch).is_multiple_of(opt.eval_every)
        && selection
            .trials
            .last()
            .is_none_or(|t| t.step != resumed_from_step)
    {
        guard.before_save()?;
        selection.measure(&dir, resumed_from_step, (&w, opt.scope, &tok), &valid)?;
    }
    let mut train_time_s = 0.;
    let mut rng = fastrand::Rng::with_seed(opt.seed);
    let mut order: Vec<_> = (0..train.cuts.len()).collect();
    for epoch in 1..=opt.epochs {
        // Replay only the shuffles of previous epochs, never their Adam updates.
        rng.shuffle(&mut order);
        let offset = resumed_from_step.saturating_sub((epoch - 1) * per_epoch);
        for batch in order.chunks(opt.batch).skip(offset) {
            let now = Instant::now();
            let view = qat.view(&w)?;
            let mut batch_grad = Weights::new();
            let mut loss = 0.;
            let mut tokens = 0;
            for &i in batch {
                let cut = &train.cuts[i];
                let f = cache.forward(&view, cut)?;
                let (nll, grad) = f.objective(&view, &cut.tokens, Some(opt.scope))?;
                accumulate(&mut batch_grad, grad)?;
                loss += nll;
                tokens += cut.tokens.len();
            }
            drop(view);
            let norm = adam.update(&mut w, batch_grad, tokens, opt.lr)?;
            train_time_s += now.elapsed().as_secs_f64();
            eprintln!(
                "epoch {epoch} step {} batch nll/token {:.5} grad_norm {:.5} MLX peak {:.0} MiB",
                adam.steps,
                loss / tokens as f64,
                norm,
                memory::peak_memory()? as f64 / 1048576.
            );
            let boundary = opt.eval_every != 0
                && epoch.is_multiple_of(opt.eval_every)
                && adam.steps.is_multiple_of(per_epoch);
            if adam.steps == target || boundary {
                guard.before_save()?;
                selection.measure(&dir, adam.steps, (&w, opt.scope, &tok), &valid)?;
            }
            let pause = opt.stop_after == Some(adam.steps);
            if pause
                || (opt.save_every > 0
                    && (adam.steps.is_multiple_of(opt.save_every) || adam.steps == target))
            {
                guard.before_save()?;
                writer.save(&dir, &signature, &w, &adam, &selection)?;
                eprintln!("Saved optimizer step {}", adam.steps);
            }
            if pause {
                println!("{}", dir.join("resume.json").display());
                return Ok(());
            }
        }
    }
    let steps = adam.steps;
    ensure!(steps == target, "incomplete training schedule");
    if selection.trials.last().is_none_or(|t| t.step != target) {
        guard.before_save()?;
        selection.measure(&dir, target, (&w, opt.scope, &tok), &valid)?;
    }
    if resumed_from_step == target && opt.save_every > 0 {
        guard.before_save()?;
        writer.save(&dir, &signature, &w, &adam, &selection)?;
    }
    drop(adam);
    let winner = selection.select(&mut w, &valid)?;
    eprintln!("Selected validation step {} of {steps}", winner.step);
    let after = scores(qat.view(&w)?.as_ref(), &train, &valid, &mut cache)?;
    drop(qat);
    let encoder_cache = cache.finish();
    eprintln!("selected nll/token {}", serde_json::to_string(&after)?);
    guard.before_save()?;
    let checkpoint = dir.join("model.safetensors");
    export::save_checkpoint(&w, &checkpoint, &extra_syllables)?;
    write_json(&dir.join("tokens.json"), &tok.pieces)?;
    let runtime = dir.join("ko.tzf.gz");
    let changed_runtime_tensors = selection.publish((&w, opt.scope, &tok), &runtime)?;
    drop(w);
    memory::clear_cache()?;
    let tzf_sha256 = winner.tzf_sha256;
    let validation = winner.validation;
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
        selected_step: winner.step,
        eval_every: opt.eval_every,
        validation_history: selection.trials,
        train_time_s,
        encoder_cache,
        qat_tensors,
        syllable_init,
        resumed_from_step,
        save_every: opt.save_every,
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
    write_json(&dir.join("report.json"), &report)?;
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

pub fn candidate_path(run: &str) -> Result<(PathBuf, String)> {
    let (dir, report) = completed(run)?;
    Ok((dir.join("ko.tzf.gz"), report.tzf_sha256))
}

pub fn test(run: &str, path: &Path, show_changes: bool, hotwords: Option<&Path>) -> Result<()> {
    let (dir, report) = completed(run)?;
    let out = dir.join("test.json");
    ensure!(!out.exists(), "this run already has test results");
    let test = Dataset::open(path, None)?;
    report.train_ids.disjoint(&test.ids)?;
    report.valid_ids.disjoint(&test.ids)?;
    test.check_overlaps("test", true)?;
    let hints = Hotwords::load(hotwords)?;
    let (raw, biased) = evaluate::compare(
        &test,
        &dir.join("ko.tzf.gz"),
        &report.tzf_sha256,
        show_changes,
        hotwords.map(|_| &hints),
    )?;
    let mut result = serde_json::to_value(raw)?;
    if let Some(biased) = biased {
        result["with_hotwords"] = serde_json::to_value(biased)?;
    }
    let text = serde_json::to_string_pretty(&result)?;
    assets::write_new(&out, text.as_bytes())?;
    println!("{text}");
    Ok(())
}
