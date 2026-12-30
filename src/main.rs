//! TinyASR Korean fine-tuning. No service, Python interpreter or network at runtime.
extern crate alloc;
mod assets;
mod checkpoint;
mod data;
mod draft;
mod evaluate;
mod export;
mod guard;
mod hotwords;
mod learn;
mod model;
mod optim;
#[cfg(test)]
mod parity;
mod qat;
mod syllable;
mod tdt;
mod tokens;
mod train;

// Compile the exact private frontend from the same pinned engine, with serial
// iteration for this single-utterance training process. Never edit its sources.
#[rustfmt::skip]
#[allow(dead_code, clippy::all)]
#[path="../runtime/tinyasr/src/fbank.rs"]
mod fbank;
mod par {
    pub fn chunks_mut<T>(a: &mut [T], width: usize, _work: usize, f: impl Fn(usize, &mut [T])) {
        for (i, part) in a.chunks_mut(width).enumerate() {
            f(i, part);
        }
    }
}

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use mlx_rs::{Device, memory, with_device};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "Korean TinyASR finetuning on Apple silicon")]
struct Cli {
    /// Wait for LocalAI lock and resource admission
    #[arg(long, global = true)]
    wait: bool,
    #[arg(long, global = true, value_enum, default_value = "metal")]
    device: Backend,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(ValueEnum, Copy, Clone)]
enum Backend {
    Metal,
    Cpu,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print Korean token ids or unknown characters for explicit terms
    Vocab {
        /// Optionally map missing Hangul syllables to unused ids 23..31
        #[arg(long, default_value = "")]
        syllables: String,
        #[arg(required=true,num_args=1..)]
        terms: Vec<String>,
    },
    /// Preflight paired audio and transcripts without loading the acoustic model
    Check(train::Inputs),
    /// Propose timestamped clips from a long WAV for manual review
    Draft(draft::Options),
    /// Fit a new local candidate, reload it and measure validation CER
    Train(train::Options),
    /// Compare a finished run to the release pack on disjoint unseen recordings
    Test {
        #[arg(long)]
        run: String,
        #[arg(long)]
        input: PathBuf,
        /// Print changed normalized hypotheses and references to local stderr
        #[arg(long, conflicts_with = "hotwords")]
        show_changes: bool,
        /// Also score both models with the same private UTF-8 phrase list
        #[arg(long, value_name = "FILE")]
        hotwords: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    // SAFETY: Set once before creating any threads. Audio-derived data stays private.
    unsafe {
        libc::umask(0o077);
    }
    let cli = Cli::parse();
    if let Cmd::Vocab {
        ref terms,
        ref syllables,
    } = cli.command
    {
        return tokens::Korean::load()?
            .with_syllables(syllables)?
            .audit(terms);
    }
    if let Cmd::Check(ref input) = cli.command {
        train::check(input)?;
        return Ok(());
    }
    let guard = guard::Guard::acquire(cli.wait)?;
    match cli.command {
        Cmd::Check(_) | Cmd::Vocab { .. } => unreachable!(),
        Cmd::Draft(options) => draft::draft(&options),
        Cmd::Test {
            run,
            input,
            show_changes,
            hotwords,
        } => train::test(&run, &input, show_changes, hotwords.as_deref()),
        Cmd::Train(opt) => {
            let (device, name) = match cli.device {
                Backend::Cpu => (Device::cpu(), "cpu"),
                Backend::Metal => (Device::gpu(), "metal"),
            };
            memory::set_cache_limit(128 << 20)?;
            memory::set_memory_limit(2304 << 20)?;
            with_device(device, || train::train(&opt, &guard, name))
        }
    }
}
