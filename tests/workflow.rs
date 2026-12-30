//! Public training examples only. This integration smoke test never loads the
//! FLEURS test split, updates the checkout or uses a real private dictionary.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, os::unix::fs::symlink, path::Path, process::Command};

fn cli(dir: &Path, args: &[&str], success: bool) -> Result<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_tinyasr-mac"))
        .current_dir(dir)
        .args(args)
        .output()?;
    let logs = format!(
        "{}{}",
        String::from_utf8(out.stdout)?,
        String::from_utf8(out.stderr)?
    );
    ensure!(
        out.status.success() == success,
        "unexpected CLI status: {logs}"
    );
    Ok(logs)
}

fn json(root: &Path, name: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(root.join(name))?)?)
}

#[test]
#[ignore = "pinned model and FLEURS train split, actual Metal training and decoding"]
fn resume_across_epoch_and_private_phrases() -> Result<()> {
    let sandbox = tempfile::tempdir()?;
    let d = sandbox.path();
    let runtime = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    fs::create_dir_all(d.join("runtime/tinyasr"))?;
    for dir in ["hf", "tinyasr/models", "fleurs"] {
        symlink(runtime.join(dir), d.join("runtime").join(dir))?;
    }
    let lines = fs::read_to_string(runtime.join("fleurs/train.jsonl"))?;
    let mut rows: Vec<Value> = lines
        .lines()
        .take(5)
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    ensure!(rows.len() == 5, "run tools/fleurs.py first");
    for row in &mut rows {
        row["audio"] = format!(
            "runtime/fleurs/{}",
            row["audio"].as_str().context("missing WAV")?
        )
        .into();
    }
    let put = |name: &str, slice: &[Value]| {
        let text = slice.iter().map(|v| format!("{v}\n")).collect::<String>();
        fs::write(d.join(name), text)
    };
    put("train.jsonl", &rows[..3])?;
    put("valid.jsonl", &rows[3..4])?;
    put("check.jsonl", &rows[4..])?;
    // Three cuts, two per step: the second batch is short. Pause in epoch two.
    let train = |run: &str, opts: &[&str], success: bool| {
        let mut args = vec![
            "train",
            "--train",
            "train.jsonl",
            "--valid",
            "valid.jsonl",
            "--epochs",
            "2",
            "--batch",
            "2",
            "--run",
            run,
            "--qat",
        ];
        args.extend_from_slice(opts);
        cli(d, &args, success)
    };
    train("control", &["--save-every", "0", "--cache-mib", "0"], true)?;
    train("paused", &["--stop-after", "3", "--save-every", "2"], true)?;
    let saved = json(d, "runs/paused/resume.json")?;
    assert_eq!(saved["step"], 3);
    assert!(!d.join("runs/paused/report.json").exists());
    assert!(
        train("mismatch", &["--resume", "paused", "--seed", "1"], false)?
            .contains("resume mismatch")
    );
    assert!(!d.join("runs/mismatch").exists());
    train("continued", &["--resume", "paused"], true)?;
    assert_eq!(json(d, "runs/paused/resume.json")?, saved);
    let before = json(d, "runs/control/report.json")?;
    let after = json(d, "runs/continued/report.json")?;
    assert_eq!(after["steps"], 4);
    assert_eq!(after["resumed_from_step"], 3);
    assert_eq!(after["qat_tensors"], 166);
    assert_eq!(before["encoder_cache"]["hits"], 0);
    assert!(after["encoder_cache"]["hits"].as_u64().unwrap() > 0);
    for key in ["tzf_sha256", "after", "validation"] {
        assert_eq!(before[key], after[key], "{key}");
    }
    let private_phrase = "바다 여행";
    fs::write(d.join("phrases.txt"), private_phrase)?;
    let test = [
        "test",
        "--run",
        "continued",
        "--input",
        "check.jsonl",
        "--hotwords",
        "phrases.txt",
    ];
    let log = cli(d, &test, true)?;
    let report = json(d, "runs/continued/test.json")?;
    assert_eq!(report["cuts"], 1);
    assert_eq!(report["with_hotwords"]["cuts"], 1);
    for source in [&log, &report.to_string()] {
        assert!(!source.contains(private_phrase) && !source.contains("phrases.txt"));
    }
    assert!(cli(d, &test, false)?.contains("already has test results"));
    let draft = [
        "draft",
        "--run",
        "continued",
        "--audio",
        rows[0]["audio"].as_str().unwrap(),
        "--out",
        "draft.jsonl",
        "--group",
        "session",
        "--pause-review",
        "suggestions.jsonl",
        "--hotwords",
        "phrases.txt",
    ];
    let log = cli(d, &draft, true)?;
    assert!(!log.contains(private_phrase) && !log.contains("phrases.txt"));
    assert!(d.join("suggestions.jsonl").is_file());
    let text = fs::read_to_string(d.join("draft.jsonl"))?;
    let mut row: Value = serde_json::from_str(text.lines().next().context("empty draft")?)?;
    assert_eq!(row["origin"], "draft");
    assert_eq!(row["reviewed"], false);
    row.as_object_mut().unwrap().remove("reviewed");
    put("stripped.jsonl", &[row])?;
    assert!(
        cli(
            d,
            &[
                "check",
                "--train",
                "stripped.jsonl",
                "--valid",
                "valid.jsonl"
            ],
            false
        )?
        .contains("unreviewed draft")
    );
    Ok(())
}
