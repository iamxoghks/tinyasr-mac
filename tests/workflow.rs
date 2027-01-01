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
    train(
        "paused",
        &[
            "--stop-after",
            "3",
            "--save-every",
            "2",
            "--disk-cache-mib",
            "32",
        ],
        true,
    )?;
    let saved = json(d, "runs/paused/resume.json")?;
    assert_eq!(saved["step"], 3);
    assert!(!d.join("runs/paused/report.json").exists());
    assert!(
        train("mismatch", &["--resume", "paused", "--seed", "1"], false)?
            .contains("resume mismatch")
    );
    assert!(!d.join("runs/mismatch").exists());
    train(
        "continued",
        &["--resume", "paused", "--disk-cache-mib", "32"],
        true,
    )?;
    assert_eq!(json(d, "runs/paused/resume.json")?, saved);
    let before = json(d, "runs/control/report.json")?;
    let after = json(d, "runs/continued/report.json")?;
    assert_eq!(after["steps"], 4);
    assert_eq!(after["resumed_from_step"], 3);
    assert_eq!(after["qat_tensors"], 166);
    assert_eq!(before["encoder_cache"]["hits"], 0);
    assert!(after["encoder_cache"]["hits"].as_u64().unwrap() > 0);
    assert_eq!(after["encoder_cache"]["disk"]["hits"], 4);
    assert_eq!(after["encoder_cache"]["disk"]["writes"], 0);
    assert_eq!(after["validation_history"].as_array().unwrap().len(), 2);
    let choices = after["validation_history"].as_array().unwrap();
    let best = choices
        .iter()
        .min_by_key(|r| {
            let score = &r["validation"]["candidate"];
            (
                score["errors"].as_u64().unwrap(),
                score["empty"].as_u64().unwrap(),
                r["step"].as_u64().unwrap(),
            )
        })
        .unwrap();
    assert_eq!(best["step"], after["selected_step"]);
    assert_eq!(best["tzf_sha256"], after["tzf_sha256"]);
    for key in [
        "tzf_sha256",
        "after",
        "validation",
        "selected_step",
        "validation_history",
    ] {
        assert_eq!(before[key], after[key], "{key}");
    }
    let dir = d.join("runs/.encoder-cache-v1");
    fs::write(dir.join("unrelated"), "keep")?;
    let status: Value = serde_json::from_str(&cli(d, &["cache", "info"], true)?)?;
    assert_eq!(status["entries"], 4);
    cli(d, &["cache", "clear"], true)?;
    assert_eq!(fs::read(dir.join("unrelated"))?, b"keep");
    assert!(d.join("runs/continued/model.safetensors").is_file());
    let rejected = "오늘\n한국\n\n윷판\n오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘 오늘\n오늘\n";
    fs::write(d.join("rejected.txt"), rejected)?;
    let audit = cli(
        d,
        &[
            "hotwords",
            "--file",
            "rejected.txt",
            "--run",
            "continued",
            "--strict",
        ],
        false,
    )?;
    assert_eq!(audit.matches("zero eligible hotwords").count(), 2);
    for reason in ["one_token", "over_12_tokens", "not_encodable"] {
        assert!(audit.contains(reason));
    }
    assert!(audit.contains("\"duplicate_lines\":[6]"));
    assert!(!audit.contains("오늘") && !audit.contains("윷판") && !audit.contains("rejected.txt"));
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
        "--conversation",
        "--beam",
        "8",
        "--pause-review",
        "suggestions.jsonl",
        "--recover-out",
        "recovered.jsonl",
        "--hotwords",
        "phrases.txt",
    ];
    let log = cli(d, &draft, true)?;
    assert!(!log.contains(private_phrase) && !log.contains("phrases.txt"));
    assert!(d.join("suggestions.jsonl").is_file());
    let text = fs::read_to_string(d.join("draft.jsonl"))?;
    let proposal = fs::read_to_string(d.join("recovered.jsonl"))?;
    assert!(proposal.lines().all(|line| {
        serde_json::from_str::<Value>(line)
            .is_ok_and(|q| q["origin"] == "draft" && q["reviewed"] == false)
    }));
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

#[test]
fn conversation_requires_review_and_a_bounded_beam_before_audio_is_opened() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let base = [
        "draft",
        "--group",
        "sample",
        "--audio",
        "unavailable.wav",
        "--out",
        "new.jsonl",
    ];
    for (extra, error) in [
        (vec!["--conversation"], "--pause-review"),
        (
            vec!["--verbatim", "--pause-review", "review.jsonl"],
            "--conversation",
        ),
        (vec!["--verbatim", "--conversation"], "--pause-review"),
        (vec!["--beam", "1"], "--beam"),
        (vec!["--beam", "9"], "--beam"),
    ] {
        let args = [base.to_vec(), extra].concat();
        assert!(cli(dir.path(), &args, false)?.contains(error));
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}
