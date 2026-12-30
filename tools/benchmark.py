"""Paired, offline comparison on pinned public train/dev data only.

Use from the checkout root. Model outputs and temporary WAVs are removed on
exit. The JSON sent to stdout contains timings and aggregate results only.
"""

import argparse
import json
import math
import mmap
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from fleurs import OUT, SPLITS, check, digest


def fixtures(root):
    (root / "runtime/tinyasr").mkdir(parents=True)
    for name in ("hf", "tinyasr/models", "fleurs"):
        (root / "runtime" / name).symlink_to(
            Path("runtime", name).resolve(), target_is_directory=True
        )
    pcm = bytearray()
    for split in ("train", "dev"):
        manifest = OUT / (split + ".jsonl")
        check(manifest, SPLITS[split][2])
        lines = manifest.read_bytes().splitlines(keepends=True)
        for line in lines:
            row = json.loads(line)
            path = OUT / row["audio"]
            check(path, row["sha256"])
            if split == "train":
                wav = path.read_bytes()
                # Fixed, checksummed FLEURS WAVs use IEEE float mono at 16 kHz.
                fmt = wav.index(b"fmt ") + 8
                if struct.unpack_from("<HHIIHH", wav, fmt) != (
                    3,
                    1,
                    16000,
                    64000,
                    4,
                    32,
                ):
                    raise ValueError("unexpected FLEURS WAV")
                pos = wav.index(b"data") + 4
                size = struct.unpack_from("<I", wav, pos)[0]
                pcm.extend(wav[pos + 4 : pos + 4 + size])
        # Small QAT and scoring smoke test. Never use the final test split.
        for suffix, rows in [("small", lines[:4]), ("other", lines[4:8])]:
            subset = []
            for line in rows:
                row = json.loads(line)
                row["audio"] = "runtime/fleurs/" + row["audio"]
                subset.append(json.dumps(row, ensure_ascii=False) + "\n")
            (root / f"{split}-{suffix}.jsonl").write_text("".join(subset))
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        len(pcm) + 36,
        b"WAVE",
        b"fmt ",
        16,
        3,
        1,
        16000,
        64000,
        4,
        32,
        b"data",
        len(pcm),
    )
    (root / "combined.wav").write_bytes(header + pcm)
    (root / "hints.txt").write_text("바다 여행\n", encoding="utf-8")


def tensors(path, moments=None):
    """Compare metadata, names, shapes, dtypes and raw values regardless of key order."""
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        start = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:start])
        result = {"__metadata__": header.pop("__metadata__", {})}
        for key, spec in header.items():
            lo, hi = spec.pop("data_offsets")
            if not 0 <= lo <= hi <= len(data) - start:
                raise ValueError("invalid tensor offsets")
            raw = data[start + lo : start + hi]
            if moments is not None and key in (
                "first.decoder.embedding.weight",
                "second.decoder.embedding.weight",
            ):
                if spec != {"dtype": "F32", "shape": [3104, 512]}:
                    raise ValueError("wrong embedding state layout")
                moments[key] = raw
                result[key] = spec
            else:
                result[key] = (spec, digest(raw))
        return result


def differences(left, right):
    """Report every changed row in the two nondeterministic 0.2.0 moments."""
    result = {}
    row = struct.Struct("<512f")
    for key, a in left.items():
        b = right[key]
        if a == b:
            continue
        rows = []
        peak = 0.0
        for off in range(0, len(a), row.size):
            if a[off : off + row.size] != b[off : off + row.size]:
                rows.append(off // row.size)
                for x, y in zip(row.unpack_from(a, off), row.unpack_from(b, off)):
                    if not math.isfinite(x - y):
                        raise ValueError("non-finite moment")
                    peak = max(peak, abs(x - y))
        # Only tolerate the observed 0.2.0 summation jitter on this fixture.
        # Deltas between two candidate runs are rejected even below these bounds.
        limit = 1e-12 if key.startswith("first.") else 1e-18
        if rows != [125] or peak > limit:
            raise ValueError(f"unexpected optimizer change in {key}: {rows}, {peak}")
        result[key] = {"rows": rows, "max_abs": peak}
    return result


def selection_details(report):
    """Validate new, additive v0.3 evidence before comparing shared v0.2 fields."""
    if "validation_history" not in report:
        return {}
    history = report.pop("validation_history")
    step = report.pop("selected_step")
    interval = report.pop("eval_every")
    if (
        report["epochs"] != 1
        or interval != 1
        or step != report["steps"]
        or history
        != [
            {
                "step": step,
                "validation": report["validation"],
                "tzf_sha256": report["tzf_sha256"],
            }
        ]
    ):
        raise ValueError("expected the sole measured epoch to be selected")
    details = {"history": history}
    for key in ("train_ids", "valid_ids"):
        ids = report[key]
        excerpts = [v for v in ids["pcm"] if v.startswith("excerpt1:")]
        if not excerpts or excerpts != sorted(set(excerpts)):
            raise ValueError("missing or inconsistent PCM excerpt hashes")
        details[key] = digest(json.dumps(excerpts).encode())
        ids["pcm"] = [v for v in ids["pcm"] if not v.startswith("excerpt1:")]
    return details


def trial(binary, root, full):
    times = {}
    evidence = {}
    extensions = {}
    moments = {}
    peaks = {}

    def run(key, *args):
        now = perf_counter()
        # Fail rather than include queueing for another model in a comparison.
        result = subprocess.run(
            [binary, *args], cwd=root, capture_output=True, check=False
        )
        times[key] = perf_counter() - now
        if result.returncode:
            raise RuntimeError(f"{key} failed: {result.stderr.decode()[-400:]}")
        evidence[key] = digest(result.stdout)

    run("vocab", "vocab", "오늘", "하늘")
    pair = [
        "--train",
        "runtime/fleurs/train.jsonl",
        "--valid",
        "runtime/fleurs/dev.jsonl",
    ]
    run("check", "check", *pair)
    run(
        "draft",
        "draft",
        "--audio",
        "combined.wav",
        "--group",
        "sample",
        "--out",
        "draft.jsonl",
        "--pause-review",
        "review.jsonl",
    )
    evidence["draft.jsonl"] = digest((root / "draft.jsonl").read_bytes())
    reviews = [
        json.loads(line) for line in (root / "review.jsonl").read_bytes().splitlines()
    ]
    proposals = [r.pop("proposal") for r in reviews if "proposal" in r]
    if proposals:
        if len(proposals) != len(reviews):
            raise ValueError("incomplete proposal decisions")
        extensions["review"] = digest(json.dumps(proposals, sort_keys=True).encode())
    evidence["review.jsonl"] = digest(json.dumps(reviews, sort_keys=True).encode())
    small = ["--train", "train-small.jsonl", "--valid", "dev-small.jsonl", "--qat"]
    jobs = [("train", pair), ("qat", small)]
    if full:
        jobs.append(("full", [*small, "--scope", "full", "--save-every", "0"]))
    for key, args in jobs:
        run(key, "train", "--run", key, *args)
        folder = root / "runs" / key
        report = json.loads((folder / "report.json").read_bytes())
        times[key + "_updates"] = report.pop("train_time_s")
        # The safetensors container may order keys differently.
        peaks[key] = {
            field: report.pop(field)
            for field in ("peak_mlx_bytes", "sampled_peak_rss_bytes")
        }
        report.pop("safetensors_sha256")
        details = selection_details(report)
        if details:
            if not proposals:
                raise ValueError("missing review decisions")
            extensions[key] = details
        evidence[key + "_report"] = report
        for name in ("ko.tzf.gz", "tokens.json"):
            evidence[key + name] = digest((folder / name).read_bytes())
        evidence[key + "model"] = tensors(folder / "model.safetensors")
        if key == "full":
            if (folder / "resume.json").exists():
                raise ValueError("unexpected full optimizer checkpoint")
            continue
        step = json.loads((folder / "resume.json").read_bytes())["step"]
        evidence[key + "optimizer"] = tensors(
            folder / f"optimizer-{step:012}.safetensors",
            moments if key == "train" else None,
        )
        meta = evidence[key + "optimizer"]["__metadata__"]
        saved_history = meta.pop("validation_history_v1", None)
        if (json.loads(saved_history) if saved_history else None) != details.get(
            "history"
        ):
            raise ValueError("optimizer and report disagree on selection")
    if len(moments) != 2:
        raise ValueError("incomplete embedding state")
    run(
        "test",
        "test",
        "--run",
        "qat",
        "--input",
        "dev-other.jsonl",
        "--hotwords",
        "hints.txt",
    )
    evidence["paired scores"] = json.loads((root / "runs/qat/test.json").read_bytes())
    return times, evidence, moments, peaks, extensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "candidate", type=Path, nargs="?", default=Path("target/release/tinyasr-mac")
    )
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument(
        "--full", action="store_true", help="also update the full encoder with QAT"
    )
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    builds = [args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)]
    samples = [[], []]
    memory = [[], []]
    expected = None
    initial = [None, None]
    details_by_build = [None, None]
    changes = [[], []]
    for pair in range(args.pairs):
        for index in (pair % 2, 1 - pair % 2):
            with tempfile.TemporaryDirectory(prefix="tinyasr-benchmark-") as directory:
                root = Path(directory)
                fixtures(root)
                times, outputs, moments, peaks, details = trial(
                    builds[index], root, args.full
                )
            if details_by_build[index] is None:
                details_by_build[index] = details
            if details_by_build[index] != details:
                raise ValueError("new evidence differs across runs of one build")
            other = details_by_build[1 - index]
            if other and details and other != details:
                raise ValueError("new evidence differs across v0.3 builds")
            if expected is None:
                expected = outputs
            if expected != outputs:
                diff = [
                    k
                    for k in expected.keys() | outputs.keys()
                    if expected.get(k) != outputs.get(k)
                ]
                raise ValueError(f"outputs differ: {diff}")
            if initial[index] is None:
                initial[index] = moments
            delta = differences(initial[index], moments)
            if index == 1 and delta:
                raise ValueError(f"candidate optimizer is not repeatable: {delta}")
            changes[index].append(delta)
            print(
                f"pair {pair + 1} build {index} verified {times}",
                file=sys.stderr,
                flush=True,
            )
            samples[index].append(times)
            memory[index].append(peaks)
    medians = {}
    for key in samples[0][0]:
        a, b = [statistics.median(row[key] for row in runs) for runs in samples]
        medians[key] = {"baseline_s": a, "candidate_s": b, "speedup": a / b}
    print(
        json.dumps(
            {
                "samples_s": samples,
                "memory": memory,
                "medians": medians,
                "all_other_outputs_equal": True,
                "embedding_moments_between_builds": differences(*initial),
                "embedding_moments_within_build": changes,
                "verification_keys": len(expected),
                "extension_keys_by_build": [sorted(d) for d in details_by_build],
                "model_sha256": {
                    key: expected[key + "ko.tzf.gz"]
                    for key in ("train", "qat", "full")
                    if key + "ko.tzf.gz" in expected
                },
                "validation": expected["train_report"]["validation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
