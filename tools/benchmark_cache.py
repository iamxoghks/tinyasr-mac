"""Compare repeated decoder training with and without an on-disk cache.

Use the pinned public train/dev subset. All runs share one new temporary
directory. Never read or clear an existing experiment's private cache.
"""

import argparse
import json
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from benchmark import fixtures, tensors
from fleurs import SPLITS, check


def run(binary, root, index, mode):
    name = f"trial-{index}"
    command = [
        binary,
        "train",
        "--run",
        name,
        "--scope",
        "decoder",
        "--train",
        "runtime/fleurs/train.jsonl",
        "--valid",
        "runtime/fleurs/dev.jsonl",
        "--epochs",
        "1",
        "--batch",
        "4",
        "--save-every",
        "0",
    ]
    if mode != "off":
        command.extend(["--disk-cache-mib", "64"])
    start = perf_counter()
    # Fail on contention instead of counting a wait behind an unrelated job.
    subprocess.run(command, cwd=root, check=True, stdout=subprocess.DEVNULL)
    elapsed = perf_counter() - start
    folder = root / "runs" / name
    report = json.loads((folder / "report.json").read_bytes())
    check(folder / "ko.tzf.gz", report["tzf_sha256"])
    proof = (
        tensors(folder / "model.safetensors"),
        report["tzf_sha256"],
        report["before"],
        report["after"],
        report["validation_history"],
    )
    stats = report["encoder_cache"].get("disk")
    count = SPLITS["train"][0] + SPLITS["dev"][0]
    if mode == "off":
        if stats is not None:
            raise ValueError("disk cache unexpectedly enabled")
    else:
        observed = stats["hits"], stats["misses"], stats["writes"]
        expected = (count, 0, 0) if mode == "warm" else (0, count, count)
        if observed != expected or stats["invalid"] or stats["skipped"]:
            raise ValueError(f"unexpected {mode} cache counters: {stats}")
    shutil.rmtree(folder)
    return {"mode": mode, "elapsed_s": elapsed, "disk": stats}, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, default=Path("target/release/tinyasr-mac")
    )
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="tinyasr-cache-") as directory:
        root = Path(directory)
        fixtures(root)
        first, expected = run(binary, root, 0, "prime")
        rows = []
        for pair in range(args.pairs):
            for mode in ("off", "warm") if pair % 2 == 0 else ("warm", "off"):
                row, proof = run(binary, root, len(rows) + 1, mode)
                if proof != expected:
                    raise ValueError(
                        "weights, deployment pack, loss or validation changed"
                    )
                rows.append(row)
    medians = {
        mode: statistics.median(row["elapsed_s"] for row in rows if row["mode"] == mode)
        for mode in ("off", "warm")
    }
    print(
        json.dumps(
            {
                "first": first,
                "pairs": rows,
                "medians_s": medians,
                "reduction_percent": 100 * (1 - medians["warm"] / medians["off"]),
                "outputs_equal": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
