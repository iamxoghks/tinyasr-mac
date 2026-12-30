"""Optional reproduction set from Google FLEURS (ko_kr, CC BY 4.0).

Select the first eligible short excerpts in archive order, at most one per
sentence id. Stream only the beginning of each archive. Verify the aggregate
manifest, which also pins the SHA-256 of every selected WAV. No tar extraction.
"""
import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

OUT = Path("runtime/fleurs")
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/ko_kr/"
SPLITS = {
    "train": (28, "5a943f1fdbb8534c09ac8a81d94418c0f04b030d56a1485ec72f57a9a34d7a58",
              "13fa4517c50816ab8a45be5f6be58531bf38a5bb5b21f4346d4253d9bc18c220"),
    "dev": (8, "6b236de107c6a1672233f6d710d26adfdb55570a3e6e35aca9dc4ff2be01cea4",
            "11376a83f7fead9d9e198fa44baf4f47d8d4bb97600fa3ea144194e1a110ec21"),
    "test": (32, "cf2f7c8765f6203e3c46ef620d5e936d3f331b6e8865455557777dd1347517f5",
             "016319c8f86fa48c4cb4cc8d10e52168e8b8cc94f6175a406ca1e690bddd1dd7"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Wrong SHA-256 for {path}")


def store(path, data):
    if path.exists():
        check(path, digest(data))
    else:
        with path.open("xb") as f:
            f.write(data)


def prepare(split, count, tsv_hash, list_hash):
    manifest = OUT / f"{split}.jsonl"
    if manifest.exists():
        check(manifest, list_hash)
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            check(OUT / row["audio"], row["sha256"])
        return
    with urllib.request.urlopen(BASE + split + ".tsv", timeout=60) as response:
        data = response.read(4 << 20)
    if digest(data) != tsv_hash:
        raise ValueError("Unexpected transcript file")
    rows = {r[1]: r for r in (line.split("\t") for line in data.decode().splitlines()) if len(r) >= 6}
    kept, clips, seen = [], {}, set()
    with urllib.request.urlopen(BASE + "audio/" + split + ".tar.gz", timeout=90) as response, \
            tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or not re.fullmatch(r"\d+\.wav", name) or member.size > 2 << 20:
                continue
            row = rows.get(name)
            if not row or row[0] in seen or int(row[5]) > 160000:
                continue
            if not re.fullmatch(r"[가-힣 .,?!]+", row[2]):
                continue
            audio = archive.extractfile(member).read()
            seen.add(row[0])
            clips[name] = audio
            kept.append({
                "id": split + "-" + row[0], "text": row[2],
                "audio": name, "sha256": digest(audio),
            })
            if len(kept) == count:
                break
    payload = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in kept).encode()
    if digest(payload) != list_hash:
        raise ValueError(f"Wrong selection or audio in {split}")
    for name, data in clips.items():
        store(OUT / name, data)
    store(manifest, payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-dev-only", action="store_true",
        help="skip downloading and opening the final test split",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for split, spec in SPLITS.items():
        if args.train_dev_only and split == "test":
            continue
        prepare(split, *spec)
        print(f"{split} {spec[0]} recordings checked")
