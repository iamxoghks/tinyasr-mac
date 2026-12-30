#!/bin/bash
# Fetch only the pinned Korean model, VAD and the published Rust engine.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
ENGINE=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
HF=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
engine=runtime/tinyasr
ko=runtime/hf/checkpoints/float32/ko
mkdir -p runtime
if [[ ! -e $engine ]]; then
    scratch=$(mktemp -d runtime/source.XXXXXX)
    git init -q "$scratch"
    (
        cd "$scratch"
        git remote add origin https://github.com/dkaraush/tinyasr.git
        git config remote.origin.promisor true
        git config remote.origin.partialclonefilter blob:none
        git sparse-checkout init --no-cone
        git sparse-checkout set --no-cone /src/ /include/ /Cargo.toml /README.md /LICENSE
        git fetch -q --depth=1 --filter=blob:none origin "$ENGINE"
        git checkout -q --detach FETCH_HEAD
        test "$(git rev-parse HEAD)" = "$ENGINE"
    )
    mv "$scratch" "$engine"
fi
[[ "$(git -C "$engine" rev-parse HEAD)" == "$ENGINE" ]] || { echo 'wrong tinyasr revision' >&2; exit 1; }
git -C "$engine" diff --quiet HEAD -- src Cargo.toml
[[ ! -e "$engine/build.rs" ]] || { echo 'unexpected extra build script' >&2; exit 1; }
if [[ "$#" == 1 && $1 == --source-only ]]; then exit 0; fi
if [[ "$#" != 0 ]]; then echo 'usage: tools/prepare.sh [--source-only]' >&2; exit 2; fi

check_file() {
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c -
}
download() {
    local file=$1 digest=$2 url=$3 partial
    if [[ -e "$file" ]]; then check_file "$digest" "$file"; return; fi
    mkdir -p "$(dirname "$file")"
    partial=$(mktemp "$file.part.XXXXXX")
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 --max-time 600 -o "$partial" "$url"
    check_file "$digest" "$partial"
    ln "$partial" "$file"
    rm "$partial"
}
hf_base="https://huggingface.co/TelegramMessenger/TinyASR/resolve/$HF/checkpoints/float32/ko"
raw="https://raw.githubusercontent.com/dkaraush/tinyasr/$ENGINE/models"
download "$ko/config.json" d4d87bd702dad0b57489b71dc7e6467685739e8124254e6124e8324da566a839 "$hf_base/config.json"
download "$ko/tokens.json" 3524aa46781f7dcd51ad70badb8485b11f3d7c2d0fadca75b655d47e7a43cbdb "$hf_base/tokens.json"
download "$ko/tokenizer/ko/tokenizer.model" c2bfcf68011db1c05dc62a2fae0fdeb50b75a4c1633788931cdad59ea91b30d4 "$hf_base/tokenizer/ko/tokenizer.model"
download "$ko/model.safetensors" a1f5fc11fbc3a370d5abb2e7c1e827d029091cd56b7a11e9b00385eea2cf8eb4 "$hf_base/model.safetensors"
download "$engine/models/ko.tzf.gz" 90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0 "$raw/ko.tzf.gz"
download "$engine/models/silero_vad.onnx.gz" 4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13 "$raw/silero_vad.onnx.gz"
