use std::{
    fs::{self, File},
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

pub const KO: &str = "runtime/hf/checkpoints/float32/ko";
pub const BASE: &str = "a1f5fc11fbc3a370d5abb2e7c1e827d029091cd56b7a11e9b00385eea2cf8eb4";
pub const TZF: &str = "runtime/tinyasr/models/ko.tzf.gz";
pub const VAD: &str = "runtime/tinyasr/models/silero_vad.onnx.gz";
pub const TZF_HASH: &str = "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0";
pub const VAD_HASH: &str = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13";

pub fn sha256(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut input = BufReader::with_capacity(
        256 * 1024,
        File::open(path).with_context(|| format!("open {}", path.display()))?,
    );
    io::copy(&mut input, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn verify(path: &Path, hash: &str) -> Result<()> {
    ensure!(
        hash_file(path)? == hash,
        "SHA-256 mismatch for {}",
        path.display()
    );
    Ok(())
}

pub fn verified_ko(name: &str, hash: &str) -> Result<PathBuf> {
    let path = Path::new(KO).join(name);
    verify(&path, hash)?;
    Ok(path)
}

pub fn inflated(path: &Path, hash: &str, max: u64) -> Result<Vec<u8>> {
    let compressed = fs::read(path)?;
    ensure!(
        sha256(&compressed) == hash,
        "SHA-256 mismatch for {}",
        path.display()
    );
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(compressed.as_slice())
        .take(max + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= max, "unexpected archive size");
    Ok(bytes)
}

pub fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

pub fn write_json(path: &Path, data: &impl serde::Serialize) -> Result<()> {
    write_new(path, &serde_json::to_vec_pretty(data)?)
}

/// Only one component under the ignored, private local output directory.
pub fn run_path(name: &str) -> Result<PathBuf> {
    ensure!(
        !name.is_empty()
            && name.len() <= 80
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')),
        "use a run name of 1–80 letters, digits, underscores or hyphens"
    );
    let root = Path::new("runs");
    ensure!(!root.is_symlink(), "refusing a symlinked runs directory");
    let path = root.join(name);
    ensure!(!path.is_symlink(), "refusing a symlinked run");
    Ok(path)
}

pub fn new_run(name: &str) -> Result<PathBuf> {
    let dir = run_path(name)?;
    fs::create_dir_all("runs")?;
    fs::create_dir(&dir).context("use a fresh run name; existing runs are never replaced")?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runs_cannot_escape_or_clobber_files() {
        for name in ["", ".", "..", "sub/file", "/tmp/another", "out.jsonl"] {
            assert!(run_path(name).is_err());
        }
        let t = tempfile::tempdir().unwrap();
        let file = t.path().join("data");
        write_new(&file, b"first").unwrap();
        assert!(write_new(&file, b"second").is_err());
        verify(&file, &sha256(b"first")).unwrap();
        assert!(verify(&file, &sha256(b"second")).is_err());
    }
}
