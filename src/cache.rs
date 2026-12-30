//! Optional private cache for frozen encoder outputs. Entries are derived
//! from speech. Never use them to skip reading and hashing the source PCM.
use crate::{assets, guard};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use mlx_rs::Array;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

const ROOT: &str = "runs/.encoder-cache-v1";
const MAGIC: &[u8; 8] = b"TASRenc1";
const HEADER: usize = MAGIC.len() + 32;
const MAX_MIB: usize = 4096;

#[derive(ValueEnum, Clone, Copy)]
pub enum Action {
    Info,
    Clear,
}

#[derive(Default, Serialize, Deserialize)]
pub struct Stats {
    pub limit_bytes: usize,
    pub used_bytes: usize,
    pub hits: usize,
    pub misses: usize,
    pub writes: usize,
    pub invalid: usize,
    pub skipped: usize,
}

struct Store {
    root: PathBuf,
    _lock: File,
}

impl Store {
    fn open(root: &Path) -> Result<Self> {
        ensure!(!root.is_symlink(), "refusing a symlinked cache directory");
        fs::create_dir_all(root)?;
        ensure!(
            root.metadata()?.permissions().mode() & 0o077 == 0,
            "cache directory must be private (0700)"
        );
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(root.join(".lock"))?;
        ensure!(lock.metadata()?.is_file(), "invalid cache lock");
        lock.try_lock().context("cache in use")?;
        Ok(Self {
            root: root.to_owned(),
            _lock: lock,
        })
    }
    fn inventory(&self, clear: bool) -> Result<(usize, usize)> {
        let (mut count, mut bytes) = (0, 0);
        for item in fs::read_dir(&self.root)? {
            let item = item?;
            let name = item.file_name();
            if !item.file_type()?.is_file()
                || !name
                    .to_str()
                    .and_then(|n| n.strip_suffix(".asrcache"))
                    .is_some_and(|n| n.len() == 64 && n.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                continue;
            }
            count += 1;
            bytes += item.metadata()?.len() as usize;
            if clear {
                fs::remove_file(item.path())?;
            }
        }
        Ok((count, bytes))
    }
}

pub fn command(action: Action) -> Result<()> {
    let root = Path::new(ROOT);
    let clear = matches!(action, Action::Clear);
    ensure!(
        !Path::new("runs").is_symlink() && !root.is_symlink(),
        "refusing a symlinked cache path"
    );
    let (entries, bytes) = if root.try_exists()? {
        Store::open(root)?.inventory(clear)?
    } else {
        (0, 0)
    };
    println!(
        "{}",
        serde_json::json!({"entries":entries,"bytes":bytes,"cleared":clear})
    );
    Ok(())
}

pub struct Disk {
    store: Store,
    namespace: String,
    pub stats: Stats,
}

fn namespace(device: &str, qat: bool) -> String {
    // The verified FP32 base is immutable for joiner/decoder. Include
    // preprocessing, runtime, output layout and QAT implementation too.
    let mut h = Sha256::new();
    for s in [
        "encoder-f32-le-512-v1",
        device,
        if qat { "qat" } else { "fp32" },
        std::env::consts::ARCH,
        assets::BASE,
        assets::TZF_HASH,
        include_str!("../Cargo.lock"),
        include_str!("../runtime/tinyasr/src/fbank.rs"),
        include_str!("model.rs"),
        include_str!("learn.rs"),
        include_str!("export.rs"),
        include_str!("qat.rs"),
        include_str!("data.rs"),
    ] {
        h.update(s.as_bytes());
        h.update([0]);
    }
    format!("{:x}", h.finalize())
}

fn digest(key: &str, bytes: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(key.as_bytes())
        .chain_update(bytes)
        .finalize()
        .into()
}

impl Disk {
    pub fn open(device: &str, qat: bool, mib: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_MIB).contains(&mib),
            "use --disk-cache-mib 0..{MAX_MIB}"
        );
        ensure!(
            !Path::new("runs").is_symlink(),
            "refusing a symlinked runs directory"
        );
        Self::new(
            Path::new(ROOT),
            namespace(device, qat),
            mib << 20,
            guard::cache_budget()?,
        )
    }
    fn new(root: &Path, namespace: String, limit: usize, available: usize) -> Result<Self> {
        let store = Store::open(root)?;
        let (_, used_bytes) = store.inventory(false)?;
        let limit_bytes = limit.min(used_bytes.saturating_add(available));
        Ok(Self {
            store,
            namespace,
            stats: Stats {
                limit_bytes,
                used_bytes,
                ..Stats::default()
            },
        })
    }
    fn key(&self, pcm: &str) -> String {
        assets::sha256(format!("{}:{pcm}", self.namespace).as_bytes())
    }
    fn path(&self, key: &str) -> PathBuf {
        self.store.root.join(format!("{key}.asrcache"))
    }
    fn decode(&self, path: &Path, key: &str, frames: usize) -> Result<Array> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let meta = file.metadata()?;
        let expected = HEADER + frames * 512 * 4;
        ensure!(
            meta.is_file() && meta.len() == expected as u64,
            "unexpected cache length"
        );
        let mut bytes = Vec::with_capacity(expected);
        file.take(expected as u64 + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() == expected && bytes.starts_with(MAGIC),
            "invalid encoder entry"
        );
        let data = &bytes[HEADER..];
        ensure!(
            bytes[MAGIC.len()..HEADER] == digest(key, data),
            "invalid encoder digest"
        );
        let values = bytemuck::try_cast_slice::<u8, f32>(data)
            .map_err(|_| anyhow::anyhow!("invalid encoder layout"))?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite encoder data"
        );
        Ok(Array::from_slice(values, &[frames as i32, 512]))
    }

    pub fn get(&mut self, pcm: &str, frames: usize) -> Result<Option<Array>> {
        let key = self.key(pcm);
        let path = self.path(&key);
        ensure!(!path.is_symlink(), "refusing a symlinked encoder entry");
        if path.try_exists()? {
            match self.decode(&path, &key, frames) {
                Ok(a) => {
                    self.stats.hits += 1;
                    return Ok(Some(a));
                }
                Err(_) => {
                    self.stats.invalid += 1;
                    eprintln!("Ignoring invalid encoder cache entry. Use cache clear to rebuild.");
                }
            }
        }
        self.stats.misses += 1;
        Ok(None)
    }

    pub fn put(&mut self, pcm: &str, frames: usize, encoder: &Array) -> Result<()> {
        ensure!(
            encoder.shape() == [frames as i32, 512],
            "unexpected frozen encoder output"
        );
        let size = HEADER + frames * 512 * 4;
        let key = self.key(pcm);
        let path = self.path(&key);
        if size > self.stats.limit_bytes.saturating_sub(self.stats.used_bytes)
            || path.try_exists()?
        {
            self.stats.skipped += 1;
            return Ok(());
        }
        let array = encoder.contiguous()?;
        let values = array.try_as_slice::<f32>()?;
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite encoder");
        let bytes = bytemuck::cast_slice(values);
        let mut pending = tempfile::NamedTempFile::new_in(&self.store.root)?;
        pending.write_all(MAGIC)?;
        pending.write_all(&digest(&key, bytes))?;
        pending.write_all(bytes)?;
        pending.as_file().sync_all()?;
        pending.persist_noclobber(path)?;
        self.stats.writes += 1;
        self.stats.used_bytes += size;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn persistent_features_are_bounded_and_bound_to_the_source() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let d = tmp.path();
        fs::set_permissions(d, fs::Permissions::from_mode(0o700))?;
        let size = HEADER + 512 * 4;
        let values = vec![0.125f32; 512];
        let array = Array::from_slice(&values, &[1, 512]);
        let mut cold = Disk::new(d, "gen-a".into(), size * 4, size)?;
        assert!(Store::open(d).is_err());
        assert!(cold.get("example", 1)?.is_none());
        cold.put("example", 1, &array)?;
        cold.put("another", 1, &array)?;
        assert_eq!(
            (cold.stats.used_bytes, cold.stats.writes, cold.stats.skipped),
            (size, 1, 1)
        );
        let stored = cold.path(&cold.key("example"));
        drop(cold);
        let mut warm = Disk::new(d, "gen-a".into(), size * 3, usize::MAX)?;
        assert_eq!(
            warm.get("example", 1)?.unwrap().try_as_slice::<f32>()?,
            values
        );
        assert!(warm.get("different", 1)?.is_none());
        assert!(warm.get("example", 2)?.is_none());
        // A valid file with a different name is not a valid hit.
        let wrong = warm.path(&warm.key("wrong"));
        fs::copy(&stored, &wrong)?;
        assert!(warm.get("wrong", 1)?.is_none());
        let mut bytes = fs::read(&stored)?;
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&stored, &bytes)?;
        assert!(warm.get("example", 1)?.is_none());
        assert_eq!(warm.stats.invalid, 3);
        drop(warm);
        let mut other = Disk::new(d, "gen-b".into(), size * 5, usize::MAX)?;
        assert!(other.get("example", 1)?.is_none());
        let private = d.join("preserve.txt");
        fs::write(&private, "local")?;
        let link = other.path(&other.key("symlink"));
        symlink(&private, &link)?;
        assert!(other.get("symlink", 1).is_err());
        assert_eq!(other.store.inventory(true)?, (2, size * 2));
        assert!(link.is_symlink());
        assert_eq!(fs::read_to_string(&private)?, "local");
        assert_eq!(other.store.inventory(false)?, (0, 0));
        assert_ne!(namespace("cpu", false), namespace("metal", false));
        assert_ne!(namespace("metal", false), namespace("metal", true));
        Ok(())
    }
}
