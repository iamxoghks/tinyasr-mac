//! Stage each file next to its destination. Link only complete data, never replace
//! another file, and publish the primary draft last. This is not a multi-file
//! transaction across power loss. An absent primary means the set is incomplete.
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::Write,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};
use tempfile::{Builder, NamedTempFile};

pub(super) struct Outputs(Vec<Output>);

struct Output {
    path: PathBuf,
    stage: NamedTempFile,
    linked: bool,
}

impl Output {
    fn link(&mut self) -> Result<()> {
        fs::hard_link(self.stage.path(), &self.path)
            .context("choose distinct, new output files on a local volume supporting hard links")?;
        self.linked = true;
        Ok(())
    }

    fn rollback(&mut self) -> Result<()> {
        if self.linked {
            let ours = self.stage.as_file().metadata()?;
            let seen = fs::symlink_metadata(&self.path)?;
            ensure!(
                (ours.dev(), ours.ino()) == (seen.dev(), seen.ino()),
                "output was replaced by another writer"
            );
            fs::remove_file(&self.path)?;
            self.linked = false;
        }
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.rollback();
    }
}

impl Outputs {
    pub fn prepare(paths: &[&Path]) -> Result<Self> {
        // Let the volume itself resolve aliases (case, Unicode and symlinks).
        // Remove the empty probes before the slow decode. Recheck on publication.
        let mut files = Vec::new();
        for path in paths {
            let parent = path.parent().context("missing output directory")?;
            let stage = Builder::new()
                .prefix(".asr-")
                .suffix(".pending")
                .tempfile_in(parent)?;
            let mut file = Output {
                path: path.to_path_buf(),
                stage,
                linked: false,
            };
            file.link()?;
            files.push(file);
        }
        for file in &mut files {
            file.rollback()?;
        }
        Ok(Self(files))
    }

    pub fn publish(mut self, data: &[&[u8]]) -> Result<()> {
        ensure!(data.len() == self.0.len(), "missing output data");
        for (file, bytes) in self.0.iter_mut().zip(data) {
            file.stage.write_all(bytes)?;
            file.stage.as_file().sync_all()?;
        }
        for file in self.0.iter_mut().rev() {
            file.link()?;
            File::open(file.path.parent().unwrap())?.sync_all()?;
        }
        for file in &mut self.0 {
            file.linked = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn collisions_and_late_conflicts_preserve_other_writers() -> Result<()> {
        let d = tempfile::tempdir()?;
        let a = d.path().join("Main.jsonl");
        let b = d.path().join("review.jsonl");
        let c = d.path().join("other.jsonl");
        assert!(Outputs::prepare(&[&a, &a]).is_err());
        assert!(!a.exists());
        let outputs = Outputs::prepare(&[&a, &b, &c])?;
        assert!(!a.exists() && !b.exists() && !c.exists());
        fs::write(&b, "unrelated")?;
        assert!(outputs.publish(&[b"one", b"two", b"three"]).is_err());
        assert_eq!(fs::read(&b)?, b"unrelated");
        assert_eq!(fs::read_dir(d.path())?.count(), 1);
        Outputs::prepare(&[&a, &c])?.publish(&[b"draft", b"extras"])?;
        assert_eq!(fs::read(a)?, b"draft");
        assert_eq!(fs::read(c)?, b"extras");
        Ok(())
    }
    #[test]
    fn checks_filesystem_aliases_before_decode() -> Result<()> {
        let d = tempfile::tempdir()?;
        for (s, t) in [("Case", "case"), ("가", "가")] {
            let a = d.path().join(s);
            let b = d.path().join(t);
            fs::write(&a, "")?;
            let alias = b.exists();
            fs::remove_file(&a)?;
            assert_eq!(Outputs::prepare(&[&a, &b]).is_err(), alias);
            assert_eq!(fs::read_dir(d.path())?.count(), 0);
        }
        Ok(())
    }
}
