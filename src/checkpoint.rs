//! Adam-step checkpoints. Publish a new, synced payload before replacing the
//! small pointer. Resume always writes to a fresh run, never into its source.
use crate::{assets, learn::Scope, model::Weights, optim::Adam};
use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Device, transforms::eval, with_device};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

const FORMAT: &str = "tinyasr-mac-adam-v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pointer {
    step: usize,
    sha256: String,
}

fn payload(dir: &Path, step: usize) -> PathBuf {
    dir.join(format!("optimizer-{step:012}.safetensors"))
}

/// The signature binds the schedule, exact input lists and WAV fingerprints.
/// Checkpoint frequency, cache budget and total target epochs may change.
pub fn signature(plan: impl Serialize) -> Result<String> {
    Ok(assets::sha256(&serde_json::to_vec(&(
        FORMAT,
        assets::BASE,
        plan,
    ))?))
}

#[derive(Default)]
pub struct Writer {
    // Only discard earlier generations created by this writer in its new run.
    previous: Option<PathBuf>,
}

impl Writer {
    pub fn save(&mut self, dir: &Path, signature: &str, w: &Weights, adam: &Adam) -> Result<()> {
        ensure!(
            adam.steps > 0 && !adam.first.is_empty() && adam.first.keys().eq(adam.second.keys()),
            "incomplete Adam state"
        );
        let path = payload(dir, adam.steps);
        ensure!(
            !path.exists() && !path.is_symlink(),
            "checkpoint already exists"
        );
        let mut tensors = Weights::new();
        for (key, first) in &adam.first {
            tensors.insert(format!("param.{key}"), w[key].clone());
            tensors.insert(format!("first.{key}"), first.clone());
            tensors.insert(format!("second.{key}"), adam.second[key].clone());
        }
        let metadata = HashMap::from([
            ("format".into(), FORMAT.into()),
            ("signature".into(), signature.to_owned()),
            ("step".into(), adam.steps.to_string()),
        ]);
        with_device(Device::cpu(), || {
            Array::save_safetensors(&tensors, Some(&metadata), &path)
        })?;
        File::open(&path)?.sync_all()?;
        let record = Pointer {
            step: adam.steps,
            sha256: assets::hash_file(&path)?,
        };
        let pending = dir.join(format!("resume-{}.pending", adam.steps));
        assets::write_new(&pending, &serde_json::to_vec_pretty(&record)?)?;
        let folder = File::open(dir)?;
        folder.sync_all()?;
        fs::rename(&pending, dir.join("resume.json"))?;
        folder.sync_all()?;
        if let Some(old) = self.previous.replace(path) {
            fs::remove_file(old).context("could not prune the previous optimizer checkpoint")?;
        }
        Ok(())
    }
}

pub fn load(dir: &Path, signature: &str, scope: Scope, w: &mut Weights) -> Result<Adam> {
    let pointer = dir.join("resume.json");
    ensure!(
        pointer.is_file() && !pointer.is_symlink() && pointer.metadata()?.len() <= 1024,
        "no valid resume.json in the source run"
    );
    let record: Pointer = serde_json::from_slice(&fs::read(pointer)?)?;
    ensure!(record.step > 0, "invalid checkpoint step");
    let path = payload(dir, record.step);
    ensure!(
        path.is_file() && !path.is_symlink(),
        "missing checkpoint payload"
    );
    assets::verify(&path, &record.sha256)?;
    let (mut data, meta) = with_device(Device::cpu(), || -> Result<_> {
        let (data, meta) = Array::load_safetensors_with_metadata(&path)?;
        eval(data.values())?;
        Ok((data, meta))
    })?;
    ensure!(
        meta.get("format").is_some_and(|v| v == FORMAT)
            && meta
                .get("step")
                .is_some_and(|v| v == &record.step.to_string()),
        "wrong optimizer checkpoint format or step"
    );
    ensure!(
        meta.get("signature").is_some_and(|s| s == signature),
        "resume mismatch: check audio, manifests, device, scope, syllables, QAT, seed, batch and lr"
    );
    let mut adam = Adam {
        steps: record.step,
        ..Adam::default()
    };
    let mut restored = Weights::new();
    for (name, base) in w.iter().filter(|(k, _)| scope.trains(k)) {
        for (kind, dest) in [
            ("param", &mut restored),
            ("first", &mut adam.first),
            ("second", &mut adam.second),
        ] {
            let v = data
                .remove(&format!("{kind}.{name}"))
                .context("incomplete checkpoint")?;
            ensure!(
                v.shape() == base.shape() && v.dtype() == base.dtype(),
                "checkpoint tensor shape or type mismatch"
            );
            let v = v.contiguous()?;
            ensure!(
                v.try_as_slice::<f32>()?
                    .iter()
                    .all(|x| x.is_finite() && (kind != "second" || *x >= 0.)),
                "invalid checkpoint values"
            );
            dest.insert(name.clone(), v);
        }
    }
    ensure!(
        !restored.is_empty() && data.is_empty(),
        "unexpected checkpoint keys"
    );
    w.extend(restored);
    Ok(adam)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn atomic_checkpoint_keeps_adam_and_rejects_corruption() -> Result<()> {
        let d = tempfile::tempdir()?;
        let dir = d.path();
        let named =
            |data: &[f32]| Weights::from([("joiner.x".into(), Array::from_slice(data, &[2]))]);
        let mut w = named(&[2., 3.]);
        let mut adam = Adam::default();
        let mut writer = Writer::default();
        for i in [1., -1.] {
            adam.update(&mut w, named(&[i, 2.]), 2, 1e-3)?;
            writer.save(dir, "same", &w, &adam)?;
        }
        assert!(!payload(dir, 1).exists());
        assert!(payload(dir, 2).exists());
        let mut other = named(&[0., 0.]);
        assert!(load(dir, "changed", Scope::Decoder, &mut other).is_err());
        let mut resumed = load(dir, "same", Scope::Decoder, &mut other)?;
        assert_eq!(resumed.steps, 2);
        for (params, opt) in [(&mut w, &mut adam), (&mut other, &mut resumed)] {
            opt.update(params, named(&[-1., 3.]), 2, 1e-3)?;
        }
        assert_eq!(
            w["joiner.x"].try_as_slice::<f32>()?,
            other["joiner.x"].try_as_slice::<f32>()?
        );
        fs::write(payload(dir, 2), b"truncated")?;
        assert!(load(dir, "same", Scope::Decoder, &mut other).is_err());
        Ok(())
    }
}
