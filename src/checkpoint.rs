//! Adam-step checkpoints. Publish a new, synced payload before replacing the
//! small pointer. Resume always writes to a fresh run, never into its source.
use crate::{assets, export, learn::Scope, model::Weights, optim::Adam, selection::Selection};
use anyhow::{Context, Result, ensure};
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
    pub fn save(
        &mut self,
        dir: &Path,
        signature: &str,
        w: &Weights,
        adam: &Adam,
        selection: &Selection,
    ) -> Result<()> {
        ensure!(
            adam.steps > 0 && !adam.first.is_empty() && adam.first.keys().eq(adam.second.keys()),
            "incomplete Adam state"
        );
        let path = payload(dir, adam.steps);
        let mut tensors = Weights::new();
        for (key, first) in &adam.first {
            tensors.insert(format!("param.{key}"), w[key].clone());
            tensors.insert(format!("first.{key}"), first.clone());
            tensors.insert(format!("second.{key}"), adam.second[key].clone());
        }
        let mut metadata = HashMap::from([
            ("format".into(), FORMAT.into()),
            ("signature".into(), signature.to_owned()),
            ("step".into(), adam.steps.to_string()),
        ]);
        selection.save(adam.steps, &mut tensors, &mut metadata)?;
        export::save_new(&tensors, &metadata, &path)?;
        let record = Pointer {
            step: adam.steps,
            sha256: assets::hash_file(&path)?,
        };
        let pending = dir.join(format!("resume-{}.pending", adam.steps));
        assets::write_json(&pending, &record)?;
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

pub fn load(
    dir: &Path,
    signature: &str,
    scope: Scope,
    w: &mut Weights,
) -> Result<(Adam, Selection)> {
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
    let (mut data, meta) = export::read_state(&path)?;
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
    let selection = Selection::load(record.step, &meta, &mut data, &restored)?;
    ensure!(
        !restored.is_empty() && data.is_empty(),
        "unexpected checkpoint keys"
    );
    w.extend(restored);
    Ok((adam, selection))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Array;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(20))]
        #[test]
        fn interruption_preserves_future_updates(
            (gradients,cut) in (2usize..=10).prop_flat_map(|n|
                (prop::collection::vec((-100i16..=100,1i16..=100,1usize..50),n),1..n)),
            byte in any::<usize>()
        ) {
            let d = tempfile::tempdir().unwrap();
            let dir = d.path();
            let named =
                |v: &[f32]| Weights::from([("joiner.x".to_owned(), Array::from_slice(v, &[2]))]);
            let mut control = named(&[0.1, -2.]);
            let mut adam = Adam::default();
            let run = |w: &mut Weights, a: &mut Adam, slice: &[(i16, i16, usize)]| {
                for &(x, y, n) in slice {
                    a.update(w, named(&[x as f32, y as f32]), n, 1e-3).unwrap();
                }
            };
            run(&mut control, &mut adam, &gradients[..cut]);
            Writer::default()
                .save(dir, "test", &control, &adam, &Selection::default())
                .unwrap();
            let mut resumed = named(&[0., 0.]);
            let (mut state,_) = load(dir, "test", Scope::Joiner, &mut resumed).unwrap();
            run(&mut control, &mut adam, &gradients[cut..]);
            run(&mut resumed, &mut state, &gradients[cut..]);
            prop_assert_eq!(state.steps, gradients.len());
            for (a, b) in [
                (&control, &resumed),
                (&adam.first, &state.first),
                (&adam.second, &state.second),
            ] {
                prop_assert_eq!(
                    a["joiner.x"].as_slice::<f32>(),
                    b["joiner.x"].as_slice::<f32>()
                );
            }
            let path = payload(dir, cut);
            let mut bytes = fs::read(&path).unwrap();
            let i = byte % bytes.len();
            bytes[i] ^= 1;
            fs::write(path, bytes).unwrap();
            prop_assert!(load(dir, "test", Scope::Joiner, &mut resumed).is_err());
        }

        #[test]
        fn checkpoint_destinations_never_follow_symlinks(
            data in prop::option::of(prop::collection::vec(any::<u8>(), 0..512))
        ) {
            let dir = tempfile::tempdir().unwrap();
            let target = dir.path().join("unrelated.safetensors");
            if let Some(bytes) = &data {
                fs::write(&target, bytes).unwrap();
            }
            let w = Weights::from([("joiner.x".to_owned(), Array::from_slice(&[1f32], &[1]))]);
            let adam = Adam { steps: 1, first: w.clone(), second: w.clone() };
            let model = dir.path().join("model.safetensors");
            let state = payload(dir.path(), 1);
            for link in [&model, &state] {
                std::os::unix::fs::symlink(&target, link).unwrap();
            }
            prop_assert!(export::save_checkpoint(&w, &model, "").is_err());
            prop_assert!(Writer::default().save(dir.path(), "test", &w, &adam,&Selection::default()).is_err());
            prop_assert!(model.is_symlink() && state.is_symlink());
            prop_assert_eq!(fs::read(&target).ok(), data);
        }
    }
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
            writer.save(dir, "same", &w, &adam, &Selection::default())?;
        }
        assert!(!payload(dir, 1).exists());
        assert!(payload(dir, 2).exists());
        let mut other = named(&[0., 0.]);
        assert!(load(dir, "changed", Scope::Decoder, &mut other).is_err());
        let (mut resumed, _) = load(dir, "same", Scope::Decoder, &mut other)?;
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
