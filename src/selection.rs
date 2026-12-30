//! Rank snapshots of the *deployed* pack on validation data only. Adam
//! always follows the last step, even if the selected model is earlier.
use crate::{
    assets,
    data::Dataset,
    evaluate::{self, Comparison},
    export,
    learn::Scope,
    model::Weights,
    tokens::Korean,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, path::Path};

#[derive(Serialize, Deserialize, Clone)]
pub struct Trial {
    pub step: usize,
    pub tzf_sha256: String,
    pub validation: Comparison,
}

impl Trial {
    fn rank(&self) -> (usize, usize, usize) {
        let score = &self.validation.candidate;
        (score.errors, score.empty, self.step)
    }
}

#[derive(Default)]
pub struct Selection {
    pub trials: Vec<Trial>,
    params: Weights,
    staged: Option<(tempfile::TempDir, usize)>,
}

impl Selection {
    pub fn best(&self) -> Option<&Trial> {
        self.trials.iter().min_by_key(|t| t.rank())
    }

    fn record(&mut self, trial: Trial, w: &Weights, scope: Scope) {
        if self.best().is_none_or(|best| trial.rank() < best.rank()) {
            self.params = w
                .iter()
                .filter(|(k, _)| scope.trains(k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
        }
        self.trials.push(trial);
    }

    pub fn measure(
        &mut self,
        dir: &Path,
        step: usize,
        model: (&Weights, Scope, &Korean),
        valid: &Dataset,
    ) -> Result<()> {
        let (w, scope, tok) = model;
        let tmp = tempfile::tempdir_in(dir)?;
        let path = tmp.path().join("ko.tzf.gz");
        let (bytes, changed) = export::pack(w, scope, tok)?;
        ensure!(changed > 0, "no runtime changes survived export");
        export::write_gzip(&path, &bytes)?;
        drop(bytes);
        let sha = assets::hash_file(&path)?;
        let (validation, _) = evaluate::compare(valid, &path, &sha, false, None)?;
        let score = &validation.candidate;
        eprintln!(
            "validation step {step}: {}/{} errors, {} empty",
            score.errors, score.characters, score.empty
        );
        self.record(
            Trial {
                step,
                tzf_sha256: sha,
                validation,
            },
            w,
            scope,
        );
        if self.best().is_some_and(|b| b.step == step) {
            self.staged = Some((tmp, changed));
        }
        Ok(())
    }

    /// Keep independent copies of only the winning trainable tensors. An
    /// optimizer checkpoint already contains them if its own step is best.
    pub fn save(
        &self,
        step: usize,
        data: &mut Weights,
        meta: &mut HashMap<String, String>,
    ) -> Result<()> {
        if let Some(best) = self.best() {
            ensure!(
                self.trials.last().unwrap().step <= step,
                "validation ahead of optimizer"
            );
            meta.insert(
                "validation_history_v1".into(),
                serde_json::to_string(&self.trials)?,
            );
            if best.step != step {
                for (name, v) in &self.params {
                    data.insert(format!("best.{name}"), v.clone());
                }
            }
        }
        Ok(())
    }

    pub fn load(
        step: usize,
        meta: &HashMap<String, String>,
        data: &mut Weights,
        current: &Weights,
    ) -> Result<Self> {
        let Some(history) = meta.get("validation_history_v1") else {
            return Ok(Self::default());
        };
        let trials: Vec<Trial> = serde_json::from_str(history)?;
        let mut selection = Self {
            trials,
            params: Weights::new(),
            staged: None,
        };
        let best = selection.best().context("empty validation history")?;
        let use_current = best.step == step;
        let mut last = 0;
        for t in &selection.trials {
            ensure!(
                t.step > last
                    && t.step <= step
                    && t.validation.candidate.characters > 0
                    && t.validation.manifest_sha256 == best.validation.manifest_sha256
                    && t.validation.candidate.characters == best.validation.candidate.characters,
                "inconsistent validation history"
            );
            last = t.step;
        }
        for (name, value) in current {
            let v = if use_current {
                value.clone()
            } else {
                let x = data
                    .remove(&format!("best.{name}"))
                    .context("missing selected tensor")?
                    .contiguous()?;
                ensure!(
                    x.shape() == value.shape()
                        && x.dtype() == value.dtype()
                        && x.try_as_slice::<f32>()?.iter().all(|v| v.is_finite()),
                    "invalid selected tensor"
                );
                x
            };
            selection.params.insert(name.clone(), v);
        }
        Ok(selection)
    }

    pub fn publish(&self, model: (&Weights, Scope, &Korean), path: &Path) -> Result<usize> {
        let changed = if let Some((stage, n)) = &self.staged {
            fs::hard_link(stage.path().join("ko.tzf.gz"), path)?;
            *n
        } else {
            // A previous run's private staging directory is gone. Rebuild and
            // verify the chosen pack from the checkpointed FP32 tensors.
            let (bytes, n) = export::pack(model.0, model.1, model.2)?;
            export::write_gzip(path, &bytes)?;
            n
        };
        assets::verify(path, &self.best().context("missing winner")?.tzf_sha256)?;
        Ok(changed)
    }

    pub fn select(&mut self, w: &mut Weights, valid: &Dataset) -> Result<Trial> {
        let best = self.best().context("missing validation")?.clone();
        ensure!(
            best.validation.manifest_sha256 == valid.manifest_hash,
            "validation inputs changed"
        );
        w.append(&mut self.params);
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Array;

    #[test]
    fn lower_cer_then_fewer_empty_then_earliest_step_survives_resume() -> Result<()> {
        let mut s = Selection::default();
        let mut current = Weights::new();
        for (step, errors, empty) in [(1, 10, 0), (2, 6, 1), (3, 6, 0), (4, 6, 0), (5, 9, 0)] {
            current.insert(
                "decoder.weight".into(),
                Array::from_slice(&[step as f32], &[1]),
            );
            let mut validation = Comparison::default();
            validation.candidate.characters = 25;
            validation.candidate.errors = errors;
            validation.candidate.empty = empty;
            s.record(
                Trial {
                    step,
                    tzf_sha256: String::new(),
                    validation,
                },
                &current,
                Scope::Decoder,
            );
        }
        let mut data = Weights::new();
        let mut meta = HashMap::new();
        s.save(5, &mut data, &mut meta)?;
        assert!(Selection::load(5, &meta, &mut Weights::new(), &current).is_err());
        let r = Selection::load(5, &meta, &mut data, &current)?;
        assert_eq!(r.best().unwrap().step, 3);
        assert_eq!(r.params["decoder.weight"].try_as_slice::<f32>()?, [3.]);
        assert_eq!(current["decoder.weight"].try_as_slice::<f32>()?, [5.]);
        assert!(data.is_empty());
        Ok(())
    }
}
