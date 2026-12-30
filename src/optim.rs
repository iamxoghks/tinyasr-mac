// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Rust Adam implementation for the TinyASR port, replacing the upstream training optimizer.
// See NOTICE for upstream source and original copyright notices.
use crate::model::Weights;
use anyhow::{Result, ensure};
use mlx_rs::{ops, transforms::eval};

/// Gradients from each cut are accumulated as sums. Divide by total reference
/// tokens once per update, including a short final batch.
pub fn accumulate(batch: &mut Weights, grad: Weights) -> Result<()> {
    if batch.is_empty() {
        *batch = grad;
    } else {
        ensure!(batch.keys().eq(grad.keys()), "inconsistent parameter set");
        for (key, g) in grad {
            let v = &batch[&key] + g;
            batch.insert(key, v);
        }
        eval(batch.values())?;
    }
    Ok(())
}

#[derive(Default)]
pub struct Adam {
    pub steps: usize,
    pub(crate) first: Weights,
    pub(crate) second: Weights,
}

impl Adam {
    pub fn update(&mut self, w: &mut Weights, g: Weights, tokens: usize, lr: f32) -> Result<f32> {
        ensure!(
            tokens > 0 && !g.is_empty() && lr > 0. && lr.is_finite(),
            "empty or invalid update"
        );
        let sums = g
            .values()
            .map(|x| x.square()?.sum(false))
            .collect::<mlx_rs::error::Result<Vec<_>>>()?;
        let norm = ops::stack(&sums, 0)?
            .sum(false)?
            .sqrt()?
            .try_item_exact::<f32>()?
            / tokens as f32;
        ensure!(
            norm.is_finite() && norm > 0.,
            "zero or non-finite gradient, stopping"
        );
        let scale = 1. / (tokens as f32 * norm.max(1.));
        self.steps += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let c1 = (1. - b1.powf(self.steps as f32)).recip();
        let c2 = (1. - b2.powf(self.steps as f32)).recip();
        let mut pending = Vec::new();
        for (key, g) in g {
            let param = &w[&key];
            let g = g * scale;
            let m = match self.first.remove(&key) {
                None => &g * (1. - b1),
                Some(old) => old * b1 + &g * (1. - b1),
            };
            let v = match self.second.remove(&key) {
                None => g.square()? * (1. - b2),
                Some(old) => old * b2 + g.square()? * (1. - b2),
            };
            let update = (&m * c1) / ((&v * c2).sqrt()? + 1e-8f32);
            let new = param - update * lr;
            pending.extend([new.clone(), m.clone(), v.clone()]);
            w.insert(key.clone(), new);
            self.first.insert(key.clone(), m);
            self.second.insert(key, v);
            // Materialize groups promptly; release old graphs rather than
            // retaining both versions of every moment until the epoch ends.
            if pending.len() >= 48 {
                eval(&pending)?;
                pending.clear();
            }
        }
        if !pending.is_empty() {
            eval(&pending)?;
        }
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Array;
    #[test]
    fn accumulation_and_first_adam_update() {
        let named = |v: &[f32]| Weights::from([("x".to_owned(), Array::from_slice(v, &[2]))]);
        let mut w = named(&[0., 1.]);
        let mut a = Adam::default();
        let mut g = named(&[0.5, -0.25]);
        accumulate(&mut g, named(&[0.5, -0.75])).unwrap();
        let norm = a.update(&mut w, g, 2, 0.01).unwrap();
        assert!((norm - 0.5f32.sqrt()).abs() < 1e-6);
        let values = w["x"].as_slice::<f32>();
        assert!((values[0] + 0.01).abs() < 1e-6 && (values[1] - 1.01).abs() < 1e-6);
        assert!(a.update(&mut w, named(&[0., f32::NAN]), 1, 0.01).is_err());
        assert_eq!(a.steps, 1);
    }
}
