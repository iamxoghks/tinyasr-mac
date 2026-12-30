// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted TinyASR training to tiled joiner gradients and stack recomputation in MLX.
// See NOTICE for upstream source and original copyright notices.
//! Activation checkpointing at stack boundaries keeps backward memory bounded.
//! Logits are recomputed in strips, and the exact lattice posterior is the
//! cotangent of the selected log-probabilities. No forced alignment is needed.
use crate::{
    data::Cut,
    fbank::Fbank,
    model::{self, Stack, Weights},
    tdt,
};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use mlx_rs::{
    Array,
    error::Result as Mlx,
    nn,
    ops::{self, indexing::TryIndexOp},
    transforms::{eval, fallible_vjp},
};
use serde::{Deserialize, Serialize};

/// Each successive scope includes all tensors trained by the preceding one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    Joiner,
    Decoder,
    Last,
    Full,
}
impl Scope {
    pub fn trains(self, name: &str) -> bool {
        match name.split_once('.') {
            Some(("joiner", _)) => true,
            Some(("decoder", _) | ("lang_dec", "weight")) => self >= Self::Decoder,
            Some(("encoder", part))
                if part.starts_with("encoders.3.") || part.starts_with("out_norm.") =>
            {
                self >= Self::Last
            }
            Some(("encoder" | "encoder_embed", _) | ("lang_embed", "weight")) => self == Self::Full,
            _ => false,
        }
    }
}

/// Replay one differentiable block. The per-block map contains only tensors
/// needed by that block; the checkpoint and frozen parameters stay immutable.
fn backward(
    w: &Weights,
    inputs: &[Array],
    select: impl Fn(&str) -> bool,
    f: impl Fn(&Weights, &[Array]) -> Mlx<Array>,
    cotangent: &Array,
    gradients: &mut Weights,
) -> Result<Vec<Array>> {
    let names: Vec<_> = w.keys().filter(|s| select(s)).collect();
    let params: Vec<_> = inputs
        .iter()
        .cloned()
        .chain(names.iter().map(|k| w[*k].clone()))
        .collect();
    let (_, mut dx) = fallible_vjp(
        |xs| {
            let (values, params) = xs.split_at(inputs.len());
            let local = names
                .iter()
                .zip(params)
                .map(|(&k, v)| (k.clone(), v.clone()))
                .collect();
            Ok(vec![f(&local, values)?])
        },
        &params,
        std::slice::from_ref(cotangent),
    )?;
    ensure!(dx.len() == params.len(), "missing MLX gradients");
    for (key, v) in names.iter().zip(dx.drain(inputs.len()..)) {
        let g = if let Some(prev) = gradients.get(*key) {
            prev + v
        } else {
            v
        };
        gradients.insert((**key).clone(), g);
    }
    eval(dx.iter().chain(names.iter().map(|k| &gradients[*k])))?;
    Ok(dx)
}

fn features(pcm: &[f32]) -> Result<Array> {
    static FILTER: std::sync::LazyLock<Fbank> = std::sync::LazyLock::new(Fbank::new);
    let t = Fbank::num_frames(pcm.len());
    let f = FILTER.frames(pcm, 0, t);
    Ok(Array::from_slice(&f, &[t as i32, 80]))
}

pub struct Forward {
    pub encoder: Array,
    pub decoder: Array,
    enc_proj: Array,
    dec_proj: Array,
    trace: Option<EncoderTrace>,
}

struct EncoderTrace {
    features: Array,
    layers: Vec<(Stack, Array)>,
    output: Array,
    length: i32,
}

/// In-memory entries last for one run. Optional persistent entries use a
/// device-, revision-, PCM- and QAT-specific namespace.
#[derive(Default)]
pub struct EncoderCache {
    values: std::collections::HashMap<String, Array>,
    stats: CacheStats,
    disk: Option<crate::cache::Disk>,
}

#[derive(Default, Serialize, Deserialize)]
pub struct CacheStats {
    pub limit_bytes: usize,
    pub used_bytes: usize,
    pub hits: usize,
    pub misses: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk: Option<crate::cache::Stats>,
}

impl EncoderCache {
    pub fn set_disk(&mut self, disk: crate::cache::Disk) {
        self.disk = Some(disk);
    }

    pub fn finish(mut self) -> CacheStats {
        self.stats.disk = self.disk.map(|d| d.stats);
        self.stats
    }

    pub fn new(scope: Scope, mib: usize) -> Result<Self> {
        ensure!(mib <= 512, "use --cache-mib 0..512");
        let mut cache = Self::default();
        if scope < Scope::Last {
            cache.stats.limit_bytes = mib << 20;
        }
        Ok(cache)
    }

    pub fn forward(&mut self, w: &Weights, cut: &Cut) -> Result<Forward> {
        if let Some(encoded) = self.values.get(&cut.pcm_hash) {
            // Re-read the WAV and verify the PCM even on a hit.
            cut.samples()?;
            self.stats.hits += 1;
            return Forward::from_encoder(w, encoded.clone(), &cut.tokens, None);
        }
        let pcm = cut.samples()?;
        let frames = ((Fbank::num_frames(pcm.len()) - 7) / 2).div_ceil(2);
        let pass = if let Some(disk) = &mut self.disk {
            if let Some(enc) = disk.get(&cut.pcm_hash, frames)? {
                Forward::from_encoder(w, enc, &cut.tokens, None)?
            } else {
                let f = Forward::new(w, features(&pcm)?, &cut.tokens)?;
                disk.put(&cut.pcm_hash, frames, &f.encoder)?;
                f
            }
        } else {
            Forward::new(w, features(&pcm)?, &cut.tokens)?
        };
        self.stats.misses += 1;
        let bytes = pass.encoder.size() * pass.encoder.item_size();
        if bytes <= self.stats.limit_bytes - self.stats.used_bytes {
            pass.encoder.eval()?;
            self.values
                .insert(cut.pcm_hash.clone(), pass.encoder.clone());
            self.stats.used_bytes += bytes;
        }
        Ok(pass)
    }
}

impl Forward {
    pub fn new(w: &Weights, features: Array, labels: &[i32]) -> Result<Self> {
        let length = (features.shape()[0] - 7) / 2;
        ensure!(length > 0 && !labels.is_empty(), "empty features or labels");
        let mut hidden = model::embed(w, &features)?;
        hidden.eval()?;
        let mut layers = Vec::with_capacity(model::DOWN.len());
        for i in 0..model::DOWN.len() {
            let stack = Stack::new(i, length)?;
            let next = stack.forward(w, &hidden)?;
            next.eval()?;
            layers.push((stack, hidden));
            hidden = next;
        }
        let encoder = model::output(w, &hidden, length)?;
        Self::from_encoder(
            w,
            encoder,
            labels,
            Some(EncoderTrace {
                features,
                layers,
                output: hidden,
                length,
            }),
        )
    }

    fn from_encoder(
        w: &Weights,
        encoder: Array,
        labels: &[i32],
        trace: Option<EncoderTrace>,
    ) -> Result<Self> {
        let decoder = model::decoder(w, labels)?;
        let enc_proj = model::linear(w, "joiner.encoder_proj", &encoder)?;
        let dec_proj = model::linear(w, "joiner.decoder_proj", &decoder)?;
        eval([&enc_proj, &dec_proj])?;
        Ok(Self {
            encoder,
            decoder,
            enc_proj,
            dec_proj,
            trace,
        })
    }

    pub fn objective(
        &self,
        w: &Weights,
        labels: &[i32],
        scope: Option<Scope>,
    ) -> Result<(f64, Weights)> {
        let mut grad = Weights::new();
        let (nll, de, dd) = joint_loss(
            w,
            &self.enc_proj,
            &self.dec_proj,
            labels,
            scope.is_some(),
            &mut grad,
            2048,
        )?;
        let Some(scope) = scope else {
            return Ok((nll, grad));
        };
        let project = |name: &str, value: &Array, dy: &Array, grad: &mut Weights| {
            backward(
                w,
                std::slice::from_ref(value),
                |s| s.starts_with(name),
                |p, v| model::linear(p, name, &v[0]),
                dy,
                grad,
            )
        };
        let enc_grad = project("joiner.encoder_proj", &self.encoder, &de, &mut grad)?;
        let dec_grad = project("joiner.decoder_proj", &self.decoder, &dd, &mut grad)?;
        if scope >= Scope::Decoder {
            backward(
                w,
                &[],
                |s| s.starts_with("decoder.") || s == "lang_dec.weight",
                |p, _| model::decoder(p, labels),
                &dec_grad[0],
                &mut grad,
            )?;
        }
        if scope >= Scope::Last {
            let trace = self
                .trace
                .as_ref()
                .context("cannot backpropagate into a cached encoder")?;
            let mut delta = backward(
                w,
                std::slice::from_ref(&trace.output),
                |s| s.starts_with("encoder.out_norm."),
                |p, v| model::output(p, &v[0], trace.length),
                &enc_grad[0],
                &mut grad,
            )?;
            for (stack, input) in trace.layers.iter().rev() {
                delta = backward(
                    w,
                    std::slice::from_ref(input),
                    |s| stack.contains(s),
                    |p, v| stack.forward(p, &v[0]),
                    &delta[0],
                    &mut grad,
                )?;
                if scope == Scope::Last {
                    break;
                }
            }
            if scope == Scope::Full {
                backward(
                    w,
                    std::slice::from_ref(&trace.features),
                    |s| s.starts_with("encoder_embed.") || s == "lang_embed.weight",
                    |p, v| model::embed(p, &v[0]),
                    &delta[0],
                    &mut grad,
                )?;
            }
        }
        ensure!(
            w.keys().filter(|k| scope.trains(k)).eq(grad.keys()),
            "missing trainable parameter"
        );
        for (key, g) in &grad {
            ensure!(g.shape() == w[key].shape(), "gradient shape mismatch {key}");
        }
        Ok((nll, grad))
    }
}

/// [frames, labels+1, 7] in the same order consumed by tdt::align.
fn joint(w: &Weights, enc: &Array, dec: &Array, ids: &Array) -> Mlx<Array> {
    let h = ops::tanh(enc.reshape(&[-1, 1, enc.shape()[1]])? + dec)?;
    let logits = model::linear(w, "joiner.output_linear", &h)?;
    let dur = model::linear(w, "joiner.duration_linear", &h)?;
    let tok = logits.take_along_axis(ids, 2)? - logits.logsumexp_axis(2, true)?;
    ops::concatenate(&[tok, nn::log_softmax(dur, 2)?], 2)
}

fn joint_loss(
    w: &Weights,
    enc: &Array,
    dec: &Array,
    labels: &[i32],
    training: bool,
    grad: &mut Weights,
    budget: usize,
) -> Result<(f64, Array, Array)> {
    let (t, u) = (enc.shape()[0] as usize, labels.len() + 1);
    ensure!(
        dec.shape()[0] as usize == u
            && labels
                .iter()
                .all(|&v| v > 0 && v < w["joiner.output_linear.bias"].shape()[0]),
        "invalid label ids"
    );
    let mut data: Vec<_> = labels.iter().flat_map(|y| [0, *y]).collect();
    data.extend([0, 0]); // At u == U only the first column (blank) is used.
    let ids = Array::from_slice(&data, &[1, u as i32, 2]);
    let slice = (budget / u).max(1);
    let ranges = (0..t).step_by(slice).map(|i| i..(i + slice).min(t));
    let mut grid = Vec::with_capacity(t * u);
    for r in ranges.clone() {
        let ep = enc.try_index(r.start as i32..r.end as i32)?;
        let out = joint(w, &ep, dec, &ids)?.contiguous()?;
        let (rows, rem) = out.try_as_slice::<f32>()?.as_chunks::<7>();
        ensure!(
            rem.is_empty() && rows.len() == r.len() * u,
            "invalid joiner strip"
        );
        grid.extend_from_slice(rows);
    }
    let a = tdt::align(&grid, t, u - 1, tdt::SIGMA, training)?;
    if !training {
        return Ok((a.nll, enc.clone(), dec.clone()));
    }
    let mut de = Vec::new();
    let mut dd = ops::zeros_like(dec)?;
    for r in ranges {
        let ep = enc.try_index(r.start as i32..r.end as i32)?;
        let dy = Array::from_slice(
            a.grad[r.start * u..r.end * u].as_flattened(),
            &[r.len() as i32, u as i32, 7],
        );
        let dx = backward(
            w,
            &[ep, dec.clone()],
            |k| k.starts_with("joiner.duration_linear.") || k.starts_with("joiner.output_linear."),
            |p, v| joint(p, &v[0], &v[1], &ids),
            &dy,
            grad,
        )?;
        de.push(dx[0].clone());
        dd += &dx[1];
        dd.eval()?;
    }
    Ok((a.nll, ops::concatenate(&de, 0)?, dd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn even_a_cached_cut_rejects_mutated_pcm() -> Result<()> {
        let d = tempfile::tempdir()?;
        let wav = d.path().join("short.wav");
        let manifest = d.path().join("input.jsonl");
        std::fs::write(&manifest, r#"{"audio":"short.wav","text":"예시"}"#)?;
        let mut writer = hound::WavWriter::create(
            &wav,
            hound::WavSpec {
                channels: 1,
                sample_rate: 16000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for _ in 0..4000 {
            writer.write_sample(8192i16)?;
        }
        writer.finalize()?;
        let data = crate::data::Dataset::open(&manifest, None)?;
        let cut = &data.cuts[0];
        let mut bytes = std::fs::read(&wav)?;
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(wav, bytes)?;
        for hit in [false, true] {
            let mut cache = EncoderCache::new(Scope::Decoder, 1)?;
            if hit {
                cache
                    .values
                    .insert(cut.pcm_hash.clone(), Array::zeros::<f32>(&[1, 512])?);
            }
            let error = cache
                .forward(&Weights::new(), cut)
                .err()
                .context("accepted a stale cut")?;
            assert!(error.to_string().contains("source changed"));
            assert_eq!((cache.stats.hits, cache.stats.misses), (0, 0));
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn encoder_cache_and_trainable_weights_are_mutually_exclusive(
            layer in 0u8..4, limit in 0usize..550, suffix in "[a-z_]{1,16}"
        ) {
            let scopes = [Scope::Joiner, Scope::Decoder, Scope::Last, Scope::Full];
            let keys = [
                format!("joiner.{suffix}"),
                format!("decoder.{suffix}"),
                format!("encoder.encoders.{layer}.{suffix}"),
                format!("encoder.out_norm.{suffix}"),
                format!("encoder_embed.{suffix}"),
                format!("aux.{suffix}"),
            ];
            for (s, scope) in scopes.iter().copied().enumerate() {
                let selected = keys.clone().map(|name| scope.trains(&name));
                let expected = [
                    true,
                    s > 0,
                    s == 3 || (layer == 3 && s == 2),
                    s >= 2,
                    s == 3,
                    false,
                ];
                prop_assert_eq!(selected, expected);
                let cache = EncoderCache::new(scope, limit);
                prop_assert_eq!(cache.is_ok(), limit <= 512);
                if let Ok(cache) = cache {
                    let bytes = cache.finish().limit_bytes;
                    prop_assert_eq!(bytes, if selected[3] { 0 } else { limit << 20 });
                }
            }
        }
    }
    #[test]
    fn only_frozen_encoder_scopes_admit_cached_values() {
        for scope in [Scope::Full, Scope::Last] {
            assert_eq!(
                EncoderCache::new(scope, 32).unwrap().finish().limit_bytes,
                0
            );
        }
        for scope in [Scope::Joiner, Scope::Decoder] {
            assert_eq!(
                EncoderCache::new(scope, 32).unwrap().finish().limit_bytes,
                32 << 20
            );
            assert_eq!(EncoderCache::new(scope, 0).unwrap().finish().limit_bytes, 0);
        }
        assert!(EncoderCache::new(Scope::Decoder, 513).is_err());
    }
    #[test]
    fn strips_agree_and_gradients_include_softmax_and_both_projections() {
        let make = |s: &[i32], offset: i32| {
            let data = (0..s.iter().product())
                .map(|i: i32| ((i * 7 + offset) % 29) as f32 / 18. - 0.7)
                .collect::<Vec<_>>();
            Array::from_slice(&data, s)
        };
        let w = Weights::from([
            ("joiner.output_linear.weight".into(), make(&[6, 3], 2)),
            ("joiner.output_linear.bias".into(), make(&[6], 3)),
            ("joiner.duration_linear.weight".into(), make(&[5, 3], 4)),
            ("joiner.duration_linear.bias".into(), make(&[5], 6)),
        ]);
        let enc = make(&[7, 3], 8);
        let dec = make(&[4, 3], 9);
        let f = |w: &Weights, enc: &Array, dec: &Array, budget, train| {
            let mut g = Weights::new();
            let (v, de, dd) = joint_loss(w, enc, dec, &[2, 2, 5], train, &mut g, budget).unwrap();
            (v, de, dd, g)
        };
        let (a, de, dd, g) = f(&w, &enc, &dec, 8, true);
        let (b, xe, xd, xg) = f(&w, &enc, &dec, 64, true);
        assert!((a - b).abs() < 1e-5);
        let close = |x: &Array, y: &Array| {
            assert!(
                (x - y)
                    .abs()
                    .unwrap()
                    .max(false)
                    .unwrap()
                    .item_exact::<f32>()
                    < 1e-5
            );
        };
        close(&de, &xe);
        close(&dd, &xd);
        for (k, v) in &g {
            close(v, &xg[k]);
        }
        let adjust = |v: &Array, i: usize, h: f32| {
            let mut a = v.contiguous().unwrap().as_slice::<f32>().to_vec();
            a[i] += h;
            Array::from_slice(&a, v.shape())
        };
        let check = |fun: &dyn Fn(f32) -> f64, expected: f32| {
            let e = 2e-3f32;
            let diff = (fun(e) - fun(-e)) / f64::from(e * 2.);
            assert!(
                (diff - f64::from(expected)).abs() < 8e-4,
                "{diff}, {expected}"
            );
        };
        check(
            &|h| f(&w, &adjust(&enc, 2, h), &dec, 64, false).0,
            de.contiguous().unwrap().as_slice::<f32>()[2],
        );
        check(
            &|h| f(&w, &enc, &adjust(&dec, 4, h), 64, false).0,
            dd.contiguous().unwrap().as_slice::<f32>()[4],
        );
        for (k, v) in &g {
            check(
                &|h| {
                    let mut perturbed = w.clone();
                    perturbed.insert(k.clone(), adjust(&w[k], 1, h));
                    f(&perturbed, &enc, &dec, 64, false).0
                },
                v.contiguous().unwrap().as_slice::<f32>()[1],
            );
        }
    }
}
