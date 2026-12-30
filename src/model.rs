// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted TinyASR Zapformer v10 for Korean, with native MLX layers and single-utterance shapes.
// See NOTICE for upstream source and original copyright notices.
//! Native MLX implementation of the ko Zapformer v10 c6 prediction path.
//! Shapes are for one utterance. Parameters retain their original torch layout.
//! Equations follow TelegramMessenger/TinyASR/train/zapformer_v10 (Apache-2.0).
use mlx_rs::{
    Array,
    error::Result,
    nn,
    ops::{self, indexing::TryIndexOp},
};
use std::collections::BTreeMap;

pub type Weights = BTreeMap<String, Array>;
pub const DOWN: [i32; 4] = [1, 2, 4, 2];
const LAYERS: [usize; 4] = [3, 4, 12, 4];

pub fn linear(w: &Weights, name: &str, x: &Array) -> Result<Array> {
    let a = x.matmul(w[&format!("{name}.weight")].transpose()?)?;
    Ok(match w.get(&format!("{name}.bias")) {
        Some(b) => a + b,
        None => a,
    })
}

fn swash(x: &Array) -> Result<Array> {
    Ok(nn::softplus(x * 4.0f32 - 1.0f32)? * 0.25f32 - x * 0.08f32 - 0.07831542f32)
}

/// Three 3x3 convolutions, symmetric ConvNeXt and per-language conditioning.
pub fn embed(w: &Weights, features: &Array) -> Result<Array> {
    let conv = |x: &Array, name: &str, stride, padding, groups| {
        let k = w[&format!("encoder_embed.{name}.weight")].transpose_axes(&[0, 2, 3, 1])?;
        ops::conv2d(x, k, stride, padding, None, groups)?
            .add(&w[&format!("encoder_embed.{name}.bias")])
    };
    let mut x = features.reshape(&[1, -1, 80, 1])?;
    for (name, stride, padding) in [
        ("conv.0", (1, 1), (0, 1)),
        ("conv.3", (2, 2), (0, 0)),
        ("conv.5", (1, 2), (0, 0)),
    ] {
        x = swash(&conv(&x, name, stride, padding, 1)?)?;
    }
    let y = conv(&x, "convnext.depthwise_conv", (1, 1), (3, 3), 128)?;
    let y = swash(&conv(&y, "convnext.pointwise_conv1", (1, 1), (0, 0), 1)?)?;
    let x = x + conv(&y, "convnext.pointwise_conv2", (1, 1), (0, 0), 1)?;
    // Channel-major, frequency-minor as in zap_subsampling.py.
    let x = x.transpose_axes(&[0, 1, 3, 2])?.reshape(&[-1, 128 * 19])?;
    let x = linear(w, "encoder_embed.out", &x)? * 0.15f32 + w["lang_embed.weight"].try_index(0)?;
    let pad = (4 - x.shape()[0] % 4) % 4;
    if pad == 0 {
        return Ok(x);
    }
    let last = ops::broadcast_to(x.try_index(-1)?, &[pad, 256])?;
    ops::concatenate(&[x, last], 0)
}

/// Fourier transform of the triangular frequency bins at each relative lag.
/// Kept constant under autodiff. Rows give [real frequencies, imaginary frequencies].
fn angular_basis(t: i32) -> Array {
    const N: usize = 64;
    let low = 0.001_f64;
    let mut freq = [0.; N];
    for (i, f) in freq.iter_mut().enumerate().skip(1) {
        let exponent = low.ln() + ((1. + low).ln() - low.ln()) * i as f64 / (N - 1) as f64;
        *f = std::f64::consts::PI * (exponent.exp() - low);
    }
    let mut data = Vec::with_capacity((2 * t - 1) as usize * N * 2);
    for lag in (1 - t)..t {
        let x = f64::from(lag);
        let mut real = [1f32; N];
        let mut imag = [0f32; N];
        if lag != 0 {
            for (i, &center) in freq.iter().enumerate() {
                let left = i.max(1);
                let right = i.min(N - 2);
                let l = freq[left] - freq[left - 1];
                let r = freq[right + 1] - freq[right];
                let (s, c) = (center * x).sin_cos();
                let (sl, cl) = ((center + l) * x).sin_cos();
                let (sr, cr) = ((center - r) * x).sin_cos();
                let factor = 2. / (x * x * (l + r));
                real[i] = (((c - cr) / r + (c - cl) / l) * factor) as f32;
                imag[i] = (((s - sr) / r + (s - sl) / l) * factor) as f32;
            }
        }
        data.extend(real);
        data.extend(imag);
    }
    Array::from_slice(&data, &[2 * t - 1, 128])
}

pub struct Stack {
    pub number: usize,
    prefix: String,
    basis: Array,
    lags: Array,
    mask: Array,
    valid: Array,
    times: Array,
}

impl Stack {
    pub fn new(number: usize, length: i32) -> Self {
        let ds = DOWN[number];
        let t = ((length + 3) / 4 * 4) / ds;
        let valid: Vec<f32> = (0..t)
            .map(|i| if i * ds < length { 1. } else { 0. })
            .collect();
        let mask: Vec<f32> = valid.iter().map(|v| (v - 1.) * 1000.).collect();
        let times: Vec<f32> = (1..=t).map(|x| x as f32).collect();
        let lags: Vec<i32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| t - 1 - i + j))
            .collect();
        Self {
            number,
            prefix: format!("encoder.encoders.{number}"),
            basis: angular_basis(t),
            lags: Array::from_slice(&lags, &[1, t, t]),
            valid: Array::from_slice(&valid, &[t, 1]),
            mask: Array::from_slice(&mask, &[1, 1, t]),
            times: Array::from_slice(&times, &[t, 1]),
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        name.starts_with(&self.prefix)
    }

    fn mean(&self, w: &Weights, name: &str, x: &Array) -> Result<Array> {
        Ok(x.cumsum(0, false, true)? / &self.times * &w[&format!("{name}.weighted_mean.weights")])
    }

    fn norm(&self, w: &Weights, name: &str, x: &Array) -> Result<Array> {
        let frames = w[&format!("{name}.ballast_frames")].abs()? * 100.0f32;
        let start = w[&format!("{name}.ballast_rms")].square()? * &frames;
        let power = x.square()?.mean_axis(1, true)?.cumsum(0, false, true)? + start;
        let inv = ((frames + &self.times) / power).sqrt()?;
        Ok(x * (inv * &w[&format!("{name}.scale")] + &w[&format!("{name}.offset")]))
    }

    fn attention(&self, w: &Weights, name: &str, before: &Array, x: &Array) -> Result<Array> {
        let t = x.shape()[0];
        let heads = |a: &Array| a.reshape(&[t, 4, -1])?.transpose_axes(&[1, 0, 2]);
        let z = rms(w, &format!("{name}.in_norm"), before)?;
        let qkp =
            linear(w, &format!("{name}.qkp_in_proj"), &z)?.split_at_indices(&[192, 384], 1)?;
        let q = heads(&qkp[0])?;
        let k = heads(&qkp[1])? * 48f32.sqrt().recip();
        let p = heads(&qkp[2])?;
        let pos = w[&format!("{name}.rel_pos.weight")].matmul(self.basis.transpose()?)?;
        let pos = p.matmul(pos)?.take_along_axis(&self.lags, 2)?;
        let scores = q.matmul(k.transpose_axes(&[0, 2, 1])?)? + pos + &self.mask;
        let weights = ops::softmax_axis(scores, -1, true)?;
        let vg = linear(w, &format!("{name}.vg_in_proj"), x)?.split_at_indices(&[256, 512], 1)?;
        let v = &vg[0] * ops::sigmoid(&vg[1])?;
        let attended = weights
            .matmul(heads(&v)?)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[t, 256])?;
        let z = (attended + self.mean(w, name, &v)?) * ops::sigmoid(&vg[2])?;
        linear(w, &format!("{name}.out_proj"), &z)
    }

    fn conv(&self, w: &Weights, name: &str, x: &Array) -> Result<Array> {
        let (t, dim) = (x.shape()[0], x.shape()[1]);
        let xy = linear(w, &format!("{name}.in_proj"), &(x * 3f32))?.split_at_indices(&[dim], 1)?;
        let x = &xy[0] * &self.valid;
        let kernel = w[&format!("{name}.depthwise_conv.weight")].transpose_axes(&[0, 2, 1])?;
        let padded = ops::concatenate(&[Array::zeros::<f32>(&[30, dim])?, x.clone()], 0)?;
        let depth = ops::conv1d(padded.reshape(&[1, -1, dim])?, kernel, 1, 0, 1, dim)?
            .reshape(&[t, dim])?;
        let out = (depth + self.mean(w, name, &x)?) * ops::sigmoid(&xy[1])?;
        linear(w, &format!("{name}.out_proj"), &nn::silu(out)?)
    }

    pub fn forward(&self, w: &Weights, input: &Array) -> Result<Array> {
        let full = 256 * DOWN[self.number];
        let base = &self.prefix;
        let proj = &w[&format!("{base}.proj.weight")] * ((full as f32).sqrt().recip() / 0.3f32);
        let scales = &w[&format!("{base}.residual_scales")];
        let original = input.reshape(&[-1, full])?;
        let mut x = original.matmul(proj.transpose()?)?;
        let mut bypass = &x * scales.try_index(0)?;
        x *= &w[&format!("{base}.input_scale")];
        for i in 0..LAYERS[self.number] {
            let layer = format!("{base}.layers.{i}");
            let ff = |n: usize, v: &Array| {
                let key = format!("{layer}.feed_forward{n}");
                let h = linear(w, &format!("{key}.in_proj"), v)?;
                linear(w, &format!("{key}.out_proj"), &nn::silu(h)?)
            };
            let y = &x + ff(1, &x)?;
            let mut y = &y + self.attention(w, &format!("{layer}.self_attn"), &x, &y)?;
            if self.number != 2 {
                y = &y + self.conv(w, &format!("{layer}.conv_module"), &y)?;
                y = &y + ff(2, &y)?;
            }
            let z = &x + (y - &x) * 0.25f32;
            x = ops::clip(
                self.norm(w, &format!("{layer}.norm"), &z)?,
                (-5.0f32, 5.0f32),
            )?;
            bypass += &x * scales.try_index((i + 1) as i32)?;
        }
        (original + bypass.matmul(proj)?).reshape(&[-1, 256])
    }
}

fn rms(w: &Weights, name: &str, x: &Array) -> Result<Array> {
    let eps = &w[&format!("{name}.eps")];
    let denom = (x.square()?.mean_axis(-1, true)? + eps.square()?).sqrt()?;
    Ok(x * (&w[&format!("{name}.scale")] / denom))
}

pub fn output(w: &Weights, input: &Array, length: i32) -> Result<Array> {
    let x = input.reshape(&[-1, 512])?.try_index(..(length + 1) / 2)?;
    rms(w, "encoder.out_norm", &x)
}

/// The prediction history consists of a blank followed by the reference ids.
/// Five left padding vectors are truly zero, unlike the learned blank embedding.
pub fn decoder(w: &Weights, labels: &[i32]) -> Result<Array> {
    let n = labels.len() as i32 + 1;
    let ids: Vec<i32> = std::iter::once(0).chain(labels.iter().copied()).collect();
    let e = w["decoder.embedding.weight"].take_axis(Array::from_slice(&ids, &[n]), 0)?;
    let e = ops::concatenate(&[Array::zeros::<f32>(&[5, 512])?, e], 0)?.reshape(&[1, -1, 512])?;
    let k = w["decoder.conv.weight"].transpose_axes(&[0, 2, 1])?;
    let h = nn::relu(ops::conv1d(e, k, 1, 0, 1, 128)?)?;
    let k = w["decoder.conv2_dw.weight"].transpose_axes(&[0, 2, 1])?;
    let c = ops::conv1d(&h, k, 1, 0, 1, 512)?.reshape(&[n, 512])? + &w["decoder.conv2_dw.bias"];
    let vg = linear(w, "decoder.conv2_in", &c)?.split_at_indices(&[256], 1)?;
    let delta = linear(w, "decoder.conv2_out", &(&vg[0] * nn::silu(&vg[1])?))?;
    let h = h.reshape(&[-1, 512])?.try_index(3..)?;
    Ok(h + delta * &w["decoder.conv2_gate.g"] + w["lang_dec.weight"].try_index(0)?)
}
