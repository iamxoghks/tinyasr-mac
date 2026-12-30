// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted TinyASR TZF7 export to a Rust template-based writer for Korean packs.
// See NOTICE for upstream source and original copyright notices.
//! Emit the ko pack using the pinned TZF7 header, tensor layout and vocabulary.
//! Quantization matches train/export_tzf_zapformer.py (round to nearest even,
//! signed INT8 or two offset INT4 codes, then little-endian fp16 scales).
use crate::{assets, learn::Scope, model::Weights, tokens::VOCAB};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use half::f16;
use mlx_rs::{Array, Device, transforms::eval, with_device};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Write,
    path::Path,
};

/// MLX's safetensors Load primitive only implements CPU evaluation. Use the
/// CPU stream for file I/O even when the surrounding graph targets Metal.
pub fn read_weights(path: &Path) -> Result<Weights> {
    with_device(Device::cpu(), || {
        let weights: Weights = Array::load_safetensors(path)?.into_iter().collect();
        eval(weights.values())?;
        Ok(weights)
    })
}

pub fn load() -> Result<Weights> {
    let path = assets::verified_ko("model.safetensors", assets::BASE)?;
    let weights = read_weights(&path)?;
    ensure!(
        weights.len() == 574
            && weights["joiner.output_linear.weight"].shape() == [VOCAB as i32, 512],
        "unexpected checkpoint layout"
    );
    Ok(weights)
}

pub fn save_checkpoint(w: &Weights, path: &Path, extra: &str) -> Result<()> {
    ensure!(!path.exists(), "checkpoint already exists");
    let meta: HashMap<String, String> = [
        ("format", "pt"),
        ("precision", "float32"),
        ("weight_origin", "fine-tuned"),
        ("base_sha256", assets::BASE),
        ("ko_reserved_from_23", extra),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    with_device(Device::cpu(), || {
        Array::save_safetensors(w, Some(&meta), path)
    })?;
    File::open(path)?.sync_all()?;
    let read = read_weights(path)?;
    ensure!(read.len() == w.len(), "incomplete checkpoint");
    for (key, param) in w {
        let saved = read.get(key).context("missing tensor after save")?;
        ensure!(
            saved.shape() == param.shape(),
            "invalid reloaded tensor {key}"
        );
        let original = param.contiguous()?;
        let a = saved.try_as_slice::<f32>()?;
        let b = original.try_as_slice::<f32>()?;
        ensure!(
            a == b && a.iter().all(|v| v.is_finite()),
            "failed checkpoint round trip {key}"
        );
    }
    Ok(())
}

/// Derive the simulation directly from the pinned TZF table, including the
/// nonuniform group widths. A missing entry means an unquantized tensor.
#[derive(Copy, Clone)]
pub struct Quantizer {
    pub bits: usize,
    pub group: usize,
}

type Scheme = BTreeMap<String, Quantizer>;

struct Layout<'a> {
    bytes: &'a mut [u8],
    cursor: usize,
}
impl Layout<'_> {
    fn bytes(&mut self, n: usize) -> Result<&mut [u8]> {
        let i = self.cursor;
        self.cursor = i.checked_add(n).context("TZF offset overflow")?;
        self.bytes.get_mut(i..self.cursor).context("truncated TZF")
    }
    fn u8(&mut self) -> Result<usize> {
        Ok(self.bytes(1)?[0] as usize)
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into()?) as usize)
    }
    fn string(&mut self) -> Result<String> {
        let n = u16::from_le_bytes(self.bytes(2)?.try_into()?);
        Ok(std::str::from_utf8(self.bytes(n as usize)?)?.to_owned())
    }
    fn align(&mut self) {
        self.cursor = self.cursor.next_multiple_of(4);
    }

    fn tensors(&mut self, w: &Weights, scope: Option<Scope>) -> Result<(usize, Scheme)> {
        ensure!(self.bytes(4)? == b"TZF7", "expected TZF7");
        for _ in 0..self.u32()? {
            self.string()?;
            self.u32()?;
        }
        for _ in 0..self.u32()? {
            self.string()?;
            self.string()?;
        }
        let count = self.u32()?;
        ensure!(count == 570, "unexpected TZF tensor count");
        let mut changed = 0;
        let mut scheme = Scheme::new();
        for _ in 0..count {
            changed += self.tensor(w, scope, &mut scheme)?;
        }
        ensure!(self.u32()? == VOCAB, "invalid TZF vocabulary");
        Ok((changed, scheme))
    }

    fn tensor(&mut self, w: &Weights, scope: Option<Scope>, scheme: &mut Scheme) -> Result<usize> {
        let name = self.string()?;
        let kind = self.u8()?;
        let rank = self.u8()?;
        let dims = (0..rank)
            .map(|_| self.u32().map(|x| x as i32))
            .collect::<Result<Vec<_>>>()?;
        let p = w.get(&name).context("unknown TZF parameter")?;
        let matches = p.shape() == dims || (p.shape().is_empty() && dims == [1]);
        ensure!(matches && kind <= 1, "incorrect tensor layout {name}");
        let size = p.size();
        let selected = scope.is_some_and(|s| s.trains(&name));
        let mut changes = 0;
        if kind == 0 {
            self.align();
            let buf = self.bytes(size * 4)?;
            if selected {
                let scale =
                    if name.starts_with("encoder.encoders.") && name.ends_with(".proj.weight") {
                        ((dims[1] as f64).sqrt().recip() / 0.3) as f32
                    } else {
                        1.0
                    };
                let param = p.contiguous()?;
                for (&v, dest) in param
                    .try_as_slice::<f32>()?
                    .iter()
                    .zip(buf.chunks_exact_mut(4))
                {
                    let b = (v * scale).to_le_bytes();
                    changes += usize::from(dest != b);
                    dest.copy_from_slice(&b);
                }
            }
        } else {
            let (bits, group, scale_type) = (self.u8()?, self.u32()?, self.u8()?);
            ensure!(
                matches!(bits, 4 | 8)
                    && group > 0
                    && group.is_multiple_of(2)
                    && rank == 2
                    && (dims[1] as usize).is_multiple_of(group)
                    && size.is_multiple_of(group)
                    && scale_type == 1,
                "invalid quantizer"
            );
            ensure!(
                scheme.insert(name, Quantizer { bits, group }).is_none(),
                "duplicate quantizer"
            );
            self.align();
            let n = size * bits / 8;
            if !selected {
                self.bytes(n)?;
                self.align();
                self.bytes(2 * size / group)?;
            } else {
                let param = p.contiguous()?;
                let (q, s) = quantize(param.try_as_slice::<f32>()?, bits, group)?;
                ensure!(
                    q.len() == n && s.len() == 2 * size / group,
                    "packed size mismatch"
                );
                for bytes in [&q, &s] {
                    self.align();
                    let dest = self.bytes(bytes.len())?;
                    changes += usize::from(dest != bytes.as_slice());
                    dest.copy_from_slice(bytes);
                }
            }
        }
        Ok(usize::from(changes > 0))
    }
}

pub fn quantizers(w: &Weights) -> Result<Scheme> {
    let mut bytes = assets::inflated(Path::new(assets::TZF), assets::TZF_HASH, 64 << 20)?;
    let mut layout = Layout {
        bytes: &mut bytes,
        cursor: 0,
    };
    let (_, scheme) = layout.tensors(w, None)?;
    ensure!(scheme.len() == 166, "unexpected Korean quantization scheme");
    Ok(scheme)
}

impl Quantizer {
    /// Reuse the exact exporter for rounding, clipping and f16 scale storage.
    /// Evaluation here is detached: the trainer explicitly supplies the STE.
    pub fn simulate(self, param: &Array) -> Result<Array> {
        let packed = param.contiguous()?;
        let values = packed.try_as_slice::<f32>()?;
        ensure!(
            matches!(self.bits, 4 | 8)
                && self.group > 0
                && self.group.is_multiple_of(2)
                && values.len().is_multiple_of(self.group),
            "invalid simulated quantization group"
        );
        let (codes, scales) = quantize(values, self.bits, self.group)?;
        let mut out = Vec::with_capacity(values.len());
        let stride = self.group * self.bits / 8;
        for (q, s) in codes.chunks_exact(stride).zip(scales.chunks_exact(2)) {
            let scale = f16::from_le_bytes([s[0], s[1]]).to_f32();
            if self.bits == 4 {
                for &v in q {
                    out.push((f32::from(v & 15) - 8.) * scale);
                    out.push((f32::from(v >> 4) - 8.) * scale);
                }
            } else {
                out.extend(q.iter().map(|&v| (v as i8) as f32 * scale));
            }
        }
        ensure!(out.len() == values.len(), "incomplete simulated weights");
        Ok(Array::from_slice(&out, param.shape()))
    }
}

fn quantize(values: &[f32], bits: usize, group: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut codes = Vec::with_capacity(values.len() * bits / 8);
    let mut scales = Vec::with_capacity(values.len() / group * 2);
    let limit = if bits == 4 { 7.0 } else { 127.0 };
    for chunk in values.chunks_exact(group) {
        let max = chunk.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let scale = if max > 0. { max / limit } else { 1. };
        let stored = f16::from_f32(scale);
        ensure!(
            stored.is_finite() && chunk.iter().all(|v| v.is_finite()),
            "non-finite quantization"
        );
        scales.extend(stored.to_le_bytes());
        let code = |v: f32| (v / scale).round_ties_even().clamp(-limit, limit) as i8;
        if bits == 4 {
            for pair in chunk.chunks_exact(2) {
                codes.push((code(pair[0]) + 8) as u8 | (((code(pair[1]) + 8) as u8) << 4));
            }
        } else {
            codes.extend(chunk.iter().map(|&v| code(v) as u8));
        }
    }
    Ok((codes, scales))
}

pub fn pack(w: &Weights, scope: Scope, tok: &crate::tokens::Korean) -> Result<(Vec<u8>, usize)> {
    let mut bytes = assets::inflated(Path::new(assets::TZF), assets::TZF_HASH, 64 << 20)?;
    let mut layout = Layout {
        bytes: &mut bytes,
        cursor: 0,
    };
    let (changed, _) = layout.tensors(w, Some(scope))?;
    let start = layout.cursor;
    for (i, piece) in tok.pieces.iter().enumerate() {
        let original = layout.string()?;
        if (crate::tokens::FIRST_RESERVED..crate::tokens::FIRST_RESERVED + tok.extra.len())
            .contains(&i)
        {
            ensure!(
                original == format!("<reserved{i}>"),
                "expected an unused token row"
            );
        } else {
            ensure!(&original == piece, "unexpected token change at {i}");
        }
    }
    ensure!(
        layout.cursor == layout.bytes.len(),
        "unexpected trailing bytes"
    );
    if !tok.extra.is_empty() {
        bytes.truncate(start);
        for piece in &tok.pieces {
            bytes.extend(u16::try_from(piece.len())?.to_le_bytes());
            bytes.extend(piece.as_bytes());
        }
    }
    Ok((bytes, changed))
}

pub fn write_gzip(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut out = GzEncoder::new(File::create_new(path)?, Compression::fast());
    out.write_all(bytes)?;
    out.finish()?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simulated_values_use_signed_codes_group_boundaries_and_stored_scales() -> Result<()> {
        let p = Array::from_slice(&[-7., 7., 0.5, 1.5, -14., 14., 3., 1.], &[2, 4]);
        let q4 = Quantizer { bits: 4, group: 4 }.simulate(&p)?;
        assert_eq!(
            q4.try_as_slice::<f32>()?,
            &[-7., 7., 0., 2., -14., 14., 4., 0.]
        );
        let p = Array::from_slice(&[1., -1., 0., 0.], &[2, 2]);
        let q8 = Quantizer { bits: 8, group: 2 }.simulate(&p)?;
        let hi = f16::from_f32(1. / 127.).to_f32() * 127.;
        assert_eq!(q8.try_as_slice::<f32>()?, &[hi, -hi, 0., 0.]);
        Ok(())
    }
    #[test]
    fn packed_order_scaling_ties_and_all_zero() {
        let (q, s) = quantize(&[-7., 7., 0.5, 1.5, 0., 0., 0., 0.], 4, 4).unwrap();
        assert_eq!(q, [0xf1, 0xa8, 0x88, 0x88]);
        assert_eq!(s, [0, 60, 0, 60]);
        let (q, _) = quantize(&[-254., 254., -3., 1.], 8, 4).unwrap();
        assert_eq!(q, [129, 127, 254, 0]);
        assert!(quantize(&[f32::INFINITY, 1.], 8, 2).is_err());
    }
}
