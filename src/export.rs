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
pub fn read_state(path: &Path) -> Result<(Weights, HashMap<String, String>)> {
    with_device(Device::cpu(), || {
        let (weights, meta) = Array::load_safetensors_with_metadata(path)?;
        eval(weights.values())?;
        Ok((weights.into_iter().collect(), meta))
    })
}

pub fn read_weights(path: &Path) -> Result<Weights> {
    Ok(read_state(path)?.0)
}

pub fn save_new(w: &Weights, meta: &HashMap<String, String>, path: &Path) -> Result<()> {
    let file = File::create_new(path).context("cannot reserve new checkpoint")?;
    with_device(Device::cpu(), || {
        Array::save_safetensors(w, Some(meta), path)
    })?;
    file.sync_all()?;
    Ok(())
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
    save_new(w, &meta, path)?;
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

struct Layout {
    bytes: Vec<u8>,
    cursor: usize,
}
impl Layout {
    fn open() -> Result<Self> {
        let bytes = assets::inflated(Path::new(assets::TZF), assets::TZF_HASH, 64 << 20)?;
        Ok(Self { bytes, cursor: 0 })
    }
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
    fn aligned(&mut self, n: usize) -> Result<&mut [u8]> {
        self.cursor = self.cursor.next_multiple_of(4);
        self.bytes(n)
    }

    fn tensors(&mut self, w: Option<&Weights>, scope: Option<Scope>) -> Result<(usize, Scheme)> {
        ensure!(self.bytes(4)? == b"TZF7", "expected TZF7");
        let mut ko_shape = (None, None, None);
        for _ in 0..self.u32()? {
            let key = self.string()?;
            let value = self.u32()?;
            match key.as_str() {
                "shared" => ko_shape.0 = Some(value),
                "lang_size" => ko_shape.1 = Some(value),
                "n_langs" => ko_shape.2 = Some(value),
                _ => (),
            }
        }
        ensure!(
            ko_shape == (Some(VOCAB), Some(0), Some(1)),
            "expected one shared Korean vocabulary"
        );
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

    fn tensor(
        &mut self,
        w: Option<&Weights>,
        scope: Option<Scope>,
        scheme: &mut Scheme,
    ) -> Result<usize> {
        let name = self.string()?;
        let kind = self.u8()?;
        let rank = self.u8()?;
        let dims = (0..rank)
            .map(|_| self.u32().map(|x| x as i32))
            .collect::<Result<Vec<_>>>()?;
        let size = dims
            .iter()
            .try_fold(1usize, |size, &n| {
                size.checked_mul(usize::try_from(n).ok()?)
            })
            .context("invalid dimensions")?;
        ensure!(
            (1..=64 << 20).contains(&size) && kind <= 1,
            "invalid tensor"
        );
        let p = if let Some(weights) = w {
            let p = weights.get(&name).context("unknown TZF parameter")?;
            ensure!(
                p.shape() == dims || (p.shape().is_empty() && dims == [1]),
                "incorrect tensor layout {name}"
            );
            Some(p)
        } else {
            None
        };
        let selected = scope.is_some_and(|s| s.trains(&name));
        if kind == 0 {
            let dest = self.aligned(4 * size)?;
            if !selected {
                return Ok(0);
            }
            let param = p.context("missing weights")?.contiguous()?;
            let values = param.try_as_slice::<f32>()?;
            let scaled;
            let data = if name.starts_with("encoder.encoders.") && name.ends_with(".proj.weight") {
                let scale = ((dims[1] as f64).sqrt().recip() / 0.3) as f32;
                scaled = values.iter().map(|v| v * scale).collect::<Vec<_>>();
                scaled.as_slice()
            } else {
                values
            };
            return Ok(replace(dest, bytemuck::cast_slice(data))? as usize);
        }

        let quant = Quantizer {
            bits: self.u8()?,
            group: self.u32()?,
        };
        let scale_type = self.u8()?;
        ensure!(
            rank == 2 && scale_type == 1 && quant.valid(dims[1] as usize) && quant.valid(size),
            "invalid quantizer"
        );
        ensure!(scheme.insert(name, quant).is_none(), "duplicate quantizer");
        let codes = size * quant.bits / 8;
        let scales = 2 * size / quant.group;
        if !selected {
            self.aligned(codes)?;
            self.aligned(scales)?;
            return Ok(0);
        }
        let param = p.context("missing weights")?.contiguous()?;
        let (q, s) = quantize(param.try_as_slice::<f32>()?, quant.bits, quant.group)?;
        let changed = replace(self.aligned(codes)?, &q)?;
        let rescaled = replace(self.aligned(scales)?, &s)?;
        Ok((changed || rescaled) as usize)
    }
}

fn replace(dest: &mut [u8], data: &[u8]) -> Result<bool> {
    ensure!(dest.len() == data.len(), "packed size mismatch");
    if dest == data {
        return Ok(false);
    }
    dest.copy_from_slice(data);
    Ok(true)
}

/// Read the actual deployed table, including any user-added syllables.
pub fn deployed_pieces(bytes: Vec<u8>) -> Result<(Vec<u8>, Vec<String>)> {
    let mut layout = Layout { bytes, cursor: 0 };
    layout.tensors(None, None)?;
    let pieces = (0..VOCAB)
        .map(|_| layout.string())
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        layout.cursor == layout.bytes.len(),
        "unexpected trailing data"
    );
    Ok((layout.bytes, pieces))
}

pub fn quantizers(w: &Weights) -> Result<Scheme> {
    let (_, scheme) = Layout::open()?.tensors(Some(w), None)?;
    ensure!(scheme.len() == 166, "unexpected Korean quantization scheme");
    Ok(scheme)
}

impl Quantizer {
    fn valid(self, size: usize) -> bool {
        matches!(self.bits, 4 | 8)
            && self.group > 0
            && self.group.is_multiple_of(2)
            && size.is_multiple_of(self.group)
    }

    /// Share rounding and f16 scales between export and simulation. Scratch
    /// space is one group, independent of the size of the matrix.
    fn groups(self, values: &[f32], mut use_codes: impl FnMut(&[i8], f16)) -> Result<()> {
        ensure!(self.valid(values.len()), "invalid quantization group");
        let limit = if self.bits == 4 { 7.0 } else { 127.0 };
        let mut codes = vec![0i8; self.group];
        for chunk in values.chunks_exact(self.group) {
            let max = chunk.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let scale = if max > 0. { max / limit } else { 1. };
            let stored = f16::from_f32(scale);
            ensure!(
                stored.is_finite() && chunk.iter().all(|v| v.is_finite()),
                "non-finite quantization"
            );
            for (q, v) in codes.iter_mut().zip(chunk) {
                *q = (v / scale).round_ties_even().clamp(-limit, limit) as i8;
            }
            use_codes(&codes, stored);
        }
        Ok(())
    }

    /// The identity STE is supplied by the trainer. Avoid packing a deployment
    /// byte stream just to unpack it immediately into a detached MLX array.
    pub fn simulate(self, param: &Array) -> Result<Array> {
        let mut out = Vec::with_capacity(param.size());
        self.groups(param.contiguous()?.try_as_slice::<f32>()?, |q, s| {
            let scale = s.to_f32();
            out.extend(q.iter().map(|&v| f32::from(v) * scale));
        })?;
        Ok(Array::from_slice(&out, param.shape()))
    }
}

fn quantize(values: &[f32], bits: usize, group: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    Quantizer { bits, group }.groups(values, |q, s| {
        scales.extend(s.to_le_bytes());
        if bits == 4 {
            codes.extend(
                q.chunks_exact(2)
                    .map(|p| ((p[0] + 8) as u8) | (((p[1] + 8) as u8) << 4)),
            );
        } else {
            codes.extend_from_slice(bytemuck::cast_slice(q));
        }
    })?;
    Ok((codes, scales))
}
pub fn pack(w: &Weights, scope: Scope, tok: &crate::tokens::Korean) -> Result<(Vec<u8>, usize)> {
    let mut layout = Layout::open()?;
    let (changed, _) = layout.tensors(Some(w), Some(scope))?;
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
    let mut bytes = layout.bytes;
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
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn quantization_rejects_partial_final_groups(
            pairs in 1usize..64, n in 0usize..8, extra in 0usize..256,
        ) {
            let group = 2 * pairs;
            let len = group * n + 1 + extra % (group - 1);
            for bits in [4, 8] {
                prop_assert!(quantize(&vec![0.; len], bits, group).is_err());
            }
        }

        #[test]
        fn qat_matches_the_actual_deployment_bytes(
            x in prop::collection::vec(-1024f32..1024., 128),
            bits in prop::sample::select(vec![4usize,8]),
            group in prop::sample::select(vec![2usize,4,8,16,32,64,128])
        ) {
            let (packed, scales) = quantize(&x, bits, group).unwrap();
            let a = Array::from_slice(&x, &[1, 128]);
            let simulated = Quantizer { bits, group }.simulate(&a).unwrap();
            prop_assert_eq!(packed.len() * 8, x.len() * bits);
            prop_assert_eq!(scales.len() * group, x.len() * 2);
            for (i, &v) in simulated.as_slice::<f32>().iter().enumerate() {
                let j = i / group * 2;
                let scale = f16::from_le_bytes([scales[j], scales[j + 1]]).to_f32();
                let q = if bits == 4 {
                    ((packed[i / 2] >> ((i % 2) * 4)) & 15) as i8 - 8
                } else {
                    packed[i] as i8
                };
                prop_assert_eq!(v.to_bits(), (q as f32 * scale).to_bits());
                prop_assert!((v - x[i]).abs() <= scale * 0.501 + x[i].abs() * 0.0005);
            }
        }
    }

    #[test]
    fn incomplete_groups_are_never_truncated() {
        for (bits, group) in [(4, 0), (8, 3), (4, 8), (2, 4)] {
            assert!(quantize(&[0.; 4], bits, group).is_err());
        }
    }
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
