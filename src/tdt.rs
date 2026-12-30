// SPDX-License-Identifier: Apache-2.0
// Modified for tinyasr-mac. Adapted TinyASR TDT loss to a Rust forward-backward pass over log probabilities.
// See NOTICE for upstream source and original copyright notices.
//! Exact unpruned token-and-duration transducer objective for the Korean pack.
//! Each cell stores only log P(blank), log P(next label), and log P(d=0..4).
//! The softmax normalization over *all* 3104 tokens is handled by the joiner.
//! See TelegramMessenger/TinyASR train/support/tdt/tdt_loss.py (Apache-2.0).
use anyhow::{Context, Result, ensure};

pub const SIGMA: f32 = 0.05;
pub type Cell = [f32; 7];

pub struct Alignment {
    pub nll: f64,
    /// Derivative w.r.t. the seven log probabilities, before backprop through log-softmax.
    pub grad: Vec<Cell>,
}

fn logadd(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return a.max(b);
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

/// State (t,u) is flattened in row-major order. The sole sink follows the last
/// cell. A final blank can skip several frames but must land exactly at T.
pub fn align(
    cells: &[Cell],
    frames: usize,
    labels: usize,
    sigma: f32,
    backward: bool,
) -> Result<Alignment> {
    let cols = labels.checked_add(1).context("label count overflow")?;
    let end = cells.len();
    ensure!(
        frames > 0 && frames.checked_mul(cols) == Some(end),
        "invalid TDT grid"
    );
    ensure!(
        sigma.is_finite() && cells.iter().flatten().all(|v| v.is_finite()),
        "non-finite TDT input"
    );
    let edges = |i: usize, visit: &mut dyn FnMut(usize, usize, usize, f64)| {
        let left = frames - i / cols;
        let last = (i + 1).is_multiple_of(cols);
        let p = cells[i];
        for d in 0..=4.min(left) {
            let duration = f64::from(p[2 + d]);
            if d > 0 && (d < left || last) {
                let next = if d == left { end } else { i + d * cols };
                visit(next, 0, d, f64::from(p[0] - sigma) + duration);
            }
            // A zero-duration emission moves one column to the right, so a
            // simple left-to-right pass accounts for all such emissions.
            if !last && d < left {
                visit(i + d * cols + 1, 1, d, f64::from(p[1] - sigma) + duration);
            }
        }
    };
    let mut alpha = vec![f64::NEG_INFINITY; end + 1];
    alpha[0] = 0.;
    for i in 0..end {
        let a = alpha[i];
        edges(i, &mut |j, _, _, w| alpha[j] = logadd(alpha[j], a + w));
    }
    let total = alpha[end];
    ensure!(total.is_finite(), "no complete TDT alignment");
    if !backward {
        return Ok(Alignment {
            nll: -total,
            grad: Vec::new(),
        });
    }
    let mut beta = vec![f64::NEG_INFINITY; end + 1];
    beta[end] = 0.;
    let mut grad = vec![[0.; 7]; end];
    for i in (0..end).rev() {
        let mut b = f64::NEG_INFINITY;
        let mut counts = [0f64; 7];
        edges(i, &mut |j, sym, d, w| {
            let tail = w + beta[j];
            b = logadd(b, tail);
            let prob = (alpha[i] + tail - total).exp();
            counts[sym] -= prob;
            counts[d + 2] -= prob;
        });
        grad[i] = counts.map(|v| v as f32);
        beta[i] = b;
    }
    ensure!(
        (beta[0] - total).abs() < 1e-7 * (1. + total.abs()),
        "forward/backward mismatch"
    );
    Ok(Alignment { nll: -total, grad })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // Independent oracle: enumerate complete paths in (time,label) coordinates.
    // No logadd, flattened successor formula or backward recurrence is shared.
    fn enumerate(grid: &[Cell], frames: usize, cols: usize) -> (f64, Vec<[f64; 7]>) {
        struct Paths<'a> {
            grid: &'a [Cell],
            frames: usize,
            cols: usize,
            sum: f64,
            counts: Vec<[f64; 7]>,
            path: Vec<(usize, usize, usize)>,
        }
        impl Paths<'_> {
            fn walk(&mut self, time: usize, label: usize, p: f64) {
                if time == self.frames {
                    if label + 1 == self.cols {
                        self.sum += p;
                        for &(i, token, duration) in &self.path {
                            self.counts[i][token] += p;
                            self.counts[i][duration + 2] += p;
                        }
                    }
                    return;
                }
                let i = time * self.cols + label;
                let cell = self.grid[i];
                for token in 0..=1 {
                    for duration in 0..=4 {
                        if token + duration == 0
                            || label + token >= self.cols
                            || time + duration > self.frames
                            || (token == 1 && time + duration == self.frames)
                        {
                            continue;
                        }
                        let weight =
                            (f64::from(cell[token] - SIGMA) + f64::from(cell[duration + 2])).exp();
                        self.path.push((i, token, duration));
                        self.walk(time + duration, label + token, p * weight);
                        self.path.pop();
                    }
                }
            }
        }
        let mut paths = Paths {
            grid,
            frames,
            cols,
            sum: 0.,
            counts: vec![[0.; 7]; grid.len()],
            path: Vec::new(),
        };
        paths.walk(0, 0, 1.);
        (
            -paths.sum.ln(),
            paths
                .counts
                .into_iter()
                .map(|row| row.map(|v| -v / paths.sum))
                .collect(),
        )
    }

    proptest! {
        #[test]
        fn all_small_path_weights_and_edge_posteriors(
            (t,u,cells) in (1usize..=5,0usize..=3).prop_flat_map(|(t,u)|
                (Just(t),Just(u),prop::collection::vec(prop::array::uniform7(-12f32..0.),t*(u+1))))
        ) {
            let (nll, counts) = enumerate(&cells, t, u + 1);
            let scored = align(&cells, t, u, SIGMA, false).unwrap();
            let full = align(&cells, t, u, SIGMA, true).unwrap();
            prop_assert_eq!(scored.nll, full.nll);
            prop_assert!(scored.grad.is_empty());
            prop_assert!((nll - full.nll).abs() < 1e-10);
            for (got, want) in full.grad.iter().flatten().zip(counts.iter().flatten()) {
                prop_assert!((f64::from(*got) - want).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn terminating_blank_and_same_frame_labels() {
        let a = align(&[[0.; 7]; 3], 1, 2, SIGMA, true).unwrap();
        assert!((a.nll - 3. * f64::from(SIGMA)).abs() < 1e-7);
        assert_eq!(a.grad[0], [0., -1., -1., 0., 0., 0., 0.]);
        assert_eq!(a.grad[2], [-1., 0., 0., -1., 0., 0., 0.]);
        // No label. The four-frame input has 8 compositions of positive durations.
        let a = align(&[[0.; 7]; 4], 4, 0, 0., true).unwrap();
        assert!((a.nll + 8f64.ln()).abs() < 1e-10);
        assert_eq!(a.grad[0][6], -0.125);
    }

    #[test]
    fn posterior_matches_central_differences_every_edge() {
        let mut grid: Vec<Cell> = (0..24)
            .map(|i| std::array::from_fn(|j| -0.4 - ((17 * i + 23 * j) % 31) as f32 * 0.08))
            .collect();
        let f = |g: &[Cell]| align(g, 6, 3, SIGMA, true).unwrap();
        let a = f(&grid);
        let score = align(&grid, 6, 3, SIGMA, false).unwrap();
        assert_eq!(a.nll, score.nll);
        assert!(score.grad.is_empty());
        let mut emitted = 0f32;
        for (i, row) in a.grad.iter().enumerate() {
            emitted -= row[1];
            assert!((row[0] + row[1] - row[2..].iter().sum::<f32>()).abs() < 2e-6);
            for (j, &g) in row.iter().enumerate() {
                let p = grid[i][j];
                let h = 1. / 1024.;
                grid[i][j] = p + h;
                let plus = f(&grid).nll;
                grid[i][j] = p - h;
                let minus = f(&grid).nll;
                grid[i][j] = p;
                assert!(((plus - minus) / f64::from(2. * h) - f64::from(g)).abs() < 1e-4);
            }
        }
        assert!((emitted - 3.).abs() < 1e-5);
    }

    #[test]
    fn fails_closed_on_bad_grids() {
        assert!(align(&[], 0, 0, SIGMA, true).is_err());
        assert!(align(&[[0.; 7]], 1, 1, SIGMA, true).is_err());
        assert!(align(&[[f32::NAN; 7]], 1, 0, SIGMA, false).is_err());
    }
}
