//! Sparse exact excerpt fingerprints anchored to signal peaks, not a grid
//! relative to the WAV header. This tolerates an arbitrary cut offset. It is
//! intentionally not a perceptual matcher for gain changes or re-encoding.
use super::{RATE, sha256};
use std::collections::{HashMap, HashSet};

const HALF: usize = RATE / 10;
const RADIUS: usize = HALF / 2;

fn excerpts(pcm: &[f32]) -> impl Iterator<Item = String> + '_ {
    let slope = |i: usize| (pcm[i] - pcm[i - 1]).abs();
    let end = pcm.len().saturating_sub(HALF) + 1;
    (HALF..end).step_by(RADIUS).filter_map(move |a| {
        // Only one maximum per bin can beat every sample within RADIUS
        // on both sides. Prefer the earliest on ties, including across bins.
        let mut peak = a;
        for i in a + 1..end.min(a + RADIUS) {
            if slope(i) > slope(peak) {
                peak = i
            }
        }
        let level = slope(peak);
        if level <= 1e-5
            || (peak - RADIUS..peak).any(|i| slope(i) >= level)
            || (peak + 1..=peak + RADIUS).any(|i| slope(i) > level)
        {
            return None;
        }
        let excerpt = &pcm[peak - HALF..peak + HALF];
        // Identical low-level dither/padding is common at file boundaries.
        // Require RMS >= -60 dBFS over the excerpt, in addition to activity.
        if excerpt.iter().map(|v| v * v).sum::<f32>() < excerpt.len() as f32 * 1e-6 {
            return None;
        }
        if !excerpt.chunks_exact(HALF / 2).all(|part| {
            part.windows(2)
                .filter(|w| (w[0] - w[1]).abs() > 1e-5)
                .take(16)
                .count()
                == 16
        }) {
            return None;
        }
        Some(format!(
            "excerpt1:{}",
            sha256(bytemuck::cast_slice(excerpt))
        ))
    })
}

#[derive(Default)]
pub(super) struct Index {
    excerpts: HashMap<String, usize>,
    intervals: HashMap<String, Vec<(u64, u64, usize)>>,
    pairs: HashSet<(usize, usize)>,
}

impl Index {
    pub fn add(&mut self, line: usize, recording: &str, offset: u32, pcm: &[f32]) {
        let a = u64::from(offset);
        self.intervals
            .entry(recording.into())
            .or_default()
            .push((a, a + pcm.len() as u64, line));
        for hash in excerpts(pcm) {
            let first = *self.excerpts.entry(hash).or_insert(line);
            if first != line {
                self.pairs.insert((first, line));
            }
        }
    }

    pub fn finish(mut self, aliases: &mut Vec<String>) -> Vec<(usize, usize)> {
        for spans in self.intervals.values_mut() {
            spans.sort_unstable();
            // One witness per overlapping interval, including nested spans.
            let mut active = (0, 0);
            for &(a, b, line) in spans.iter() {
                if a < active.0 {
                    self.pairs.insert((line.min(active.1), line.max(active.1)));
                }
                if b > active.0 {
                    active = (b, line)
                }
            }
        }
        let mut hashes = self.excerpts.into_keys().collect::<Vec<_>>();
        hashes.sort_unstable();
        aliases.extend(hashes);
        let mut pairs = self.pairs.into_iter().collect::<Vec<_>>();
        pairs.sort_unstable();
        pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn samples(n: usize) -> Vec<f32> {
        let mut rng = fastrand::Rng::with_seed(7);
        (0..n).map(|_| rng.f32() * 0.2 - 0.1).collect()
    }
    proptest! {
        #[test]
        fn shifted_excerpts_survive_unaligned_cuts(shift in 1usize..RATE/2){
            let x=samples(RATE*2);
            let a=excerpts(&x[..RATE]).collect::<HashSet<_>>();
            prop_assert!(excerpts(&x[shift..shift+RATE]).any(|p|a.contains(&p)));
        }
    }
    #[test]
    fn ignores_silence_and_matches_only_shared_signal() {
        let x = samples(RATE * 2);
        let a = excerpts(&x[..RATE]).collect::<HashSet<_>>();
        assert!(!excerpts(&x[RATE..]).any(|key| a.contains(&key)));
        let quiet = x.iter().map(|v| v * 0.001).collect::<Vec<_>>();
        assert_eq!(excerpts(&quiet).count(), 0);
        let mut flat = vec![0.; RATE];
        flat[RATE / 2] = 0.4;
        assert_eq!(excerpts(&flat).count(), 0);
    }
    #[test]
    fn touches_are_allowed_and_nested_intervals_detected() {
        let mut idx = Index::default();
        for (i, a, b) in [
            (1, 1000, 4000),
            (2, 0, 1000),
            (3, 1100, 1200),
            (4, 1400, 1600),
        ] {
            idx.add(i, "source", a, &vec![0.; (b - a) as usize]);
        }
        assert_eq!(idx.finish(&mut Vec::new()), [(1, 3), (1, 4)]);
    }
}
