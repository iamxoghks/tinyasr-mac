//! A conservative *proposal*. A temporal intersection is not permission to
//! replace a sentence. Uncertain cases stay in the review file only.
use super::{Span, cut_id};
use crate::data::{MAX_SECONDS, RATE, normalized};
use serde::Serialize;

pub(super) struct Recovery<'a> {
    original: &'a [Span],
    group: &'a str,
    edited: Vec<Span>,
    touched: Vec<bool>,
    inserted: Vec<(String, Span)>,
    pub changes: usize,
}

#[derive(Serialize)]
pub(super) struct Decision {
    action: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proposed_cut: Option<ProposedCut>,
    boundary_ids: Vec<String>,
    added_chars: usize,
}

#[derive(Serialize)]
struct ProposedCut {
    start: f64,
    duration: f64,
    text: String,
    reviewed: bool,
}

fn proposed(start: usize, end: usize, text: &str) -> ProposedCut {
    ProposedCut {
        start: start as f64 / RATE as f64,
        duration: (end - start) as f64 / RATE as f64,
        text: text.to_owned(),
        reviewed: false,
    }
}

fn review(action: &'static str) -> Decision {
    Decision {
        action,
        target_id: None,
        proposed_cut: None,
        boundary_ids: Vec::new(),
        added_chars: 0,
    }
}

fn repeats(left: &str, right: &str) -> bool {
    let left = left.chars().collect::<Vec<_>>();
    let right = right.chars().collect::<Vec<_>>();
    (3..=left.len().min(right.len())).any(|n| left[left.len() - n..] == right[..n])
}

// Match the end of one hypothesis and the start of the next in the
// independent decode. Trust only unambiguous anchors, keeping spaces in
// the intervening text. Never copy the matched words into the new cut.
fn bridge(left: &str, right: &str, text: &str, norm: &str) -> Option<(String, usize, usize)> {
    let anchor = |word: &str, suffix: bool| {
        let chars = word.chars().collect::<Vec<_>>();
        (6..=chars.len()).rev().find_map(|n| {
            let part = if suffix {
                &chars[chars.len() - n..]
            } else {
                &chars[..n]
            };
            let part = part.iter().collect::<String>();
            let pos = norm.find(&part)?;
            (norm.rfind(&part) == Some(pos)).then_some(if suffix { pos + part.len() } else { pos })
        })
    };
    let a = anchor(left, true)?;
    let b = anchor(right, false)?;
    let added = norm.get(a..b)?;
    if added.chars().count() < 2 || left.ends_with(added) || right.starts_with(added) {
        return None;
    }
    let first = norm[..a].chars().count();
    let last = first + added.chars().count() - 1;
    let offsets = text
        .char_indices()
        .filter(|(_, c)| c.is_alphanumeric())
        .collect::<Vec<_>>();
    let (i, _) = *offsets.get(first)?;
    let (j, c) = *offsets.get(last)?;
    let proposed = text.get(i..j + c.len_utf8())?;
    (normalized(proposed) == added).then(|| (proposed.to_owned(), first, last))
}

impl<'a> Recovery<'a> {
    pub fn new(original: &'a [Span], group: &'a str) -> Self {
        Self {
            original,
            group,
            edited: original.to_vec(),
            touched: vec![false; original.len()],
            inserted: Vec::new(),
            changes: 0,
        }
    }

    fn id(&self, i: usize) -> String {
        cut_id(self.group, i, &self.original[i])
    }

    pub fn rows(&self) -> anyhow::Result<Vec<(String, &Span)>> {
        // A bad proposal must never delete any of the original words.
        for (old, new) in self.original.iter().zip(&self.edited) {
            anyhow::ensure!(
                old.text == new.text || normalized(&new.text).contains(&normalized(&old.text)),
                "recovery would remove original text"
            );
        }
        let mut all = self
            .edited
            .iter()
            .enumerate()
            .map(|(i, c)| (self.id(i), c))
            .chain(self.inserted.iter().map(|(id, c)| (id.clone(), c)))
            .collect::<Vec<_>>();
        all.sort_by_key(|(_, c)| c.start);
        Ok(all)
    }

    fn insert(&mut self, start: usize, end: usize, text: &str, action: &'static str) -> Decision {
        let id = format!("{}-insert-{:05}", self.group, self.inserted.len() + 1);
        self.inserted.push((
            id.clone(),
            Span {
                start,
                end,
                text: text.into(),
                retry: false,
            },
        ));
        self.changes += 1;
        Decision {
            action,
            target_id: Some(id),
            proposed_cut: Some(proposed(start, end, text)),
            boundary_ids: Vec::new(),
            added_chars: normalized(text).chars().count(),
        }
    }

    // Called once per disjoint VAD window, in increasing time order. Only
    // extend a unique complete prefix/suffix, or fill a wholly empty window.
    pub fn propose(
        &mut self,
        a: usize,
        b: usize,
        text: &str,
        range: std::ops::Range<usize>,
        times: &[(usize, usize)],
    ) -> Decision {
        let norm = normalized(text);
        let n = norm.chars().count();
        let clips = self.original;
        let local = range
            .clone()
            .map(|i| normalized(&clips[i].text))
            .collect::<Vec<_>>();
        if !norm.is_empty() && (norm == local.concat() || local.contains(&norm)) {
            return review("unchanged");
        }
        if n < 4
            || text.len() > 4096
            || !(RATE / 4..=MAX_SECONDS * RATE).contains(&(b - a))
            || self.touched[range.clone()].iter().any(|&x| x)
        {
            return review("inspect");
        }
        let mut gaps = local.windows(2).enumerate().filter_map(|(j, pair)| {
            let k = range.start + j;
            let (start, end) = (clips[k].end, clips[k + 1].start);
            let gap = end.checked_sub(start)?;
            if gap < RATE / 4 {
                return None;
            }
            let (phrase, first, last) = bridge(&pair[0], &pair[1], text, &norm)?;
            // The original adjacent cuts include padding. A missing word may
            // cross into that padding. Redistribute it at word midpoints only
            // if both text anchors touch distinct, correctly ordered words.
            let (mut lo, mut hi) = (start, end);
            if times.len() == n && first > 0 && last + 1 < n {
                let (prev, from, to, next) = (
                    times[first - 1].1,
                    times[first].0,
                    times[last].1,
                    times[last + 1].0,
                );
                if prev <= from && from < to && to <= next && from < end && to > start {
                    lo = lo.min(prev + (from - prev) / 2);
                    hi = hi.max(to + (next - to) / 2);
                }
            }
            if lo < clips[k].start + RATE / 4
                || hi + RATE / 4 > clips[k + 1].end
                || hi - lo > MAX_SECONDS * RATE
            {
                return None;
            }
            (normalized(&phrase).chars().count() * RATE <= 12 * gap).then_some((k, lo, hi, phrase))
        });
        if let Some((k, start, end, phrase)) = gaps.next() {
            if gaps.next().is_some() {
                return review("inspect");
            }
            let mut decision = self.insert(start, end, &phrase, "bridge");
            if start < clips[k].end {
                self.edited[k].end = start;
                self.touched[k] = true;
                decision.boundary_ids.push(self.id(k));
            }
            if end > clips[k + 1].start {
                self.edited[k + 1].start = end;
                self.touched[k + 1] = true;
                decision.boundary_ids.push(self.id(k + 1));
            }
            return decision;
        }
        let mut matches = range.clone().zip(&local).filter(|(i, s)| {
            let c = &clips[*i];
            s.chars().count() >= 4
                && (norm.starts_with(*s) || norm.ends_with(*s))
                && norm.find(*s) == norm.rfind(*s)
                && 2 * (b.min(c.end) - a.max(c.start)) >= c.end - c.start
        });
        let matched = matches.next();
        if matches.next().is_some() || (matched.is_none() && !range.is_empty()) {
            return review("inspect");
        }
        let (lo, hi) = matched.map_or((range.start, range.end), |(i, _)| (i, i + 1));
        let before = lo.checked_sub(1);
        let after = (hi < clips.len()).then_some(hi);
        if before.is_some_and(|i| repeats(&normalized(&self.edited[i].text), &norm))
            || after.is_some_and(|i| repeats(&norm, &normalized(&self.edited[i].text)))
            || self
                .inserted
                .last()
                .is_some_and(|(_, p)| p.end == a && repeats(&normalized(&p.text), &norm))
        {
            return review("inspect");
        }
        let Some((i, s)) = matched else {
            return self.insert(a, b, text, "insert");
        };
        let added = n - s.chars().count();
        let c = &clips[i];
        let start = a.min(c.start);
        let end = b.max(c.end);
        if added < 2
            || end - start > MAX_SECONDS * RATE
            || (range.len() > 1 && !c.retry)
            || (norm.ends_with(s) && a >= c.start)
            || (norm.starts_with(s) && b <= c.end)
        {
            return review("inspect");
        }
        // Preserve neighbors verbatim. A boundary adjustment must leave a
        // complete, usable neighboring cut and cannot absorb a third cut.
        let left = before.filter(|&j| clips[j].end > start);
        let right = after.filter(|&j| clips[j].start < end);
        if left.is_some_and(|j| clips[j].start + RATE / 4 > start || !norm.ends_with(s))
            || right.is_some_and(|j| end + RATE / 4 > clips[j].end || !norm.starts_with(s))
        {
            return review("inspect");
        }
        let mut boundary_ids = Vec::new();
        if let Some(j) = left {
            self.edited[j].end = start;
            self.touched[j] = true;
            boundary_ids.push(self.id(j));
        }
        if let Some(j) = right {
            self.edited[j].start = end;
            self.touched[j] = true;
            boundary_ids.push(self.id(j));
        }
        self.edited[i] = Span {
            start,
            end,
            text: text.into(),
            retry: c.retry,
        };
        self.touched[i] = true;
        self.changes += 1;
        Decision {
            action: "extend",
            target_id: Some(self.id(i)),
            proposed_cut: Some(proposed(start, end, text)),
            boundary_ids,
            added_chars: added,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cut(start: usize, end: usize, text: &str, retry: bool) -> Span {
        Span {
            start: start * RATE,
            end: end * RATE,
            text: text.into(),
            retry,
        }
    }

    #[test]
    fn recovers_only_the_partial_line_and_keeps_the_previous_sentence() {
        let clips = [
            cut(0, 10, "앞 문장은 맞습니다.", false),
            cut(10, 13, "남은 부분입니다.", true),
        ];
        let mut r = Recovery::new(&clips, "demo");
        let d = r.propose(
            7 * RATE,
            14 * RATE,
            "빠진 내용과 남은 부분입니다.",
            0..2,
            &[],
        );
        assert_eq!(d.action, "extend");
        assert_eq!(d.target_id.unwrap(), "demo-retry-00002");
        assert_eq!(d.boundary_ids, ["demo-00001"]);
        let rows = r.rows().unwrap();
        assert_eq!(rows[0].1.text, clips[0].text);
        assert_eq!(rows[0].1.end, rows[1].1.start);
        assert_eq!(rows[1].1.text, "빠진 내용과 남은 부분입니다.");
        assert_eq!(clips[0].end, 10 * RATE);
        assert_eq!(clips[1].text, "남은 부분입니다.");
    }

    #[test]
    fn only_the_missing_words_between_two_independent_anchors_are_inserted() {
        let clips = [
            cut(0, 4, "오른쪽에는 소나무가 있습니다.", false),
            cut(5, 8, "왼쪽에는 꽃이 피었습니다.", false),
        ];
        let mut r = Recovery::new(&clips, "t");
        let d = r.propose(
            RATE,
            7 * RATE,
            "소나무가 있습니다. 그리고 또 왼쪽에는 꽃이",
            0..2,
            &[],
        );
        assert_eq!(d.action, "bridge");
        let rows = r.rows().unwrap();
        assert_eq!(rows[1].1.text, "그리고 또");
        assert_eq!((rows[1].1.start, rows[1].1.end), (4 * RATE, 5 * RATE));
        assert_eq!(rows[2].0, "t-00002");
        assert_eq!(rows[2].1.text, clips[1].text);
        assert!(
            bridge(
                "하늘이파랗다",
                "시작하겠습니다",
                "",
                "하늘이파랗다하늘이파랗다가을시작하겠습니다"
            )
            .is_none()
        );
    }

    #[test]
    fn word_midpoints_recover_speech_inside_neighbor_padding() {
        let clips = [
            cut(0, 4, "가나다라마바사", false),
            cut(5, 9, "아자차카타파하", false),
        ];
        let mut r = Recovery::new(&clips, "t");
        let q = RATE / 4;
        let times = [
            vec![(0, 14 * q); 7],
            vec![(15 * q, 21 * q); 2],
            vec![(22 * q, 30 * q); 7],
        ]
        .concat();
        let d = r.propose(
            0,
            8 * RATE,
            "가나다라마바사 보충 아자차카타파하",
            0..2,
            &times,
        );
        assert_eq!(d.action, "bridge");
        assert_eq!(d.boundary_ids.len(), 2);
        let rows = r.rows().unwrap();
        assert_eq!(rows[0].1.end, rows[1].1.start);
        assert_eq!(rows[1].1.end, rows[2].1.start);
        assert!(rows[1].1.start < 15 * q && rows[1].1.end > 21 * q);
        assert_eq!(rows[1].1.text, "보충");
    }

    #[test]
    fn repeated_or_unanchored_words_cannot_erase_adjacent_text() {
        let clips = [
            cut(0, 5, "여기는 어디", false),
            cut(5, 7, "하늘 바다", true),
        ];
        for alt in [
            "같은 말",
            "하늘 바다 하늘 바다",
            "전혀 다른 문장",
            "여기는 어디 하늘 바다",
            "기는 어디 하늘 바다",
        ] {
            let mut r = Recovery::new(&clips, "test");
            let d = r.propose(4 * RATE, 7 * RATE, alt, 0..2, &[]);
            assert!(matches!(d.action, "inspect" | "unchanged"));
            assert_eq!(r.changes, 0);
        }
        let mut r = Recovery::new(&clips, "test");
        assert_eq!(
            r.propose(8 * RATE, 10 * RATE, "추가 문장입니다", 2..2, &[])
                .action,
            "insert"
        );
        assert_eq!(r.rows().unwrap().len(), 3);
    }
}
