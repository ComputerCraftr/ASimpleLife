//! Resumable, caller-owned bottom-up D4 orbit interning.
//!
//! Storage and its bounded probe cursor are supplied by the eventual arena
//! owner. No oriented shadow registry is allocated here.

use super::Symmetry;
use super::d4_compare::{CompareError, CompareVisit, Expanded, MortonCompare};
use super::d4_occurrence::Occurrence;
use std::cmp::Ordering;

pub(super) type Children = [Occurrence; 4];

/// Fingerprints are epoch-local accelerators only; full labels establish equality.
pub(super) fn fingerprint(children: Children) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for child in children {
        hash ^= child.raw();
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

pub(super) trait OrbitStore {
    type Probe;
    type Error;

    // These operations must have constant, caller-accounted cost, and must
    // reject stale/out-of-range occurrences or inconsistent levels.
    fn expand(&self, occurrence: Occurrence) -> Option<Expanded<Occurrence>>;
    fn transform(&self, occurrence: Occurrence, action: Symmetry) -> Option<Occurrence>;
    fn compare_visit(
        &self,
        left: Occurrence,
        right: Occurrence,
    ) -> Result<CompareVisit<Occurrence>, CompareError> {
        let left = self.expand(left).ok_or(CompareError::InvalidOccurrence)?;
        let right = self.expand(right).ok_or(CompareError::InvalidOccurrence)?;
        Ok(match (left, right) {
            (Expanded::Leaf(a), Expanded::Leaf(b)) => CompareVisit::Leaves(a, b),
            (Expanded::Children(a), Expanded::Children(b)) => {
                match a.into_iter().zip(b).find(|(x, y)| x != y) {
                    Some((a, b)) => CompareVisit::FirstDifference(a, b),
                    None => CompareVisit::EqualChildren,
                }
            }
            _ => CompareVisit::MismatchedLevel,
        })
    }

    // The optional comparator is attempted only where the store can use it.
    fn supports_complete_comparison(&self) -> bool {
        false
    }

    // Return an exact complete Morton ordering when available in bounded work.
    fn compare_complete(&self, _left: Occurrence, _right: Occurrence) -> Option<Ordering> {
        None
    }

    // Implementations retain resumable probe state in `probe` and consume at
    // most `budget` units, including collisions and table growth/rehash work.
    // Successful insertion publishes the exact key and stabilizer atomically.
    fn intern_step(
        &mut self,
        children: Children,
        stabilizer: u8,
        fingerprint: u64,
        probe: &mut Option<Self::Probe>,
        budget: &mut usize,
    ) -> Result<Option<u32>, Self::Error>;
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum NormalizeError<E> {
    InvalidOccurrence,
    Compare(CompareError),
    Store(E),
    NoProgress,
}

pub(super) struct ParentCursor<P, const LABEL_ORDER: bool = false> {
    input: Children,
    candidates: [Children; 8],
    active: u8,
    generated: usize,
    generated_child: usize,
    candidate: usize,
    best: usize,
    child: usize,
    compare: Option<MortonCompare<Occurrence>>,
    stabilizer: u8,
    checked: usize,
    probe: Option<P>,
}

impl<P, const LABEL_ORDER: bool> ParentCursor<P, LABEL_ORDER> {
    pub(super) fn new(input: Children) -> Self {
        Self {
            input,
            candidates: [input; 8],
            active: u8::MAX,
            generated: 0,
            generated_child: 0,
            candidate: 1,
            best: 0,
            child: 0,
            compare: None,
            stabilizer: 0,
            checked: 0,
            probe: None,
        }
    }

    /// Keep both square actions that bring each minimum orbit to NW.
    /// The orbit IDs and normalized frames are meaningful only within this
    /// owner epoch; every parent at a given level uses this same order.
    pub(super) fn use_parent_label_order(&mut self) {
        const fn action_masks() -> [u8; 4] {
            let mut masks = [0; 4];
            let mut i = 0;
            while i < 8 {
                let source = Symmetry::ALL[i].inverse().quadrant_perm()[0];
                masks[source] |= 1 << i;
                i += 1;
            }
            masks
        }
        const MASKS: [u8; 4] = action_masks();
        let ids = self.input.map(Occurrence::orbit);
        let minimum = ids[0].min(ids[1]).min(ids[2]).min(ids[3]);
        let mut active = 0;
        for (q, mask) in MASKS.into_iter().enumerate() {
            if ids[q] == minimum {
                active |= mask;
            }
        }
        self.retain_minima(active);
    }

    // The screen only removes strict losers. Exact comparisons break every
    // remaining prefix tie in the original Symmetry::ALL order.
    pub(super) fn retain_minima(&mut self, active: u8) {
        debug_assert_ne!(active, 0);
        self.active = active;
        self.best = active.trailing_zeros() as usize;
        self.candidate = self.best + 1;
        self.generated = self.best;
    }

    #[cfg(test)]
    pub(super) fn selection(&self) -> (usize, u8) {
        (self.best, self.stabilizer)
    }

    pub(super) fn step<S: OrbitStore<Probe = P>>(
        &mut self,
        store: &mut S,
        budget: &mut usize,
    ) -> Result<Option<Occurrence>, NormalizeError<S::Error>> {
        while *budget > 0 && self.generated < 8 {
            if self.active & (1 << self.generated) == 0 {
                self.generated += 1;
                continue;
            }
            let action = Symmetry::ALL[self.generated];
            // `quadrant_perm` is a pullback; this interface uses forward actions.
            let source = action.inverse().quadrant_perm()[self.generated_child];
            self.candidates[self.generated][self.generated_child] = store
                .transform(self.input[source], action)
                .ok_or(NormalizeError::InvalidOccurrence)?;
            self.generated_child += 1;
            *budget -= 1;
            if self.generated_child == 4 {
                self.generated += 1;
                self.generated_child = 0;
            }
        }
        while *budget > 0 && self.generated == 8 && self.candidate < 8 {
            if self.active & (1 << self.candidate) == 0 {
                self.candidate += 1;
                continue;
            }
            let left = self.candidates[self.candidate][self.child];
            let right = self.candidates[self.best][self.child];
            if left == right {
                self.child += 1;
                *budget -= 1;
            } else if LABEL_ORDER {
                *budget -= 1;
                if left.raw() < right.raw() {
                    self.best = self.candidate;
                }
                self.child = 4;
            } else {
                if self.compare.is_none() && store.supports_complete_comparison() && *budget >= 64 {
                    // Charge both packed-prefix transforms in this slice.
                    *budget -= 64;
                    if let Some(order) = store.compare_complete(left, right) {
                        if order == Ordering::Equal {
                            return Err(NormalizeError::Compare(CompareError::InvalidEquality));
                        }
                        if order == Ordering::Less {
                            self.best = self.candidate;
                        }
                        self.child = 4;
                        self.candidate += 1;
                        self.child = 0;
                        continue;
                    }
                }
                let compare = self
                    .compare
                    .get_or_insert_with(|| MortonCompare::new(left, right));
                match compare
                    .step_with(budget, |a, b| store.compare_visit(a, b))
                    .map_err(NormalizeError::Compare)?
                {
                    None => return Ok(None),
                    Some(order) => {
                        self.compare = None;
                        if order == Ordering::Less {
                            self.best = self.candidate;
                        }
                        self.child = 4;
                    }
                }
            }
            if self.child == 4 {
                self.candidate += 1;
                self.child = 0;
            }
        }
        while *budget > 0 && self.candidate == 8 && self.checked < 8 {
            if self.active & (1 << self.checked) != 0
                && self.candidates[self.checked] == self.candidates[self.best]
            {
                let fixed = Symmetry::ALL[self.checked].then(Symmetry::ALL[self.best].inverse());
                self.stabilizer |= 1 << fixed.fingerprint_code();
            }
            self.checked += 1;
            *budget -= 1;
        }
        if *budget == 0 || self.checked != 8 {
            return Ok(None);
        }
        let before = *budget;
        let orbit = store
            .intern_step(
                self.candidates[self.best],
                self.stabilizer,
                fingerprint(self.candidates[self.best]),
                &mut self.probe,
                budget,
            )
            .map_err(NormalizeError::Store)?;
        if *budget >= before {
            return Err(NormalizeError::NoProgress);
        }
        let Some(orbit) = orbit else { return Ok(None) };
        let frame = Symmetry::ALL[self.best].inverse();
        Occurrence::new(orbit, frame)
            .and_then(|occurrence| occurrence.normalized(self.stabilizer))
            .map(Some)
            .ok_or(NormalizeError::InvalidOccurrence)
    }
}

#[cfg(test)]
mod tests;
