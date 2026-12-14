use super::{
    CanonicalShapeId, CanonicalStructKey, ExperimentalState, FutureClass, PackedSymmetryKey,
    ProbeMode, ProbeTable, h1, hash_words, packed_h2,
};
use crate::hashlife::Symmetry;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Frame {
    pub(super) id: FutureClass,
    pub(super) to_canonical: Symmetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClassSignature {
    H1(h1::Words),
    H2 { index: u32, fingerprint: u64 },
    Parent([Frame; 4]),
}

impl ClassSignature {
    pub(super) fn fingerprint(self) -> u64 {
        match self {
            Self::H1(words) => hash_words(0x5041_434b_4544_4831, words),
            Self::H2 { fingerprint, .. } => fingerprint,
            Self::Parent(children) => hash_words(
                0x5041_434b_5041_524e,
                children.map(|child| {
                    (u64::from(child.id.0) << 3) | u64::from(child.to_canonical as u8)
                }),
            ),
        }
    }
}

#[derive(Debug)]
pub(super) struct ClassRecord {
    pub(super) signature: ClassSignature,
    pub(super) stabilizer: u8,
    pub(super) next: Option<FutureClass>,
    pub(super) results: [Option<PackedSymmetryKey>; 3],
}

#[derive(Debug)]
pub(super) struct Registry {
    pub(super) records: Vec<ClassRecord>,
    pub(super) index: ProbeTable<u64, FutureClass>,
    pub(super) h2: Vec<packed_h2::PackedH2>,
}

impl Default for Registry {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            index: ProbeTable::empty(ProbeMode::AppendOnly),
            h2: Vec::new(),
        }
    }
}

impl Registry {
    pub(super) fn allocated_bytes(&self) -> usize {
        self.records.capacity() * std::mem::size_of::<ClassRecord>()
            + self.index.allocated_bytes()
            + self.h2.capacity() * std::mem::size_of::<packed_h2::PackedH2>()
    }

    pub(super) fn record(&self, id: FutureClass) -> Option<&ClassRecord> {
        self.records.get(usize::try_from(id.0).ok()?)
    }

    pub(super) fn record_mut(&mut self, id: FutureClass) -> Option<&mut ClassRecord> {
        self.records.get_mut(usize::try_from(id.0).ok()?)
    }

    pub(super) fn find(
        &self,
        mut id: Option<FutureClass>,
        signature: ClassSignature,
        stabilizer: u8,
        candidate_h2: Option<&packed_h2::PackedH2>,
    ) -> Option<Option<FutureClass>> {
        let mut remaining = 8;
        while let Some(current) = id {
            if remaining == 0 {
                return None;
            }
            remaining -= 1;
            let record = self.record(current)?;
            let equal = match (record.signature, signature) {
                (ClassSignature::H2 { index, .. }, ClassSignature::H2 { .. }) => {
                    candidate_h2 == self.h2.get(usize::try_from(index).ok()?)
                }
                (a, b) => a == b,
            };
            if record.stabilizer == stabilizer && equal {
                return Some(Some(current));
            }
            id = record.next;
        }
        Some(None)
    }

    pub(super) fn parent_children(
        &self,
        state: &ExperimentalState,
        children: [CanonicalShapeId; 4],
        mut exact_key: impl FnMut(CanonicalShapeId) -> Option<CanonicalStructKey>,
    ) -> Option<[Frame; 4]> {
        let mut frames = [Frame {
            id: FutureClass(0),
            to_canonical: Symmetry::Identity,
        }; 4];
        for (child, frame) in children.into_iter().zip(&mut frames) {
            let exact = exact_key(child)?;
            *frame = state.input_slot(exact)?.1?;
        }
        Some(frames)
    }

    pub(super) fn canonical_parent(
        &self,
        children: [Frame; 4],
    ) -> Option<([Frame; 4], Symmetry, u8)> {
        let mut winner = children;
        let mut orientation = Symmetry::Identity;
        let mut aliases = 0;
        for action in Symmetry::ALL {
            let mut candidate = action.quadrant_perm().map(|index| children[index]);
            for child in &mut candidate {
                let record = self.record(child.id)?;
                let from = child.to_canonical.inverse().then(action);
                // The canonical child's stabilizer acts before its occurrence transform.
                child.to_canonical = Symmetry::ALL
                    .into_iter()
                    .filter(|symmetry| record.stabilizer & (1 << *symmetry as usize) != 0)
                    .map(|symmetry| symmetry.then(from).inverse())
                    .min()?;
            }
            let order = if aliases == 0 {
                Ordering::Less
            } else {
                self.compare_children(candidate, winner)?
            };
            match order {
                Ordering::Less => {
                    winner = candidate;
                    orientation = action;
                    aliases = 1 << action as usize;
                }
                Ordering::Equal => aliases |= 1 << action as usize,
                Ordering::Greater => {}
            }
        }
        Some((winner, orientation, stabilizer(orientation, aliases)))
    }

    fn compare_children(&self, left: [Frame; 4], right: [Frame; 4]) -> Option<Ordering> {
        for (a, b) in left.into_iter().zip(right) {
            if a == b {
                continue;
            }
            let af = a.to_canonical.inverse();
            let bf = b.to_canonical.inverse();
            let order = match (self.record(a.id)?.signature, self.record(b.id)?.signature) {
                (ClassSignature::H1(a), ClassSignature::H1(b)) => {
                    h1::orient(a, af).cmp(&h1::orient(b, bf))
                }
                (ClassSignature::H2 { index: a, .. }, ClassSignature::H2 { index: b, .. }) => {
                    let a = self.h2.get(usize::try_from(a).ok()?)?;
                    let b = self.h2.get(usize::try_from(b).ok()?)?;
                    a.compare(b, af, bf, packed_h2::bounds().compare_work)
                        .ok()?
                        .0
                }
                _ => return None,
            };
            if order != Ordering::Equal {
                return Some(order);
            }
        }
        Some(Ordering::Equal)
    }
}

pub(super) fn stabilizer(winner: Symmetry, aliases: u8) -> u8 {
    Symmetry::ALL.into_iter().fold(0, |mask, symmetry| {
        if aliases & (1 << winner.then(symmetry) as usize) != 0 {
            mask | (1 << symmetry as usize)
        } else {
            mask
        }
    })
}

pub(super) fn canonical_h1(signature: h1::Words) -> (h1::Words, Symmetry, u8) {
    let mut winner = signature;
    let mut orientation = Symmetry::Identity;
    let mut aliases = 1;
    for symmetry in Symmetry::ALL.into_iter().skip(1) {
        let mut words = [0; 5];
        let mut order = Ordering::Equal;
        for (index, (word, bits)) in words.iter_mut().zip(signature).enumerate() {
            *word = h1::transform(bits, symmetry);
            if order == Ordering::Equal {
                order = (*word).cmp(&winner[index]);
                if order == Ordering::Greater {
                    break;
                }
            }
        }
        match order {
            Ordering::Less => {
                winner = words;
                orientation = symmetry;
                aliases = 1 << symmetry as usize;
            }
            Ordering::Equal => aliases |= 1 << symmetry as usize,
            Ordering::Greater => {}
        }
    }
    (winner, orientation, stabilizer(orientation, aliases))
}
