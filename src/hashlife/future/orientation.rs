//! Behavioral frames are independent of the structural canonical frame.
use super::*;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FutureOrientation {
    pub(super) class: FutureClass,
    pub(super) to_canonical: Symmetry,
    pub(super) from_canonical: Symmetry,
    pub(super) aliases: u8,
    pub(super) stabilizer: u8,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denied_orientation_publication_retains_only_accounted_complete_records() {
        let mut engine = HashLifeEngine::default();
        let node = engine.empty(3);
        let shape = engine.node_columns.identity_ref(node);
        let orbit = engine
            .future_orbit_for_shape(shape, &mut FutureProofBudget::default())
            .or_invariant("complete orbit");
        engine.future_state.orientations.release_storage();
        let retained = engine.future_state.allocated_bytes();
        let records = engine.future_state.records.len();
        engine.begin_allocation_transaction(engine.allocated_bytes() as u128);
        engine.cache_future_orbit(shape, orbit);
        assert_eq!(engine.future_state.orientations.len(), 0);
        assert_eq!(engine.future_state.records.len(), records);
        assert_eq!(engine.future_state.allocated_bytes(), retained);
        assert!(!engine.allocation_failed());
        assert_eq!(engine.take_allocation_failure(), None);
        engine.release_future_state();
        assert!(engine.future_state.records.is_empty());
        assert!(engine.future_state.allocated_bytes() < retained);
    }

    #[test]
    fn parent_prefix_is_literal_and_equal_prefixes_require_suffix_comparison() {
        let mut engine = HashLifeEngine::default();
        let mut budget = FutureProofBudget::default();
        let zero = engine
            .intern_future_key(
                FutureKey::Exact8x8 {
                    rule: FutureRule::Conway,
                    current_border: 0,
                    next_interior: 0,
                },
                &mut budget,
            )
            .or_invariant("zero interface");
        let one = engine
            .intern_future_key(
                FutureKey::Exact8x8 {
                    rule: FutureRule::Conway,
                    current_border: 1,
                    next_interior: 0,
                },
                &mut budget,
            )
            .or_invariant("one interface");
        let left_key = FutureKey::Parent {
            level: 4,
            rule: FutureRule::Conway,
            children: [zero, zero, zero, one],
        };
        let right_key = FutureKey::Parent {
            level: 4,
            rule: FutureRule::Conway,
            children: [zero, zero, one, zero],
        };
        // Insert the larger interface first: identity allocation cannot order it.
        let right = engine
            .intern_future_key(right_key, &mut budget)
            .or_invariant("right interface");
        let left = engine
            .intern_future_key(left_key, &mut budget)
            .or_invariant("left interface");
        let lp = engine
            .future_record(left_key)
            .or_invariant("left record")
            .prefix;
        let rp = engine
            .future_record(right_key)
            .or_invariant("right record")
            .prefix;
        assert_eq!(lp, rp);
        assert!(!lp.complete);
        assert_eq!(
            engine.compare_future_classes(left, right, &mut budget),
            Some(Ordering::Less)
        );
        assert!(engine.stats.future.economics.comparator_child_visits > 0);
        for children in [
            [zero, one, zero, one],
            [one, zero, one, zero],
            [left, right, left, right],
        ] {
            let prefixes = children.map(|id| {
                engine.future_state.records[usize::try_from(id.0).or_invariant("id")].prefix
            });
            let key = FutureKey::Parent {
                level: if prefixes[0].bit_len == 84 { 4 } else { 5 },
                rule: FutureRule::Conway,
                children,
            };
            assert_eq!(
                engine.future_record(key).or_invariant("parent").prefix,
                SemanticPrefix::parent(prefixes)
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FutureOrbit {
    pub(super) classes: [FutureClass; 8],
    pub(super) orientation: FutureOrientation,
}

impl FutureOrbit {
    const EMPTY: Self = Self {
        classes: [FutureClass(0); 8],
        orientation: FutureOrientation {
            class: FutureClass(0),
            to_canonical: Symmetry::Identity,
            from_canonical: Symmetry::Identity,
            aliases: 0,
            stabilizer: 0,
        },
    };
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FutureRecord {
    key: FutureKey,
    prefix: SemanticPrefix,
    members: usize,
}

#[derive(Clone, Copy)]
struct Frame {
    shape: CanonicalShapeId,
    children: [FutureOrbit; 4],
    next: usize,
}

impl Frame {
    const fn new(shape: CanonicalShapeId) -> Self {
        Self {
            shape,
            children: [FutureOrbit::EMPTY; 4],
            next: 0,
        }
    }
}

pub(super) fn transform_square(bits: u64, side: usize, symmetry: Symmetry) -> u64 {
    let mut transformed = 0;
    let mut remaining = bits;
    while remaining != 0 {
        let bit = usize::try_from(remaining.trailing_zeros()).or_invariant("bit index fits usize");
        let (x, y) = symmetry
            .inverse()
            .transform_coords(bit % side, bit / side, side - 1);
        transformed |= 1_u64 << (y * side + x);
        remaining &= remaining - 1;
    }
    transformed
}

fn interface_prefix(border: u64, interior: u64) -> SemanticPrefix {
    let mut prefix = SemanticPrefix {
        complete: true,
        ..SemanticPrefix::default()
    };
    for index in 0..64 {
        let x = index % 8;
        let y = index / 8;
        if x.min(y).min(7 - x).min(7 - y) < 2 {
            let cursor = usize::from(prefix.bit_len);
            prefix.words[cursor / 64] |= ((border >> index) & 1) << (63 - cursor % 64);
            prefix.bit_len += 1;
        }
    }
    for index in 0..36 {
        let cursor = usize::from(prefix.bit_len);
        prefix.words[cursor / 64] |= ((interior >> index) & 1) << (63 - cursor % 64);
        prefix.bit_len += 1;
    }
    prefix
}

impl HashLifeEngine {
    pub(super) fn future_record(&self, key: FutureKey) -> Option<FutureRecord> {
        let prefix = match key {
            FutureKey::Exact8x8 {
                current_border,
                next_interior,
                ..
            } => interface_prefix(current_border, next_interior),
            FutureKey::Parent { children, .. } => {
                let first = self
                    .future_state
                    .records
                    .get(usize::try_from(children[0].0).ok()?)?
                    .prefix;
                match first.bit_len {
                    128 => SemanticPrefix {
                        complete: false,
                        ..first
                    },
                    // Interface8 is exactly 84 literal bits. The parent's
                    // prefix needs those plus the first 44 bits of child one.
                    84 => {
                        let second = self
                            .future_state
                            .records
                            .get(usize::try_from(children[1].0).ok()?)?
                            .prefix;
                        SemanticPrefix {
                            words: [first.words[0], first.words[1] | (second.words[0] >> 20)],
                            bit_len: 128,
                            complete: false,
                        }
                    }
                    _ => return None,
                }
            }
        };
        Some(FutureRecord {
            key,
            prefix,
            members: 0,
        })
    }

    fn compare_future_classes(
        &mut self,
        left: FutureClass,
        right: FutureClass,
        budget: &mut FutureProofBudget,
    ) -> Option<Ordering> {
        let mut stack = [(left, right, 0_usize); 128];
        let mut len = 1;
        while len != 0 {
            len -= 1;
            let (left, right, child) = stack[len];
            if left == right {
                continue;
            }
            if !budget.visit_child_slots(1) {
                return None;
            }
            self.stats.future.economics.comparator_child_visits += 1;
            let a = *self
                .future_state
                .records
                .get(usize::try_from(left.0).ok()?)?;
            let b = *self
                .future_state
                .records
                .get(usize::try_from(right.0).ok()?)?;
            let order = a.prefix.words.cmp(&b.prefix.words);
            if order != Ordering::Equal {
                return Some(order);
            }
            if a.prefix.complete && b.prefix.complete {
                continue;
            }
            let (FutureKey::Parent { children: ac, .. }, FutureKey::Parent { children: bc, .. }) =
                (a.key, b.key)
            else {
                return None;
            };
            if child < 4 {
                if len + 2 > stack.len() {
                    return None;
                }
                stack[len] = (left, right, child + 1);
                stack[len + 1] = (ac[child], bc[child], 0);
                len += 2;
            }
        }
        Some(Ordering::Equal)
    }

    fn intern_future_orbit(
        &mut self,
        keys: [FutureKey; 8],
        budget: &mut FutureProofBudget,
    ) -> Option<FutureOrbit> {
        let mut orbit = FutureOrbit::EMPTY;
        let mut batch = kernels::contracts::D4PrefixBatch {
            active_lanes: 0,
            complete: true,
            ..kernels::contracts::D4PrefixBatch::default()
        };
        for (index, key) in keys.iter().copied().enumerate() {
            if !budget.visit_child_slots(1) {
                return None;
            }
            if let Some(previous) = keys[..index].iter().position(|prior| *prior == key) {
                orbit.classes[index] = orbit.classes[previous];
                self.stats.future.economics.eliminated_candidates += 1;
                continue;
            }
            orbit.classes[index] = self.intern_future_key(key, budget)?;
            let record = self
                .future_state
                .records
                .get(usize::try_from(orbit.classes[index].0).ok()?)?;
            let lane = batch.active_lanes;
            batch.transforms[lane] = Symmetry::ALL[index];
            for limb in 0..2 {
                batch.words[limb][lane] = record.prefix.words[limb];
            }
            batch.complete &= record.prefix.complete;
            batch.active_lanes += 1;
        }
        if !budget.visit_child_slots(batch.active_lanes) {
            return None;
        }
        let (decision, accounting) = kernels::KernelSet::selected().compare_d4_prefixes(&batch);
        let stats = &mut self.stats.future.economics;
        stats.prefix_candidate_lanes += accounting.candidate_lanes;
        stats.native_prefix_lanes += accounting.native_d4_prefix_compare_lanes;
        stats.native_exact_winner_lanes += accounting.native_d4_exact_winner_lanes;
        stats.scalar_prefix_lanes += accounting.scalar_lanes;
        let mut winner = decision.transform;
        if !decision.exact {
            for symmetry in Symmetry::ALL {
                if decision.unresolved_mask & (1 << symmetry as usize) != 0
                    && self.compare_future_classes(
                        orbit.classes[symmetry as usize],
                        orbit.classes[winner as usize],
                        budget,
                    )? == Ordering::Less
                {
                    winner = symmetry;
                }
            }
        }
        let class = orbit.classes[winner as usize];
        let mut aliases = 0_u8;
        let mut stabilizer = 0_u8;
        for symmetry in Symmetry::ALL {
            if orbit.classes[symmetry as usize] == class {
                aliases |= 1 << symmetry as usize;
            }
            if orbit.classes[winner.then(symmetry) as usize] == class {
                stabilizer |= 1 << symmetry as usize;
            }
        }
        let winner = Symmetry::ALL[usize::try_from(aliases.trailing_zeros()).ok()?];
        orbit.orientation = FutureOrientation {
            class,
            to_canonical: winner,
            from_canonical: winner.inverse(),
            aliases,
            stabilizer,
        };
        Some(orbit)
    }

    fn cache_future_orbit(&mut self, shape: CanonicalShapeId, orbit: FutureOrbit) {
        let Ok(bytes) = self
            .future_state
            .orientations
            .reservation_bytes_for_insert_with_fingerprint(&shape, shape.fingerprint())
        else {
            return;
        };
        if self.future_optional_growth_permitted(bytes)
            && self
                .future_state
                .orientations
                .try_insert(shape, orbit)
                .is_ok()
            && let Ok(index) = usize::try_from(orbit.orientation.class.0)
            && let Some(record) = self.future_state.records.get_mut(index)
        {
            if record.members == 0 {
                self.stats.future.economics.canonical_interfaces += 1;
            } else {
                self.stats.future.economics.additional_interface_members += 1;
            }
            record.members = record.members.saturating_add(1);
        }
    }

    pub(super) fn future_orbit_for_shape(
        &mut self,
        shape: CanonicalShapeId,
        budget: &mut FutureProofBudget,
    ) -> Option<FutureOrbit> {
        if !self.future_shape_epoch_is_current() {
            return None;
        }
        let scratch = std::mem::size_of::<[Frame; 64]>()
            + std::mem::size_of::<[(FutureClass, FutureClass, usize); 128]>()
            + std::mem::size_of::<kernels::contracts::D4PrefixBatch>()
            + std::mem::size_of::<[FutureKey; 8]>();
        if scratch > FUTURE_TRANSIENT_MAX_BYTES
            || crate::hashlife::memory::wide_allocated_bytes(self.allocated_bytes())
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(scratch as u128))
                .is_none_or(|total| total > self.allocation_hard_limit)
        {
            return None;
        }
        self.allocation_transient_reserved += scratch as u128;
        let result = self.resolve_future_orbit(shape, budget);
        self.allocation_transient_reserved -= scratch as u128;
        result
    }

    fn resolve_future_orbit(
        &mut self,
        shape: CanonicalShapeId,
        budget: &mut FutureProofBudget,
    ) -> Option<FutureOrbit> {
        let mut stack = [Frame::new(CanonicalShapeId::DEAD); 64];
        stack[0] = Frame::new(shape);
        let mut len = 1;
        loop {
            let index = len - 1;
            let frame = stack[index];
            if !budget.visit_child_slots(1) {
                return None;
            }
            let orbit = if let Some(cached) = self.future_state.orientations.get(&frame.shape) {
                self.stats.future.economics.orientation_hits += 1;
                cached
            } else {
                let key = self.canonical_caches.shapes.get(frame.shape.index())?.key;
                let keys = if key.level == 3 {
                    let bits = self.canonical_shape_bits_8x8(frame.shape, budget)?;
                    if !budget.visit_child_slots(80) {
                        return None;
                    }
                    let (border, interior) = exact_8x8_signature(bits);
                    let set_bits =
                        usize::try_from(border.count_ones() + interior.count_ones()).ok()?;
                    if !budget.visit_child_slots(8 * set_bits) {
                        return None;
                    }
                    Symmetry::ALL.map(|symmetry| FutureKey::Exact8x8 {
                        rule: FutureRule::Conway,
                        current_border: transform_square(border, 8, symmetry),
                        next_interior: transform_square(interior, 6, symmetry),
                    })
                } else if key.level > 3 {
                    if frame.next < 4 {
                        if len == stack.len() {
                            return None;
                        }
                        stack[len] = Frame::new(key.children[frame.next]);
                        len += 1;
                        continue;
                    }
                    Symmetry::ALL.map(|symmetry| FutureKey::Parent {
                        level: key.level,
                        rule: FutureRule::Conway,
                        children: symmetry
                            .quadrant_perm()
                            .map(|child| frame.children[child].classes[symmetry as usize]),
                    })
                } else {
                    return None;
                };
                let orbit = self.intern_future_orbit(keys, budget)?;
                self.cache_future_orbit(frame.shape, orbit);
                self.stats.future.economics.orientations_built += 1;
                orbit
            };
            len -= 1;
            if len == 0 {
                return Some(orbit);
            }
            let parent = &mut stack[len - 1];
            parent.children[parent.next] = orbit;
            parent.next += 1;
        }
    }
}
