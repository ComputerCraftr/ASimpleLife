//! Behavioral frames are independent of the structural canonical frame.
#[cfg(test)]
use super::{CanonicalJumpKey, runtime};
use super::{
    CanonicalShapeId, CanonicalStructKey, FUTURE_TRANSIENT_MAX_BYTES, FutureClass, FutureKey,
    FutureProofBudget, FutureRule, HashLifeEngine, ProbeKey, RequiredExt, SemanticPrefix, Symmetry,
    exact_8x8_signature, hash_words, kernels,
};

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FutureOrientation {
    pub(super) class: FutureClass,
    pub(super) to_canonical: Symmetry,
    pub(super) from_canonical: Symmetry,
    pub(super) aliases: u8,
    pub(super) stabilizer: u8,
}

/// Exact action identity, valid only for the captured registry and shape epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct KnownFutureActionKey {
    pub(super) contract: FutureActionContract,
    pub(super) class: FutureClass,
    pub(super) level: u32,
    pub(super) step_exp: u32,
    pub(super) symmetry_admitted: bool,
    pub(super) registry_epoch: u64,
    pub(super) shape_epoch: u64,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FutureActionContract {
    Interface8,
    #[cfg(any(test, feature = "experimental-future"))]
    PackedH1,
    #[cfg(any(test, feature = "experimental-future"))]
    PackedH2,
    #[cfg(any(test, feature = "experimental-future"))]
    PackedParentH1,
    #[cfg(any(test, feature = "experimental-future"))]
    PackedParentH2,
}

impl ProbeKey for KnownFutureActionKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            0x4143_5449_4f4e_4938,
            [
                u64::from(self.contract as u8),
                u64::from(self.class.0),
                u64::from(self.level),
                u64::from(self.step_exp),
                u64::from(self.symmetry_admitted),
                self.registry_epoch,
                self.shape_epoch,
            ],
        )
    }
}

/// Ephemeral scheduler certificate; frame is intentionally not part of key.
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct KnownFutureAction {
    pub(super) key: KnownFutureActionKey,
    pub(super) to_canonical: Symmetry,
    pub(super) from_canonical: Symmetry,
}

impl KnownFutureAction {
    pub(in crate::hashlife) fn key(self) -> KnownFutureActionKey {
        self.key
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn is_packed(self) -> bool {
        self.key.contract != FutureActionContract::Interface8
    }

    /// Transform a completed producer result into the consumer's structural frame.
    pub(in crate::hashlife) fn transport_to(self, consumer: Self) -> Option<Symmetry> {
        (self.key == consumer.key).then(|| self.to_canonical.then(consumer.from_canonical))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CanonicalJumpKey, FutureKey, FutureProofBudget, FutureRule, HashLifeEngine, Ordering,
        RequiredExt, SemanticPrefix, Symmetry, runtime,
    };

    #[test]
    fn shallow_known_children_compose_without_descendant_resolution() {
        let mut engine = HashLifeEngine::default();
        let child = engine.empty(3);
        let parent = engine.join(child, child, child, child);
        let parent_shape = engine.node_columns.identity_ref(parent);
        let structural = engine.oriented_shape_key(parent_shape);
        let jump = CanonicalJumpKey {
            structural,
            step_exp: 0,
            symmetry_admitted: false,
        };
        let before = engine.stats.future.economics.orientations_built;
        let class_count = engine.future_state.class_count;
        assert!(engine.known_future_action(jump).is_none());
        assert_eq!(engine.stats.future.economics.orientations_built, before);
        assert_eq!(engine.future_state.class_count, class_count);
        assert!(!engine.allocation_failed());

        let child_shape = engine.node_columns.identity_ref(child);
        engine
            .future_orbit_for_shape(child_shape, &mut FutureProofBudget::default())
            .or_invariant("seed child interface");
        let before = engine.stats.future.economics.orientations_built;
        let mut budget = FutureProofBudget::default();
        let shallow = engine
            .future_orbit_from_known_children(structural, &mut budget)
            .or_invariant("known children compose");
        assert_eq!(
            engine.stats.future.economics.orientations_built, before,
            "must not invoke structural descendant resolver"
        );
        assert!(
            budget.visits < 64,
            "shallow composition exceeded fixed work"
        );
        let action = engine
            .known_future_action(jump)
            .or_invariant("known parent action");
        assert_eq!(action.transport_to(action), Some(Symmetry::Identity));
        assert_eq!(action.key().level, 4);
        engine.future_state.orientations.release_storage();
        let recomputed = engine
            .future_orbit_for_shape(parent_shape, &mut FutureProofBudget::default())
            .or_invariant("independent recursive parent orbit");
        assert_eq!(shallow.classes, recomputed.classes);
        assert_eq!(shallow.orientation, recomputed.orientation);
    }

    #[test]
    fn known_parent_composes_at_level_five_without_descending() {
        let mut engine = HashLifeEngine::default();
        let tile = engine.empty(3);
        let level4 = engine.empty(4);
        let level5 = engine.empty(5);
        let tile_shape = engine.node_columns.identity_ref(tile);
        let shape4 = engine.node_columns.identity_ref(level4);
        let shape5 = engine.node_columns.identity_ref(level5);
        let key4 = engine.oriented_shape_key(shape4);
        let key5 = engine.oriented_shape_key(shape5);
        let action_key = CanonicalJumpKey {
            structural: key5,
            step_exp: 1,
            symmetry_admitted: false,
        };
        let visits = engine.stats.future.economics.orientations_built;
        assert!(engine.known_future_action(action_key).is_none());
        assert_eq!(engine.stats.future.economics.orientations_built, visits);
        engine
            .future_orbit_for_shape(tile_shape, &mut FutureProofBudget::default())
            .or_invariant("seed known Interface8 child");
        engine
            .future_orbit_from_known_children(key4, &mut FutureProofBudget::default())
            .or_invariant("compose level four");
        let before = engine.stats.future.economics.orientations_built;
        let comparator_before = engine.stats.future.economics.comparator_child_visits;
        let mut budget = FutureProofBudget::default();
        let shallow = engine
            .future_orbit_from_known_children(key5, &mut budget)
            .or_invariant("compose level five");
        assert_eq!(engine.stats.future.economics.orientations_built, before);
        assert_eq!(
            engine.stats.future.economics.comparator_child_visits,
            comparator_before
        );
        assert!(budget.visits < 64);
        assert!(engine.known_future_action(action_key).is_some());
        engine.future_state.orientations.release_storage();
        let recursive = engine
            .future_orbit_for_shape(shape5, &mut FutureProofBudget::default())
            .or_invariant("recursive reference");
        assert_eq!(shallow.classes, recursive.classes);
        assert_eq!(shallow.orientation, recursive.orientation);
    }

    #[test]
    fn ambiguous_known_prefixes_are_not_interned() {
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
            .or_invariant("zero");
        let one = engine
            .intern_future_key(
                FutureKey::Exact8x8 {
                    rule: FutureRule::Conway,
                    current_border: 1,
                    next_interior: 0,
                },
                &mut budget,
            )
            .or_invariant("one");
        let first = engine
            .intern_future_key(
                FutureKey::Parent {
                    level: 4,
                    rule: FutureRule::Conway,
                    children: [zero, zero, zero, one],
                },
                &mut budget,
            )
            .or_invariant("first");
        let second = engine
            .intern_future_key(
                FutureKey::Parent {
                    level: 4,
                    rule: FutureRule::Conway,
                    children: [zero, zero, one, zero],
                },
                &mut budget,
            )
            .or_invariant("second");
        let a = FutureKey::Parent {
            level: 5,
            rule: FutureRule::Conway,
            children: [first; 4],
        };
        let b = FutureKey::Parent {
            level: 5,
            rule: FutureRule::Conway,
            children: [second; 4],
        };
        let before = engine.future_state.class_count;
        let comparator_before = engine.stats.future.economics.comparator_child_visits;
        assert!(
            engine
                .intern_known_child_orbit([a, b, a, b, a, b, a, b], &mut budget)
                .is_none()
        );
        assert_eq!(engine.future_state.class_count, before);
        assert_eq!(
            engine.stats.future.economics.comparator_child_visits,
            comparator_before
        );
        assert!(!engine.allocation_failed());
    }

    #[test]
    fn known_action_rejects_structural_only_and_incompatible_jump() {
        let mut engine = HashLifeEngine::default();
        let child = engine.empty(3);
        let parent = engine.join(child, child, child, child);
        let shape = engine.node_columns.identity_ref(parent);
        engine
            .future_orbit_for_shape(shape, &mut FutureProofBudget::default())
            .or_invariant("parent orbit");
        let structural = engine.oriented_shape_key(shape);
        let mut jump = CanonicalJumpKey {
            structural,
            step_exp: 0,
            symmetry_admitted: false,
        };
        let action = engine
            .known_future_action(jump)
            .or_invariant("known action");
        jump.step_exp = 1;
        let other = engine.known_future_action(jump).or_invariant("other jump");
        assert!(action.transport_to(other).is_none());
        engine.future_state.experimental.profile = runtime::ExecutionProfile::StructuralOnly;
        assert!(engine.known_future_action(jump).is_none());
    }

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

    /// Compose a parent from four already-known child orbits. Compare only
    /// immediate child class prefixes; ambiguous ties remain unknown rather
    /// than descending into the child certificates.
    pub(super) fn future_orbit_from_known_children(
        &mut self,
        key: CanonicalStructKey,
        budget: &mut FutureProofBudget,
    ) -> Option<FutureOrbit> {
        if key.level <= 3 || !self.future_shape_epoch_is_current() {
            return None;
        }
        // Only eight four-child keys and their resolved orbits are needed.
        let scratch =
            std::mem::size_of::<[FutureOrbit; 4]>() + std::mem::size_of::<[FutureKey; 8]>();
        if scratch > FUTURE_TRANSIENT_MAX_BYTES
            || crate::hashlife::memory::wide_allocated_bytes(self.allocated_bytes())
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(scratch as u128))
                .is_none_or(|total| total > self.allocation_hard_limit)
        {
            return None;
        }
        let shape = self.lookup_owned_shape(key)?;
        let children = key
            .children
            .map(|child| self.future_state.orientations.get(&child));
        let [Some(a), Some(b), Some(c), Some(d)] = children else {
            return None;
        };
        let children = [a, b, c, d];
        let keys = Symmetry::ALL.map(|symmetry| FutureKey::Parent {
            level: key.level,
            rule: FutureRule::Conway,
            children: symmetry
                .quadrant_perm()
                .map(|child| children[child].classes[symmetry as usize]),
        });
        self.allocation_transient_reserved += scratch as u128;
        let orbit = self.intern_known_child_orbit(keys, budget);
        self.allocation_transient_reserved -= scratch as u128;
        let orbit = orbit?;
        self.cache_future_orbit(shape, orbit);
        Some(orbit)
    }

    /// Match the ordinary semantic ordering using only immediate records.
    /// If a prefix tie could require opening a descendant, return unknown
    /// before interning any parent class.
    fn intern_known_child_orbit(
        &mut self,
        keys: [FutureKey; 8],
        budget: &mut FutureProofBudget,
    ) -> Option<FutureOrbit> {
        let mut winner = 0;
        for candidate in 1..8 {
            let (
                FutureKey::Parent { children: left, .. },
                FutureKey::Parent {
                    children: right, ..
                },
            ) = (keys[candidate], keys[winner])
            else {
                return None;
            };
            for (a, b) in left.into_iter().zip(right) {
                if !budget.visit_child_slots(1) {
                    return None;
                }
                if a == b {
                    continue;
                }
                let a = self.future_state.records.get(usize::try_from(a.0).ok()?)?;
                let b = self.future_state.records.get(usize::try_from(b.0).ok()?)?;
                match a.prefix.words.cmp(&b.prefix.words) {
                    Ordering::Less => {
                        winner = candidate;
                        break;
                    }
                    Ordering::Greater => break,
                    Ordering::Equal => return None,
                }
            }
        }
        let mut orbit = FutureOrbit::EMPTY;
        for (index, key) in keys.iter().copied().enumerate() {
            if !budget.visit_child_slots(1) {
                return None;
            }
            if let Some(previous) = keys[..index].iter().position(|prior| *prior == key) {
                orbit.classes[index] = orbit.classes[previous];
                self.stats.future.economics.eliminated_candidates += 1;
            } else {
                orbit.classes[index] = self.intern_future_key(key, budget)?;
            }
        }
        let class = orbit.classes[winner];
        let mut aliases = 0_u8;
        let mut stabilizer = 0_u8;
        let winner_symmetry = Symmetry::ALL[winner];
        for symmetry in Symmetry::ALL {
            if orbit.classes[symmetry as usize] == class {
                aliases |= 1 << symmetry as usize;
            }
            if orbit.classes[winner_symmetry.then(symmetry) as usize] == class {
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
                self.canonical_caches.shapes.get(frame.shape.index())?;
                let key = self.oriented_shape_key(frame.shape);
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
