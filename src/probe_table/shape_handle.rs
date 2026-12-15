//! Single exact shape index storing only a control byte and a 32-bit handle.
//! There is intentionally no implicit Clone: relocation requires the owning
//! metadata to recover every handle's fingerprint.
#[cfg(feature = "compact-node-index")]
use super::grouped;
use super::{
    ControlGroup, DELETED, EMPTY, GROUP_WIDTH, INDIRECT_GROUP_UNITS, MAX_LOAD_DENOMINATOR,
    MAX_LOAD_NUMERATOR, ProbeKeyEqualityReceipt, ProbeReserveError, ProbeWorkReceipt, arithmetic,
    boolean, compare, control_compare, group_index, init_word, is_full, slots_for_capacity_checked,
    tag, validate_owned_capacity,
};
#[cfg(feature = "resumable-gc")]
use super::{ProbeRetainCursor, load64};
use crate::RequiredExt;
#[cfg(feature = "reserved-gc-step")]
mod rehash;
#[cfg(feature = "reserved-gc-step")]
pub(crate) use rehash::ShapeHandleRehash;

#[derive(Default)]
pub(crate) struct ShapeHandleTable {
    controls: Vec<ControlGroup>,
    handles: Vec<u32>,
    len: usize,
    deleted: usize,
    revision: u64,
}

impl std::fmt::Debug for ShapeHandleTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShapeHandleTable")
            .field("len", &self.len)
            .field("capacity", &self.capacity())
            .finish()
    }
}

/// A vacant slot established without mutating the table. The version makes
/// a later atomic publication fail closed after any intervening mutation.
#[cfg(feature = "reserved-gc-step")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreparedVacancy {
    index: usize,
    fingerprint: u64,
    revision: u64,
}

#[cfg(feature = "reserved-gc-step")]
pub(crate) enum PreparedLookup {
    Found(u32),
    Vacant(PreparedVacancy),
}

pub(crate) struct ShapeHandleCursor {
    value: u32,
    fingerprint: u64,
    group: usize,
    groups_remaining: usize,
    first_deleted: Option<usize>,
    receipt: ProbeWorkReceipt,
    read_only: bool,
    #[cfg(feature = "reserved-gc-step")]
    revision: u64,
}

impl ShapeHandleCursor {
    pub(crate) fn take_receipt(&mut self) -> ProbeWorkReceipt {
        std::mem::take(&mut self.receipt)
    }
    pub(crate) fn set_read_only(&mut self) {
        self.read_only = true;
    }
    #[cfg(feature = "authoritative-d4")]
    pub(crate) fn is_read_only(&self) -> bool {
        self.read_only
    }
}

impl ShapeHandleTable {
    pub(crate) fn new() -> Self {
        Self::try_with_slots(slots_for_capacity_checked(GROUP_WIDTH).or_invariant("shape capacity"))
            .or_invariant("shape table allocation")
    }
    fn try_with_slots(slots: usize) -> Result<Self, ProbeReserveError> {
        let mut controls = Vec::new();
        controls
            .try_reserve_exact(slots / GROUP_WIDTH)
            .map_err(|_| ProbeReserveError::Allocation)?;
        validate_owned_capacity(controls.capacity(), slots / GROUP_WIDTH)?;
        controls.resize(slots / GROUP_WIDTH, ControlGroup::EMPTY);
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(slots)
            .map_err(|_| ProbeReserveError::Allocation)?;
        validate_owned_capacity(handles.capacity(), slots)?;
        handles.resize(slots, 0);
        Ok(Self {
            controls,
            handles,
            len: 0,
            deleted: 0,
            revision: 0,
        })
    }
    #[cfg(any(feature = "compact-transform-index", feature = "pressure-dense-active"))]
    pub(crate) fn release_storage(&mut self) {
        self.touch();
        self.controls = Vec::new();
        self.handles = Vec::new();
        self.len = 0;
        self.deleted = 0;
    }
    fn touch(&mut self) {
        self.revision = self.revision.saturating_add(1);
    }

    /// A saturated revision is never admitted to a detached continuation.
    #[cfg(feature = "reserved-gc-step")]
    pub(crate) fn revision(&self) -> Option<u64> {
        (self.revision != u64::MAX).then_some(self.revision)
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn capacity(&self) -> usize {
        self.handles.len() * MAX_LOAD_NUMERATOR / MAX_LOAD_DENOMINATOR
    }
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.controls.capacity() * std::mem::size_of::<ControlGroup>()
            + self.handles.capacity() * std::mem::size_of::<u32>()
    }
    fn rehash_slots_for(&self, additional: usize) -> Result<Option<usize>, ProbeReserveError> {
        let required = self
            .len
            .checked_add(additional)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let slots = slots_for_capacity_checked(required)?;
        if slots > self.handles.len() {
            return Ok(Some(slots));
        }
        let occupied = self
            .len
            .checked_add(self.deleted)
            .and_then(|v| v.checked_add(additional))
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let empty_floor = self.handles.len() / 16;
        if occupied > self.capacity()
            && (self.deleted < additional
                || occupied >= self.handles.len().saturating_sub(empty_floor))
        {
            return Ok(Some(self.handles.len()));
        }
        Ok(None)
    }
    pub(crate) fn reservation_bytes(&self, additional: usize) -> Result<u128, ProbeReserveError> {
        let Some(slots) = self.rehash_slots_for(additional)? else {
            return Ok(0);
        };
        (slots as u128)
            .checked_mul((std::mem::size_of::<u32>() + 1) as u128)
            .ok_or(ProbeReserveError::CapacityOverflow)
    }
    pub(crate) fn can_rebuild_without_allocation(&self, entries: usize) -> bool {
        entries <= self.capacity()
    }
    fn control(&self, index: usize) -> u8 {
        self.controls[index / GROUP_WIDTH].0[index % GROUP_WIDTH]
    }
    fn set_control(&mut self, index: usize, value: u8) {
        self.touch();
        self.controls[index / GROUP_WIDTH].0[index % GROUP_WIDTH] = value;
    }
    fn handle(&self, index: usize) -> u32 {
        debug_assert!(is_full(self.control(index)));
        self.handles[index]
    }
    fn write(&mut self, index: usize, handle: u32, fingerprint: u64) {
        if self.control(index) == DELETED {
            self.deleted -= 1;
        }
        self.handles[index] = handle;
        self.set_control(index, tag(fingerprint));
        self.len += 1;
    }
    fn insert_unique_no_grow(
        &mut self,
        handle: u32,
        fingerprint: u64,
    ) -> Result<(), ProbeReserveError> {
        let mut group = group_index(fingerprint, self.controls.len());
        let mut deleted = None;
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            if deleted.is_none() {
                let lanes = controls.matching(DELETED);
                if lanes != 0 {
                    deleted = Some(group * GROUP_WIDTH + lanes.trailing_zeros() as usize);
                }
            }
            let empty = controls.matching(EMPTY);
            if empty != 0 {
                let index =
                    deleted.unwrap_or(group * GROUP_WIDTH + empty.trailing_zeros() as usize);
                self.write(index, handle, fingerprint);
                return Ok(());
            }
            group = (group + 1) & (self.controls.len() - 1);
        }
        let index = deleted.ok_or(ProbeReserveError::Full)?;
        self.write(index, handle, fingerprint);
        Ok(())
    }
    pub(crate) fn try_reserve_with(
        &mut self,
        additional: usize,
        mut fingerprint_of: impl FnMut(u32) -> Option<u64>,
    ) -> Result<(), ProbeReserveError> {
        #[cfg(feature = "reserved-gc-step")]
        {
            let Some(mut state) = self.begin_rehash(additional)? else {
                return Ok(());
            };
            loop {
                let mut budget = 4096;
                if self.poll_rehash(&mut state, &mut budget, &mut fingerprint_of)? {
                    return self.commit_rehash(state);
                }
            }
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            let Some(slots) = self.rehash_slots_for(additional)? else {
                return Ok(());
            };
            let mut next = Self::try_with_slots(slots)?;
            for index in 0..self.handles.len() {
                if !is_full(self.control(index)) {
                    continue;
                }
                let handle = self.handle(index);
                let fingerprint = fingerprint_of(handle).ok_or(ProbeReserveError::Full)?;
                next.insert_unique_no_grow(handle, fingerprint)?;
            }
            next.revision = self.revision.saturating_add(1);
            *self = next;
            Ok(())
        }
    }
    pub(crate) fn insert_reserved(
        &mut self,
        value: u32,
        fingerprint: u64,
    ) -> Result<(), ProbeReserveError> {
        self.insert_unique_no_grow(value, fingerprint)
    }
    pub(crate) fn get_matching_fingerprint(
        &self,
        fingerprint: u64,
        mut equal: impl FnMut(u32) -> bool,
    ) -> Option<u32> {
        if self.controls.is_empty() {
            return None;
        }
        let mut group = group_index(fingerprint, self.controls.len());
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            let mut candidates = controls.matching(tag(fingerprint));
            while candidates != 0 {
                let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let value = self.handle(index);
                if equal(value) {
                    return Some(value);
                }
                candidates &= candidates - 1;
            }
            if controls.matching(EMPTY) != 0 {
                return None;
            }
            group = (group + 1) & (self.controls.len() - 1);
        }
        None
    }
    #[cfg(feature = "compact-node-index")]
    pub(crate) fn get_many_by_handle<K: Eq, V: Copy, const N: usize>(
        &self,
        keys: &[K; N],
        fingerprints: &[u64; N],
        active: usize,
        controls: impl FnMut(&[u8; GROUP_WIDTH], &[u8; N], usize) -> [u16; N],
        resolve: impl Fn(u32, usize) -> Option<V>,
    ) -> [Option<V>; N] {
        grouped::lookup(
            &self.controls,
            keys,
            fingerprints,
            active,
            controls,
            |index, lane| resolve(self.handle(index), lane),
        )
    }

    pub(crate) fn get_matching_fingerprint_metered(
        &self,
        fingerprint: u64,
        mut equal: impl FnMut(u32) -> ProbeKeyEqualityReceipt,
    ) -> (Option<u32>, ProbeWorkReceipt) {
        let mut receipt = ProbeWorkReceipt::default();
        if self.controls.is_empty() {
            return (None, receipt);
        }
        receipt.add(arithmetic, 2);
        receipt.add(boolean, 2);
        let mut group = group_index(fingerprint, self.controls.len());
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(tag(fingerprint));
            loop {
                receipt.add(compare, 1);
                if candidates == 0 {
                    break;
                }
                receipt.add(arithmetic, 3);
                let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let value = self.handle(index);
                if receipt.record_key_equality(equal(value)) {
                    return (Some(value), receipt);
                }
                receipt.add(arithmetic, 1);
                receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            receipt.add(control_compare, GROUP_WIDTH as u128);
            receipt.add(compare, 1);
            if controls.matching(EMPTY) != 0 {
                return (None, receipt);
            }
            receipt.add(arithmetic, 2);
            receipt.add(boolean, 1);
            group = (group + 1) & (self.controls.len() - 1);
        }
        (None, receipt)
    }
    pub(crate) fn clear_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        // Reserve one unit for invalidating suspended read cursors.
        let count = self
            .controls
            .len()
            .saturating_sub(*cursor)
            .min(budget.saturating_sub(1) / GROUP_WIDTH);
        if count != 0 {
            self.touch();
            self.controls[*cursor..*cursor + count].fill(ControlGroup::EMPTY);
            *cursor += count;
            *budget -= count * GROUP_WIDTH + 1;
        }
        if *cursor == self.controls.len() {
            self.len = 0;
            self.deleted = 0;
            true
        } else {
            false
        }
    }
    pub(crate) fn begin_insert_slice(
        &self,
        fingerprint: u64,
        value: u32,
    ) -> Result<ShapeHandleCursor, ProbeReserveError> {
        if self.controls.is_empty() {
            return Err(ProbeReserveError::Full);
        }
        let mut receipt = ProbeWorkReceipt::default();
        receipt.add(arithmetic, 2);
        receipt.add(boolean, 2);
        Ok(ShapeHandleCursor {
            value,
            fingerprint,
            group: group_index(fingerprint, self.controls.len()),
            groups_remaining: self.controls.len(),
            first_deleted: None,
            receipt,
            read_only: false,
            #[cfg(feature = "reserved-gc-step")]
            revision: self.revision,
        })
    }
    /// Read-only group cursor. The caller must keep this table unchanged for
    /// the lifetime of the cursor and bound each equality callback. `None`
    /// means yield; a completed miss is `Some(None)` even on a full wrap.
    #[cfg(feature = "compact-node-index")]
    pub(crate) fn lookup_slice_matching(
        &self,
        cursor: &mut ShapeHandleCursor,
        budget: &mut usize,
        mut equal: impl FnMut(u32) -> ProbeKeyEqualityReceipt,
    ) -> Option<Option<u32>> {
        while *budget >= INDIRECT_GROUP_UNITS && cursor.groups_remaining != 0 {
            *budget -= INDIRECT_GROUP_UNITS;
            let controls = self.controls[cursor.group];
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(tag(cursor.fingerprint));
            while candidates != 0 {
                cursor.receipt.add(compare, 1);
                cursor.receipt.add(arithmetic, 3);
                let index = cursor.group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let value = self.handle(index);
                if cursor.receipt.record_key_equality(equal(value)) {
                    return Some(Some(value));
                }
                cursor.receipt.add(arithmetic, 1);
                cursor.receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            cursor.receipt.add(compare, 1);
            cursor.groups_remaining -= 1;
            if controls.matching(EMPTY) != 0 || cursor.groups_remaining == 0 {
                return Some(None);
            }
            cursor.receipt.add(arithmetic, 2);
            cursor.receipt.add(boolean, 1);
            cursor.group = (cursor.group + 1) & (self.controls.len() - 1);
        }
        None
    }
    /// Locate an existing handle or a vacancy without publishing either.
    /// A mutation between slices must be rejected by the exclusive owner.
    #[cfg(feature = "reserved-gc-step")]
    pub(crate) fn prepare_slot_slice(
        &self,
        cursor: &mut ShapeHandleCursor,
        budget: &mut usize,
        mut equal: impl FnMut(u32) -> ProbeKeyEqualityReceipt,
    ) -> Result<Option<PreparedLookup>, ProbeReserveError> {
        const VALIDATION_UNITS: usize = 32;
        if *budget < VALIDATION_UNITS {
            return Ok(None);
        }
        *budget -= VALIDATION_UNITS;
        if self.revision() != Some(cursor.revision) {
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        let revision = cursor.revision;
        // Reserve 96 units for the three 16-byte control comparisons, group
        // load and bookkeeping. Each matching lane reserves 32: at most six
        // metadata loads, five key comparisons, and lane/index bookkeeping.
        // A short poll pays for its attempted load but leaves the cursor intact.
        while *budget >= 32 && cursor.groups_remaining != 0 {
            *budget -= 32;
            let controls = self.controls[cursor.group];
            let mut candidates = controls.matching(tag(cursor.fingerprint));
            let remaining = 64 + 32 * candidates.count_ones() as usize;
            if *budget < remaining {
                return Ok(None);
            }
            *budget -= remaining;
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            while candidates != 0 {
                cursor.receipt.add(compare, 1);
                cursor.receipt.add(arithmetic, 3);
                let index = cursor.group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let value = self.handle(index);
                if cursor.receipt.record_key_equality(equal(value)) {
                    return Ok(Some(PreparedLookup::Found(value)));
                }
                cursor.receipt.add(arithmetic, 1);
                cursor.receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            if cursor.first_deleted.is_none() {
                cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
                cursor.receipt.add(compare, 1);
                let deleted = controls.matching(DELETED);
                if deleted != 0 {
                    cursor.first_deleted =
                        Some(cursor.group * GROUP_WIDTH + deleted.trailing_zeros() as usize);
                }
            }
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            cursor.receipt.add(compare, 1);
            let empty = controls.matching(EMPTY);
            cursor.groups_remaining -= 1;
            if empty != 0 || cursor.groups_remaining == 0 {
                let index = cursor
                    .first_deleted
                    .or_else(|| {
                        (empty != 0)
                            .then(|| cursor.group * GROUP_WIDTH + empty.trailing_zeros() as usize)
                    })
                    .ok_or(ProbeReserveError::Full)?;
                return Ok(Some(PreparedLookup::Vacant(PreparedVacancy {
                    index,
                    fingerprint: cursor.fingerprint,
                    revision,
                })));
            }
            cursor.group = (cursor.group + 1) & (self.controls.len() - 1);
        }
        Ok(None)
    }

    /// Publish only if the exact table version and vacancy are still current.
    #[cfg(feature = "reserved-gc-step")]
    pub(crate) fn prepared_is_current(&self, vacancy: PreparedVacancy) -> bool {
        self.revision() == Some(vacancy.revision)
            && vacancy.index < self.handles.len()
            && matches!(self.control(vacancy.index), EMPTY | DELETED)
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(crate) fn commit_prepared(
        &mut self,
        vacancy: PreparedVacancy,
        value: u32,
    ) -> Result<(), ProbeReserveError> {
        if !self.prepared_is_current(vacancy) {
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        self.write(vacancy.index, value, vacancy.fingerprint);
        Ok(())
    }

    pub(crate) fn insert_slice_matching(
        &mut self,
        cursor: &mut ShapeHandleCursor,
        budget: &mut usize,
        mut equal: impl FnMut(u32) -> ProbeKeyEqualityReceipt,
    ) -> Result<Option<Option<u32>>, ProbeReserveError> {
        while *budget >= INDIRECT_GROUP_UNITS && cursor.groups_remaining != 0 {
            *budget -= INDIRECT_GROUP_UNITS;
            let controls = self.controls[cursor.group];
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(tag(cursor.fingerprint));
            while candidates != 0 {
                cursor.receipt.add(compare, 1);
                cursor.receipt.add(arithmetic, 3);
                let index = cursor.group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let value = self.handle(index);
                if cursor.receipt.record_key_equality(equal(value)) {
                    return Ok(Some(Some(value)));
                }
                cursor.receipt.add(arithmetic, 1);
                cursor.receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            cursor.receipt.add(compare, 2);
            if cursor.first_deleted.is_none() {
                cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
                let deleted = controls.matching(DELETED);
                cursor.receipt.add(compare, 1);
                if deleted != 0 {
                    cursor.receipt.add(arithmetic, 3);
                    cursor.first_deleted =
                        Some(cursor.group * GROUP_WIDTH + deleted.trailing_zeros() as usize);
                }
            }
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            let empty = controls.matching(EMPTY);
            cursor.receipt.add(compare, 1);
            cursor.groups_remaining -= 1;
            if empty != 0 || cursor.groups_remaining == 0 {
                let index = cursor
                    .first_deleted
                    .or_else(|| {
                        (empty != 0)
                            .then(|| cursor.group * GROUP_WIDTH + empty.trailing_zeros() as usize)
                    })
                    .ok_or(ProbeReserveError::Full)?;
                if !cursor.read_only {
                    self.write(index, cursor.value, cursor.fingerprint);
                    cursor.receipt.add(init_word, 1);
                }
                return Ok(Some(None));
            }
            cursor.receipt.add(arithmetic, 2);
            cursor.receipt.add(boolean, 1);
            cursor.group = (cursor.group + 1) & (self.controls.len() - 1);
        }
        Ok(None)
    }
    #[cfg(feature = "resumable-gc")]
    pub(crate) fn retain_for_gc_bounded(
        &mut self,
        cursor: &mut ProbeRetainCursor,
        budget: &mut usize,
        receipt: &mut ProbeWorkReceipt,
        mut keep: impl FnMut(u32) -> bool,
    ) -> bool {
        loop {
            if cursor.remaining == 0 {
                if cursor.next_group >= self.controls.len() {
                    return true;
                }
                if *budget < 32 {
                    return false;
                }
                cursor.active_group = cursor.next_group;
                cursor.next_group += 1;
                cursor.remaining = self.controls[cursor.active_group].occupied();
                *budget -= 32;
                receipt.add(control_compare, GROUP_WIDTH as u128);
                receipt.add(load64, 2);
                receipt.add(boolean, 4);
                receipt.add(arithmetic, 2);
                continue;
            }
            if *budget < 32 {
                return false;
            }
            let lane = cursor.remaining.trailing_zeros() as usize;
            cursor.remaining &= cursor.remaining - 1;
            let index = cursor.active_group * GROUP_WIDTH + lane;
            let value = self.handle(index);
            *budget -= 32;
            receipt.add(load64, 1);
            receipt.add(compare, 1);
            receipt.key_equality_complete = false;
            if !keep(value) {
                self.set_control(index, DELETED);
                self.len -= 1;
                self.deleted += 1;
                receipt.add(|p| &mut p.word_store_64, 2);
                receipt.add(arithmetic, 2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DELETED, INDIRECT_GROUP_UNITS, ProbeKeyEqualityReceipt, ProbeReserveError, ShapeHandleTable,
    };
    #[cfg(feature = "reserved-gc-step")]
    use super::{GROUP_WIDTH, PreparedLookup};
    #[cfg(feature = "resumable-gc")]
    use super::{ProbeRetainCursor, ProbeWorkReceipt};
    use crate::RequiredExt;
    use crate::probe_table::ProbePrimitiveReceipt;

    #[cfg(feature = "reserved-gc-step")]
    fn fixed_absent() -> ProbeKeyEqualityReceipt {
        ProbeKeyEqualityReceipt {
            equal: false,
            primitives: ProbePrimitiveReceipt::default(),
            complete: false,
        }
    }

    #[test]
    fn handle_table_preserves_exact_collisions_and_transactional_rehash() {
        let mut table = ShapeHandleTable::new();
        for id in 0..200_u32 {
            table
                .try_reserve_with(1, |_| Some(17))
                .or_invariant("reserve");
            table.insert_reserved(id, 17).or_invariant("insert");
        }
        for id in 0..200_u32 {
            assert_eq!(
                table.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
        let before = table.len();
        let bytes = table.allocated_bytes();
        let reserve = table
            .reservation_bytes(table.capacity())
            .or_invariant("reservation");
        assert!(reserve > 0);
        let mut copied = 0;
        assert_eq!(
            table.try_reserve_with(table.capacity(), |_| {
                copied += 1;
                (copied < 37).then_some(17)
            }),
            Err(ProbeReserveError::Full)
        );
        assert_eq!(copied, 37);
        assert_eq!(table.len(), before);
        assert_eq!(table.allocated_bytes(), bytes);
        for id in 0..200_u32 {
            assert_eq!(
                table.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
        table
            .try_reserve_with(table.capacity(), |_| Some(17))
            .or_invariant("rehash");
        for id in 0..200_u32 {
            assert_eq!(
                table.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
        let mut cursor = table.begin_insert_slice(17, 777).or_invariant("lookup");
        cursor.set_read_only();
        loop {
            let mut budget = INDIRECT_GROUP_UNITS;
            if let Some(found) = table
                .insert_slice_matching(&mut cursor, &mut budget, |id| ProbeKeyEqualityReceipt {
                    equal: id == 777,
                    primitives: ProbePrimitiveReceipt::default(),
                    complete: false,
                })
                .or_invariant("read-only probe")
            {
                assert_eq!(found, None);
                break;
            }
        }
        assert_eq!(table.len(), before);
        #[cfg(feature = "resumable-gc")]
        {
            let mut cursor = ProbeRetainCursor::default();
            loop {
                let mut budget = 128;
                if table.retain_for_gc_bounded(
                    &mut cursor,
                    &mut budget,
                    &mut ProbeWorkReceipt::default(),
                    |id| id % 2 == 0,
                ) {
                    break;
                }
            }
            table
                .try_reserve_with(1, |_| Some(17))
                .or_invariant("reserve");
            table.insert_reserved(999, 17).or_invariant("deleted slot");
            assert_eq!(
                table.get_matching_fingerprint(17, |id| id == 999),
                Some(999)
            );
            assert_eq!(table.get_matching_fingerprint(17, |id| id == 199), None);
        }
    }

    #[cfg(feature = "compact-node-index")]
    #[test]
    fn immutable_lookup_yields_on_collision_and_finishes_full_wrap() {
        fn equality(equal: bool) -> ProbeKeyEqualityReceipt {
            ProbeKeyEqualityReceipt {
                equal,
                primitives: ProbePrimitiveReceipt::default(),
                complete: false,
            }
        }
        let mut table = ShapeHandleTable::try_with_slots(256).or_invariant("table");
        for id in 0..224_u32 {
            table.insert_reserved(id, 17).or_invariant("insert");
        }
        let before = (table.len(), table.allocated_bytes());
        let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
        let mut short = INDIRECT_GROUP_UNITS - 1;
        assert_eq!(
            table.lookup_slice_matching(&mut cursor, &mut short, |_| equality(false)),
            None
        );
        assert_eq!(short, INDIRECT_GROUP_UNITS - 1);
        let mut slices = 0;
        let found = loop {
            let mut budget = INDIRECT_GROUP_UNITS;
            let result =
                table.lookup_slice_matching(&mut cursor, &mut budget, |id| equality(id == 223));
            assert!(budget <= INDIRECT_GROUP_UNITS);
            slices += 1;
            if let Some(found) = result {
                break found;
            }
        };
        assert_eq!(found, Some(223));
        assert!(slices > 1);
        assert_eq!((table.len(), table.allocated_bytes()), before);

        let mut bounded = table
            .begin_insert_slice(17, 0)
            .or_invariant("bounded cursor");
        let mut budget = 4096;
        assert_eq!(
            table.lookup_slice_matching(&mut bounded, &mut budget, |id| equality(id == 223)),
            None
        );
        assert_eq!(budget, 0);
        let mut budget = 4096;
        assert_eq!(
            table.lookup_slice_matching(&mut bounded, &mut budget, |id| equality(id == 223)),
            Some(Some(223))
        );
        assert!(budget <= 4096);

        let mut full = ShapeHandleTable::try_with_slots(32).or_invariant("full table");
        for id in 0..32_u32 {
            full.write(usize::try_from(id).or_invariant("id"), id, 17);
        }
        let mut miss = full.begin_insert_slice(17, 0).or_invariant("cursor");
        for group in 0..2 {
            let mut budget = INDIRECT_GROUP_UNITS;
            let result = full.lookup_slice_matching(&mut miss, &mut budget, |_| equality(false));
            assert_eq!(budget, 0);
            assert_eq!(result, if group == 0 { None } else { Some(None) });
        }
        assert_eq!(full.len(), 32);
    }

    #[cfg(feature = "reserved-gc-step")]
    #[test]
    fn prepared_scan_charges_matching_lanes_and_retains_short_progress() {
        let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("table");
        for id in 0..16_u32 {
            table.insert_reserved(id, 17).or_invariant("insert");
        }
        let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
        // Validation + control load + group bookkeeping + all 16 lane checks.
        let mut short = 32 + 32 + 64 + 16 * 32 - 1;
        let mut calls = 0;
        assert!(matches!(
            table.prepare_slot_slice(&mut cursor, &mut short, |_| {
                calls += 1;
                fixed_absent()
            }),
            Ok(None)
        ));
        assert_eq!(calls, 0);
        let mut budget = 4096;
        assert!(matches!(
            table.prepare_slot_slice(&mut cursor, &mut budget, |_| {
                calls += 1;
                fixed_absent()
            }),
            Ok(Some(PreparedLookup::Vacant(_)))
        ));
        assert_eq!(calls, 16);
        assert!(budget < 4096 - 16 * 32);
    }

    #[cfg(feature = "reserved-gc-step")]
    #[test]
    fn prepared_vacancy_is_atomic_and_rejects_stale_table() {
        let mut table = ShapeHandleTable::try_with_slots(256).or_invariant("table");
        for id in 0..200_u32 {
            table.insert_reserved(id, 17).or_invariant("insert");
        }
        let before = (table.len(), table.allocated_bytes());
        let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
        let mut short = 31;
        assert!(matches!(
            table.prepare_slot_slice(&mut cursor, &mut short, |_| fixed_absent()),
            Ok(None)
        ));
        assert_eq!(short, 31);
        let slot = loop {
            let mut budget = 4096;
            let result = table
                .prepare_slot_slice(&mut cursor, &mut budget, |_| fixed_absent())
                .or_invariant("prepare");
            assert!(budget <= 4096);
            if let Some(PreparedLookup::Vacant(slot)) = result {
                break slot;
            }
        };
        assert_eq!((table.len(), table.allocated_bytes()), before);
        table.commit_prepared(slot, 999).or_invariant("publish");
        assert_eq!(
            table.get_matching_fingerprint(17, |id| id == 999),
            Some(999)
        );

        let mut stale = table.begin_insert_slice(17, 0).or_invariant("cursor");
        let slot = loop {
            let mut budget = 4096;
            if let Some(PreparedLookup::Vacant(slot)) = table
                .prepare_slot_slice(&mut stale, &mut budget, |_| fixed_absent())
                .or_invariant("prepare")
            {
                break slot;
            }
        };
        table
            .insert_reserved(1000, 17)
            .or_invariant("intervening insert");
        let len = table.len();
        assert_eq!(
            table.commit_prepared(slot, 1001),
            Err(ProbeReserveError::WorkLimitExceeded)
        );
        assert_eq!(table.len(), len);
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 1001), None);
    }

    #[cfg(feature = "reserved-gc-step")]
    #[test]
    fn handle_revision_invalidates_on_clear_and_never_wraps() {
        let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("table");
        table.insert_reserved(7, 17).or_invariant("insert");
        let before = table.revision().or_invariant("revision");
        let mut cursor = 0;
        let mut short = GROUP_WIDTH;
        assert!(!table.clear_slice(&mut cursor, &mut short));
        assert_eq!(cursor, 0);
        assert_eq!(table.revision(), Some(before));
        let mut budget = GROUP_WIDTH + 1;
        assert!(!table.clear_slice(&mut cursor, &mut budget));
        assert_eq!(budget, 0);
        assert_ne!(table.revision(), Some(before));
        let mut remainder = GROUP_WIDTH + 1;
        assert!(table.clear_slice(&mut cursor, &mut remainder));
        table.revision = u64::MAX - 1;
        table.insert_reserved(8, 19).or_invariant("insert");
        assert_eq!(table.revision(), None);
    }

    #[test]
    fn full_wrap_terminates_and_reservation_cleans_tombstones() {
        fn full_controls() -> ShapeHandleTable {
            let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("fixture");
            for index in 0..32 {
                table.write(index, u32::try_from(index).or_invariant("id"), 17);
            }
            for index in 0..5 {
                table.set_control(index, DELETED);
            }
            table.len -= 5;
            table.deleted += 5;
            table
        }
        let mut table = full_controls();
        assert_eq!(table.reservation_bytes(1), Ok(160));
        let mut visited = 0;
        assert_eq!(
            table.get_matching_fingerprint(17, |_| {
                visited += 1;
                false
            }),
            None
        );
        assert_eq!(visited, 27);
        table
            .insert_reserved(999, 17)
            .or_invariant("full-wrap tombstone");
        assert_eq!(
            table.get_matching_fingerprint(17, |id| id == 999),
            Some(999)
        );

        let mut cleaned = full_controls();
        cleaned
            .try_reserve_with(1, |_| Some(17))
            .or_invariant("same-size cleanup");
        assert_eq!(cleaned.deleted, 0);
        assert_eq!(cleaned.len(), 27);
        for id in 5..32_u32 {
            assert_eq!(
                cleaned.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
    }
}
