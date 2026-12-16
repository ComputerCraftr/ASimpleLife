use super::{
    DELETED, EMPTY, Entry, GROUP_WIDTH, ProbeKey, ProbeMode, ProbeReserveError, ProbeTable,
    SliceReport, group_index, is_full, tag, words_for_bytes,
};

/// Resume an exclusively owned retaining scan at a control-group boundary or
/// within the occupied lanes of a group. Optional callers must additionally
/// reject the cursor if the table mutation revision changes between polls.
#[cfg(feature = "resumable-gc")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeRetainCursor {
    pub(super) next_group: usize,
    pub(super) active_group: usize,
    pub(super) remaining: u16,
    #[cfg(feature = "compact-shape-index")]
    pub(super) shape_cleanup_pending: bool,
    #[cfg(feature = "compact-shape-index")]
    pub(super) shape_cleanup_mask: u16,
    #[cfg(feature = "future-memory-audit")]
    pub(super) reclaimed_tombstones: u64,
}

#[cfg(all(feature = "resumable-gc", feature = "future-memory-audit"))]
impl ProbeRetainCursor {
    pub(crate) fn take_reclaimed_tombstones(&mut self) -> u64 {
        std::mem::take(&mut self.reclaimed_tombstones)
    }
}

#[cfg(all(test, feature = "resumable-gc"))]
impl ProbeRetainCursor {
    pub(crate) fn has_progress(&self) -> bool {
        self.next_group != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProbePrimitiveReceipt {
    pub(crate) logical_scalar_arithmetic: u128,
    pub(crate) logical_boolean: u128,
    pub(crate) logical_compare: u128,
    pub(crate) word_load_64: u128,
    pub(crate) word_store_64: u128,
    pub(crate) control_byte_compare: u128,
    pub(crate) init_word: u128,
    pub(crate) copy_word: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeKeyEqualityReceipt {
    pub(crate) equal: bool,
    pub(crate) primitives: ProbePrimitiveReceipt,
    pub(crate) complete: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeWorkReceipt {
    pub(crate) primitives: ProbePrimitiveReceipt,
    pub(crate) allocator_calls: u128,
    pub(crate) allocated_bytes: u128,
    pub(crate) full_key_confirmations: u128,
    // Also false when a metered operation invokes an unmetered caller predicate.
    pub(crate) key_equality_complete: bool,
    pub(crate) overflowed: bool,
}

impl Default for ProbeWorkReceipt {
    fn default() -> Self {
        Self {
            primitives: ProbePrimitiveReceipt::default(),
            allocator_calls: 0,
            allocated_bytes: 0,
            full_key_confirmations: 0,
            key_equality_complete: true,
            overflowed: false,
        }
    }
}

impl ProbeWorkReceipt {
    pub(super) fn add(
        &mut self,
        target: fn(&mut ProbePrimitiveReceipt) -> &mut u128,
        amount: u128,
    ) {
        let field = target(&mut self.primitives);
        if let Some(value) = field.checked_add(amount) {
            *field = value;
        } else {
            self.overflowed = true;
        }
    }

    pub(super) fn merge(&mut self, other: Self) {
        macro_rules! merge_field {
            ($field:ident) => {
                if let Some(value) = self.primitives.$field.checked_add(other.primitives.$field) {
                    self.primitives.$field = value;
                } else {
                    self.overflowed = true;
                }
            };
        }
        merge_field!(logical_scalar_arithmetic);
        merge_field!(logical_boolean);
        merge_field!(logical_compare);
        merge_field!(word_load_64);
        merge_field!(word_store_64);
        merge_field!(control_byte_compare);
        merge_field!(init_word);
        merge_field!(copy_word);
        for (target, amount) in [
            (&mut self.allocator_calls, other.allocator_calls),
            (&mut self.allocated_bytes, other.allocated_bytes),
            (
                &mut self.full_key_confirmations,
                other.full_key_confirmations,
            ),
        ] {
            if let Some(value) = target.checked_add(amount) {
                *target = value;
            } else {
                self.overflowed = true;
            }
        }
        self.key_equality_complete &= other.key_equality_complete;
        self.overflowed |= other.overflowed;
    }

    pub(super) fn record_key_equality(&mut self, equality: ProbeKeyEqualityReceipt) -> bool {
        self.full_key_confirmations =
            self.full_key_confirmations
                .checked_add(1)
                .unwrap_or_else(|| {
                    self.overflowed = true;
                    u128::MAX
                });
        self.merge(Self {
            primitives: equality.primitives,
            key_equality_complete: equality.complete,
            ..Self::default()
        });
        equality.equal
    }
}

fn checked_primitive_total(primitives: ProbePrimitiveReceipt) -> Option<u128> {
    [
        primitives.logical_scalar_arithmetic,
        primitives.logical_boolean,
        primitives.logical_compare,
        primitives.word_load_64,
        primitives.word_store_64,
        primitives.control_byte_compare,
        primitives.init_word,
        primitives.copy_word,
    ]
    .into_iter()
    .try_fold(0_u128, u128::checked_add)
}

pub(super) fn fits_budget(primitives: ProbePrimitiveReceipt, remaining: u128) -> bool {
    checked_primitive_total(primitives).is_some_and(|total| total <= remaining)
}

pub(super) fn consume_actual(
    primitives: ProbePrimitiveReceipt,
    remaining: &mut u128,
) -> Result<(), ProbeReserveError> {
    let Some(total) = checked_primitive_total(primitives) else {
        return Err(ProbeReserveError::WorkLimitExceeded);
    };
    let Some(next) = remaining.checked_sub(total) else {
        return Err(ProbeReserveError::WorkLimitExceeded);
    };
    *remaining = next;
    Ok(())
}

pub(super) fn charge_bounded(
    receipt: &mut ProbeWorkReceipt,
    remaining: &mut u128,
    primitives: ProbePrimitiveReceipt,
) -> Result<(), ProbeReserveError> {
    let Some(total) = checked_primitive_total(primitives) else {
        return Err(ProbeReserveError::WorkLimitExceeded);
    };
    if total > *remaining {
        return Err(ProbeReserveError::WorkLimitExceeded);
    }
    *remaining -= total;
    receipt.merge(ProbeWorkReceipt {
        primitives,
        key_equality_complete: false,
        ..ProbeWorkReceipt::default()
    });
    Ok(())
}

pub(super) fn arithmetic(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.logical_scalar_arithmetic
}
pub(super) fn boolean(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.logical_boolean
}
pub(super) fn compare(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.logical_compare
}
pub(super) fn load64(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.word_load_64
}
pub(super) fn control_compare(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.control_byte_compare
}
pub(super) fn init_word(receipt: &mut ProbePrimitiveReceipt) -> &mut u128 {
    &mut receipt.init_word
}

impl<K: ProbeKey, V: Copy> ProbeTable<K, V> {
    pub(crate) fn try_insert_with_fingerprint_metered(
        &mut self,
        key: K,
        fingerprint: u64,
        value: V,
    ) -> (Result<Option<V>, ProbeReserveError>, ProbeWorkReceipt) {
        let mut receipt = ProbeWorkReceipt::default();
        let rehash = match self.rehash_slots_for(1) {
            Ok(value) => value,
            Err(error) => return (Err(error), receipt),
        };
        if rehash.is_some()
            && let Some(index) = self.find_index_metered(&key, fingerprint, &mut receipt)
        {
            let entry = self.entry_mut(index);
            let previous = entry.value;
            entry.value = value;
            receipt.add(load64, words_for_bytes(std::mem::size_of::<V>()));
            receipt.add(
                |p| &mut p.word_store_64,
                words_for_bytes(std::mem::size_of::<V>()),
            );
            return (Ok(Some(previous)), receipt);
        }
        let (reserved, reserve_receipt) = self.try_reserve_metered(1);
        receipt.merge(reserve_receipt);
        if let Err(error) = reserved {
            return (Err(error), receipt);
        }
        let expected_tag = tag(fingerprint);
        let mut group = group_index(fingerprint, self.controls.len());
        let mut first_deleted = None;
        receipt.add(arithmetic, 2);
        receipt.add(boolean, 2);
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(expected_tag);
            loop {
                receipt.add(compare, 1);
                if candidates == 0 {
                    break;
                }
                receipt.add(arithmetic, 3);
                let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let entry = self.entry_mut(index);
                receipt.add(load64, 1);
                receipt.add(compare, 1);
                receipt.add(boolean, 1);
                if entry.fingerprint == fingerprint
                    && receipt.record_key_equality(entry.key.equality_receipt(&key))
                {
                    let previous = entry.value;
                    entry.value = value;
                    receipt.add(load64, words_for_bytes(std::mem::size_of::<V>()));
                    receipt.add(
                        |p| &mut p.word_store_64,
                        words_for_bytes(std::mem::size_of::<V>()),
                    );
                    return (Ok(Some(previous)), receipt);
                }
                receipt.add(arithmetic, 1);
                receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            receipt.add(compare, 1);
            if first_deleted.is_none() {
                receipt.add(control_compare, GROUP_WIDTH as u128);
                let deleted = controls.matching(DELETED);
                receipt.add(compare, 1);
                if deleted != 0 {
                    receipt.add(arithmetic, 3);
                    first_deleted = Some(group * GROUP_WIDTH + deleted.trailing_zeros() as usize);
                }
            }
            receipt.add(control_compare, GROUP_WIDTH as u128);
            let empty = controls.matching(EMPTY);
            receipt.add(compare, 1);
            if empty != 0 {
                receipt.add(arithmetic, 3);
                let index =
                    first_deleted.unwrap_or(group * GROUP_WIDTH + empty.trailing_zeros() as usize);
                self.write_entry(
                    index,
                    Entry {
                        key,
                        value,
                        fingerprint,
                    },
                    expected_tag,
                );
                receipt.add(
                    init_word,
                    words_for_bytes(std::mem::size_of::<Entry<K, V>>()),
                );
                receipt.add(arithmetic, if first_deleted.is_some() { 2 } else { 1 });
                return (Ok(None), receipt);
            }
            receipt.add(arithmetic, 2);
            receipt.add(boolean, 1);
            group = (group + 1) & (self.controls.len() - 1);
        }
        let Some(index) = first_deleted else {
            return (Err(ProbeReserveError::Full), receipt);
        };
        self.write_entry(
            index,
            Entry {
                key,
                value,
                fingerprint,
            },
            expected_tag,
        );
        receipt.add(
            init_word,
            words_for_bytes(std::mem::size_of::<Entry<K, V>>()),
        );
        receipt.add(arithmetic, 2);
        (Ok(None), receipt)
    }

    fn find_index_metered(
        &self,
        key: &K,
        fingerprint: u64,
        receipt: &mut ProbeWorkReceipt,
    ) -> Option<usize> {
        if self.controls.is_empty() {
            return None;
        }
        receipt.add(arithmetic, 2);
        receipt.add(boolean, 2);
        let mut group = group_index(fingerprint, self.controls.len());
        let expected_tag = tag(fingerprint);
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(expected_tag);
            loop {
                receipt.add(compare, 1);
                if candidates == 0 {
                    break;
                }
                receipt.add(arithmetic, 3);
                let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let entry = self.entry(index);
                receipt.add(load64, 1);
                receipt.add(compare, 1);
                receipt.add(boolean, 1);
                if entry.fingerprint == fingerprint
                    && receipt.record_key_equality(entry.key.equality_receipt(key))
                {
                    return Some(index);
                }
                receipt.add(arithmetic, 1);
                receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            receipt.add(control_compare, GROUP_WIDTH as u128);
            receipt.add(compare, 1);
            if controls.matching(EMPTY) != 0 {
                return None;
            }
            receipt.add(arithmetic, 2);
            receipt.add(boolean, 1);
            group = (group + 1) & (self.controls.len() - 1);
        }
        None
    }

    pub(crate) fn remove_metered(&mut self, key: &K) -> (Option<V>, ProbeWorkReceipt) {
        let mut receipt = ProbeWorkReceipt::default();
        if !matches!(self.mode, ProbeMode::Mutable | ProbeMode::Scratch) {
            return (None, receipt);
        }
        let Some(index) = self.find_index_metered(key, key.fingerprint(), &mut receipt) else {
            return (None, receipt);
        };
        let value = self.entry(index).value;
        self.set_control(index, DELETED);
        self.len -= 1;
        self.deleted += 1;
        receipt.add(load64, words_for_bytes(std::mem::size_of::<V>()));
        receipt.add(arithmetic, 2);
        receipt.add(|p| &mut p.word_store_64, 2);
        (Some(value), receipt)
    }
}

impl<K: Copy + Eq, V: Copy> ProbeTable<K, V> {
    /// Remove optional entries using tombstones, leaving a valid table after
    /// every slice. The caller must retain exclusive access across slices.
    #[cfg(feature = "resumable-gc")]
    pub(crate) fn discard_gc_slice(
        &mut self,
        cursor: &mut ProbeRetainCursor,
        budget: &mut usize,
        expected_revision: &mut Option<u64>,
    ) -> (bool, ProbeWorkReceipt, usize) {
        let mut receipt = ProbeWorkReceipt::default();
        if self.mutation_revision == u64::MAX
            || expected_revision.is_some_and(|revision| revision != self.mutation_revision)
        {
            *budget = (*budget).saturating_sub(16);
            return (true, receipt, 0);
        }
        if self.len == 0 {
            if *budget < 16 {
                return (false, receipt, 0);
            }
            let released = self.allocated_bytes();
            if released != 0 {
                self.release_storage();
            }
            *budget -= 16;
            return (true, receipt, released);
        }
        let done = self.retain_for_gc_charged(cursor, budget, &mut receipt, 16, |_, _| false);
        *expected_revision = Some(self.mutation_revision);
        if !done {
            return (false, receipt, 0);
        }
        if self.len != 0 {
            return (true, receipt, 0);
        }
        if *budget < 16 {
            return (false, receipt, 0);
        }
        let released = self.allocated_bytes();
        if released != 0 {
            self.release_storage();
        }
        *budget -= 16;
        (true, receipt, released)
    }

    /// Predicate work is external to the table and must be accounted separately.
    /// Resume a retaining scan without rebuilding the table. The caller must
    /// keep the table and the predicate's underlying graph stable across polls.
    #[cfg(all(
        feature = "resumable-gc",
        any(test, not(feature = "compact-node-index"))
    ))]
    pub(crate) fn retain_for_gc_bounded(
        &mut self,
        cursor: &mut ProbeRetainCursor,
        budget: &mut usize,
        receipt: &mut ProbeWorkReceipt,
        keep: impl FnMut(K, V) -> bool,
    ) -> bool {
        // Reserve room for the bounded predicate as well as the table visit.
        self.retain_for_gc_charged(cursor, budget, receipt, 32, keep)
    }

    #[cfg(feature = "resumable-gc")]
    fn retain_for_gc_charged(
        &mut self,
        cursor: &mut ProbeRetainCursor,
        budget: &mut usize,
        receipt: &mut ProbeWorkReceipt,
        units_per_entry: usize,
        mut keep: impl FnMut(K, V) -> bool,
    ) -> bool {
        const GROUP_UNITS: usize = 32;
        let mut groups = 0_u128;
        let mut visited = 0_u128;
        let mut removed = 0_u128;
        let done = loop {
            if cursor.remaining == 0 {
                if cursor.next_group >= self.controls.len() {
                    break true;
                }
                if *budget < GROUP_UNITS {
                    break false;
                }
                let controls = self.controls[cursor.next_group];
                let mut reclaimable = if controls.matching(EMPTY) != 0 {
                    controls.matching(DELETED)
                } else {
                    0
                };
                let cost = GROUP_UNITS + usize::from(reclaimable != 0) * GROUP_UNITS;
                if *budget < cost {
                    break false;
                }
                if reclaimable != 0 {
                    *budget -= GROUP_UNITS;
                    receipt.add(control_compare, GROUP_WIDTH as u128);
                    while reclaimable != 0 {
                        let lane = reclaimable.trailing_zeros() as usize;
                        reclaimable &= reclaimable - 1;
                        self.set_control(cursor.next_group * GROUP_WIDTH + lane, EMPTY);
                        self.deleted -= 1;
                        #[cfg(feature = "future-memory-audit")]
                        {
                            cursor.reclaimed_tombstones =
                                cursor.reclaimed_tombstones.saturating_add(1);
                        }
                        receipt.add(|p| &mut p.word_store_64, 1);
                        receipt.add(arithmetic, 1);
                    }
                }
                cursor.active_group = cursor.next_group;
                cursor.next_group += 1;
                cursor.remaining = self.controls[cursor.active_group].occupied();
                *budget -= GROUP_UNITS;
                groups += 1;
                continue;
            }
            if *budget < units_per_entry {
                break false;
            }
            let lane = cursor.remaining.trailing_zeros() as usize;
            cursor.remaining &= cursor.remaining - 1;
            let index = cursor.active_group * GROUP_WIDTH + lane;
            let entry = *self.entry(index);
            *budget -= units_per_entry;
            visited += 1;
            if !keep(entry.key, entry.value) {
                self.set_control(index, DELETED);
                self.len -= 1;
                self.deleted += 1;
                removed += 1;
            }
        };
        receipt.add(
            load64,
            groups * 2 + visited * words_for_bytes(std::mem::size_of::<Entry<K, V>>()),
        );
        receipt.add(control_compare, groups * GROUP_WIDTH as u128);
        receipt.add(boolean, groups * 4);
        receipt.add(arithmetic, groups * 2 + removed * 2);
        receipt.add(compare, visited);
        receipt.add(|p| &mut p.word_store_64, removed * 2);
        if visited != 0 {
            receipt.key_equality_complete = false;
        }
        done
    }

    /// Predicate work is external to the table and must be accounted separately.
    pub(crate) fn retain_for_gc_observed(
        &mut self,
        mut keep: impl FnMut(K, V) -> bool,
    ) -> (ProbeWorkReceipt, SliceReport) {
        let mut receipt = ProbeWorkReceipt::default();
        let mut slices = SliceReport::default();
        let mut cursor = 0;
        while cursor < self.entries.len() {
            let before = cursor;
            let started = std::time::Instant::now();
            self.retain_for_gc_slice(&mut cursor, 4096, &mut receipt, &mut keep);
            slices.observe(cursor - before, started.elapsed().as_nanos());
            if cursor < self.entries.len() {
                std::thread::yield_now();
            }
        }
        (receipt, slices)
    }

    fn retain_for_gc_slice(
        &mut self,
        cursor: &mut usize,
        limit: usize,
        receipt: &mut ProbeWorkReceipt,
        keep: &mut impl FnMut(K, V) -> bool,
    ) {
        let end = cursor.saturating_add(limit).min(self.entries.len());
        while *cursor < end {
            let index = *cursor;
            *cursor += 1;
            receipt.add(control_compare, 1);
            if !is_full(self.control(index)) {
                continue;
            }
            let entry = *self.entry(index);
            receipt.add(load64, words_for_bytes(std::mem::size_of::<Entry<K, V>>()));
            receipt.add(compare, 1);
            receipt.key_equality_complete = false;
            if !keep(entry.key, entry.value) {
                self.set_control(index, DELETED);
                self.len -= 1;
                self.deleted += 1;
                receipt.add(arithmetic, 2);
                receipt.add(|p| &mut p.word_store_64, 2);
            }
        }
    }

    pub(crate) fn retain_observed(
        &mut self,
        keep: impl FnMut(K, V) -> bool,
    ) -> (bool, ProbeWorkReceipt, SliceReport) {
        if self.mode == ProbeMode::AppendOnly {
            return (false, ProbeWorkReceipt::default(), SliceReport::default());
        }
        let (receipt, slices) = self.retain_for_gc_observed(keep);
        (true, receipt, slices)
    }
}
impl<K: Copy + Eq, V: Copy> ProbeTable<K, V> {
    pub(super) fn insert_known_unique_metered_bounded(
        &mut self,
        entry: Entry<K, V>,
        remaining: &mut u128,
        receipt: &mut ProbeWorkReceipt,
    ) -> Result<(), ProbeReserveError> {
        charge_bounded(
            receipt,
            remaining,
            ProbePrimitiveReceipt {
                logical_scalar_arithmetic: 2,
                logical_boolean: 2,
                ..ProbePrimitiveReceipt::default()
            },
        )?;
        let expected_tag = tag(entry.fingerprint);
        let mut group = group_index(entry.fingerprint, self.controls.len());
        for _ in 0..self.controls.len() {
            charge_bounded(
                receipt,
                remaining,
                ProbePrimitiveReceipt {
                    logical_compare: 1,
                    control_byte_compare: GROUP_WIDTH as u128,
                    ..ProbePrimitiveReceipt::default()
                },
            )?;
            let empty = self.controls[group].matching(EMPTY);
            if empty != 0 {
                charge_bounded(
                    receipt,
                    remaining,
                    ProbePrimitiveReceipt {
                        logical_scalar_arithmetic: 3,
                        init_word: words_for_bytes(std::mem::size_of::<Entry<K, V>>()),
                        ..ProbePrimitiveReceipt::default()
                    },
                )?;
                let index = group * GROUP_WIDTH + empty.trailing_zeros() as usize;
                self.entries[index].write(entry);
                self.set_control(index, expected_tag);
                self.len += 1;
                return Ok(());
            }
            charge_bounded(
                receipt,
                remaining,
                ProbePrimitiveReceipt {
                    logical_scalar_arithmetic: 2,
                    logical_boolean: 1,
                    ..ProbePrimitiveReceipt::default()
                },
            )?;
            group = (group + 1) & (self.controls.len() - 1);
        }
        Err(ProbeReserveError::Full)
    }
}
