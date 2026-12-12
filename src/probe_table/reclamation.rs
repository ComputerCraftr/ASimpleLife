use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SliceReport {
    pub(crate) count: usize,
    pub(crate) max_units: usize,
    pub(crate) max_elapsed_ns: u128,
}

impl SliceReport {
    pub(crate) fn observe(&mut self, units: usize, elapsed_ns: u128) {
        if units != 0 {
            self.count += 1;
            self.max_units = self.max_units.max(units);
            self.max_elapsed_ns = self.max_elapsed_ns.max(elapsed_ns);
        }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.max_units = self.max_units.max(other.max_units);
        self.max_elapsed_ns = self.max_elapsed_ns.max(other.max_elapsed_ns);
    }
}

/// State of an allocation-free insertion while an exclusive rebuild owns the table.
pub(crate) struct ProbeInsertCursor<K, V> {
    key: K,
    value: V,
    fingerprint: u64,
    group: usize,
    groups_remaining: usize,
    first_deleted: Option<usize>,
    receipt: ProbeWorkReceipt,
    #[cfg(feature = "compact-shape-index")]
    read_only: bool,
}

impl<K, V> ProbeInsertCursor<K, V> {
    pub(crate) fn take_receipt(&mut self) -> ProbeWorkReceipt {
        std::mem::take(&mut self.receipt)
    }

    #[cfg(feature = "compact-shape-index")]
    pub(crate) fn set_read_only(&mut self) {
        self.read_only = true;
    }

    #[cfg(feature = "compact-shape-index")]
    pub(crate) fn is_read_only(&self) -> bool {
        self.read_only
    }
}

impl<K: Copy + Eq, V: Copy> ProbeTable<K, V> {
    /// Clear up to `budget` control slots. The table must not be observed until
    /// this returns true, since its counters are reset only after the final slice.
    pub(crate) fn clear_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        let count = self
            .controls
            .len()
            .saturating_sub(*cursor)
            .min(*budget / GROUP_WIDTH);
        #[cfg(feature = "resumable-gc")]
        if count != 0 {
            self.touch_mutation();
        }
        self.controls[*cursor..*cursor + count].fill(ControlGroup::EMPTY);
        *cursor += count;
        *budget -= count * GROUP_WIDTH;
        if *cursor == self.controls.len() {
            self.len = 0;
            self.deleted = 0;
            true
        } else {
            false
        }
    }

    /// Start an insertion into already reserved storage, preserving any
    /// existing value. The caller holds exclusive access until completion.
    pub(crate) fn begin_insert_slice(
        &self,
        key: K,
        fingerprint: u64,
        value: V,
    ) -> Result<ProbeInsertCursor<K, V>, ProbeReserveError> {
        if self.controls.is_empty() {
            return Err(ProbeReserveError::Full);
        }
        let mut receipt = ProbeWorkReceipt::default();
        receipt.add(arithmetic, 2);
        receipt.add(boolean, 2);
        Ok(ProbeInsertCursor {
            key,
            value,
            fingerprint,
            group: group_index(fingerprint, self.controls.len()),
            groups_remaining: self.controls.len(),
            first_deleted: None,
            receipt,
            #[cfg(feature = "compact-shape-index")]
            read_only: false,
        })
    }

    /// Charge 16 slots per inspected group, including colliding fingerprints.
    pub(crate) fn insert_slice(
        &mut self,
        cursor: &mut ProbeInsertCursor<K, V>,
        budget: &mut usize,
    ) -> Result<Option<Option<V>>, ProbeReserveError>
    where
        K: ProbeKey,
    {
        let key = cursor.key;
        self.insert_slice_using(cursor, budget, GROUP_WIDTH, |stored, _| {
            stored.equality_receipt(&key)
        })
    }

    #[cfg(feature = "compact-shape-index")]
    pub(crate) fn insert_slice_matching(
        &mut self,
        cursor: &mut ProbeInsertCursor<K, V>,
        budget: &mut usize,
        equal: impl FnMut(K, V) -> ProbeKeyEqualityReceipt,
    ) -> Result<Option<Option<V>>, ProbeReserveError> {
        self.insert_slice_using(cursor, budget, INDIRECT_GROUP_UNITS, equal)
    }

    fn insert_slice_using(
        &mut self,
        cursor: &mut ProbeInsertCursor<K, V>,
        budget: &mut usize,
        group_cost: usize,
        mut equal: impl FnMut(K, V) -> ProbeKeyEqualityReceipt,
    ) -> Result<Option<Option<V>>, ProbeReserveError> {
        while *budget >= group_cost && cursor.groups_remaining != 0 {
            *budget -= group_cost;
            let controls = self.controls[cursor.group];
            cursor.receipt.add(control_compare, GROUP_WIDTH as u128);
            let mut candidates = controls.matching(tag(cursor.fingerprint));
            while candidates != 0 {
                cursor.receipt.add(compare, 1);
                cursor.receipt.add(arithmetic, 3);
                let lane = candidates.trailing_zeros() as usize;
                let index = cursor.group * GROUP_WIDTH + lane;
                let entry = self.entry(index);
                cursor.receipt.add(load64, 1);
                cursor.receipt.add(compare, 1);
                cursor.receipt.add(boolean, 1);
                if entry.fingerprint == cursor.fingerprint
                    && cursor
                        .receipt
                        .record_key_equality(equal(entry.key, entry.value))
                {
                    let previous = entry.value;
                    cursor
                        .receipt
                        .add(load64, words_for_bytes(std::mem::size_of::<V>()));
                    return Ok(Some(Some(previous)));
                }
                cursor.receipt.add(arithmetic, 1);
                cursor.receipt.add(boolean, 1);
                candidates &= candidates - 1;
            }
            cursor.receipt.add(compare, 1);
            cursor.receipt.add(compare, 1);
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
                if empty == 0 {
                    cursor.receipt.add(arithmetic, 2);
                    cursor.receipt.add(boolean, 1);
                }
                let index = cursor.first_deleted.or_else(|| {
                    (empty != 0)
                        .then(|| cursor.group * GROUP_WIDTH + empty.trailing_zeros() as usize)
                });
                let Some(index) = index else {
                    return Err(ProbeReserveError::Full);
                };
                if empty != 0 {
                    cursor.receipt.add(arithmetic, 3);
                }
                #[cfg(feature = "compact-shape-index")]
                if cursor.read_only {
                    return Ok(Some(None));
                }
                self.write_entry(
                    index,
                    Entry {
                        key: cursor.key,
                        value: cursor.value,
                        fingerprint: cursor.fingerprint,
                    },
                    tag(cursor.fingerprint),
                );
                cursor.receipt.add(
                    init_word,
                    words_for_bytes(std::mem::size_of::<Entry<K, V>>()),
                );
                cursor.receipt.add(
                    arithmetic,
                    if empty == 0 || cursor.first_deleted.is_some() {
                        2
                    } else {
                        1
                    },
                );
                return Ok(Some(None));
            }
            cursor.receipt.add(arithmetic, 2);
            cursor.receipt.add(boolean, 1);
            cursor.group = (cursor.group + 1) & (self.controls.len() - 1);
        }
        Ok(None)
    }
}
