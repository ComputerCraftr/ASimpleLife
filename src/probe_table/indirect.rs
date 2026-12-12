//! Exact indirect probes: the caller supplies equality against owned records.
use super::*;

impl<K: Copy + Eq, V: Copy> ProbeTable<K, V> {
    pub(crate) fn get_matching_fingerprint_metered(
        &self,
        fingerprint: u64,
        mut equal: impl FnMut(V) -> ProbeKeyEqualityReceipt,
    ) -> (Option<V>, ProbeWorkReceipt) {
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
                let entry = self.entry(index);
                receipt.add(load64, 1);
                receipt.add(compare, 1);
                receipt.add(boolean, 1);
                if entry.fingerprint == fingerprint
                    && receipt.record_key_equality(equal(entry.value))
                {
                    return (Some(entry.value), receipt);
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

    pub(crate) fn get_matching_fingerprint(
        &self,
        fingerprint: u64,
        mut equal: impl FnMut(V) -> bool,
    ) -> Option<V> {
        if self.controls.is_empty() {
            return None;
        }
        let mut group = group_index(fingerprint, self.controls.len());
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            let mut candidates = controls.matching(tag(fingerprint));
            while candidates != 0 {
                let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                let entry = self.entry(index);
                if entry.fingerprint == fingerprint && equal(entry.value) {
                    return Some(entry.value);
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

    /// The caller must have established exact-key absence before this call.
    pub(crate) fn try_insert_unique_fingerprint(
        &mut self,
        key: K,
        value: V,
        fingerprint: u64,
    ) -> Result<(), ProbeReserveError> {
        self.try_reserve(1)?;
        let mut group = group_index(fingerprint, self.controls.len());
        let mut first_deleted = None;
        for _ in 0..self.controls.len() {
            let controls = self.controls[group];
            if first_deleted.is_none() {
                let deleted = controls.matching(DELETED);
                if deleted != 0 {
                    first_deleted = Some(group * GROUP_WIDTH + deleted.trailing_zeros() as usize);
                }
            }
            let empty = controls.matching(EMPTY);
            if empty != 0 {
                let index =
                    first_deleted.unwrap_or(group * GROUP_WIDTH + empty.trailing_zeros() as usize);
                self.write_entry(
                    index,
                    Entry {
                        key,
                        value,
                        fingerprint,
                    },
                    tag(fingerprint),
                );
                return Ok(());
            }
            group = (group + 1) & (self.controls.len() - 1);
        }
        let index = first_deleted.ok_or(ProbeReserveError::Full)?;
        self.write_entry(
            index,
            Entry {
                key,
                value,
                fingerprint,
            },
            tag(fingerprint),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_indirect_collisions_survive_slices_rehash_and_tombstones() {
        let mut table = ProbeTable::<(), u32>::new(ProbeMode::AppendOnly);
        for id in 0..200 {
            table
                .try_insert_unique_fingerprint((), id, 17)
                .or_invariant("insert test row");
        }
        for id in 0..200 {
            assert_eq!(
                table.get_matching_fingerprint(17, |stored| stored == id),
                Some(id)
            );
        }
        let cloned = table.clone();
        assert_eq!(cloned.len(), table.len());
        for id in 0..200 {
            assert_eq!(
                cloned.get_matching_fingerprint(17, |stored| stored == id),
                Some(id)
            );
        }
        assert_eq!(
            table.get_matching_fingerprint(17, |stored| stored == 999),
            None
        );
        let mut cursor = table
            .begin_insert_slice((), 17, 999)
            .or_invariant("start test insertion");
        let mut slices = 0;
        loop {
            let mut budget = INDIRECT_GROUP_UNITS;
            let result = table
                .insert_slice_matching(&mut cursor, &mut budget, |_, id| ProbeKeyEqualityReceipt {
                    equal: id == 199,
                    primitives: ProbePrimitiveReceipt::default(),
                    complete: false,
                })
                .or_invariant("test insertion has capacity");
            assert_eq!(budget, 0);
            slices += 1;
            if let Some(found) = result {
                assert_eq!(found, Some(199));
                break;
            }
        }
        assert!(slices > 1);
        let before = table.len();
        let mut lookup = table
            .begin_insert_slice((), 17, 777)
            .or_invariant("start lookup");
        lookup.set_read_only();
        loop {
            let mut budget = INDIRECT_GROUP_UNITS;
            let result = table
                .insert_slice_matching(&mut lookup, &mut budget, |_, id| ProbeKeyEqualityReceipt {
                    equal: id == 777,
                    primitives: ProbePrimitiveReceipt::default(),
                    complete: false,
                })
                .or_invariant("lookup has capacity");
            if let Some(found) = result {
                assert_eq!(found, None);
                break;
            }
        }
        assert_eq!(table.len(), before);
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 777), None);
        #[cfg(feature = "resumable-gc")]
        let mut retain = ProbeRetainCursor::default();
        #[cfg(feature = "resumable-gc")]
        loop {
            let mut budget = 128;
            if table.retain_for_gc_bounded(
                &mut retain,
                &mut budget,
                &mut ProbeWorkReceipt::default(),
                |_, id| id % 2 == 0,
            ) {
                break;
            }
        }
        #[cfg(not(feature = "resumable-gc"))]
        table.retain_for_gc_observed(|_, id| id % 2 == 0);
        table
            .try_insert_unique_fingerprint((), 999, 17)
            .or_invariant("reuse deleted slot");
        assert_eq!(
            table.get_matching_fingerprint(17, |stored| stored == 999),
            Some(999)
        );
        assert_eq!(
            table.get_matching_fingerprint(17, |stored| stored == 199),
            None
        );
    }
}
