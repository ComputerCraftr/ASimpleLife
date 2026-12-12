//! Request-local active results split by exact fingerprint into single-owner shards.
use super::{CanonicalJumpKey, PackedSymmetryKey};
#[cfg(test)]
use crate::probe_table::ProbeKey;
use crate::probe_table::{ProbeMode, ProbeReserveError, ProbeTable, ProbeWorkReceipt, SliceReport};

const SHARDS: usize = 64;
type Table = ProbeTable<CanonicalJumpKey, PackedSymmetryKey>;

#[derive(Debug)]
pub(super) struct ActiveIndex {
    tables: [Table; SHARDS],
    storage: usize,
    entries: usize,
}

impl ActiveIndex {
    pub(super) fn new(mode: ProbeMode) -> Self {
        Self {
            tables: std::array::from_fn(|_| Table::empty(mode)),
            storage: 0,
            entries: 0,
        }
    }
    fn shard(fingerprint: u64) -> usize {
        // Use high bits: ProbeTable itself uses the low bits for its first group.
        (fingerprint >> 58) as usize
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        // Unlike the original single inline table, the extra shard headers are
        // directly accounted as well as all backing allocations.
        self.storage + std::mem::size_of::<Self>() - std::mem::size_of::<Table>()
    }
    pub(super) fn allocated_bytes_for(&self, fingerprint: u64) -> usize {
        self.tables[Self::shard(fingerprint)].allocated_bytes()
    }
    pub(super) fn len(&self) -> usize {
        self.entries
    }
    pub(super) fn reset(&mut self) {
        for table in &mut self.tables {
            table.reset();
        }
        self.entries = 0;
    }
    pub(super) fn release_storage(&mut self) {
        for table in &mut self.tables {
            table.release_storage();
        }
        self.entries = 0;
        self.storage = 0;
    }
    pub(super) fn clear_sliced(&mut self) -> SliceReport {
        let mut report = SliceReport::default();
        for table in &mut self.tables {
            report.merge(super::cache_lifecycle::clear_reclamation_table(table));
        }
        self.entries = 0;
        report
    }
    pub(super) fn get_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Option<PackedSymmetryKey> {
        self.tables[Self::shard(fingerprint)].get_with_fingerprint(key, fingerprint)
    }
    pub(super) fn get_with_fingerprint_metered(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> (Option<PackedSymmetryKey>, ProbeWorkReceipt) {
        self.tables[Self::shard(fingerprint)].get_with_fingerprint_metered(key, fingerprint)
    }
    pub(super) fn reservation_bytes_for_insert_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Result<u128, ProbeReserveError> {
        self.tables[Self::shard(fingerprint)]
            .reservation_bytes_for_insert_with_fingerprint(key, fingerprint)
    }
    pub(super) fn try_reserve_for_metered(
        &mut self,
        fingerprint: u64,
        additional: usize,
    ) -> (Result<(), ProbeReserveError>, ProbeWorkReceipt) {
        let table = &mut self.tables[Self::shard(fingerprint)];
        let old = table.allocated_bytes();
        let result = table.try_reserve_metered(additional);
        self.storage = self.storage - old + table.allocated_bytes();
        result
    }
    pub(super) fn try_insert_with_fingerprint(
        &mut self,
        key: CanonicalJumpKey,
        fingerprint: u64,
        value: PackedSymmetryKey,
    ) -> Result<Option<PackedSymmetryKey>, ProbeReserveError> {
        let table = &mut self.tables[Self::shard(fingerprint)];
        let old_bytes = table.allocated_bytes();
        let old_len = table.len();
        let result = table.try_insert_with_fingerprint(key, fingerprint, value);
        self.storage = self.storage - old_bytes + table.allocated_bytes();
        self.entries = self.entries - old_len + table.len();
        result
    }
    #[cfg(test)]
    pub(super) fn get(&self, key: &CanonicalJumpKey) -> Option<PackedSymmetryKey> {
        self.get_with_fingerprint(key, key.fingerprint())
    }
    #[cfg(test)]
    pub(super) fn try_reserve(&mut self, additional: usize) -> Result<(), ProbeReserveError> {
        for table in &mut self.tables {
            let old = table.allocated_bytes();
            let result = table.try_reserve(additional);
            self.storage = self.storage - old + table.allocated_bytes();
            result?;
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn insert(
        &mut self,
        key: CanonicalJumpKey,
        value: PackedSymmetryKey,
    ) -> Option<PackedSymmetryKey> {
        let fingerprint = key.fingerprint();
        let table = &mut self.tables[Self::shard(fingerprint)];
        let old_bytes = table.allocated_bytes();
        let old_len = table.len();
        let result = table.insert(key, value);
        self.storage = self.storage - old_bytes + table.allocated_bytes();
        self.entries = self.entries - old_len + table.len();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalShapeId, CanonicalStructKey, NodeId, PackedNodeKey, Symmetry};

    fn key(seed: u32) -> CanonicalJumpKey {
        CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(2, [CanonicalShapeId::from_raw(seed); 4]),
            step_exp: 1,
            symmetry_admitted: false,
        }
    }

    #[test]
    fn exact_collisions_and_shard_growth_preserve_active_entries() {
        let mut index = ActiveIndex::new(ProbeMode::Mutable);
        let first = key(1);
        let second = key(2);
        let third = key(3);
        let value = PackedSymmetryKey {
            packed: PackedNodeKey::new(1, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
        };
        let same = 17_u64;
        let other = (1_u64 << 58) | same;
        for (key, hash) in [(first, same), (second, same), (third, other)] {
            let requested = index
                .reservation_bytes_for_insert_with_fingerprint(&key, hash)
                .or_invariant("reservation");
            let previous = index.allocated_bytes_for(hash);
            let (reserved, _) = index.try_reserve_for_metered(hash, 1);
            reserved.or_invariant("reserve shard");
            assert!(
                index.allocated_bytes_for(hash)
                    <= previous + usize::try_from(requested).or_invariant("request")
            );
            index
                .try_insert_with_fingerprint(key, hash, value)
                .or_invariant("insert");
        }
        assert_eq!(index.get_with_fingerprint(&first, same), Some(value));
        assert_eq!(index.get_with_fingerprint(&second, same), Some(value));
        assert_eq!(index.get_with_fingerprint(&third, other), Some(value));
        assert_eq!(index.get_with_fingerprint(&third, same), None);
        for seed in 4..132 {
            let entry = key(seed);
            let (reserved, _) = index.try_reserve_for_metered(same, 1);
            reserved.or_invariant("grow collision shard");
            index
                .try_insert_with_fingerprint(entry, same, value)
                .or_invariant("insert collision");
        }
        for seed in 4..132 {
            assert_eq!(index.get_with_fingerprint(&key(seed), same), Some(value));
        }
        assert_eq!(index.len(), 131);
        let old = index.allocated_bytes();
        assert!(index.allocated_bytes_for(same) < old);
        let _ = index.clear_sliced();
        assert_eq!(index.len(), 0);
        assert_eq!(index.get_with_fingerprint(&first, same), None);
        index.release_storage();
        assert!(index.allocated_bytes() < old);
    }
}
