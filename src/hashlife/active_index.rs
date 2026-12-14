//! Request-local active results split by exact fingerprint into single-owner shards.
use super::{CanonicalJumpKey, PackedSymmetryKey};
#[cfg(any(test, feature = "pressure-compact-active"))]
use crate::probe_table::ProbeKey;
use crate::probe_table::{ProbeMode, ProbeReserveError, ProbeWorkReceipt, SliceReport};

const SHARDS: usize = 64;
#[cfg(not(feature = "pressure-compact-active"))]
type ActiveKey = CanonicalJumpKey;
#[cfg(feature = "pressure-compact-active")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ActiveKey {
    children: [u32; 4],
    level: u32,
    step_exp: u32,
    #[cfg(feature = "authoritative-d4")]
    frames: u16,
    symmetry_admitted: bool,
}

#[cfg(feature = "pressure-compact-active")]
impl From<CanonicalJumpKey> for ActiveKey {
    fn from(key: CanonicalJumpKey) -> Self {
        Self {
            children: key.structural.children.map(super::CanonicalNodeRef::raw),
            level: key.structural.level,
            step_exp: key.step_exp,
            #[cfg(feature = "authoritative-d4")]
            frames: key
                .structural
                .children
                .iter()
                .enumerate()
                .fold(0, |bits, (i, child)| {
                    bits | (u16::from(child.frame() as u8) << (i * 3))
                }),
            symmetry_admitted: key.symmetry_admitted,
        }
    }
}

#[cfg(feature = "pressure-compact-active")]
impl ProbeKey for ActiveKey {
    // ActiveIndex always uses the explicit original jump fingerprint, including
    // for rehashing. This hash is only a fallback for generic table operations.
    fn fingerprint(&self) -> u64 {
        let mut hash = u64::from(self.level) ^ (u64::from(self.step_exp) << 32);
        for child in self.children {
            hash = hash.rotate_left(11) ^ u64::from(child);
        }
        #[cfg(feature = "authoritative-d4")]
        {
            hash ^= u64::from(self.frames);
        }
        hash ^ u64::from(self.symmetry_admitted)
    }

    fn equality_receipt(&self, other: &Self) -> crate::probe_table::ProbeKeyEqualityReceipt {
        if self.step_exp != other.step_exp {
            return super::fixed_key_equality(false, 1);
        }
        if self.symmetry_admitted != other.symmetry_admitted {
            return super::fixed_key_equality(false, 2);
        }
        if self.level != other.level {
            return super::fixed_key_equality(false, 3);
        }
        for i in 0..4 {
            let equal = self.children[i] == other.children[i];
            #[cfg(feature = "authoritative-d4")]
            let equal = equal && ((self.frames ^ other.frames) >> (3 * i)) & 7 == 0;
            if !equal {
                return super::fixed_key_equality(false, 4 + i as u128);
            }
        }
        super::fixed_key_equality(true, 7)
    }
}

#[cfg(feature = "pressure-dense-active")]
mod dense;
#[cfg(feature = "pressure-dense-active")]
use dense::DenseActive as ActiveIndexStorage;
#[cfg(not(feature = "pressure-dense-active"))]
type Table = crate::probe_table::ProbeTable<ActiveKey, PackedSymmetryKey>;

#[cfg(feature = "pressure-compact-active")]
fn active_key(key: &CanonicalJumpKey) -> ActiveKey {
    (*key).into()
}
#[cfg(not(feature = "pressure-compact-active"))]
fn active_key(key: &CanonicalJumpKey) -> ActiveKey {
    *key
}

#[cfg(not(feature = "pressure-dense-active"))]
#[derive(Debug)]
pub(super) struct ActiveIndexStorage {
    tables: [Table; SHARDS],
    storage: usize,
    entries: usize,
}

pub(super) type ActiveIndex = ActiveIndexStorage;

#[cfg(not(feature = "pressure-dense-active"))]
impl ActiveIndexStorage {
    pub(super) fn new(mode: ProbeMode) -> Self {
        Self {
            tables: std::array::from_fn(|_| Table::empty(mode)),
            storage: 0,
            entries: 0,
        }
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
        self.tables[Self::shard(fingerprint)].get_with_fingerprint(&active_key(key), fingerprint)
    }
    pub(super) fn get_with_fingerprint_metered(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> (Option<PackedSymmetryKey>, ProbeWorkReceipt) {
        self.tables[Self::shard(fingerprint)]
            .get_with_fingerprint_metered(&active_key(key), fingerprint)
    }
    pub(super) fn reservation_bytes_for_insert_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Result<u128, ProbeReserveError> {
        self.tables[Self::shard(fingerprint)]
            .reservation_bytes_for_insert_with_fingerprint(&active_key(key), fingerprint)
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
        let result = table.try_insert_with_fingerprint(active_key(&key), fingerprint, value);
        self.storage = self.storage - old_bytes + table.allocated_bytes();
        self.entries = self.entries - old_len + table.len();
        result
    }
}

impl ActiveIndexStorage {
    fn shard(fingerprint: u64) -> usize {
        // Use high bits: ProbeTable itself uses the low bits for its first group.
        (fingerprint >> 58) as usize
    }
    #[cfg(test)]
    pub(super) fn get(&self, key: &CanonicalJumpKey) -> Option<PackedSymmetryKey> {
        self.get_with_fingerprint(key, key.fingerprint())
    }
}

#[cfg(test)]
mod tests {
    use super::{ActiveIndex, ActiveKey, CanonicalJumpKey, PackedSymmetryKey, ProbeKey, ProbeMode};
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalShapeId, CanonicalStructKey, NodeId, PackedNodeKey, Symmetry};

    fn key(seed: u32) -> CanonicalJumpKey {
        CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(2, [CanonicalShapeId::from_raw(seed); 4]),
            step_exp: 1,
            symmetry_admitted: false,
        }
    }

    #[cfg(feature = "pressure-compact-active")]
    #[test]
    fn compact_active_keys_preserve_exact_equality_and_receipts() {
        let base = key(41);
        let mut variants = vec![base];
        let mut different = base;
        different.step_exp += 1;
        variants.push(different);
        different = base;
        different.symmetry_admitted = !different.symmetry_admitted;
        variants.push(different);
        different = base;
        different.structural.level += 1;
        variants.push(different);
        for i in 0..4 {
            different = base;
            different.structural.children[i] = CanonicalShapeId::from_raw(42);
            variants.push(different);
            #[cfg(feature = "authoritative-d4")]
            for frame in Symmetry::ALL {
                different = base;
                different.structural.children[i] =
                    different.structural.children[i].with_frame(frame);
                variants.push(different);
            }
        }
        for a in &variants {
            for b in &variants {
                let left = ActiveKey::from(*a);
                let right = ActiveKey::from(*b);
                assert_eq!(left == right, a == b);
                let original = a.equality_receipt(b);
                let packed = left.equality_receipt(&right);
                assert_eq!(packed.equal, original.equal);
                assert_eq!(
                    packed.primitives.logical_compare,
                    original.primitives.logical_compare
                );
            }
        }
        assert!(std::mem::size_of::<ActiveKey>() < std::mem::size_of::<CanonicalJumpKey>());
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
