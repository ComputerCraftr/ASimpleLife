//! Active answers live in append-only pages for the duration of a jump.
//! Growing a shard moves only handles. Its source fingerprint is preserved,
//! including when a caller deliberately supplies colliding fingerprints.
use super::{
    ActiveKey, CanonicalJumpKey, PackedSymmetryKey, ProbeKey, ProbeMode, ProbeReserveError,
    ProbeWorkReceipt, SHARDS, SliceReport, active_key,
};
use crate::hashlife::gc::GC_SLICE_UNITS;
use crate::hashlife::shape_rows::{COMPACT_FIRST_ROWS, COMPACT_ROWS_PER_SEGMENT, SegmentedRows};
use crate::probe_table::ShapeHandleTable;

#[cfg(feature = "pressure-compact-answer")]
type StoredFingerprint = [u32; 2];
#[cfg(not(feature = "pressure-compact-answer"))]
type StoredFingerprint = u64;

#[cfg(feature = "pressure-compact-answer")]
fn store_fingerprint(value: u64) -> StoredFingerprint {
    let bytes = value.to_le_bytes();
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    ]
}
#[cfg(not(feature = "pressure-compact-answer"))]
fn store_fingerprint(value: u64) -> StoredFingerprint {
    value
}
#[cfg(feature = "pressure-compact-answer")]
fn load_fingerprint(value: StoredFingerprint) -> u64 {
    u64::from(value[0]) | (u64::from(value[1]) << 32)
}
#[cfg(not(feature = "pressure-compact-answer"))]
fn load_fingerprint(value: StoredFingerprint) -> u64 {
    value
}

#[cfg(not(feature = "pressure-flat-answer"))]
#[derive(Debug, Copy, Clone)]
struct Answer {
    key: ActiveKey,
    fingerprint: StoredFingerprint,
    value: PackedSymmetryKey,
}

#[cfg(feature = "pressure-flat-answer")]
#[derive(Debug, Copy, Clone)]
struct Answer {
    fingerprint: StoredFingerprint,
    children: [u32; 4],
    level: u32,
    step_exp: u32,
    result_children: [super::super::NodeId; 4],
    result_level: u32,
    // Four 3-bit frames, the admission bit and a 3-bit result symmetry.
    flags: u16,
}

impl Answer {
    fn new(key: ActiveKey, fingerprint: u64, value: PackedSymmetryKey) -> Self {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            Self {
                key,
                fingerprint: store_fingerprint(fingerprint),
                value,
            }
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            #[cfg(feature = "authoritative-d4")]
            let frames = key.frames;
            #[cfg(not(feature = "authoritative-d4"))]
            let frames = 0;
            Self {
                fingerprint: store_fingerprint(fingerprint),
                children: key.children,
                level: key.level,
                step_exp: key.step_exp,
                result_children: value.packed.children,
                result_level: value.packed.level,
                flags: frames
                    | (u16::from(key.symmetry_admitted) << 12)
                    | ((value.symmetry as u16) << 13),
            }
        }
    }

    fn key(self) -> ActiveKey {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.key
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            ActiveKey {
                children: self.children,
                level: self.level,
                step_exp: self.step_exp,
                #[cfg(feature = "authoritative-d4")]
                frames: self.flags & 0x0fff,
                symmetry_admitted: self.flags & 0x1000 != 0,
            }
        }
    }

    fn value(self) -> PackedSymmetryKey {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.value
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            PackedSymmetryKey {
                packed: super::super::PackedNodeKey::new(self.result_level, self.result_children),
                symmetry: super::super::Symmetry::ALL[usize::from(self.flags >> 13)],
            }
        }
    }

    fn replace_value(&mut self, value: PackedSymmetryKey) -> PackedSymmetryKey {
        let previous = self.value();
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.value = value;
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            self.result_children = value.packed.children;
            self.result_level = value.packed.level;
            self.flags = (self.flags & 0x1fff) | ((value.symmetry as u16) << 13);
        }
        previous
    }
}

#[derive(Debug)]
pub(in crate::hashlife) struct DenseActive {
    tables: [ShapeHandleTable; SHARDS],
    rows: SegmentedRows<Answer, COMPACT_ROWS_PER_SEGMENT, COMPACT_FIRST_ROWS>,
    table_bytes: usize,
    #[cfg(feature = "pressure-shape-trim")]
    idle_trim: Option<usize>,
}

impl DenseActive {
    pub(in crate::hashlife) fn new(mode: ProbeMode) -> Self {
        debug_assert_eq!(mode, ProbeMode::Mutable);
        Self {
            tables: std::array::from_fn(|_| ShapeHandleTable::default()),
            rows: SegmentedRows::new(),
            table_bytes: 0,
            #[cfg(feature = "pressure-shape-trim")]
            idle_trim: None,
        }
    }
    pub(in crate::hashlife) fn allocated_bytes(&self) -> usize {
        self.table_bytes + self.rows.allocated_bytes() + size_of::<Self>()
            - size_of::<crate::probe_table::ProbeTable<CanonicalJumpKey, PackedSymmetryKey>>()
    }
    pub(in crate::hashlife) fn allocated_bytes_for(&self, fingerprint: u64) -> usize {
        // A single reservation can extend both this shard and the shared directory.
        self.tables[Self::shard(fingerprint)].allocated_bytes() + self.rows.allocated_bytes()
    }
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn len(&self) -> usize {
        self.rows.len()
    }
    pub(in crate::hashlife) fn reset(&mut self) {
        let _ = self.clear_sliced();
    }
    #[cfg(any(test, feature = "pressure-jump-backoff"))]
    pub(in crate::hashlife) fn release_storage(&mut self) {
        *self = Self::new(ProbeMode::Mutable);
    }
    #[cfg(any(
        feature = "reserved-gc-step",
        all(test, feature = "segmented-transform-storage")
    ))]
    pub(in crate::hashlife) fn begin_bounded_release(&mut self) {
        // Each of the fixed 64 shards contains only flat allocation owners.
        for table in &mut self.tables {
            table.release_storage();
        }
        self.table_bytes = 0;
        self.rows.clear();
    }

    /// Discard one shard per owned poll. Until the last shard is gone the
    /// answer rows remain intact, so cancelling the cursor is safe.
    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn release_owned_shard(
        &mut self,
        cursor: &mut usize,
        budget: &mut usize,
    ) -> bool {
        if *cursor < SHARDS && *budget != 0 && self.table_bytes == 0 {
            *budget -= 1;
            *cursor = SHARDS;
        }
        while *cursor < SHARDS && *budget > 0 {
            let table = &mut self.tables[*cursor];
            let bytes = table.allocated_bytes();
            *cursor += 1;
            *budget -= 1;
            if bytes != 0 {
                self.table_bytes -= bytes;
                table.release_storage();
                if *cursor == SHARDS {
                    self.rows.clear();
                }
                return false;
            }
        }
        if *cursor >= SHARDS {
            self.rows.clear();
            true
        } else {
            false
        }
    }

    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn release_pages_slice(&mut self, budget: &mut usize) -> bool {
        self.rows.release_unused_tail_slice(budget)
    }

    /// At a pressure safepoint, give back at most one slice of
    /// unused pages. Keep the directory and empty shards if they do not fit
    /// in this slice. Their capacity remains charged and reusable.
    #[cfg(feature = "pressure-shape-trim")]
    pub(in crate::hashlife) fn trim_idle_storage(&mut self) -> SliceReport {
        let mut report = SliceReport::default();
        if self.idle_trim.is_none() && (self.table_bytes != 0 || self.rows.allocated_bytes() != 0) {
            self.idle_trim = Some(0);
        }
        if !self.rows.is_empty() {
            if self.idle_trim.is_some() {
                self.idle_trim = Some(0);
            }
            return report;
        }
        let Some(mut cursor) = self.idle_trim else {
            return report;
        };
        let start = std::time::Instant::now();
        const IDLE_BUDGET: usize = 64;
        let mut budget = IDLE_BUDGET;
        if self.rows.release_unused_tail_slice(&mut budget) {
            while cursor < SHARDS && budget >= 3 {
                let table = &mut self.tables[cursor];
                let bytes = table.allocated_bytes();
                budget -= 3;
                cursor += 1;
                if bytes != 0 {
                    self.table_bytes -= bytes;
                    table.release_storage();
                    break;
                }
            }
            if cursor == SHARDS && budget > 0 {
                self.rows = SegmentedRows::new();
                budget -= 1;
                self.idle_trim = None;
            } else {
                self.idle_trim = Some(cursor);
            }
        }
        report.observe(IDLE_BUDGET - budget, start.elapsed().as_nanos());
        report
    }
    #[cfg(feature = "pressure-shape-trim")]
    pub(in crate::hashlife) fn idle_trim_pending(&self) -> bool {
        self.idle_trim.is_some()
    }
    pub(in crate::hashlife) fn clear_sliced(&mut self) -> SliceReport {
        let mut report = SliceReport::default();
        // No published row implies there are no live handles to clear.
        if self.rows.is_empty() {
            return report;
        }
        for table in &mut self.tables {
            // These shards are append-only within a jump. A reservation or
            // retained capacity from an earlier jump publishes no handles.
            if table.len() == 0 {
                continue;
            }
            let mut cursor = 0;
            loop {
                let mut budget = GC_SLICE_UNITS;
                let start = std::time::Instant::now();
                let done = table.clear_slice(&mut cursor, &mut budget);
                report.observe(GC_SLICE_UNITS - budget, start.elapsed().as_nanos());
                if done {
                    break;
                }
                std::thread::yield_now();
            }
        }
        self.rows.clear();
        report
    }
    fn lookup(&self, key: &ActiveKey, fingerprint: u64) -> Option<u32> {
        self.tables[Self::shard(fingerprint)].get_matching_fingerprint(fingerprint, |id| {
            let row = &self.rows[id as usize];
            load_fingerprint(row.fingerprint) == fingerprint && row.key() == *key
        })
    }
    pub(in crate::hashlife) fn get_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Option<PackedSymmetryKey> {
        self.lookup(&active_key(key), fingerprint)
            .map(|id| self.rows[id as usize].value())
    }
    pub(in crate::hashlife) fn get_with_fingerprint_metered(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> (Option<PackedSymmetryKey>, ProbeWorkReceipt) {
        let key = active_key(key);
        let (found, receipt) = self.tables[Self::shard(fingerprint)]
            .get_matching_fingerprint_metered(fingerprint, |id| {
                let row = &self.rows[id as usize];
                let mut receipt = row.key().equality_receipt(&key);
                receipt.equal &= load_fingerprint(row.fingerprint) == fingerprint;
                receipt.primitives.logical_compare += 1;
                receipt.primitives.word_load_64 += 3;
                receipt
            });
        (found.map(|id| self.rows[id as usize].value()), receipt)
    }
    pub(in crate::hashlife) fn reservation_bytes_for_insert_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Result<u128, ProbeReserveError> {
        let table = &self.tables[Self::shard(fingerprint)];
        if self.rows.len() < self.rows.capacity() && table.len() < table.capacity() {
            return Ok(0);
        }
        if self.lookup(&active_key(key), fingerprint).is_some() {
            return Ok(0);
        }
        let rows = self
            .rows
            .growth_reservation_bytes(1)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        table
            .reservation_bytes(1)?
            .checked_add(rows)
            .ok_or(ProbeReserveError::CapacityOverflow)
    }
    pub(in crate::hashlife) fn try_reserve_for_metered(
        &mut self,
        fingerprint: u64,
        additional: usize,
    ) -> (Result<(), ProbeReserveError>, ProbeWorkReceipt) {
        #[cfg(feature = "pressure-shape-trim")]
        let rows_before = self.rows.allocated_bytes();
        let table = &mut self.tables[Self::shard(fingerprint)];
        let old = table.allocated_bytes();
        // Rehash and allocator work is not metered by the handle table.
        let receipt = ProbeWorkReceipt {
            key_equality_complete: false,
            ..Default::default()
        };
        let result = self
            .rows
            .try_reserve_exact(additional)
            .map_err(|_| ProbeReserveError::Allocation)
            .and_then(|()| {
                table.try_reserve_with(additional, |id| {
                    self.rows
                        .get(id as usize)
                        .map(|row| load_fingerprint(row.fingerprint))
                })
            });
        self.table_bytes = self.table_bytes - old + table.allocated_bytes();
        #[cfg(feature = "pressure-shape-trim")]
        if self.idle_trim.is_some()
            && (old != table.allocated_bytes() || rows_before != self.rows.allocated_bytes())
        {
            self.idle_trim = Some(0);
        }
        (result, receipt)
    }
    pub(in crate::hashlife) fn try_insert_with_fingerprint(
        &mut self,
        key: CanonicalJumpKey,
        fingerprint: u64,
        value: PackedSymmetryKey,
    ) -> Result<Option<PackedSymmetryKey>, ProbeReserveError> {
        let key = active_key(&key);
        if let Some(id) = self.lookup(&key, fingerprint) {
            return Ok(Some(self.rows[id as usize].replace_value(value)));
        }
        let table = &self.tables[Self::shard(fingerprint)];
        if self.rows.len() == self.rows.capacity() || table.len() >= table.capacity() {
            return Err(ProbeReserveError::Full);
        }
        let id = u32::try_from(self.rows.len()).map_err(|_| ProbeReserveError::CapacityOverflow)?;
        self.rows.push(Answer::new(key, fingerprint, value));
        if let Err(err) = self.tables[Self::shard(fingerprint)].insert_reserved(id, fingerprint) {
            self.rows.pop();
            return Err(err);
        }
        Ok(None)
    }
}

#[cfg(test)]
#[path = "dense_tests.rs"]
mod tests;
