mod compaction;
#[cfg(feature = "reserved-gc-step")]
mod pooled_access;
mod storage;
#[cfg(not(feature = "pooled-loader-scratch"))]
type ByteColumn = Box<[u8]>;
#[cfg(not(feature = "pooled-loader-scratch"))]
type ChildColumn = Box<[NodeId]>;
#[cfg(not(feature = "pooled-loader-scratch"))]
type PopulationColumn = Box<[u64]>;
#[cfg(not(feature = "pooled-loader-scratch"))]
type U32Column = Box<[u32]>;
use std::collections::TryReserveError;
use std::mem::size_of;

use crate::RequiredExt;
use crate::hashing::{hash_leaf_population, hash_u64_words_with_level};

use super::{CanonicalNodeRef, NodeId, PackedNodeKey, PopulationCount, PopulationStat};

#[cfg(feature = "pooled-loader-scratch")]
pub(in crate::hashlife) mod block_pool;

#[cfg(feature = "reserved-gc-step")]
mod prepared_columns;
#[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
pub(in crate::hashlife) use prepared_columns::COMMIT_SEGMENT_LIMIT;
#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) use prepared_columns::PreparedNodeColumns;
#[cfg(feature = "reserved-gc-step")]
mod prepared_segment;
#[cfg(feature = "reserved-gc-step")]
mod slot_search;
#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) use slot_search::{ReusableSlotCursor, SlotSearchPoll};

pub(super) const NODE_SEGMENT_SHIFT: usize = 12;
pub(super) const NODE_SEGMENT_LEN: usize = 1 << NODE_SEGMENT_SHIFT;
const NODE_SEGMENT_MASK: usize = NODE_SEGMENT_LEN - 1;
const POPULATION_SATURATED: u8 = 1;
#[cfg(feature = "resumable-gc")]
const SLOT_FREE: u32 = 1 << 31;

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct LoanTile {
    pub(in crate::hashlife) key_words: [u64; 2],
    pub(in crate::hashlife) payload: u64,
}

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct ShapePoolClaim {
    offset: usize,
    words: usize,
    epoch: u64,
    serial: u64,
}

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Debug)]
enum PopulationColumn {
    Owned(Box<[u64]>),
    Pooled(usize),
}

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Debug)]
enum ChildColumn {
    Owned(Box<[NodeId]>),
    Pooled(usize),
}

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Debug)]
enum ByteColumn {
    Owned(Box<[u8]>),
    Pooled(usize),
}

#[cfg(feature = "pooled-loader-scratch")]
#[derive(Debug)]
enum U32Column {
    Owned(Box<[u32]>),
    Pooled(usize),
}

#[derive(Debug)]
struct NodeSegment {
    levels: ByteColumn,
    population_los: PopulationColumn,
    population_his: PopulationColumn,
    // Bit 0 is population saturation. Bits 1–3 are the occurrence frame.
    flags: ByteColumn,
    nws: ChildColumn,
    nes: ChildColumn,
    sws: ChildColumn,
    ses: ChildColumn,
    #[cfg(not(feature = "compact-arena-fingerprint"))]
    fingerprints: Box<[u64]>,
    orbit_words: U32Column,
    mark_words: PopulationColumn,
    remap: ChildColumn,
    #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
    generations: Box<[u32]>,
    #[cfg(feature = "pooled-loader-scratch")]
    generations: U32Column,
    #[cfg(feature = "resumable-gc")]
    free_words: [u64; NODE_SEGMENT_LEN / 64],
    #[cfg(feature = "resumable-gc")]
    free_summary: u64,
    #[cfg(feature = "resumable-gc")]
    free_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NodeAllocationReceipt {
    pub(super) attempts: u128,
    pub(super) bytes: u128,
    pub(super) initialized_words: u128,
    /// Extra capacity while constructing headers and segments, including a
    /// logical old/new header overlap. Partial segments are included on error.
    pub(super) peak_extra_bytes: u128,
    current_extra_bytes: u128,
}

fn zeroed_boxed_slice<T: Copy + Default>(
    receipt: &mut NodeAllocationReceipt,
) -> Result<Box<[T]>, TryReserveError> {
    zeroed_boxed_len(NODE_SEGMENT_LEN, T::default(), receipt)
}

fn zeroed_boxed_len<T: Copy>(
    len: usize,
    value: T,
    receipt: &mut NodeAllocationReceipt,
) -> Result<Box<[T]>, TryReserveError> {
    let mut values = Vec::new();
    receipt.record_vec_attempt::<T>(len);
    values.try_reserve_exact(len)?;
    let capacity_bytes = (values.capacity() as u128).saturating_mul(size_of::<T>() as u128);
    let boxed_bytes = (len as u128).saturating_mul(size_of::<T>() as u128);
    receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(capacity_bytes);
    receipt.peak_extra_bytes = receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
    values.resize(len, value);
    receipt.record_initialized::<T>(len);
    let values = values.into_boxed_slice();
    receipt.current_extra_bytes = receipt
        .current_extra_bytes
        .saturating_sub(capacity_bytes.saturating_sub(boxed_bytes));
    Ok(values)
}

#[derive(Debug, Default)]
pub(super) struct NodeColumns {
    #[cfg(feature = "future-memory-audit")]
    quadrant_reads: std::sync::atomic::AtomicU64,
    #[cfg(feature = "reserved-gc-step")]
    pub(super) join_workspace: Vec<super::node::join_preflight::JoinWorkspace>,
    #[cfg(feature = "reserved-gc-step")]
    join_legacy_borrowed: bool,
    segments: Vec<NodeSegment>,
    #[cfg(feature = "pooled-loader-scratch")]
    loader_pool: block_pool::BlockPool,
    #[cfg(feature = "pooled-loader-scratch")]
    pooled_join_published: bool,
    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    relocation_legacy: LegacyRelocation,
    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    relocation_legacy_borrowed: bool,
    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    relocation_in_pool: bool,
    #[cfg(feature = "pooled-loader-scratch")]
    pool_used_words: usize,
    #[cfg(feature = "pooled-loader-scratch")]
    pool_epoch: u64,
    #[cfg(feature = "pooled-loader-scratch")]
    shape_pool_claim: Option<ShapePoolClaim>,
    #[cfg(feature = "pooled-loader-scratch")]
    shape_pool_serial: u64,
    #[cfg(feature = "pooled-loader-scratch")]
    pooled_segments: usize,
    len: usize,
    #[cfg(feature = "resumable-gc")]
    slot_revision: u64,
    #[cfg(feature = "resumable-gc")]
    free_slots: usize,
    // A fresh epoch prevents partial publication from exposing old bitmaps.
    #[cfg(feature = "resumable-gc")]
    free_epoch: u64,
    #[cfg(feature = "resumable-gc")]
    free_index_enabled: bool,
}

#[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
#[derive(Default)]
struct LegacyRelocation(Vec<super::gc::relocation_plan::RelocationPlan>);

#[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
impl std::fmt::Debug for LegacyRelocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("LegacyRelocation")
            .field(&self.0.len())
            .finish()
    }
}

#[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
pub(in crate::hashlife) enum RelocationOrigin {
    Pool(block_pool::RelocationClaim),
    Legacy,
}

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) enum JoinOrigin {
    #[cfg(feature = "pooled-loader-scratch")]
    Pool(block_pool::JoinClaim),
    Legacy {
        fresh: bool,
    },
}

impl NodeColumns {
    fn write_node(
        &mut self,
        index: usize,
        level: u32,
        population: PopulationStat,
        children: [NodeId; 4],
        identity_ref: CanonicalNodeRef,
    ) {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.set_population_word(index, false, population.lo);
            self.set_population_word(index, true, population.hi);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(index, which, child);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(
            index,
            false,
            u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity"),
        );
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(index, true, u8::from(population.saturated));
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location_mut(index);
        let [_nw, _ne, _sw, _se] = children;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.levels[row] =
                u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity");
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_los[row] = population.lo;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_his[row] = population.hi;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.flags[row] = u8::from(population.saturated);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nws[row] = _nw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nes[row] = _ne;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.sws[row] = _sw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.ses[row] = _se;
        }
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row] = if level == 0 {
                hash_leaf_population(population.lo)
            } else {
                hash_u64_words_with_level(level, [_nw, _ne, _sw, _se].map(u64::from))
            };
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        segment.set_identity_ref(row, identity_ref);
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_identity_ref(node_id(index), identity_ref);
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn slot_generation(&self, node: NodeId) -> u32 {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location(node.index());
            segment.generations[row]
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            debug_assert!(node.index() < self.len);
            self.u32_word(node.index(), true)
        }
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn is_free_slot(&self, node: NodeId) -> bool {
        self.slot_generation(node) & SLOT_FREE != 0
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn slot_revision(&self) -> u64 {
        self.slot_revision
    }

    /// Audit whether a failed search covered every possible later slot.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn audit_failed_slot_search(
        &self,
        minimum: usize,
    ) -> (usize, bool, bool) {
        let covers_tail = minimum.checked_add(1).is_none_or(|start| {
            start >= self.len
                || self.segments.len().saturating_sub(start / NODE_SEGMENT_LEN)
                    <= slot_search::MAX_SEGMENTS
        });
        (
            self.free_slots,
            self.free_index_enabled && covers_tail,
            self.len < self.capacity(),
        )
    }

    #[cfg(all(feature = "resumable-gc", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn audit_free_slots(&self) -> usize {
        self.free_slots
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn has_free_slots(&self) -> bool {
        self.free_slots != 0
    }

    #[cfg(all(test, feature = "resumable-gc"))]
    pub(super) fn quadrant_column_address(&self, node: NodeId) -> *const NodeId {
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            &segment.nws[row]
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            match &segment.nws {
                ChildColumn::Owned(values) => &values[row],
                ChildColumn::Pooled(offset) => {
                    let word = *offset + row / 2;
                    let tile = &self.loader_pool[word / 3];
                    let address = match word % 3 {
                        0 => &tile.key_words[0],
                        1 => &tile.key_words[1],
                        _ => &tile.payload,
                    };
                    std::ptr::from_ref(address).cast::<NodeId>()
                }
            }
        }
    }

    /// Publish dead slots only after all weak indexes have been filtered.
    #[cfg(feature = "resumable-gc")]
    pub(super) fn publish_free_slots_slice(
        &mut self,
        cursor: &mut usize,
        budget: &mut usize,
    ) -> bool {
        // Starting an index epoch is part of publishing the first row. A
        // poll without enough budget must leave the authority unchanged.
        if *cursor == 0 && *cursor < self.len && *budget >= 4 {
            self.free_index_enabled = if let Some(next) = self.free_epoch.checked_add(1) {
                self.free_epoch = next;
                true
            } else {
                false
            };
        }
        while *cursor < self.len && *budget >= 4 {
            let index = *cursor;
            let marked = self.is_marked(index);
            let epoch = self.free_epoch;
            let index_enabled = self.free_index_enabled;
            #[cfg(feature = "pooled-loader-scratch")]
            let generation = self.u32_word(index, true);
            #[cfg(feature = "pooled-loader-scratch")]
            self.set_u32_word(
                index,
                true,
                if marked {
                    generation & !SLOT_FREE
                } else {
                    generation | SLOT_FREE
                },
            );
            let (segment, row) = self.location_mut(index);
            if row == 0 {
                segment.free_summary = 0;
                segment.free_epoch = epoch;
            }
            let word = row / 64;
            let bit = row % 64;
            if bit == 0 {
                segment.free_words[word] = 0;
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            let generation = segment.generations[row];
            let was_free = generation & SLOT_FREE != 0;
            if marked {
                #[cfg(not(feature = "pooled-loader-scratch"))]
                {
                    segment.generations[row] &= !SLOT_FREE;
                }
            } else {
                #[cfg(not(feature = "pooled-loader-scratch"))]
                {
                    segment.generations[row] |= SLOT_FREE;
                }
                if index_enabled && generation & !SLOT_FREE < SLOT_FREE - 1 {
                    segment.free_words[word] |= 1_u64 << bit;
                    segment.free_summary |= 1_u64 << word;
                }
            }
            if was_free && marked {
                self.free_slots -= 1;
            } else if !was_free && !marked {
                self.free_slots += 1;
            }
            *cursor += 1;
            *budget -= 4;
        }
        *cursor == self.len
    }

    /// Find the least indexed free row after every child. Segment scans are
    /// capped and charged to ordinary execution; each group lookup is O(1).
    #[cfg(feature = "resumable-gc")]
    pub(super) fn reusable_node_after(&self, minimum: usize) -> (Option<NodeId>, usize) {
        #[cfg(feature = "reserved-gc-step")]
        {
            let mut cursor = ReusableSlotCursor::new(minimum);
            loop {
                let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
                match cursor.poll(self, &mut budget) {
                    SlotSearchPoll::Pending => {}
                    SlotSearchPoll::Complete(node) => return (node, cursor.examined()),
                    SlotSearchPoll::Invalidated => {
                        crate::invariant_failure!("free index changed during synchronous lookup")
                    }
                }
            }
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            if self.free_slots == 0
                || !self.free_index_enabled
                || self.slot_revision.checked_add(1).is_none()
            {
                return (None, 0);
            }
            let Some(start) = minimum.checked_add(1).filter(|start| *start < self.len) else {
                return (None, 0);
            };
            let first_segment = start / NODE_SEGMENT_LEN;
            let end = self.segments.len().min(first_segment.saturating_add(4096));
            let mut examined = 0;
            for segment_index in first_segment..end {
                examined += 1;
                let segment = &self.segments[segment_index];
                if segment.free_epoch != self.free_epoch {
                    continue;
                }
                let first_row = if segment_index == first_segment {
                    start % NODE_SEGMENT_LEN
                } else {
                    0
                };
                let first_word = first_row / 64;
                let first_bit = first_row % 64;
                let first = segment.free_words[first_word] & (u64::MAX << first_bit);
                let (word, bits) = if first != 0 {
                    (first_word, first)
                } else {
                    let remaining =
                        segment.free_summary & (u64::MAX << first_word) & !(1_u64 << first_word);
                    if remaining == 0 {
                        continue;
                    }
                    let word = usize::try_from(remaining.trailing_zeros())
                        .or_invariant("free group index");
                    (word, segment.free_words[word])
                };
                let bit = usize::try_from(bits.trailing_zeros()).or_invariant("free bit index");
                return (
                    Some(node_id(segment_index * NODE_SEGMENT_LEN + word * 64 + bit)),
                    examined,
                );
            }
            (None, examined)
        }
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn commit_reusable_node(
        &mut self,
        node: NodeId,
        level: u32,
        population: PopulationStat,
        children: [NodeId; 4],
        identity_ref: CanonicalNodeRef,
    ) {
        let next_revision = self
            .slot_revision
            .checked_add(1)
            .or_invariant("eligible slot revision");
        let generation = self.slot_generation(node);
        assert!(
            generation & SLOT_FREE != 0 && generation & !SLOT_FREE < SLOT_FREE - 1,
            "reserved HashLife slot is available"
        );
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(node.index(), true, (generation & !SLOT_FREE) + 1);
        let (segment, row) = self.location_mut(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.generations[row] = (generation & !SLOT_FREE) + 1;
        }
        let word = row / 64;
        segment.free_words[word] &= !(1_u64 << (row % 64));
        if segment.free_words[word] == 0 {
            segment.free_summary &= !(1_u64 << word);
        }
        self.free_slots -= 1;
        self.slot_revision = next_revision;
        self.write_node(node.index(), level, population, children, identity_ref);
        self.clear_node_remap(node);
    }

    pub(super) fn level(&self, node: NodeId) -> u32 {
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            u32::from(segment.levels[row])
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let _ = (segment, row);
            u32::from(self.byte_word(node.index(), false))
        }
    }

    pub(super) fn population(&self, node: NodeId) -> u128 {
        self.population_stat(node).value()
    }

    pub(super) fn population_stat(&self, node: NodeId) -> PopulationStat {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location(node.index());
        PopulationStat {
            #[cfg(not(feature = "pooled-loader-scratch"))]
            lo: segment.population_los[row],
            #[cfg(feature = "pooled-loader-scratch")]
            lo: self.population_word(node.index(), false),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            hi: segment.population_his[row],
            #[cfg(feature = "pooled-loader-scratch")]
            hi: self.population_word(node.index(), true),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            saturated: segment.flags[row] & POPULATION_SATURATED != 0,
            #[cfg(feature = "pooled-loader-scratch")]
            saturated: self.byte_word(node.index(), true) & POPULATION_SATURATED != 0,
        }
    }

    pub(super) fn population_count(&self, node: NodeId) -> PopulationCount {
        self.population_stat(node).count()
    }

    pub(super) fn quadrants(&self, node: NodeId) -> [NodeId; 4] {
        #[cfg(feature = "future-memory-audit")]
        self.note_quadrant_read();
        [
            self.child_for_quadrant(node, 0),
            self.child_for_quadrant(node, 1),
            self.child_for_quadrant(node, 2),
            self.child_for_quadrant(node, 3),
        ]
    }

    fn child_for_quadrant(&self, node: NodeId, which: usize) -> NodeId {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.child_word(node.index(), which)
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location(node.index());
            match which {
                0 => segment.nws[row],
                1 => segment.nes[row],
                2 => segment.sws[row],
                _ => segment.ses[row],
            }
        }
    }

    #[cfg(feature = "future-memory-audit")]
    fn note_quadrant_read(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut count = self.quadrant_reads.load(Relaxed);
        while count < u64::MAX {
            match self
                .quadrant_reads
                .compare_exchange_weak(count, count + 1, Relaxed, Relaxed)
            {
                Ok(_) => break,
                Err(actual) => count = actual,
            }
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(super) fn quadrant_reads(&self) -> u64 {
        self.quadrant_reads
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn set_quadrants(&mut self, node: NodeId, children: [NodeId; 4]) {
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(node.index(), which, child);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location_mut(node.index());
        let [_nw, _ne, _sw, _se] = children;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nws[row] = _nw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nes[row] = _ne;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.sws[row] = _sw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.ses[row] = _se;
        }
    }

    pub(super) fn fingerprint(&self, node: NodeId) -> u64 {
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row]
        }
        #[cfg(feature = "compact-arena-fingerprint")]
        {
            let level = self.level(node);
            if level == 0 {
                hash_leaf_population(self.population_stat(node).lo)
            } else {
                hash_u64_words_with_level(
                    level,
                    [
                        self.child_for_quadrant(node, 0),
                        self.child_for_quadrant(node, 1),
                        self.child_for_quadrant(node, 2),
                        self.child_for_quadrant(node, 3),
                    ]
                    .map(u64::from),
                )
            }
        }
    }

    pub(super) fn set_fingerprint(&mut self, node: NodeId, fingerprint: u64) {
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.fingerprints[row] = fingerprint;
        }
        #[cfg(feature = "compact-arena-fingerprint")]
        debug_assert_eq!(self.fingerprint(node), fingerprint);
    }

    pub(super) fn identity_ref(&self, node: NodeId) -> CanonicalNodeRef {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.identity_ref(row)
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let orbit = CanonicalNodeRef::from_raw(self.u32_word(node.index(), false));
            #[cfg(feature = "authoritative-d4")]
            let orbit = orbit.with_frame(
                super::Symmetry::ALL[usize::from(self.byte_word(node.index(), true) >> 1)],
            );
            orbit
        }
    }

    pub(super) fn set_identity_ref(&mut self, node: NodeId, identity: CanonicalNodeRef) {
        #[cfg(all(feature = "pooled-loader-scratch", feature = "authoritative-d4"))]
        {
            let flags = self.byte_word(node.index(), true);
            self.set_byte_word(
                node.index(),
                true,
                (flags & POPULATION_SATURATED) | ((identity.frame() as u8) << 1),
            );
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.set_identity_ref(row, identity);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(node.index(), false, identity.raw());
    }

    pub(super) fn packed_key(&self, node: NodeId) -> PackedNodeKey {
        let level = self.level(node);
        if level == 0 {
            return PackedNodeKey::new(
                0,
                [
                    NodeId::from(self.population_stat(node).lo != 0),
                    NodeId::ZERO,
                    NodeId::ZERO,
                    NodeId::ZERO,
                ],
            );
        }
        PackedNodeKey::new(level, self.quadrants(node))
    }

    pub(super) fn packed_key_and_fingerprint(&self, node: NodeId) -> (PackedNodeKey, u64) {
        let key = self.packed_key(node);
        #[cfg(feature = "compact-arena-fingerprint")]
        if key.level != 0 {
            return (
                key,
                hash_u64_words_with_level(key.level, key.children.map(u64::from)),
            );
        }
        (key, self.fingerprint(node))
    }

    fn mark_word(&self, segment: usize, word: usize) -> u64 {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            self.segments[segment].mark_words[word]
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            match &self.segments[segment].mark_words {
                PopulationColumn::Owned(values) => values[word],
                PopulationColumn::Pooled(offset) => {
                    Self::pool_word(&self.loader_pool, offset + word)
                }
            }
        }
    }

    fn set_mark_word(&mut self, segment: usize, word: usize, value: u64) {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            self.segments[segment].mark_words[word] = value;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            match &mut self.segments[segment].mark_words {
                PopulationColumn::Owned(values) => values[word] = value,
                PopulationColumn::Pooled(offset) => {
                    Self::set_pool_word(&mut self.loader_pool, *offset + word, value)
                }
            }
        }
    }

    /// Clear mark words from `cursor`, charging one unit per word.
    pub(super) fn clear_marks_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        let words_per_segment = NODE_SEGMENT_LEN / 64;
        let total = self.segments.len() * words_per_segment;
        while *cursor < total && *budget > 0 {
            let segment = *cursor / words_per_segment;
            let word = *cursor % words_per_segment;
            self.set_mark_word(segment, word, 0);
            *cursor += 1;
            *budget -= 1;
        }
        *cursor == total
    }

    pub(super) fn mark(&mut self, node: NodeId) {
        let index = node.index();
        if node == NodeId::MAX || index >= self.len {
            return;
        }
        let segment = index >> NODE_SEGMENT_SHIFT;
        let row = index & NODE_SEGMENT_MASK;
        let word = row / 64;
        self.set_mark_word(
            segment,
            word,
            self.mark_word(segment, word) | (1_u64 << (row % 64)),
        );
    }

    pub(super) fn is_marked(&self, index: usize) -> bool {
        if index >= self.capacity() {
            return false;
        }
        let segment = index >> NODE_SEGMENT_SHIFT;
        let row = index & NODE_SEGMENT_MASK;
        (self.mark_word(segment, row / 64) & (1_u64 << (row % 64))) != 0
    }

    /// Zero-based rank of a marked row within its segment. The call is
    /// all-or-nothing so a short work budget cannot publish a partial rank.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(super) fn marked_segment_rank(&self, node: NodeId, budget: &mut usize) -> Option<usize> {
        let index = node.index();
        if index >= self.len || !self.is_marked(index) {
            return None;
        }
        let row = index & NODE_SEGMENT_MASK;
        let words = row / 64;
        let charge = words.checked_add(1)?;
        if *budget < charge {
            return None;
        }
        *budget -= charge;
        let segment = index >> NODE_SEGMENT_SHIFT;
        let mut rank = 0_usize;
        for word in 0..words {
            rank += self.mark_word(segment, word).count_ones() as usize;
        }
        let bit = row % 64;
        rank += (self.mark_word(segment, words) & ((1_u64 << bit).wrapping_sub(1))).count_ones()
            as usize;
        Some(rank)
    }

    pub(super) fn count_marks_slice(
        &self,
        cursor: &mut usize,
        count: &mut usize,
        budget: &mut usize,
    ) -> bool {
        let words_per_segment = NODE_SEGMENT_LEN / 64;
        let total = self.segments.len() * words_per_segment;
        while *cursor < total && *budget > 0 {
            let segment = *cursor / words_per_segment;
            let word = *cursor % words_per_segment;
            *count += self.mark_word(segment, word).count_ones() as usize;
            *cursor += 1;
            *budget -= 1;
        }
        *cursor == total
    }

    pub(super) fn clear_remap_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        let total = self.capacity();
        while *cursor < total && *budget > 0 {
            let row = *cursor & NODE_SEGMENT_MASK;
            let count = (NODE_SEGMENT_LEN - row).min(*budget);
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                let segment = *cursor >> NODE_SEGMENT_SHIFT;
                self.segments[segment].remap[row..row + count].fill(NodeId::MAX);
            }
            #[cfg(feature = "pooled-loader-scratch")]
            for index in *cursor..*cursor + count {
                self.set_child_word(index, 4, NodeId::MAX);
            }
            *cursor += count;
            *budget -= count;
        }
        *cursor == total
    }

    pub(super) fn set_remap(&mut self, old_index: usize, new_node: NodeId) {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let segment = &mut self.segments[old_index >> NODE_SEGMENT_SHIFT];
            segment.remap[old_index & NODE_SEGMENT_MASK] = new_node;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_child_word(old_index, 4, new_node);
    }

    /// Return a traversal scratch link to its quiescent sentinel.
    pub(super) fn clear_node_remap(&mut self, node: NodeId) {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.remap[row] = NodeId::MAX;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_child_word(node.index(), 4, NodeId::MAX);
    }

    pub(super) fn remap(&self, old_node: NodeId) -> Option<NodeId> {
        let index = old_node.index();
        if index >= self.capacity() {
            return None;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let remapped = self.segments[index >> NODE_SEGMENT_SHIFT].remap[index & NODE_SEGMENT_MASK];
        #[cfg(feature = "pooled-loader-scratch")]
        let remapped = self.child_word(index, 4);
        (remapped != NodeId::MAX).then_some(remapped)
    }

    fn location(&self, index: usize) -> (&NodeSegment, usize) {
        debug_assert!(index < self.len);
        (
            &self.segments[index >> NODE_SEGMENT_SHIFT],
            index & NODE_SEGMENT_MASK,
        )
    }

    fn location_mut(&mut self, index: usize) -> (&mut NodeSegment, usize) {
        debug_assert!(index < self.capacity());
        (
            &mut self.segments[index >> NODE_SEGMENT_SHIFT],
            index & NODE_SEGMENT_MASK,
        )
    }
}

fn node_id(index: usize) -> NodeId {
    NodeId::try_from(index).or_invariant("HashLife node arena exceeded u32 capacity")
}

#[cfg(test)]
mod tests;
