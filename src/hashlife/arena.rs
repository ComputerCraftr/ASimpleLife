use std::collections::TryReserveError;
use std::mem::size_of;

use crate::RequiredExt;
use crate::hashing::{hash_leaf_population, hash_u64_words_with_level};

use super::{CanonicalNodeRef, NodeId, PackedNodeKey, PopulationCount, PopulationStat};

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

#[derive(Debug)]
struct NodeSegment {
    levels: Box<[u8]>,
    population_los: Box<[u64]>,
    population_his: Box<[u64]>,
    // Bit 0 is population saturation. Bits 1–3 are the occurrence frame.
    flags: Box<[u8]>,
    nws: Box<[NodeId]>,
    nes: Box<[NodeId]>,
    sws: Box<[NodeId]>,
    ses: Box<[NodeId]>,
    fingerprints: Box<[u64]>,
    orbit_words: Box<[u32]>,
    mark_words: Box<[u64]>,
    remap: Box<[NodeId]>,
    #[cfg(feature = "resumable-gc")]
    generations: Box<[u32]>,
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

impl NodeAllocationReceipt {
    fn record_vec_growth_attempt<T>(&mut self, required_capacity: usize, additional: usize) {
        let Some(capacity_bytes) = (required_capacity as u128).checked_mul(size_of::<T>() as u128)
        else {
            return;
        };
        if size_of::<T>() == 0 || additional == 0 || capacity_bytes > isize::MAX as u128 {
            return;
        }
        let Some(bytes) = (additional as u128).checked_mul(size_of::<T>() as u128) else {
            return;
        };
        self.attempts = self.attempts.saturating_add(1);
        self.bytes = self.bytes.saturating_add(bytes);
    }

    fn record_vec_attempt<T>(&mut self, elements: usize) {
        let Some(bytes) = elements
            .checked_mul(size_of::<T>())
            .filter(|bytes| *bytes <= usize::try_from(isize::MAX).unwrap_or(0))
        else {
            return;
        };
        if size_of::<T>() == 0 || elements == 0 {
            return;
        }
        self.attempts = self.attempts.saturating_add(1);
        self.bytes = self.bytes.saturating_add(bytes as u128);
    }

    fn record_initialized<T>(&mut self, elements: usize) {
        let bytes = (elements as u128).saturating_mul(size_of::<T>() as u128);
        self.initialized_words = self
            .initialized_words
            .saturating_add(bytes.div_ceil(size_of::<u64>() as u128));
    }
}

impl NodeSegment {
    fn try_new(receipt: &mut NodeAllocationReceipt) -> Result<Self, TryReserveError> {
        Ok(Self {
            levels: zeroed_boxed_slice(receipt)?,
            population_los: zeroed_boxed_slice(receipt)?,
            population_his: zeroed_boxed_slice(receipt)?,
            flags: zeroed_boxed_slice(receipt)?,
            nws: zeroed_boxed_slice(receipt)?,
            nes: zeroed_boxed_slice(receipt)?,
            sws: zeroed_boxed_slice(receipt)?,
            ses: zeroed_boxed_slice(receipt)?,
            fingerprints: zeroed_boxed_slice(receipt)?,
            orbit_words: zeroed_boxed_slice(receipt)?,
            mark_words: zeroed_boxed_len(NODE_SEGMENT_LEN / 64, 0, receipt)?,
            remap: zeroed_boxed_len(NODE_SEGMENT_LEN, NodeId::MAX, receipt)?,
            #[cfg(feature = "resumable-gc")]
            generations: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "resumable-gc")]
            free_words: [0; NODE_SEGMENT_LEN / 64],
            #[cfg(feature = "resumable-gc")]
            free_summary: 0,
            #[cfg(feature = "resumable-gc")]
            free_epoch: 0,
        })
    }

    const fn allocated_bytes() -> usize {
        let bytes = NODE_SEGMENT_LEN
            * (size_of::<u8>() * 2
                + size_of::<u64>() * 3
                + size_of::<NodeId>() * 4
                + size_of::<u32>()
                + size_of::<NodeId>())
            + NODE_SEGMENT_LEN / 64 * size_of::<u64>();
        #[cfg(feature = "resumable-gc")]
        let bytes = bytes + NODE_SEGMENT_LEN * size_of::<u32>();
        bytes
    }

    fn identity_ref(&self, row: usize) -> CanonicalNodeRef {
        let orbit = CanonicalNodeRef::from_raw(self.orbit_words[row]);
        #[cfg(feature = "authoritative-d4")]
        let orbit = orbit.with_frame(super::Symmetry::ALL[usize::from(self.flags[row] >> 1)]);
        orbit
    }

    fn set_identity_ref(&mut self, row: usize, identity: CanonicalNodeRef) {
        self.orbit_words[row] = identity.raw();
        #[cfg(feature = "authoritative-d4")]
        {
            self.flags[row] =
                (self.flags[row] & POPULATION_SATURATED) | ((identity.frame() as u8) << 1);
        }
    }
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
    #[cfg(feature = "reserved-gc-step")]
    pub(super) join_workspace: Vec<super::node::join_preflight::JoinWorkspace>,
    segments: Vec<NodeSegment>,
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

impl NodeColumns {
    pub(super) fn growth_reservation_bytes_for(&self, additional: usize) -> u128 {
        let required = self.len.saturating_add(additional);
        let missing_rows = required.saturating_sub(self.capacity());
        let missing_segments = missing_rows.div_ceil(NODE_SEGMENT_LEN);
        let segment_bytes =
            (missing_segments as u128).saturating_mul(NodeSegment::allocated_bytes() as u128);
        let required_headers = self.segments.len().saturating_add(missing_segments);
        let header_replacement = if required_headers > self.segments.capacity() {
            (required_headers as u128).saturating_mul(size_of::<NodeSegment>() as u128)
        } else {
            0
        };
        segment_bytes.saturating_add(header_replacement)
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(super) fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub(super) fn capacity(&self) -> usize {
        self.segments.len() * NODE_SEGMENT_LEN
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        #[cfg(feature = "reserved-gc-step")]
        let workspace = self.join_workspace.capacity()
            * size_of::<super::node::join_preflight::JoinWorkspace>();
        #[cfg(not(feature = "reserved-gc-step"))]
        let workspace = 0;
        workspace
            + self.segments.len() * NodeSegment::allocated_bytes()
            + self.segments.capacity() * size_of::<NodeSegment>()
    }

    pub(super) fn try_reserve_nodes_with_receipt(
        &mut self,
        additional: usize,
    ) -> (Result<(), TryReserveError>, NodeAllocationReceipt) {
        let mut receipt = NodeAllocationReceipt::default();
        let required = self.len.saturating_add(additional);
        if required <= self.capacity() {
            return (Ok(()), receipt);
        }
        let missing_segments = (required - self.capacity()).div_ceil(NODE_SEGMENT_LEN);
        if self.segments.len().saturating_add(missing_segments) > self.segments.capacity() {
            receipt.record_vec_growth_attempt::<NodeSegment>(
                self.segments.len().saturating_add(missing_segments),
                missing_segments,
            );
        }
        let old_header_bytes =
            (self.segments.capacity() as u128).saturating_mul(size_of::<NodeSegment>() as u128);
        if let Err(error) = self.segments.try_reserve_exact(missing_segments) {
            return (Err(error), receipt);
        }
        let new_header_bytes =
            (self.segments.capacity() as u128).saturating_mul(size_of::<NodeSegment>() as u128);
        if new_header_bytes != old_header_bytes {
            receipt.peak_extra_bytes = new_header_bytes;
            receipt.current_extra_bytes = new_header_bytes.saturating_sub(old_header_bytes);
        }
        for _ in 0..missing_segments {
            let segment = match NodeSegment::try_new(&mut receipt) {
                Ok(segment) => segment,
                Err(error) => return (Err(error), receipt),
            };
            self.segments.push(segment);
        }
        (Ok(()), receipt)
    }

    pub(super) fn push(
        &mut self,
        level: u32,
        population: PopulationStat,
        children: [NodeId; 4],
        identity_ref: CanonicalNodeRef,
    ) {
        debug_assert!(
            self.len < self.capacity(),
            "node segment must be reserved before push"
        );
        let index = self.len;
        self.len += 1;
        self.write_node(index, level, population, children, identity_ref);
        #[cfg(feature = "resumable-gc")]
        {
            let (segment, row) = self.location_mut(index);
            segment.generations[row] = 1;
        }
    }

    fn write_node(
        &mut self,
        index: usize,
        level: u32,
        population: PopulationStat,
        children: [NodeId; 4],
        identity_ref: CanonicalNodeRef,
    ) {
        let (segment, row) = self.location_mut(index);
        let [nw, ne, sw, se] = children;
        segment.levels[row] =
            u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity");
        segment.population_los[row] = population.lo;
        segment.population_his[row] = population.hi;
        segment.flags[row] = u8::from(population.saturated);
        segment.nws[row] = nw;
        segment.nes[row] = ne;
        segment.sws[row] = sw;
        segment.ses[row] = se;
        segment.fingerprints[row] = if level == 0 {
            hash_leaf_population(population.lo)
        } else {
            hash_u64_words_with_level(level, [nw, ne, sw, se].map(u64::from))
        };
        segment.set_identity_ref(row, identity_ref);
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn slot_generation(&self, node: NodeId) -> u32 {
        let (segment, row) = self.location(node.index());
        segment.generations[row]
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(super) fn is_free_slot(&self, node: NodeId) -> bool {
        self.slot_generation(node) & SLOT_FREE != 0
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn slot_revision(&self) -> u64 {
        self.slot_revision
    }

    #[cfg(feature = "resumable-gc")]
    pub(super) fn has_free_slots(&self) -> bool {
        self.free_slots != 0
    }

    #[cfg(all(test, feature = "resumable-gc"))]
    pub(super) fn quadrant_column_address(&self, node: NodeId) -> *const NodeId {
        let (segment, row) = self.location(node.index());
        &segment.nws[row]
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
            let generation = segment.generations[row];
            let was_free = generation & SLOT_FREE != 0;
            if marked {
                segment.generations[row] &= !SLOT_FREE;
            } else {
                segment.generations[row] |= SLOT_FREE;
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
        let (segment, row) = self.location_mut(node.index());
        let generation = segment.generations[row];
        assert!(
            generation & SLOT_FREE != 0 && generation & !SLOT_FREE < SLOT_FREE - 1,
            "reserved HashLife slot is available"
        );
        segment.generations[row] = (generation & !SLOT_FREE) + 1;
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
        u32::from(segment.levels[row])
    }

    pub(super) fn population(&self, node: NodeId) -> u128 {
        self.population_stat(node).value()
    }

    pub(super) fn population_stat(&self, node: NodeId) -> PopulationStat {
        let (segment, row) = self.location(node.index());
        PopulationStat {
            lo: segment.population_los[row],
            hi: segment.population_his[row],
            saturated: segment.flags[row] & POPULATION_SATURATED != 0,
        }
    }

    pub(super) fn population_count(&self, node: NodeId) -> PopulationCount {
        self.population_stat(node).count()
    }

    pub(super) fn quadrants(&self, node: NodeId) -> [NodeId; 4] {
        let (segment, row) = self.location(node.index());
        [
            segment.nws[row],
            segment.nes[row],
            segment.sws[row],
            segment.ses[row],
        ]
    }

    pub(super) fn set_quadrants(&mut self, node: NodeId, children: [NodeId; 4]) {
        let (segment, row) = self.location_mut(node.index());
        let [nw, ne, sw, se] = children;
        segment.nws[row] = nw;
        segment.nes[row] = ne;
        segment.sws[row] = sw;
        segment.ses[row] = se;
    }

    pub(super) fn fingerprint(&self, node: NodeId) -> u64 {
        let (segment, row) = self.location(node.index());
        segment.fingerprints[row]
    }

    pub(super) fn set_fingerprint(&mut self, node: NodeId, fingerprint: u64) {
        let (segment, row) = self.location_mut(node.index());
        segment.fingerprints[row] = fingerprint;
    }

    pub(super) fn identity_ref(&self, node: NodeId) -> CanonicalNodeRef {
        let (segment, row) = self.location(node.index());
        segment.identity_ref(row)
    }

    pub(super) fn set_identity_ref(&mut self, node: NodeId, identity: CanonicalNodeRef) {
        let (segment, row) = self.location_mut(node.index());
        segment.set_identity_ref(row, identity);
    }

    pub(super) fn packed_key(&self, node: NodeId) -> PackedNodeKey {
        if self.level(node) == 0 {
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
        PackedNodeKey::new(self.level(node), self.quadrants(node))
    }

    pub(super) fn packed_key_and_fingerprint(&self, node: NodeId) -> (PackedNodeKey, u64) {
        (self.packed_key(node), self.fingerprint(node))
    }

    pub(super) fn copy_node(&mut self, source: usize, target: usize) {
        if source == target {
            return;
        }
        let source_id = node_id(source);
        let level = self.level(source_id);
        let population = self.population_stat(source_id);
        let children = self.quadrants(source_id);
        let fingerprint = self.fingerprint(source_id);
        let identity = self.identity_ref(source_id);
        let (segment, row) = self.location_mut(target);
        segment.levels[row] = u8::try_from(level).or_invariant("node level exceeds u8");
        segment.population_los[row] = population.lo;
        segment.population_his[row] = population.hi;
        segment.flags[row] = u8::from(population.saturated);
        let [nw, ne, sw, se] = children;
        segment.nws[row] = nw;
        segment.nes[row] = ne;
        segment.sws[row] = sw;
        segment.ses[row] = se;
        segment.fingerprints[row] = fingerprint;
        segment.set_identity_ref(row, identity);
        #[cfg(feature = "resumable-gc")]
        {
            segment.generations[row] &= !SLOT_FREE;
        }
    }

    pub(super) fn set_len_after_compaction(&mut self, len: usize) {
        debug_assert!(len <= self.len);
        self.len = len;
        #[cfg(feature = "resumable-gc")]
        {
            self.free_slots = 0;
            self.free_index_enabled = false;
        }
    }

    pub(super) fn release_tail_segments_slice(&mut self, budget: &mut usize) -> bool {
        let keep = self.len.div_ceil(NODE_SEGMENT_LEN);
        while self.segments.len() > keep && *budget > 0 {
            self.segments.pop();
            *budget -= 1;
        }
        self.segments.len() == keep
    }

    /// Clear mark words from `cursor`, charging one unit per word.
    pub(super) fn clear_marks_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        let words_per_segment = NODE_SEGMENT_LEN / 64;
        let total = self.segments.len() * words_per_segment;
        while *cursor < total && *budget > 0 {
            let segment = *cursor / words_per_segment;
            let word = *cursor % words_per_segment;
            self.segments[segment].mark_words[word] = 0;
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
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        segment.mark_words[row / 64] |= 1_u64 << (row % 64);
    }

    pub(super) fn is_marked(&self, index: usize) -> bool {
        if index >= self.capacity() {
            return false;
        }
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        (segment.mark_words[row / 64] & (1_u64 << (row % 64))) != 0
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
            *count += self.segments[segment].mark_words[word].count_ones() as usize;
            *cursor += 1;
            *budget -= 1;
        }
        *cursor == total
    }

    pub(super) fn clear_remap_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool {
        let total = self.capacity();
        while *cursor < total && *budget > 0 {
            let segment = *cursor >> NODE_SEGMENT_SHIFT;
            let row = *cursor & NODE_SEGMENT_MASK;
            let count = (NODE_SEGMENT_LEN - row).min(*budget);
            self.segments[segment].remap[row..row + count].fill(NodeId::MAX);
            *cursor += count;
            *budget -= count;
        }
        *cursor == total
    }

    pub(super) fn set_remap(&mut self, old_index: usize, new_node: NodeId) {
        let segment = &mut self.segments[old_index >> NODE_SEGMENT_SHIFT];
        segment.remap[old_index & NODE_SEGMENT_MASK] = new_node;
    }

    /// Return a traversal scratch link to its quiescent sentinel.
    pub(super) fn clear_node_remap(&mut self, node: NodeId) {
        let (segment, row) = self.location_mut(node.index());
        segment.remap[row] = NodeId::MAX;
    }

    pub(super) fn remap(&self, old_node: NodeId) -> Option<NodeId> {
        let index = old_node.index();
        if index >= self.capacity() {
            return None;
        }
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let remapped = segment.remap[index & NODE_SEGMENT_MASK];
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
mod tests {
    use super::*;

    #[test]
    fn partial_segment_receipt_survives_a_later_allocation_failure() {
        let mut receipt = NodeAllocationReceipt::default();
        let first = zeroed_boxed_len(16, 0_u64, &mut receipt)
            .or_invariant("first test column should allocate");
        let second = zeroed_boxed_len(8, 0_u32, &mut receipt)
            .or_invariant("second test column should allocate");
        let expected = (first.len() * size_of::<u64>() + second.len() * size_of::<u32>()) as u128;
        assert_eq!(receipt.current_extra_bytes, expected);
        assert!(zeroed_boxed_len(usize::MAX, 0_u64, &mut receipt).is_err());
        drop((first, second));
        assert!(receipt.peak_extra_bytes >= expected);
    }

    fn push_leaf(columns: &mut NodeColumns, alive: bool) {
        columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("test segment allocation failed");
        let id = node_id(columns.len());
        columns.push(
            0,
            PopulationStat::exact(u128::from(alive)),
            [id; 4],
            if alive {
                CanonicalNodeRef::LIVE
            } else {
                CanonicalNodeRef::DEAD
            },
        );
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn slot_generations_are_initialized_and_counted_across_segments() {
        let mut columns = NodeColumns::default();
        for index in 0..=NODE_SEGMENT_LEN {
            push_leaf(&mut columns, index % 2 != 0);
        }
        assert_eq!(columns.slot_generation(node_id(0)), 1);
        assert_eq!(columns.slot_generation(node_id(NODE_SEGMENT_LEN)), 1);
        let generation_bytes = NODE_SEGMENT_LEN * size_of::<u32>();
        let segment_bytes_without_generations = NODE_SEGMENT_LEN
            * (size_of::<u8>() * 2
                + size_of::<u64>() * 3
                + size_of::<NodeId>() * 5
                + size_of::<u32>())
            + NODE_SEGMENT_LEN / 64 * size_of::<u64>();
        assert_eq!(
            NodeSegment::allocated_bytes(),
            segment_bytes_without_generations + generation_bytes
        );
        assert_eq!(
            columns.allocated_bytes(),
            2 * NodeSegment::allocated_bytes()
                + columns.segments.capacity() * size_of::<NodeSegment>()
        );
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn free_slot_publication_without_row_budget_preserves_authority() {
        let mut columns = NodeColumns::default();
        let mut cursor = 0;
        let epoch = columns.free_epoch;
        let mut empty_budget = 0;
        assert!(columns.publish_free_slots_slice(&mut cursor, &mut empty_budget));
        assert_eq!(columns.free_epoch, epoch);
        for _ in 0..3 {
            push_leaf(&mut columns, false);
        }
        columns.mark(node_id(0));
        for initial in 0..4 {
            let mut budget = initial;
            assert!(!columns.publish_free_slots_slice(&mut cursor, &mut budget));
            assert_eq!(cursor, 0);
            assert_eq!(budget, initial);
            assert_eq!(columns.free_epoch, epoch);
            assert!(!columns.free_index_enabled);
            assert_eq!(columns.free_slots, 0);
        }
        let mut budget = 4;
        assert!(!columns.publish_free_slots_slice(&mut cursor, &mut budget));
        assert_eq!((cursor, budget), (1, 0));
        assert_eq!(columns.free_epoch, epoch + 1);
        assert_eq!(columns.slot_generation(node_id(0)), 1);
        let mut budget = 8;
        assert!(columns.publish_free_slots_slice(&mut cursor, &mut budget));
        assert_eq!((cursor, budget), (3, 0));
        assert_eq!(columns.free_epoch, epoch + 1);
        assert_eq!(columns.free_slots, 2);
        assert_eq!(columns.reusable_node_after(0).0, Some(node_id(1)));
        assert_eq!(columns.slot_generation(node_id(0)), 1);
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn free_slot_count_tracks_publication_and_claim() {
        let mut columns = NodeColumns::default();
        for _ in 0..4 {
            push_leaf(&mut columns, false);
        }
        assert_eq!(columns.reusable_node_after(0), (None, 0));
        columns.mark(node_id(0));
        columns.mark(node_id(2));
        let mut cursor = 0;
        while !columns.publish_free_slots_slice(&mut cursor, &mut 4) {}
        assert_eq!(columns.free_slots, 2);
        let children = [node_id(0); 4];
        let (reused, examined) = columns.reusable_node_after(0);
        assert_eq!(examined, 1);
        let reused = reused.or_invariant("filtered slot is available");
        columns.commit_reusable_node(
            reused,
            1,
            PopulationStat::exact(0),
            children,
            CanonicalNodeRef::DEAD,
        );
        assert_eq!(reused, node_id(1));
        assert_eq!(columns.free_slots, 1);
        assert_eq!(columns.slot_generation(reused), 2);
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn free_slot_index_finds_least_hole_beyond_the_old_scan_window() {
        let mut columns = NodeColumns::default();
        for index in 0..(NODE_SEGMENT_LEN * 3) {
            push_leaf(&mut columns, false);
            if index != 6000 && index != 5001 {
                columns.mark(node_id(index));
            }
        }
        let mut cursor = 0;
        while !columns.publish_free_slots_slice(&mut cursor, &mut 4096) {}
        assert_eq!(columns.reusable_node_after(5000), (Some(node_id(5001)), 1));
        let children = [node_id(0); 4];
        columns.commit_reusable_node(
            node_id(5001),
            1,
            PopulationStat::exact(0),
            children,
            CanonicalNodeRef::DEAD,
        );
        assert_eq!(columns.remap(node_id(5001)), None);
        assert_eq!(columns.reusable_node_after(5000), (Some(node_id(6000)), 1));
        assert_eq!(columns.reusable_node_after(6000), (None, 2));
        columns.commit_reusable_node(
            node_id(6000),
            1,
            PopulationStat::exact(0),
            children,
            CanonicalNodeRef::DEAD,
        );
        assert_eq!(columns.reusable_node_after(0), (None, 0));
    }

    #[test]
    fn segmented_columns_preserve_rows_across_segment_boundaries() {
        let mut columns = NodeColumns::default();
        for index in 0..=NODE_SEGMENT_LEN {
            push_leaf(&mut columns, index % 2 != 0);
        }

        assert_eq!(columns.segment_count(), 2);
        assert_eq!(columns.population(node_id(NODE_SEGMENT_LEN - 1)), 1);
        assert_eq!(columns.population(node_id(NODE_SEGMENT_LEN)), 0);
    }

    #[cfg(feature = "authoritative-d4")]
    #[test]
    fn arena_frames_share_the_flag_column_and_survive_row_compaction() {
        use crate::symmetry::D4Symmetry;

        let mut columns = NodeColumns::default();
        let (reserved, receipt) = columns.try_reserve_nodes_with_receipt(NODE_SEGMENT_LEN + 1);
        reserved.or_invariant("test segments must allocate");
        let saved_bytes = columns.allocated_bytes();
        assert_eq!(receipt.bytes, saved_bytes as u128);
        for _ in 0..NODE_SEGMENT_LEN {
            push_leaf(&mut columns, false);
        }
        let saturated = PopulationStat::from_limbs(u64::MAX, u64::MAX, true);
        let orbit = CanonicalNodeRef::from_raw(u32::MAX - 1);
        let source = node_id(NODE_SEGMENT_LEN);
        columns.push(2, saturated, [NodeId::ZERO; 4], orbit);
        for frame in D4Symmetry::ALL {
            let occurrence = orbit.with_frame(frame);
            columns.set_identity_ref(source, occurrence);
            assert_eq!(columns.population_stat(source), saturated);
            assert_eq!(columns.identity_ref(source), occurrence);
            let unsaturated = node_id(NODE_SEGMENT_LEN - 1);
            columns.set_identity_ref(unsaturated, occurrence);
            assert_eq!(
                columns.population_stat(unsaturated),
                PopulationStat::exact(0)
            );
            assert_eq!(columns.identity_ref(unsaturated), occurrence);
            columns.copy_node(source.index(), 0);
            assert_eq!(columns.population_stat(NodeId::ZERO), saturated);
            assert_eq!(columns.identity_ref(NodeId::ZERO), occurrence);
        }
        assert_eq!(columns.allocated_bytes(), saved_bytes);
        columns.set_len_after_compaction(1);
        assert!(columns.release_tail_segments_slice(&mut 1));
        assert_eq!(
            columns.identity_ref(NodeId::ZERO),
            orbit.with_frame(D4Symmetry::MirrorXRotate270)
        );
        assert_eq!(columns.population_stat(NodeId::ZERO), saturated);
    }

    #[test]
    fn truncation_drops_unreachable_tail_segment_storage() {
        let mut columns = NodeColumns::default();
        for index in 0..=NODE_SEGMENT_LEN {
            push_leaf(&mut columns, index % 2 != 0);
        }
        let bytes_before = columns.allocated_bytes();

        columns.set_len_after_compaction(2);
        let mut budget = usize::MAX;
        assert!(columns.release_tail_segments_slice(&mut budget));

        assert_eq!(columns.segment_count(), 1);
        assert!(columns.allocated_bytes() < bytes_before);
        push_leaf(&mut columns, true);
        assert_eq!(columns.population(node_id(2)), 1);
    }

    #[test]
    fn reclamation_cursors_honor_small_budgets() {
        let mut columns = NodeColumns::default();
        for _ in 0..=NODE_SEGMENT_LEN {
            push_leaf(&mut columns, false);
        }
        columns.mark(node_id(0));
        columns.mark(node_id(NODE_SEGMENT_LEN));
        columns.set_remap(0, node_id(7));
        columns.set_remap(NODE_SEGMENT_LEN, node_id(8));

        let mut position = 0;
        let mut count = 0;
        loop {
            let before = position;
            let mut budget = 3;
            let done = columns.count_marks_slice(&mut position, &mut count, &mut budget);
            assert!(position - before <= 3);
            if done {
                break;
            }
        }
        assert_eq!(count, 2);

        position = 0;
        loop {
            let before = position;
            let mut budget = 3;
            let done = columns.clear_marks_slice(&mut position, &mut budget);
            assert!(position - before <= 3);
            if done {
                break;
            }
        }
        assert!(!columns.is_marked(0));
        assert!(!columns.is_marked(NODE_SEGMENT_LEN));

        position = 0;
        loop {
            let before = position;
            let mut budget = 3;
            let done = columns.clear_remap_slice(&mut position, &mut budget);
            assert!(position - before <= 3);
            if done {
                break;
            }
        }
        assert_eq!(columns.remap(node_id(0)), None);
        assert_eq!(columns.remap(node_id(NODE_SEGMENT_LEN)), None);

        columns.set_len_after_compaction(1);
        let mut budget = 0;
        assert!(!columns.release_tail_segments_slice(&mut budget));
        budget = 1;
        assert!(columns.release_tail_segments_slice(&mut budget));
        assert_eq!(columns.segment_count(), 1);
    }
}
