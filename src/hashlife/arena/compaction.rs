#[cfg(feature = "pooled-loader-scratch")]
use super::PopulationColumn;
#[cfg(feature = "resumable-gc")]
use super::SLOT_FREE;
use super::{NODE_SEGMENT_LEN, NodeColumns, node_id};
#[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
use super::{NODE_SEGMENT_MASK, NODE_SEGMENT_SHIFT};
use crate::RequiredExt;
impl NodeColumns {
    pub(in crate::hashlife) fn copy_node(&mut self, source: usize, target: usize) {
        if source == target {
            return;
        }
        let source_id = node_id(source);
        let level = self.level(source_id);
        let population = self.population_stat(source_id);
        let children = self.quadrants(source_id);
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        let fingerprint = self.fingerprint(source_id);
        let identity = self.identity_ref(source_id);
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.set_population_word(target, false, population.lo);
            self.set_population_word(target, true, population.hi);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(target, which, child);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(
            target,
            false,
            u8::try_from(level).or_invariant("node level exceeds u8"),
        );
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(target, true, u8::from(population.saturated));
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let generation = self.u32_word(target, true);
            self.set_u32_word(target, true, generation & !SLOT_FREE);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location_mut(target);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.levels[row] = u8::try_from(level).or_invariant("node level exceeds u8");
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
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row] = fingerprint;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        segment.set_identity_ref(row, identity);
        #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
        {
            segment.generations[row] &= !SLOT_FREE;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_identity_ref(node_id(target), identity);
    }

    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn staging_slot_available(&self, index: usize) -> bool {
        if index >= self.capacity() || self.is_marked(index) {
            return false;
        }
        if index >= self.len {
            return true;
        }
        if !self.free_index_enabled {
            return false;
        }
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        segment.free_epoch == self.free_epoch
            && segment.free_words[row / 64] & (1_u64 << (row % 64)) != 0
            && self.is_free_slot(node_id(index))
    }

    // The synchronous copy is invisible to other owners and leaves the slot
    // tagged free before returning. Staging never touches index metadata.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn stage_node_copy(&mut self, source: usize, target: usize) -> bool {
        if source >= self.len
            || target >= self.len
            || !self.is_marked(source)
            || !self.staging_slot_available(target)
        {
            return false;
        }
        let generation = self.slot_generation(node_id(target));
        self.copy_node(source, target);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location_mut(target);
            segment.generations[row] = generation;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(target, true, generation);
        true
    }

    pub(in crate::hashlife) fn set_len_after_compaction(&mut self, len: usize) {
        debug_assert!(len <= self.len);
        self.len = len;
        #[cfg(feature = "resumable-gc")]
        {
            self.free_slots = 0;
            self.free_index_enabled = false;
        }
    }

    pub(in crate::hashlife) fn release_tail_segments_slice(&mut self, budget: &mut usize) -> bool {
        let keep = self.len.div_ceil(NODE_SEGMENT_LEN);
        while self.segments.len() > keep && *budget > 0 {
            #[cfg(feature = "pooled-loader-scratch")]
            if self.segments.last().is_some_and(|segment| {
                matches!(segment.population_los, PopulationColumn::Pooled(_))
            }) {
                self.pooled_segments -= 1;
                if self.pooled_segments == 0 {
                    self.pool_used_words = 0;
                }
            }
            self.segments.pop();
            *budget -= 1;
        }
        self.segments.len() == keep
    }
}
