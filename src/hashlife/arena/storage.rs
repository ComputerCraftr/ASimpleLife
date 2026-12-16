#[cfg(all(feature = "authoritative-d4", not(feature = "pooled-loader-scratch")))]
use super::POPULATION_SATURATED;
#[cfg(feature = "pooled-loader-scratch")]
use super::{ByteColumn, ChildColumn, PopulationColumn, U32Column};
use super::{
    CanonicalNodeRef, NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns, NodeId, NodeSegment,
    PopulationStat, zeroed_boxed_len, zeroed_boxed_slice,
};
#[cfg(feature = "reserved-gc-step")]
use super::{prepared_columns, prepared_segment};
use std::collections::TryReserveError;
impl NodeAllocationReceipt {
    pub(super) fn record_vec_growth_attempt<T>(
        &mut self,
        required_capacity: usize,
        additional: usize,
    ) {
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

    pub(super) fn record_vec_attempt<T>(&mut self, elements: usize) {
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

    pub(super) fn record_initialized<T>(&mut self, elements: usize) {
        let bytes = (elements as u128).saturating_mul(size_of::<T>() as u128);
        self.initialized_words = self
            .initialized_words
            .saturating_add(bytes.div_ceil(size_of::<u64>() as u128));
    }
}

impl NodeSegment {
    pub(super) fn try_new(receipt: &mut NodeAllocationReceipt) -> Result<Self, TryReserveError> {
        Ok(Self {
            #[cfg(not(feature = "pooled-loader-scratch"))]
            levels: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            levels: ByteColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            population_los: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            population_los: PopulationColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            population_his: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            population_his: PopulationColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            flags: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            flags: ByteColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            nws: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            nws: ChildColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            nes: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            nes: ChildColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            sws: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            sws: ChildColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            ses: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            ses: ChildColumn::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "compact-arena-fingerprint"))]
            fingerprints: zeroed_boxed_slice(receipt)?,
            #[cfg(not(feature = "pooled-loader-scratch"))]
            orbit_words: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            orbit_words: U32Column::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            mark_words: zeroed_boxed_len(NODE_SEGMENT_LEN / 64, 0, receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            mark_words: PopulationColumn::Owned(zeroed_boxed_len(
                NODE_SEGMENT_LEN / 64,
                0,
                receipt,
            )?),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            remap: zeroed_boxed_len(NODE_SEGMENT_LEN, NodeId::MAX, receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            remap: ChildColumn::Owned(zeroed_boxed_len(NODE_SEGMENT_LEN, NodeId::MAX, receipt)?),
            #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
            generations: zeroed_boxed_slice(receipt)?,
            #[cfg(feature = "pooled-loader-scratch")]
            generations: U32Column::Owned(zeroed_boxed_slice(receipt)?),
            #[cfg(feature = "resumable-gc")]
            free_words: [0; NODE_SEGMENT_LEN / 64],
            #[cfg(feature = "resumable-gc")]
            free_summary: 0,
            #[cfg(feature = "resumable-gc")]
            free_epoch: 0,
        })
    }

    pub(super) const fn allocated_bytes() -> usize {
        let bytes = NODE_SEGMENT_LEN
            * (size_of::<u8>() * 2
                + size_of::<u64>() * 3
                + size_of::<NodeId>() * 4
                + size_of::<u32>()
                + size_of::<NodeId>())
            + NODE_SEGMENT_LEN / 64 * size_of::<u64>();
        #[cfg(feature = "resumable-gc")]
        let bytes = bytes + NODE_SEGMENT_LEN * size_of::<u32>();
        #[cfg(feature = "compact-arena-fingerprint")]
        let bytes = bytes - NODE_SEGMENT_LEN * size_of::<u64>();
        bytes
    }

    #[cfg(not(feature = "pooled-loader-scratch"))]
    pub(super) fn identity_ref(&self, row: usize) -> CanonicalNodeRef {
        let orbit = CanonicalNodeRef::from_raw(self.orbit_words[row]);
        #[cfg(feature = "authoritative-d4")]
        let orbit =
            orbit.with_frame(crate::hashlife::Symmetry::ALL[usize::from(self.flags[row] >> 1)]);
        orbit
    }

    #[cfg(not(feature = "pooled-loader-scratch"))]
    pub(super) fn set_identity_ref(&mut self, row: usize, identity: CanonicalNodeRef) {
        self.orbit_words[row] = identity.raw();
        #[cfg(feature = "authoritative-d4")]
        {
            self.flags[row] =
                (self.flags[row] & POPULATION_SATURATED) | ((identity.frame() as u8) << 1);
        }
    }
}

impl NodeColumns {
    pub(in crate::hashlife) fn growth_reservation_bytes_for(&self, additional: usize) -> u128 {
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

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn staged_growth_reservation_bytes(
        &self,
        additional: usize,
    ) -> Option<u128> {
        let required = self.len.checked_add(additional)?;
        let missing = required
            .saturating_sub(self.capacity())
            .div_ceil(NODE_SEGMENT_LEN);
        let target = self.segments.len().checked_add(missing)?;
        let ordinary = self.growth_reservation_bytes_for(additional);
        if missing == 1 && target <= self.segments.capacity() {
            Some(ordinary)
        } else if missing != 0 && target <= self.segments.capacity() {
            ordinary.checked_add((target as u128).checked_mul(size_of::<NodeSegment>() as u128)?)
        } else {
            Some(ordinary)
        }
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn optional_directory_slack_bytes(
        &self,
        additional: usize,
    ) -> Option<u128> {
        let required = self.len.checked_add(additional)?;
        let missing = required
            .saturating_sub(self.capacity())
            .div_ceil(NODE_SEGMENT_LEN);
        let target = self.segments.len().checked_add(missing)?;
        Some(
            if missing != 0
                && target > self.segments.capacity()
                && target < prepared_columns::COMMIT_SEGMENT_LIMIT
            {
                (prepared_columns::directory_slack_capacity(target)?.checked_sub(target)? as u128)
                    .checked_mul(size_of::<NodeSegment>() as u128)?
            } else {
                0
            },
        )
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn provision_pool_bytes(&self, additional: usize) -> Option<u128> {
        let required = self.len.checked_add(additional)?;
        let missing = required
            .saturating_sub(self.capacity())
            .div_ceil(NODE_SEGMENT_LEN);
        (missing as u128).checked_mul(size_of::<prepared_segment::PreparedNodeSegment>() as u128)
    }

    pub(in crate::hashlife) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(in crate::hashlife) fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub(in crate::hashlife) fn capacity(&self) -> usize {
        self.segments.len() * NODE_SEGMENT_LEN
    }

    pub(in crate::hashlife) fn allocated_bytes(&self) -> usize {
        #[cfg(feature = "reserved-gc-step")]
        let workspace = self.join_workspace.capacity()
            * size_of::<crate::hashlife::node::join_preflight::JoinWorkspace>();
        #[cfg(not(feature = "reserved-gc-step"))]
        let workspace = 0;
        #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
        let workspace =
            workspace.saturating_add(self.relocation_legacy.0.capacity().saturating_mul(
                size_of::<crate::hashlife::gc::relocation_plan::RelocationPlan>(),
            ));
        let bytes = workspace
            + self.segments.len() * NodeSegment::allocated_bytes()
            + self.segments.capacity() * size_of::<NodeSegment>();
        #[cfg(feature = "pooled-loader-scratch")]
        let bytes = bytes
            .saturating_sub(
                self.pooled_segments
                    * (11 * NODE_SEGMENT_LEN * size_of::<u32>()
                        + 2 * NODE_SEGMENT_LEN
                        + NODE_SEGMENT_LEN / 64 * size_of::<u64>()),
            )
            .saturating_add(self.loader_pool.reserved_bytes());
        bytes
    }

    pub(in crate::hashlife) fn try_reserve_nodes_with_receipt(
        &mut self,
        additional: usize,
    ) -> (Result<(), ()>, NodeAllocationReceipt) {
        #[cfg(feature = "reserved-gc-step")]
        {
            let required = self.len.saturating_add(additional);
            let missing = required
                .saturating_sub(self.capacity())
                .div_ceil(NODE_SEGMENT_LEN);
            let target = self.segments.len().saturating_add(missing);
            if target > self.segments.capacity() && target <= prepared_columns::COMMIT_SEGMENT_LIMIT
            {
                let mut receipt = NodeAllocationReceipt::default();
                let mut preparation = match prepared_columns::PreparedNodeColumns::begin(
                    self,
                    additional,
                    &mut receipt,
                ) {
                    Ok(Some(preparation)) => preparation,
                    Ok(None) => return (Ok(()), receipt),
                    Err(()) => return (Err(()), receipt),
                };
                loop {
                    let mut budget = NODE_SEGMENT_LEN;
                    match preparation.poll(self, &mut budget, &mut receipt) {
                        Ok(true) => break,
                        Ok(false) => {}
                        Err(()) => return (Err(()), receipt),
                    }
                }
                let mut budget = NODE_SEGMENT_LEN;
                return match preparation.commit(self, &mut budget) {
                    Ok(true) => (Ok(()), receipt),
                    Ok(false) | Err(()) => (Err(()), receipt),
                };
            }
        }
        self.try_reserve_nodes_synchronously(additional)
    }

    fn try_reserve_nodes_synchronously(
        &mut self,
        additional: usize,
    ) -> (Result<(), ()>, NodeAllocationReceipt) {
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
        if self.segments.try_reserve_exact(missing_segments).is_err() {
            return (Err(()), receipt);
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
                Err(_) => return (Err(()), receipt),
            };
            self.segments.push(segment);
        }
        (Ok(()), receipt)
    }

    pub(in crate::hashlife) fn push(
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
        #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
        {
            let (segment, row) = self.location_mut(index);
            segment.generations[row] = 1;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(index, true, 1);
    }
}
