#[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
use super::RelocationOrigin;
#[cfg(feature = "pooled-loader-scratch")]
use super::{
    ByteColumn, ChildColumn, NODE_SEGMENT_MASK, NODE_SEGMENT_SHIFT, NodeId, PopulationColumn,
    ShapePoolClaim, U32Column, block_pool,
};
use super::{JoinOrigin, NodeColumns};
#[cfg(feature = "pooled-loader-scratch")]
use crate::RequiredExt;
impl NodeColumns {
    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn relocation_pool_available(&self) -> bool {
        !self.relocation_in_pool
            && !self.relocation_legacy_borrowed
            && self.relocation_legacy.0.is_empty()
            && self.loader_pool.relocation_available()
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn relocation_legacy_capacity(&self) -> usize {
        self.relocation_legacy.0.capacity()
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn reserve_relocation_legacy(&mut self) -> Option<usize> {
        if self.relocation_legacy.0.capacity() == 1 {
            return Some(1);
        }
        if self.relocation_legacy.0.capacity() != 0 || !self.relocation_legacy.0.is_empty() {
            return None;
        }
        self.relocation_legacy.0.try_reserve_exact(1).ok()?;
        Some(self.relocation_legacy.0.capacity())
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn discard_relocation_legacy(&mut self) {
        if !self.relocation_legacy_borrowed && self.relocation_legacy.0.is_empty() {
            self.relocation_legacy.0 = Vec::new();
        }
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn install_relocation(
        &mut self,
        plan: &mut Option<crate::hashlife::gc::relocation_plan::RelocationPlan>,
    ) -> bool {
        if self.relocation_in_pool
            || self.relocation_legacy_borrowed
            || !self.relocation_legacy.0.is_empty()
        {
            return false;
        }
        if self.loader_pool.install_relocation(plan) {
            self.relocation_in_pool = true;
            return true;
        }
        if self.relocation_legacy.0.capacity() != 1 {
            return false;
        }
        let Some(plan) = plan.take() else {
            return false;
        };
        self.relocation_legacy.0.push(plan);
        true
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn relocation_first(
        &self,
    ) -> Option<&crate::hashlife::gc::relocation_plan::RelocationPlan> {
        if self.relocation_in_pool {
            self.loader_pool.relocation_first()
        } else {
            self.relocation_legacy.0.first()
        }
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn take_relocation(
        &mut self,
    ) -> Option<(
        RelocationOrigin,
        crate::hashlife::gc::relocation_plan::RelocationPlan,
    )> {
        if self.relocation_in_pool {
            let (claim, plan) = self.loader_pool.take_relocation(self.pool_epoch)?;
            return Some((RelocationOrigin::Pool(claim), plan));
        }
        if self.relocation_legacy_borrowed {
            return None;
        }
        let plan = self.relocation_legacy.0.pop()?;
        self.relocation_legacy_borrowed = true;
        Some((RelocationOrigin::Legacy, plan))
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn return_relocation(
        &mut self,
        origin: RelocationOrigin,
        plan: &mut Option<crate::hashlife::gc::relocation_plan::RelocationPlan>,
    ) -> bool {
        match origin {
            RelocationOrigin::Pool(claim) => {
                self.loader_pool
                    .return_relocation(self.pool_epoch, claim, plan)
            }
            RelocationOrigin::Legacy => {
                if !self.relocation_legacy_borrowed
                    || !self.relocation_legacy.0.is_empty()
                    || self.relocation_legacy.0.capacity() != 1
                {
                    return false;
                }
                let Some(plan) = plan.take() else {
                    return false;
                };
                self.relocation_legacy.0.push(plan);
                self.relocation_legacy_borrowed = false;
                true
            }
        }
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn clear_relocation(&mut self) {
        if self.relocation_in_pool {
            if self.loader_pool.clear_relocation() {
                self.relocation_in_pool = false;
            }
        } else if !self.relocation_legacy_borrowed {
            self.relocation_legacy.0.clear();
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn pool_join_available(&self) -> bool {
        self.join_workspace.capacity() == 0 && self.loader_pool.can_reserve_join()
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn pool_join_is_published(&self) -> bool {
        self.pooled_join_published
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn reserve_pool_join(&mut self) -> Option<block_pool::JoinClaim> {
        if self.join_workspace.capacity() != 0 {
            return None;
        }
        self.loader_pool.reserve_join(self.pool_epoch)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn take_pool_join(
        &mut self,
        claim: block_pool::JoinClaim,
    ) -> Option<crate::hashlife::node::join_preflight::JoinWorkspace> {
        self.loader_pool.take_join(self.pool_epoch, claim)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn put_pool_join(
        &mut self,
        claim: block_pool::JoinClaim,
        workspace: &mut Option<crate::hashlife::node::join_preflight::JoinWorkspace>,
    ) -> bool {
        self.loader_pool.put_join(self.pool_epoch, claim, workspace)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn release_pool_join(
        &mut self,
        claim: block_pool::JoinClaim,
        publish: bool,
    ) -> bool {
        if !self.loader_pool.release_join(self.pool_epoch, claim) {
            return false;
        }
        self.pooled_join_published = publish;
        true
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn join_ready(&self) -> bool {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first().is_some();
        }
        !self.join_legacy_borrowed && self.join_workspace.capacity() != 0
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn join_first(
        &self,
    ) -> Option<&crate::hashlife::node::join_preflight::JoinWorkspace> {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first();
        }
        self.join_workspace.first()
    }

    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn join_first_mut(
        &mut self,
    ) -> Option<&mut crate::hashlife::node::join_preflight::JoinWorkspace> {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first_mut();
        }
        self.join_workspace.first_mut()
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn take_join(
        &mut self,
    ) -> Option<(
        JoinOrigin,
        crate::hashlife::node::join_preflight::JoinWorkspace,
    )> {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            let claim = self.loader_pool.reserve_join(self.pool_epoch)?;
            let workspace = self.loader_pool.take_join(self.pool_epoch, claim)?;
            return Some((JoinOrigin::Pool(claim), workspace));
        }
        if self.join_legacy_borrowed || self.join_workspace.capacity() != 1 {
            return None;
        }
        self.join_legacy_borrowed = true;
        let workspace = self.join_workspace.pop();
        let fresh = workspace.is_none();
        Some((JoinOrigin::Legacy { fresh }, workspace.unwrap_or_default()))
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn return_join(
        &mut self,
        origin: JoinOrigin,
        workspace: &mut Option<crate::hashlife::node::join_preflight::JoinWorkspace>,
    ) -> bool {
        match origin {
            #[cfg(feature = "pooled-loader-scratch")]
            JoinOrigin::Pool(claim) => {
                self.loader_pool.put_join(self.pool_epoch, claim, workspace)
                    && self.loader_pool.release_join(self.pool_epoch, claim)
            }
            JoinOrigin::Legacy { .. } => {
                if !self.join_legacy_borrowed
                    || self.join_workspace.capacity() != 1
                    || !self.join_workspace.is_empty()
                {
                    return false;
                }
                let Some(value) = workspace.take() else {
                    return false;
                };
                self.join_workspace.push(value);
                self.join_legacy_borrowed = false;
                true
            }
        }
    }

    #[cfg(all(test, feature = "pooled-loader-scratch"))]
    pub(in crate::hashlife) fn loader_pool_ptr(&self) -> *const () {
        self.loader_pool.as_ptr()
    }

    #[cfg(all(test, feature = "pooled-loader-scratch"))]
    pub(in crate::hashlife) fn loader_pool_capacity(&self) -> usize {
        self.loader_pool.capacity()
    }

    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn audit_loader_pool(&self) -> (usize, usize, usize) {
        (
            self.pooled_segments,
            self.pool_used_words,
            self.loader_pool.reserved_bytes(),
        )
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn take_unused_loader_pool(&mut self) -> block_pool::BlockPool {
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.pooled_join_published
            || self.loader_pool.join_reserved()
            || self.pool_relocation_busy()
            || self.loader_pool.capacity() == 0
        {
            return block_pool::BlockPool::default();
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return block_pool::BlockPool::default();
        };
        self.pool_epoch = next_epoch;
        self.pool_used_words = 0;
        std::mem::take(&mut self.loader_pool)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn install_unused_loader_pool(
        &mut self,
        pool: &mut block_pool::BlockPool,
    ) -> bool {
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.loader_pool.capacity() != 0
            || pool.capacity() == 0
            || (!pool.has_join() && !pool.is_legacy())
        {
            return false;
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return false;
        };
        self.pool_epoch = next_epoch;
        self.loader_pool = std::mem::take(pool);
        true
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn discard_idle_pooled_join(&mut self) {
        if self.pooled_join_published
            && !self.loader_pool.join_reserved()
            && self
                .loader_pool
                .join_first()
                .is_some_and(|workspace| workspace.growth.is_none())
        {
            self.pooled_join_published = false;
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn pool_relocation_busy(&self) -> bool {
        #[cfg(feature = "future-memory-audit")]
        {
            self.relocation_in_pool || self.loader_pool.relocation_reserved()
        }
        #[cfg(not(feature = "future-memory-audit"))]
        {
            false
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn pool_has_no_live_segments(&self) -> bool {
        self.pooled_segments == 0
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn release_unused_loader_pool(&mut self) -> usize {
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.pooled_join_published
            || self.loader_pool.join_reserved()
            || self.pool_relocation_busy()
            || self.loader_pool.capacity() == 0
        {
            return 0;
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return 0;
        };
        self.pool_epoch = next_epoch;
        let bytes = self.loader_pool.reserved_bytes();
        self.loader_pool = block_pool::BlockPool::default();
        self.pool_used_words = 0;
        bytes
    }

    /// Keep a disjoint tail available for one explicitly owned shape bitmap.
    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn pool_segment_limit_words(&self) -> Option<usize> {
        let words = self.loader_pool.len().checked_mul(3)?;
        words.checked_sub(words / 8)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn claim_shape_pool(&mut self, words: usize) -> Option<ShapePoolClaim> {
        if words == 0 || self.shape_pool_claim.is_some() {
            return None;
        }
        let total = self.loader_pool.len().checked_mul(3)?;
        let offset = self.pool_segment_limit_words()?;
        if self.pool_used_words > offset || words > total.checked_sub(offset)? {
            return None;
        }
        let serial = self.shape_pool_serial.checked_add(1)?;
        let claim = ShapePoolClaim {
            offset,
            words,
            epoch: self.pool_epoch,
            serial,
        };
        self.shape_pool_serial = serial;
        self.shape_pool_claim = Some(claim);
        Some(claim)
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn release_shape_pool(&mut self, claim: ShapePoolClaim) -> bool {
        if self.shape_pool_claim != Some(claim) || self.pool_epoch != claim.epoch {
            return false;
        }
        self.shape_pool_claim = None;
        true
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn shape_pool_is_current(&self, claim: ShapePoolClaim) -> bool {
        self.shape_pool_claim == Some(claim) && self.pool_epoch == claim.epoch
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn shape_pool_word(
        &self,
        claim: ShapePoolClaim,
        word: usize,
    ) -> Option<u64> {
        if self.shape_pool_claim != Some(claim)
            || self.pool_epoch != claim.epoch
            || word >= claim.words
        {
            return None;
        }
        Some(Self::pool_word(
            &self.loader_pool,
            claim.offset.checked_add(word)?,
        ))
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn set_shape_pool_word(
        &mut self,
        claim: ShapePoolClaim,
        word: usize,
        value: u64,
    ) -> Option<()> {
        if self.shape_pool_claim != Some(claim)
            || self.pool_epoch != claim.epoch
            || word >= claim.words
        {
            return None;
        }
        let offset = claim.offset.checked_add(word)?;
        Self::set_pool_word(&mut self.loader_pool, offset, value);
        Some(())
    }
    #[cfg(feature = "pooled-loader-scratch")]
    #[inline(never)]
    pub(in crate::hashlife) fn pool_word(pool: &block_pool::BlockPool, word: usize) -> u64 {
        let tile = &pool[word / 3];
        match word % 3 {
            0 => tile.key_words[0],
            1 => tile.key_words[1],
            _ => tile.payload,
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline(never)]
    pub(in crate::hashlife) fn set_pool_word(
        pool: &mut block_pool::BlockPool,
        word: usize,
        value: u64,
    ) {
        let tile = &mut pool[word / 3];
        match word % 3 {
            0 => tile.key_words[0] = value,
            1 => tile.key_words[1] = value,
            _ => tile.payload = value,
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn set_population_word(
        &mut self,
        index: usize,
        high: bool,
        value: u64,
    ) {
        let row = index & NODE_SEGMENT_MASK;
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let column = if high {
            &mut segment.population_his
        } else {
            &mut segment.population_los
        };
        match column {
            PopulationColumn::Owned(values) => values[row] = value,
            PopulationColumn::Pooled(offset) => {
                Self::set_pool_word(&mut self.loader_pool, *offset + row, value)
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn population_word(&self, index: usize, high: bool) -> u64 {
        let (segment, row) = self.location(index);
        let column = if high {
            &segment.population_his
        } else {
            &segment.population_los
        };
        match column {
            PopulationColumn::Owned(values) => values[row],
            PopulationColumn::Pooled(offset) => Self::pool_word(&self.loader_pool, offset + row),
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn child_word(&self, index: usize, which: usize) -> NodeId {
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = match which {
            0 => &segment.nws,
            1 => &segment.nes,
            2 => &segment.sws,
            3 => &segment.ses,
            _ => &segment.remap,
        };
        match column {
            ChildColumn::Owned(values) => values[row],
            ChildColumn::Pooled(offset) => {
                let word = Self::pool_word(&self.loader_pool, offset + row / 2);
                let value = usize::try_from((word >> ((row % 2) * 32)) & u64::from(u32::MAX))
                    .or_invariant("pooled child id exceeds usize");
                NodeId::try_from(value).or_invariant("pooled child id exceeds u32")
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn set_child_word(
        &mut self,
        index: usize,
        which: usize,
        value: NodeId,
    ) {
        let row = index & NODE_SEGMENT_MASK;
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let column = match which {
            0 => &mut segment.nws,
            1 => &mut segment.nes,
            2 => &mut segment.sws,
            3 => &mut segment.ses,
            _ => &mut segment.remap,
        };
        match column {
            ChildColumn::Owned(values) => values[row] = value,
            ChildColumn::Pooled(offset) => {
                let word = *offset + row / 2;
                let shift = (row % 2) * 32;
                let old = Self::pool_word(&self.loader_pool, word);
                Self::set_pool_word(
                    &mut self.loader_pool,
                    word,
                    (old & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift),
                );
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn byte_word(&self, index: usize, flags: bool) -> u8 {
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if flags {
            &segment.flags
        } else {
            &segment.levels
        };
        match column {
            ByteColumn::Owned(values) => values[row],
            ByteColumn::Pooled(offset) => {
                let word = Self::pool_word(&self.loader_pool, offset + row / 8);
                u8::try_from((word >> ((row % 8) * 8)) & 255).or_invariant("level byte")
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn set_byte_word(&mut self, index: usize, flags: bool, value: u8) {
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if flags {
            &mut segment.flags
        } else {
            &mut segment.levels
        };
        match column {
            ByteColumn::Owned(values) => values[row] = value,
            ByteColumn::Pooled(offset) => {
                let word = *offset + row / 8;
                let shift = (row % 8) * 8;
                let old = Self::pool_word(&self.loader_pool, word);
                Self::set_pool_word(
                    &mut self.loader_pool,
                    word,
                    (old & !(255_u64 << shift)) | (u64::from(value) << shift),
                );
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn u32_word(&self, index: usize, generation: bool) -> u32 {
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if generation {
            &segment.generations
        } else {
            &segment.orbit_words
        };
        match column {
            U32Column::Owned(values) => values[row],
            U32Column::Pooled(offset) => {
                let word = Self::pool_word(&self.loader_pool, offset + row / 2);
                u32::try_from((word >> ((row % 2) * 32)) & u64::from(u32::MAX))
                    .or_invariant("orbit word")
            }
        }
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[inline]
    pub(in crate::hashlife) fn set_u32_word(&mut self, index: usize, generation: bool, value: u32) {
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if generation {
            &mut segment.generations
        } else {
            &mut segment.orbit_words
        };
        match column {
            U32Column::Owned(values) => values[row] = value,
            U32Column::Pooled(offset) => {
                let word = *offset + row / 2;
                let shift = (row % 2) * 32;
                let old = Self::pool_word(&self.loader_pool, word);
                Self::set_pool_word(
                    &mut self.loader_pool,
                    word,
                    (old & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift),
                );
            }
        }
    }
}
