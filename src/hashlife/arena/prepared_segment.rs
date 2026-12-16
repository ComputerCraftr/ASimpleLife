//! Two-phase, bounded reservation and initialization of one private arena segment.
use super::{NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeId, NodeSegment};

#[derive(Default)]
pub(super) struct PreparedNodeSegment {
    reserved: u8,
    step: u8,
    initialized: usize,
    terminated: bool,
    #[cfg(feature = "pooled-loader-scratch")]
    pub(super) pool_offset: Option<usize>,
    levels: Vec<u8>,
    population_los: Vec<u64>,
    population_his: Vec<u64>,
    flags: Vec<u8>,
    nws: Vec<NodeId>,
    nes: Vec<NodeId>,
    sws: Vec<NodeId>,
    ses: Vec<NodeId>,
    #[cfg(not(feature = "compact-arena-fingerprint"))]
    fingerprints: Vec<u64>,
    orbit_words: Vec<u32>,
    mark_words: Vec<u64>,
    remap: Vec<NodeId>,
    generations: Vec<u32>,
}

impl PreparedNodeSegment {
    /// Reserve at most one typed column. Allocator latency is not a work unit.
    pub(super) fn poll_reserve(
        &mut self,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<bool, ()> {
        if self.terminated {
            return Err(());
        }
        if self.reserved == 13 {
            return Ok(true);
        }
        if *budget == 0 {
            return Ok(false);
        }
        *budget -= 1;
        macro_rules! reserve {
            ($field:ident, $ty:ty, $n:expr) => {{
                receipt.record_vec_attempt::<$ty>($n);
                self.$field.try_reserve_exact($n).map_err(|_| ())?;
                let bytes = (self.$field.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<$ty>() as u128);
                receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(bytes);
                receipt.peak_extra_bytes =
                    receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
                if self.$field.capacity() != $n {
                    return Err(());
                }
            }};
        }
        match self.reserved {
            0 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(levels, u8, NODE_SEGMENT_LEN)
            }
            1 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(population_los, u64, NODE_SEGMENT_LEN)
            }
            2 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(population_his, u64, NODE_SEGMENT_LEN)
            }
            3 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(flags, u8, NODE_SEGMENT_LEN)
            }
            4 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(nws, NodeId, NODE_SEGMENT_LEN)
            }
            5 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(nes, NodeId, NODE_SEGMENT_LEN)
            }
            6 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(sws, NodeId, NODE_SEGMENT_LEN)
            }
            7 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(ses, NodeId, NODE_SEGMENT_LEN)
            }
            #[cfg(not(feature = "compact-arena-fingerprint"))]
            8 => reserve!(fingerprints, u64, NODE_SEGMENT_LEN),
            #[cfg(feature = "compact-arena-fingerprint")]
            8 => {}
            9 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(orbit_words, u32, NODE_SEGMENT_LEN)
            }
            10 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(mark_words, u64, NODE_SEGMENT_LEN / 64)
            }
            11 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(remap, NodeId, NODE_SEGMENT_LEN)
            }
            12 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if self.pool_offset.is_some() {
                    self.reserved += 1;
                    return Ok(false);
                }
                reserve!(generations, u32, NODE_SEGMENT_LEN)
            }
            _ => return Err(()),
        }
        self.reserved += 1;
        Ok(self.reserved == 13)
    }

    /// Initialize at most a budgeted column. Reserved capacity prevents allocation.
    pub(super) fn poll(
        &mut self,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
        #[cfg(feature = "pooled-loader-scratch")] pool: &mut super::block_pool::BlockPool,
    ) -> Result<Option<NodeSegment>, ()> {
        if self.terminated {
            return Ok(None);
        }
        if self.reserved <= self.step && self.step < 13 {
            if *budget == 0 {
                return Ok(None);
            }
            if let Err(error) = self.poll_reserve(budget, receipt) {
                self.terminated = true;
                return Err(error);
            }
            return Ok(None);
        }
        macro_rules! initialize {
            ($field:ident, $ty:ty, $n:expr, $value:expr) => {{
                let target = $n;
                if self.initialized > target || self.$field.len() != self.initialized {
                    return Err(());
                }
                let count = (target - self.initialized).min(*budget);
                if count == 0 {
                    return Ok(None);
                }
                let next = self.initialized.checked_add(count).ok_or(())?;
                self.$field.resize(next, $value);
                receipt.record_initialized::<$ty>(count);
                self.initialized = next;
                *budget -= count;
                if self.initialized == target {
                    self.initialized = 0;
                    self.step += 1;
                }
                return Ok(None);
            }};
        }
        #[cfg(feature = "pooled-loader-scratch")]
        macro_rules! initialize_pool {
            ($offset:expr, $n:expr, $value:expr) => {{
                let offset = $offset;
                let target = $n;
                if self.initialized > target
                    || offset
                        .checked_add(target)
                        .is_none_or(|end| end > pool.len().saturating_mul(3))
                {
                    return Err(());
                }
                let count = (target - self.initialized).min(*budget);
                if count == 0 {
                    return Ok(None);
                }
                let start = offset.checked_add(self.initialized).ok_or(())?;
                let end = start.checked_add(count).ok_or(())?;
                for word in start..end {
                    super::NodeColumns::set_pool_word(pool, word, $value);
                }
                self.initialized += count;
                *budget -= count;
                if self.initialized == target {
                    self.initialized = 0;
                    self.step += 1;
                }
                return Ok(None);
            }};
        }
        match self.step {
            0 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(9 * NODE_SEGMENT_LEN / 2).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 8, 0);
                }
                initialize!(levels, u8, NODE_SEGMENT_LEN, 0)
            }
            1 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(offset) = self.pool_offset {
                    initialize_pool!(offset, NODE_SEGMENT_LEN, 0);
                }
                initialize!(population_los, u64, NODE_SEGMENT_LEN, 0)
            }
            2 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(NODE_SEGMENT_LEN).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN, 0);
                }
                initialize!(population_his, u64, NODE_SEGMENT_LEN, 0)
            }
            3 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base
                        .checked_add(37 * NODE_SEGMENT_LEN / 8 + NODE_SEGMENT_LEN / 64)
                        .ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 8, 0);
                }
                initialize!(flags, u8, NODE_SEGMENT_LEN, 0)
            }
            4 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(7 * NODE_SEGMENT_LEN / 2).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(nws, NodeId, NODE_SEGMENT_LEN, NodeId::default())
            }
            5 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(2 * NODE_SEGMENT_LEN).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(nes, NodeId, NODE_SEGMENT_LEN, NodeId::default())
            }
            6 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base
                        .checked_add(2 * NODE_SEGMENT_LEN + (NODE_SEGMENT_LEN / 2))
                        .ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(sws, NodeId, NODE_SEGMENT_LEN, NodeId::default())
            }
            7 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base
                        .checked_add(2 * NODE_SEGMENT_LEN + NODE_SEGMENT_LEN)
                        .ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(ses, NodeId, NODE_SEGMENT_LEN, NodeId::default())
            }
            #[cfg(not(feature = "compact-arena-fingerprint"))]
            8 => initialize!(fingerprints, u64, NODE_SEGMENT_LEN, 0),
            #[cfg(feature = "compact-arena-fingerprint")]
            8 => {
                if *budget == 0 {
                    return Ok(None);
                }
                *budget -= 1;
                self.step += 1;
                return Ok(None);
            }
            9 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base
                        .checked_add(19 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                        .ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(orbit_words, u32, NODE_SEGMENT_LEN, 0)
            }
            10 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(37 * NODE_SEGMENT_LEN / 8).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 64, 0);
                }
                initialize!(mark_words, u64, NODE_SEGMENT_LEN / 64, 0)
            }
            11 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base.checked_add(4 * NODE_SEGMENT_LEN).ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, u64::MAX);
                }
                initialize!(remap, NodeId, NODE_SEGMENT_LEN, NodeId::MAX)
            }
            12 => {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some(base) = self.pool_offset {
                    let offset = base
                        .checked_add(21 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                        .ok_or(())?;
                    initialize_pool!(offset, NODE_SEGMENT_LEN / 2, 0);
                }
                initialize!(generations, u32, NODE_SEGMENT_LEN, 0)
            }
            _ => {}
        }
        if *budget < NODE_SEGMENT_LEN / 64 {
            return Ok(None);
        }
        *budget -= NODE_SEGMENT_LEN / 64;
        self.terminated = true;
        Ok(Some(NodeSegment {
            #[cfg(not(feature = "pooled-loader-scratch"))]
            levels: std::mem::take(&mut self.levels).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            levels: match self.pool_offset {
                Some(base) => super::ByteColumn::Pooled(base + 9 * NODE_SEGMENT_LEN / 2),
                None => {
                    super::ByteColumn::Owned(std::mem::take(&mut self.levels).into_boxed_slice())
                }
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            population_los: std::mem::take(&mut self.population_los).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            population_los: match self.pool_offset {
                Some(offset) => super::PopulationColumn::Pooled(offset),
                None => super::PopulationColumn::Owned(
                    std::mem::take(&mut self.population_los).into_boxed_slice(),
                ),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            population_his: std::mem::take(&mut self.population_his).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            population_his: match self.pool_offset {
                Some(offset) => super::PopulationColumn::Pooled(offset + NODE_SEGMENT_LEN),
                None => super::PopulationColumn::Owned(
                    std::mem::take(&mut self.population_his).into_boxed_slice(),
                ),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            flags: std::mem::take(&mut self.flags).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            flags: match self.pool_offset {
                Some(base) => super::ByteColumn::Pooled(
                    base + 37 * NODE_SEGMENT_LEN / 8 + NODE_SEGMENT_LEN / 64,
                ),
                None => {
                    super::ByteColumn::Owned(std::mem::take(&mut self.flags).into_boxed_slice())
                }
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            nws: std::mem::take(&mut self.nws).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            nws: match self.pool_offset {
                Some(base) => super::ChildColumn::Pooled(base + 7 * NODE_SEGMENT_LEN / 2),
                None => super::ChildColumn::Owned(std::mem::take(&mut self.nws).into_boxed_slice()),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            nes: std::mem::take(&mut self.nes).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            nes: match self.pool_offset {
                Some(base) => super::ChildColumn::Pooled(base + 2 * NODE_SEGMENT_LEN),
                None => super::ChildColumn::Owned(std::mem::take(&mut self.nes).into_boxed_slice()),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            sws: std::mem::take(&mut self.sws).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            sws: match self.pool_offset {
                Some(base) => {
                    super::ChildColumn::Pooled(base + 2 * NODE_SEGMENT_LEN + (NODE_SEGMENT_LEN / 2))
                }
                None => super::ChildColumn::Owned(std::mem::take(&mut self.sws).into_boxed_slice()),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            ses: std::mem::take(&mut self.ses).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            ses: match self.pool_offset {
                Some(base) => {
                    super::ChildColumn::Pooled(base + 2 * NODE_SEGMENT_LEN + NODE_SEGMENT_LEN)
                }
                None => super::ChildColumn::Owned(std::mem::take(&mut self.ses).into_boxed_slice()),
            },
            #[cfg(not(feature = "compact-arena-fingerprint"))]
            fingerprints: std::mem::take(&mut self.fingerprints).into_boxed_slice(),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            orbit_words: std::mem::take(&mut self.orbit_words).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            orbit_words: match self.pool_offset {
                Some(base) => super::U32Column::Pooled(
                    base + 19 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64,
                ),
                None => super::U32Column::Owned(
                    std::mem::take(&mut self.orbit_words).into_boxed_slice(),
                ),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            mark_words: std::mem::take(&mut self.mark_words).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            mark_words: match self.pool_offset {
                Some(base) => super::PopulationColumn::Pooled(base + 37 * NODE_SEGMENT_LEN / 8),
                None => super::PopulationColumn::Owned(
                    std::mem::take(&mut self.mark_words).into_boxed_slice(),
                ),
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            remap: std::mem::take(&mut self.remap).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            remap: match self.pool_offset {
                Some(base) => super::ChildColumn::Pooled(base + 4 * NODE_SEGMENT_LEN),
                None => {
                    super::ChildColumn::Owned(std::mem::take(&mut self.remap).into_boxed_slice())
                }
            },
            #[cfg(not(feature = "pooled-loader-scratch"))]
            generations: std::mem::take(&mut self.generations).into_boxed_slice(),
            #[cfg(feature = "pooled-loader-scratch")]
            generations: match self.pool_offset {
                Some(base) => super::U32Column::Pooled(
                    base + 21 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64,
                ),
                None => super::U32Column::Owned(
                    std::mem::take(&mut self.generations).into_boxed_slice(),
                ),
            },
            free_words: [0; NODE_SEGMENT_LEN / 64],
            free_summary: 0,
            free_epoch: 0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeId, PreparedNodeSegment};
    use crate::RequiredExt;

    #[test]
    fn pre_reserved_columns_initialize_without_allocator_attempts() {
        let mut preparation = PreparedNodeSegment::default();
        let mut receipt = NodeAllocationReceipt::default();
        loop {
            let mut budget = 1;
            if preparation
                .poll_reserve(&mut budget, &mut receipt)
                .or_invariant("reserve")
            {
                break;
            }
            assert_eq!(budget, 0);
        }
        assert_eq!(
            receipt.attempts,
            13 - u128::from(cfg!(feature = "compact-arena-fingerprint"))
        );
        let attempts = receipt.attempts;
        let segment = loop {
            let mut budget = NODE_SEGMENT_LEN;
            if let Some(segment) = preparation
                .poll(
                    &mut budget,
                    &mut receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut super::super::block_pool::BlockPool::default(),
                )
                .or_invariant("initialize")
            {
                break segment;
            }
            assert!(budget <= NODE_SEGMENT_LEN);
        };
        assert_eq!(receipt.attempts, attempts);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert!(segment.levels.iter().all(|value| *value == 0));
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.levels, super::super::ByteColumn::Owned(values) if values.iter().all(|value| *value == 0))
        );
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert!(segment.remap.iter().all(|value| *value == NodeId::MAX));
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.remap, super::super::ChildColumn::Owned(values) if values.iter().all(|value| *value == NodeId::MAX))
        );
    }

    #[test]
    fn small_budgets_finish_reserved_owned_columns_without_more_allocations() {
        let mut preparation = PreparedNodeSegment::default();
        let mut receipt = NodeAllocationReceipt::default();
        while !preparation
            .poll_reserve(&mut 1, &mut receipt)
            .or_invariant("reserve")
        {}
        let attempts = receipt.attempts;
        let mut completed = false;
        for _ in 0..10_000 {
            let mut budget = 64;
            if preparation
                .poll(
                    &mut budget,
                    &mut receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut super::super::block_pool::BlockPool::default(),
                )
                .or_invariant("initialize")
                .is_some()
            {
                completed = true;
                break;
            }
            assert!(budget <= 64);
        }
        assert!(completed);
        assert_eq!(receipt.attempts, attempts);
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[test]
    fn small_budgets_finish_pooled_columns_without_more_allocations() {
        let tile_count = 24_000 / 3;
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(tile_count).or_invariant("reserve pool");
        while !pool.initialize(tile_count, &mut 4096) {}
        for _ in 0..tile_count {
            pool.push(super::super::LoanTile {
                key_words: [7, 9],
                payload: 11,
            })
            .or_invariant("fill");
        }
        let mut preparation = PreparedNodeSegment {
            pool_offset: Some(0),
            ..PreparedNodeSegment::default()
        };
        let mut receipt = NodeAllocationReceipt::default();
        while !preparation
            .poll_reserve(&mut 1, &mut receipt)
            .or_invariant("reserve")
        {}
        let attempts = receipt.attempts;
        let mut result = None;
        for _ in 0..10_000 {
            let mut budget = 64;
            if let Some(segment) = preparation
                .poll(&mut budget, &mut receipt, &mut pool)
                .or_invariant("initialize")
            {
                result = Some(segment);
                break;
            }
            assert!(budget <= 64);
        }
        let segment = result.or_invariant("segment completed");
        assert_eq!(receipt.attempts, attempts);
        assert!(matches!(
            segment.remap,
            super::super::ChildColumn::Pooled(_)
        ));
        assert_eq!(
            super::super::NodeColumns::pool_word(&pool, 4 * NODE_SEGMENT_LEN),
            u64::MAX
        );
        assert_eq!(super::super::NodeColumns::pool_word(&pool, 0), 0);
    }

    #[test]
    fn segment_initialization_yields_and_publishes_only_when_complete() {
        let mut preparation = PreparedNodeSegment::default();
        let mut receipt = NodeAllocationReceipt::default();
        let mut short = NODE_SEGMENT_LEN - 1;
        assert!(
            preparation
                .poll(
                    &mut short,
                    &mut receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut super::super::block_pool::BlockPool::default()
                )
                .or_invariant("short poll")
                .is_none()
        );
        assert_eq!(short, NODE_SEGMENT_LEN - 2);
        assert_eq!(receipt.attempts, 1);
        let mut polls = 0;
        let segment = loop {
            let mut budget = NODE_SEGMENT_LEN;
            polls += 1;
            let result = preparation
                .poll(
                    &mut budget,
                    &mut receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut super::super::block_pool::BlockPool::default(),
                )
                .or_invariant("poll");
            assert!(budget <= NODE_SEGMENT_LEN);
            if let Some(segment) = result {
                break segment;
            }
        };
        assert!(polls > 1);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert_eq!(segment.levels.len(), NODE_SEGMENT_LEN);
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.levels, super::super::ByteColumn::Owned(values) if values.len() == NODE_SEGMENT_LEN)
        );
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert!(segment.levels.iter().all(|value| *value == 0));
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.levels, super::super::ByteColumn::Owned(values) if values.iter().all(|value| *value == 0))
        );
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert!(segment.remap.iter().all(|value| *value == NodeId::MAX));
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.remap, super::super::ChildColumn::Owned(values) if values.iter().all(|value| *value == NodeId::MAX))
        );
        #[cfg(not(feature = "pooled-loader-scratch"))]
        assert_eq!(segment.generations.len(), NODE_SEGMENT_LEN);
        #[cfg(feature = "pooled-loader-scratch")]
        assert!(
            matches!(&segment.generations, super::super::U32Column::Owned(values) if values.len() == NODE_SEGMENT_LEN)
        );
        assert_eq!(
            receipt.attempts,
            13 - u128::from(cfg!(feature = "compact-arena-fingerprint"))
        );
        assert!(
            preparation
                .poll(
                    &mut { NODE_SEGMENT_LEN },
                    &mut receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut super::super::block_pool::BlockPool::default()
                )
                .or_invariant("finished poll")
                .is_none()
        );
        assert_eq!(
            receipt.attempts,
            13 - u128::from(cfg!(feature = "compact-arena-fingerprint"))
        );
    }
}
