//! Private arena-directory and segment preparation before publication.
use super::{
    NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns, NodeSegment,
    prepared_segment::PreparedNodeSegment,
};
use std::mem::size_of;

pub(super) const COMMIT_SEGMENT_LIMIT: usize = 1024;

pub(in crate::hashlife) struct PreparedNodeColumns {
    segments: Vec<NodeSegment>,
    builder: Option<PreparedNodeSegment>,
    pending: Option<NodeSegment>,
    missing: usize,
    old_len: usize,
    old_count: usize,
    old_capacity: usize,
    old_revision: u64,
}

impl PreparedNodeColumns {
    pub(in crate::hashlife) fn supported(columns: &NodeColumns, additional: usize) -> bool {
        let Some(required) = columns.len.checked_add(additional) else {
            return false;
        };
        let missing = required
            .saturating_sub(columns.capacity())
            .div_ceil(NODE_SEGMENT_LEN);
        if missing == 0 {
            return true;
        }
        let Some(target) = columns.segments.len().checked_add(missing) else {
            return false;
        };
        target > columns.segments.capacity() && target <= COMMIT_SEGMENT_LIMIT
    }

    pub(in crate::hashlife) fn can_publish(&self, columns: &NodeColumns) -> bool {
        self.segments.len() == self.missing
            && self.pending.is_none()
            && self.builder.is_none()
            && columns.len == self.old_len
            && columns.segments.len() == self.old_count
            && columns.segments.capacity() == self.old_capacity
            && columns.slot_revision == self.old_revision
    }

    pub(in crate::hashlife) fn publish_cost(&self) -> usize {
        self.old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1)
    }

    /// Caller must validate `can_publish` under exclusive ownership first.
    pub(in crate::hashlife) fn publish_ready(&mut self, columns: &mut NodeColumns) {
        self.segments.append(&mut columns.segments);
        self.segments.rotate_left(self.missing);
        columns.segments = std::mem::take(&mut self.segments);
    }

    /// Reserve the replacement directory. Allocation latency is not bounded.
    pub(in crate::hashlife) fn begin(
        columns: &NodeColumns,
        additional: usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<Option<Self>, ()> {
        let required = columns.len.checked_add(additional).ok_or(())?;
        let missing = required
            .saturating_sub(columns.capacity())
            .div_ceil(NODE_SEGMENT_LEN);
        if missing == 0 {
            return Ok(None);
        }
        let total = columns.segments.len().checked_add(missing).ok_or(())?;
        if total > COMMIT_SEGMENT_LIMIT {
            return Err(());
        }
        let mut segments = Vec::new();
        receipt.record_vec_attempt::<NodeSegment>(total);
        segments.try_reserve_exact(total).map_err(|_| ())?;
        let bytes = (segments.capacity() as u128).saturating_mul(size_of::<NodeSegment>() as u128);
        receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(bytes);
        receipt.peak_extra_bytes = receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
        if segments.capacity() != total {
            return Err(());
        }
        Ok(Some(Self {
            segments,
            builder: None,
            pending: None,
            missing,
            old_len: columns.len,
            old_count: columns.segments.len(),
            old_capacity: columns.segments.capacity(),
            old_revision: columns.slot_revision,
        }))
    }

    /// Build one bounded part at a time. The original directory is unchanged.
    pub(in crate::hashlife) fn poll(
        &mut self,
        columns: &mut NodeColumns,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<bool, ()> {
        if columns.len != self.old_len
            || columns.segments.len() != self.old_count
            || columns.segments.capacity() != self.old_capacity
            || columns.slot_revision != self.old_revision
        {
            return Err(());
        }
        loop {
            if let Some(segment) = self.pending.take() {
                if *budget == 0 {
                    self.pending = Some(segment);
                    return Ok(false);
                }
                *budget -= 1;
                self.segments.push(segment);
            }
            if self.segments.len() == self.missing {
                return Ok(true);
            }
            let builder = self
                .builder
                .get_or_insert_with(PreparedNodeSegment::default);
            match builder.poll(budget, receipt).map_err(|_| ())? {
                Some(segment) => {
                    self.builder = None;
                    self.pending = Some(segment);
                }
                None => return Ok(false),
            }
        }
    }

    /// Publish the ready directory only while its original owner is unchanged.
    pub(in crate::hashlife) fn commit(
        &mut self,
        columns: &mut NodeColumns,
        budget: &mut usize,
    ) -> Result<bool, ()> {
        if self.segments.len() != self.missing
            || self.pending.is_some()
            || self.builder.is_some()
            || columns.len != self.old_len
            || columns.segments.len() != self.old_count
            || columns.segments.capacity() != self.old_capacity
            || columns.slot_revision != self.old_revision
        {
            return Err(());
        }
        let cost = self
            .old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1);
        if *budget < cost {
            return Ok(false);
        }
        *budget -= cost;
        self.segments.append(&mut columns.segments);
        self.segments.rotate_left(self.missing);
        columns.segments = std::mem::take(&mut self.segments);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COMMIT_SEGMENT_LIMIT, NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns,
        PreparedNodeColumns,
    };
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalNodeRef, NodeId, PopulationStat};

    fn leaf(columns: &mut NodeColumns) {
        columns.push(
            0,
            PopulationStat::exact(0),
            [NodeId::ZERO; 4],
            CanonicalNodeRef::DEAD,
        );
    }

    #[test]
    fn private_directory_abort_stale_and_atomic_commit_preserve_old_nodes() {
        let mut columns = NodeColumns::default();
        columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("initial reserve");
        leaf(&mut columns);
        let old_bytes = columns.allocated_bytes();
        let mut receipt = NodeAllocationReceipt::default();
        let mut cancelled = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
            .or_invariant("begin")
            .or_invariant("growth");
        let mut budget = NODE_SEGMENT_LEN;
        assert!(
            !cancelled
                .poll(&mut columns, &mut budget, &mut receipt)
                .or_invariant("poll")
        );
        assert!(budget <= NODE_SEGMENT_LEN);
        assert_eq!(columns.allocated_bytes(), old_bytes);
        drop(cancelled);
        assert_eq!(columns.len(), 1);
        assert_eq!(columns.allocated_bytes(), old_bytes);
        let mut stale = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
            .or_invariant("begin")
            .or_invariant("growth");
        leaf(&mut columns);
        assert!(
            stale
                .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
                .is_err()
        );
        drop(stale);
        assert_eq!(columns.len(), 2);
        assert_eq!(columns.allocated_bytes(), old_bytes);
        let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
            .or_invariant("begin")
            .or_invariant("growth");
        let mut polls = 0;
        loop {
            let mut budget = NODE_SEGMENT_LEN;
            polls += 1;
            let done = prepared
                .poll(&mut columns, &mut budget, &mut receipt)
                .or_invariant("poll");
            assert!(budget <= NODE_SEGMENT_LEN);
            if done {
                break;
            }
            assert_eq!(columns.allocated_bytes(), old_bytes);
            assert_eq!(columns.len(), 2);
        }
        assert!(polls > 1);
        assert_eq!(columns.allocated_bytes(), old_bytes);
        assert!(
            !prepared
                .commit(&mut columns, &mut 1)
                .or_invariant("short commit")
        );
        assert_eq!(columns.allocated_bytes(), old_bytes);
        assert!(
            prepared
                .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
                .or_invariant("commit")
        );
        assert_eq!(columns.len(), 2);
        assert_eq!(columns.capacity(), 2 * NODE_SEGMENT_LEN);
        assert!(columns.allocated_bytes() > old_bytes);
        assert_eq!(columns.population(NodeId::ZERO), 0);
    }

    #[test]
    fn stale_ready_directory_is_never_published() {
        let mut columns = NodeColumns::default();
        columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("initial reserve");
        leaf(&mut columns);
        let old_bytes = columns.allocated_bytes();
        let mut receipt = NodeAllocationReceipt::default();
        let mut preparation = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
            .or_invariant("begin")
            .or_invariant("growth");
        loop {
            if preparation
                .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
                .or_invariant("poll")
            {
                break;
            }
        }
        leaf(&mut columns);
        assert!(
            preparation
                .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
                .is_err()
        );
        assert_eq!(columns.len(), 2);
        assert_eq!(columns.allocated_bytes(), old_bytes);
        assert_eq!(columns.population(NodeId::ZERO), 0);
    }

    #[test]
    fn oversized_staging_refuses_before_mutating_the_arena() {
        let columns = NodeColumns::default();
        let mut receipt = NodeAllocationReceipt::default();
        let additional = (COMMIT_SEGMENT_LIMIT + 1) * NODE_SEGMENT_LEN;
        assert!(PreparedNodeColumns::begin(&columns, additional, &mut receipt).is_err());
        assert_eq!(columns.allocated_bytes(), 0);
        assert_eq!(receipt.attempts, 0);
    }
}
