//! Private arena-directory and segment preparation before publication.
use super::{
    NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns, NodeSegment,
    prepared_segment::PreparedNodeSegment,
};
use crate::RequiredExt;
use std::mem::size_of;

pub(in crate::hashlife) const COMMIT_SEGMENT_LIMIT: usize = 1024;

/// A geometrically sized directory, capped by the bounded publication limit.
pub(super) fn directory_slack_capacity(total: usize) -> Option<usize> {
    Some(
        total
            .checked_add(1)?
            .checked_next_power_of_two()?
            .min(COMMIT_SEGMENT_LIMIT),
    )
}

fn reserve_directory(
    exact: usize,
    preferred: usize,
    receipt: &mut NodeAllocationReceipt,
    mut reserve: impl FnMut(&mut Vec<NodeSegment>, usize) -> Result<(), ()>,
) -> Result<Vec<NodeSegment>, ()> {
    let mut segments = Vec::new();
    receipt.record_vec_attempt::<NodeSegment>(preferred);
    let chosen = if reserve(&mut segments, preferred).is_ok() {
        preferred
    } else if preferred != exact {
        receipt.record_vec_attempt::<NodeSegment>(exact);
        reserve(&mut segments, exact)?;
        exact
    } else {
        return Err(());
    };
    let bytes = (segments.capacity() as u128).saturating_mul(size_of::<NodeSegment>() as u128);
    receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(bytes);
    receipt.peak_extra_bytes = receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
    if segments.capacity() != chosen {
        return Err(());
    }
    Ok(segments)
}

pub(in crate::hashlife) struct PreparedNodeColumns {
    segments: Vec<NodeSegment>,
    builder: Option<PreparedNodeSegment>,
    provisioned_builders: Vec<PreparedNodeSegment>,
    provision_cursor: usize,
    pending: Option<NodeSegment>,
    direct_append: bool,
    missing: usize,
    old_len: usize,
    old_count: usize,
    old_capacity: usize,
    old_revision: u64,
    #[cfg(feature = "pooled-loader-scratch")]
    old_pool_used: usize,
    #[cfg(feature = "pooled-loader-scratch")]
    old_pool_epoch: u64,
    #[cfg(feature = "pooled-loader-scratch")]
    old_pool_len: usize,
    #[cfg(feature = "pooled-loader-scratch")]
    old_pool_capacity: usize,
    #[cfg(feature = "pooled-loader-scratch")]
    old_pool_address: usize,
    #[cfg(feature = "pooled-loader-scratch")]
    pool_offset: Option<usize>,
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
        target <= COMMIT_SEGMENT_LIMIT
    }

    pub(in crate::hashlife) fn can_publish(&self, columns: &NodeColumns) -> bool {
        ((self.direct_append && self.pending.is_some() && self.segments.is_empty())
            || (!self.direct_append
                && self.segments.len() == self.missing
                && self.pending.is_none()))
            && self.builder.is_none()
            && self.provisioned_builders.is_empty()
            && columns.len == self.old_len
            && columns.segments.len() == self.old_count
            && columns.segments.capacity() == self.old_capacity
            && columns.slot_revision == self.old_revision
            && self.pool_current(columns)
    }

    fn pool_current(&self, columns: &NodeColumns) -> bool {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            columns.pool_used_words == self.old_pool_used
                && columns.pool_epoch == self.old_pool_epoch
                && columns.loader_pool.len() == self.old_pool_len
                && columns.loader_pool.capacity() == self.old_pool_capacity
                && columns.loader_pool.as_ptr() as usize == self.old_pool_address
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let _ = columns;
            true
        }
    }

    pub(in crate::hashlife) fn publish_cost(&self) -> usize {
        self.old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1)
    }

    /// Caller must validate `can_publish` under exclusive ownership first.
    pub(in crate::hashlife) fn publish_ready(&mut self, columns: &mut NodeColumns) {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pool_offset.is_some() {
            columns.pool_used_words += 23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64;
            columns.pooled_segments += 1;
        }
        if self.direct_append {
            columns
                .segments
                .push(self.pending.take().or_invariant("prepared segment"));
        } else {
            self.segments.append(&mut columns.segments);
            self.segments.rotate_left(self.missing);
            columns.segments = std::mem::take(&mut self.segments);
        }
    }

    /// Reserve the replacement directory. Allocation latency is not bounded.
    pub(in crate::hashlife) fn begin(
        columns: &NodeColumns,
        additional: usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<Option<Self>, ()> {
        Self::begin_with_slack(columns, additional, receipt, false)
    }

    pub(in crate::hashlife) fn begin_with_slack(
        columns: &NodeColumns,
        additional: usize,
        receipt: &mut NodeAllocationReceipt,
        allow_slack: bool,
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
        let direct_append = missing == 1 && total <= columns.segments.capacity();
        // Charged geometric headroom lets later one-segment appends reuse this
        // directory. The exact path remains available when headroom cannot fit.
        let directory_capacity = if allow_slack && total < COMMIT_SEGMENT_LIMIT {
            directory_slack_capacity(total).ok_or(())?
        } else {
            total
        };
        let segments = if direct_append {
            Vec::new()
        } else {
            reserve_directory(total, directory_capacity, receipt, |segments, capacity| {
                segments.try_reserve_exact(capacity).map_err(|_| ())
            })?
        };
        #[cfg(feature = "pooled-loader-scratch")]
        let pool_offset = if missing == 1
            && columns
                .pool_used_words
                .checked_add(23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                .is_some_and(|end| {
                    columns
                        .pool_segment_limit_words()
                        .is_some_and(|limit| end <= limit)
                }) {
            Some(columns.pool_used_words)
        } else {
            None
        };
        Ok(Some(Self {
            segments,
            builder: None,
            provisioned_builders: Vec::new(),
            provision_cursor: 0,
            pending: None,
            direct_append,
            missing,
            old_len: columns.len,
            old_count: columns.segments.len(),
            old_capacity: columns.segments.capacity(),
            old_revision: columns.slot_revision,
            #[cfg(feature = "pooled-loader-scratch")]
            old_pool_used: columns.pool_used_words,
            #[cfg(feature = "pooled-loader-scratch")]
            old_pool_epoch: columns.pool_epoch,
            #[cfg(feature = "pooled-loader-scratch")]
            old_pool_len: columns.loader_pool.len(),
            #[cfg(feature = "pooled-loader-scratch")]
            old_pool_capacity: columns.loader_pool.capacity(),
            #[cfg(feature = "pooled-loader-scratch")]
            old_pool_address: columns.loader_pool.as_ptr() as usize,
            #[cfg(feature = "pooled-loader-scratch")]
            pool_offset,
        }))
    }

    pub(in crate::hashlife) fn provision_pool_bytes(&self) -> Option<u128> {
        if self.missing == 1 {
            Some(0)
        } else {
            (self.missing as u128).checked_mul(size_of::<PreparedNodeSegment>() as u128)
        }
    }

    /// Reserve private column capacities during measured acquisition.
    /// Each poll performs at most one allocator call and never initializes a column.
    pub(in crate::hashlife) fn poll_provision(
        &mut self,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<bool, ()> {
        if self.missing == 0 {
            return Ok(true);
        }
        if self.pending.is_some() || !self.segments.is_empty() {
            return Err(());
        }
        // A single segment can use the builder already owned by this cursor.
        // This avoids a separately allocated one-element builder pool.
        if self.missing == 1 {
            if !self.provisioned_builders.is_empty() || self.provision_cursor > 1 {
                return Err(());
            }
            if self.provision_cursor == 1 {
                return Ok(self.builder.is_some());
            }
            if self.builder.is_none() {
                if *budget == 0 {
                    return Ok(false);
                }
                *budget -= 1;
                let builder = PreparedNodeSegment::default();
                #[cfg(feature = "pooled-loader-scratch")]
                let mut builder = builder;
                #[cfg(feature = "pooled-loader-scratch")]
                {
                    builder.pool_offset = self.pool_offset;
                }
                self.builder = Some(builder);
                return Ok(false);
            }
            let done = self
                .builder
                .as_mut()
                .ok_or(())?
                .poll_reserve(budget, receipt)?;
            if done {
                self.provision_cursor = 1;
            }
            return Ok(done);
        }
        if self.builder.is_some() {
            return Err(());
        }
        if self.provisioned_builders.capacity() == 0 {
            if *budget == 0 {
                return Ok(false);
            }
            *budget -= 1;
            receipt.record_vec_attempt::<PreparedNodeSegment>(self.missing);
            self.provisioned_builders
                .try_reserve_exact(self.missing)
                .map_err(|_| ())?;
            let bytes =
                (self.provisioned_builders.capacity() as u128)
                    .saturating_mul(size_of::<PreparedNodeSegment>() as u128);
            receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(bytes);
            receipt.peak_extra_bytes = receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
            if self.provisioned_builders.capacity() != self.missing {
                return Err(());
            }
            return Ok(false);
        }
        if self.provisioned_builders.len() < self.missing {
            if *budget == 0 {
                return Ok(false);
            }
            *budget -= 1;
            self.provisioned_builders
                .push(PreparedNodeSegment::default());
            return Ok(false);
        }
        if self.provision_cursor < self.missing {
            if self.provisioned_builders[self.provision_cursor].poll_reserve(budget, receipt)? {
                self.provision_cursor += 1;
            }
            return Ok(self.provision_cursor == self.missing);
        }
        Ok(true)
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
            || !self.pool_current(columns)
        {
            return Err(());
        }
        loop {
            if self.direct_append && self.pending.is_some() {
                return Ok(true);
            }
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
            if !self.provisioned_builders.is_empty() && self.provision_cursor != self.missing {
                return Err(());
            }
            if self.builder.is_none() {
                let builder = self.provisioned_builders.pop().unwrap_or_default();
                #[cfg(feature = "pooled-loader-scratch")]
                let mut builder = builder;
                #[cfg(feature = "pooled-loader-scratch")]
                if self.missing == 1 {
                    builder.pool_offset = self.pool_offset;
                }
                self.builder = Some(builder);
            }
            let builder = self.builder.as_mut().ok_or(())?;
            match builder
                .poll(
                    budget,
                    receipt,
                    #[cfg(feature = "pooled-loader-scratch")]
                    &mut columns.loader_pool,
                )
                .map_err(|_| ())?
            {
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
        if !self.can_publish(columns) {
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
        self.publish_ready(columns);
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
