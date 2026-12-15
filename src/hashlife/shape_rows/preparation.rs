//! Private segmented-row directory growth with deferred publication.
use super::SegmentedRows;
use std::mem::size_of;

const COMMIT_SEGMENT_LIMIT: usize = 1024;

pub(in crate::hashlife) struct PreparedRows<T: Copy> {
    segments: Vec<Vec<T>>,
    first: Option<Vec<T>>,
    missing: usize,
    first_new: usize,
    new_bytes: usize,
    copied: usize,
    old_len: usize,
    old_count: usize,
    old_directory_capacity: usize,
    old_first_len: usize,
    old_first_capacity: usize,
    failed: bool,
}

impl<T: Copy> PreparedRows<T> {
    pub(in crate::hashlife) fn supported<const PAGE: usize, const FIRST: usize>(
        rows: &SegmentedRows<T, PAGE, FIRST>,
        additional: usize,
    ) -> bool {
        let Some((target, missing, first_new, directory)) = rows.growth_plan(additional) else {
            return false;
        };
        (missing == 0 && first_new == 0) || (directory && target <= COMMIT_SEGMENT_LIMIT)
    }

    pub(in crate::hashlife) fn can_publish<const PAGE: usize, const FIRST: usize>(
        &self,
        rows: &SegmentedRows<T, PAGE, FIRST>,
    ) -> bool {
        !self.failed
            && self.current(rows)
            && self.segments.len() == self.missing
            && (self.old_count == 0
                || self.first_new <= self.old_first_capacity
                || (self.first.is_some() && self.copied == self.old_first_len))
    }

    pub(in crate::hashlife) fn publish_cost(&self) -> usize {
        self.old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1)
    }

    /// Caller must validate `can_publish` under exclusive ownership first.
    pub(in crate::hashlife) fn publish_ready<const PAGE: usize, const FIRST: usize>(
        &mut self,
        rows: &mut SegmentedRows<T, PAGE, FIRST>,
    ) {
        self.segments.append(&mut rows.segments);
        self.segments.rotate_left(self.missing);
        if let Some(first) = self.first.take() {
            self.segments[0] = first;
        }
        rows.segments = std::mem::take(&mut self.segments);
        rows.segment_bytes = self.new_bytes;
        self.failed = true;
    }

    /// Allocator latency is not bounded. The live owner remains unchanged.
    pub(in crate::hashlife) fn begin<const PAGE: usize, const FIRST: usize>(
        rows: &SegmentedRows<T, PAGE, FIRST>,
        additional: usize,
    ) -> Result<Option<Self>, ()> {
        let (target, missing, first_new, directory) = rows.growth_plan(additional).ok_or(())?;
        if !directory || target > COMMIT_SEGMENT_LIMIT {
            return Ok(None);
        }
        let old_first_capacity = rows
            .segments
            .first()
            .map_or(0, |page| page.capacity().min(PAGE));
        let old_first_len = rows.segments.first().map_or(0, Vec::len);
        let full_new = missing
            .checked_sub(usize::from(rows.segments.is_empty() && missing > 0))
            .ok_or(())?;
        let added = full_new
            .checked_mul(PAGE)
            .ok_or(())?
            .checked_add(first_new.saturating_sub(old_first_capacity))
            .ok_or(())?;
        let new_bytes = rows
            .segment_bytes
            .checked_add(added.checked_mul(size_of::<T>()).ok_or(())?)
            .ok_or(())?;
        let mut segments = Vec::new();
        segments.try_reserve_exact(target).map_err(|_| ())?;
        if segments.capacity() != target {
            return Err(());
        }
        Ok(Some(Self {
            segments,
            first: None,
            missing,
            first_new,
            new_bytes,
            copied: 0,
            old_len: rows.len,
            old_count: rows.segments.len(),
            old_directory_capacity: rows.segments.capacity(),
            old_first_len,
            old_first_capacity,
            failed: false,
        }))
    }

    fn current<const PAGE: usize, const FIRST: usize>(
        &self,
        rows: &SegmentedRows<T, PAGE, FIRST>,
    ) -> bool {
        rows.len == self.old_len
            && rows.segments.len() == self.old_count
            && rows.segments.capacity() == self.old_directory_capacity
            && rows.segments.first().map_or(0, Vec::len) == self.old_first_len
            && rows
                .segments
                .first()
                .map_or(0, |page| page.capacity().min(PAGE))
                == self.old_first_capacity
    }

    pub(in crate::hashlife) fn poll<const PAGE: usize, const FIRST: usize>(
        &mut self,
        rows: &SegmentedRows<T, PAGE, FIRST>,
        budget: &mut usize,
    ) -> Result<bool, ()> {
        if self.failed || !self.current(rows) {
            self.failed = true;
            return Err(());
        }
        let result = self.poll_inner(rows, budget);
        self.failed = result.is_err();
        result
    }

    fn poll_inner<const PAGE: usize, const FIRST: usize>(
        &mut self,
        rows: &SegmentedRows<T, PAGE, FIRST>,
        budget: &mut usize,
    ) -> Result<bool, ()> {
        while self.segments.len() < self.missing {
            if *budget == 0 {
                return Ok(false);
            }
            *budget -= 1;
            let size = if self.old_count == 0 && self.segments.is_empty() {
                self.first_new
            } else {
                PAGE
            };
            let mut page = Vec::new();
            page.try_reserve_exact(size).map_err(|_| ())?;
            if size_of::<T>() != 0 && page.capacity() != size {
                return Err(());
            }
            self.segments.push(page);
        }
        if self.old_count != 0 && self.first_new > self.old_first_capacity {
            if self.first.is_none() {
                if *budget == 0 {
                    return Ok(false);
                }
                *budget -= 1;
                let mut first = Vec::new();
                first.try_reserve_exact(self.first_new).map_err(|_| ())?;
                if size_of::<T>() != 0 && first.capacity() != self.first_new {
                    return Err(());
                }
                self.first = Some(first);
            }
            let count = self.old_first_len.saturating_sub(self.copied).min(*budget);
            if count != 0 {
                let end = self.copied + count;
                self.first
                    .as_mut()
                    .ok_or(())?
                    .extend_from_slice(&rows.segments[0][self.copied..end]);
                self.copied = end;
                *budget -= count;
            }
            if self.copied != self.old_first_len {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Publish a ready replacement without allocation, under exclusive access.
    pub(in crate::hashlife) fn commit<const PAGE: usize, const FIRST: usize>(
        &mut self,
        rows: &mut SegmentedRows<T, PAGE, FIRST>,
        budget: &mut usize,
    ) -> Result<bool, ()> {
        if self.failed
            || !self.current(rows)
            || self.segments.len() != self.missing
            || (self.old_count != 0
                && self.first_new > self.old_first_capacity
                && (self.first.is_none() || self.copied != self.old_first_len))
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
        self.segments.append(&mut rows.segments);
        self.segments.rotate_left(self.missing);
        if let Some(first) = self.first.take() {
            self.segments[0] = first;
        }
        rows.segments = std::mem::take(&mut self.segments);
        rows.segment_bytes = self.new_bytes;
        self.failed = true;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{PreparedRows, SegmentedRows};
    use crate::RequiredExt;

    #[test]
    fn prepared_rows_abort_stale_and_commit_without_losing_data() {
        let mut rows = SegmentedRows::<u64, 16, 2>::new();
        rows.try_reserve_exact(2).or_invariant("initial");
        rows.push(7);
        rows.push(11);
        let old_bytes = rows.allocated_bytes();
        let mut cancelled = PreparedRows::begin(&rows, 20)
            .or_invariant("begin")
            .or_invariant("growth");
        assert!(!cancelled.poll(&rows, &mut 1).or_invariant("poll"));
        drop(cancelled);
        assert_eq!(rows.allocated_bytes(), old_bytes);
        assert_eq!((rows[0], rows[1]), (7, 11));
        let mut ready = PreparedRows::begin(&rows, 20)
            .or_invariant("begin")
            .or_invariant("growth");
        loop {
            if ready.poll(&rows, &mut 1).or_invariant("poll") {
                break;
            }
        }
        assert_eq!(rows.allocated_bytes(), old_bytes);
        assert!(!ready.commit(&mut rows, &mut 1).or_invariant("short commit"));
        assert!(ready.commit(&mut rows, &mut 4096).or_invariant("commit"));
        assert_eq!((rows[0], rows[1]), (7, 11));
        assert!(rows.capacity() >= 22);
        let mut stale = PreparedRows::begin(&rows, 48)
            .or_invariant("begin")
            .or_invariant("growth");
        loop {
            if stale.poll(&rows, &mut 16).or_invariant("poll") {
                break;
            }
        }
        rows.push(13);
        assert!(stale.commit(&mut rows, &mut 4096).is_err());
        assert_eq!((rows[0], rows[1], rows[2]), (7, 11, 13));
    }
}
