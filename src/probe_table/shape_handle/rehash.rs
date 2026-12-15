//! Transactional compact-index migration in bounded probe slices.
use super::{
    ControlGroup, GROUP_WIDTH, ProbeKeyEqualityReceipt, ProbeReserveError, ShapeHandleCursor,
    ShapeHandleTable, is_full, validate_owned_capacity,
};
use crate::probe_table::ProbePrimitiveReceipt;

/// Transactional replacement under construction. The caller must keep the
/// fingerprint source unchanged as well as the table between polls. Dropping
/// this cursor cancels without publishing the replacement.
pub(crate) struct ShapeHandleRehash {
    next: ShapeHandleTable,
    source_revision: u64,
    slots: usize,
    failed: bool,
    ready: bool,
    index: usize,
    pending: Option<ShapeHandleCursor>,
}

impl ShapeHandleTable {
    /// Reserve replacement capacity while retaining the published index.
    /// Allocator calls are outside the poll budget; initialization is sliced.
    pub(crate) fn begin_rehash(
        &self,
        additional: usize,
    ) -> Result<Option<ShapeHandleRehash>, ProbeReserveError> {
        let Some(slots) = self.rehash_slots_for(additional)? else {
            return Ok(None);
        };
        let revision = self
            .revision()
            .ok_or(ProbeReserveError::WorkLimitExceeded)?;
        let groups = slots / GROUP_WIDTH;
        let mut controls = Vec::new();
        controls
            .try_reserve_exact(groups)
            .map_err(|_| ProbeReserveError::Allocation)?;
        validate_owned_capacity(controls.capacity(), groups)?;
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(slots)
            .map_err(|_| ProbeReserveError::Allocation)?;
        validate_owned_capacity(handles.capacity(), slots)?;
        Ok(Some(ShapeHandleRehash {
            next: Self {
                controls,
                handles,
                ..Self::default()
            },
            source_revision: revision,
            slots,
            failed: false,
            ready: false,
            index: 0,
            pending: None,
        }))
    }

    /// Scan individual source slots and debit each insertion probe group.
    /// The cursor may be discarded at any point without mutating the source.
    pub(crate) fn poll_rehash(
        &mut self,
        state: &mut ShapeHandleRehash,
        budget: &mut usize,
        fingerprint_of: &mut impl FnMut(u32) -> Option<u64>,
    ) -> Result<bool, ProbeReserveError> {
        if state.failed {
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        let result = self.poll_rehash_inner(state, budget, fingerprint_of);
        state.failed = result.is_err();
        result
    }

    /// Check publication without changing either the source or the replacement.
    pub(crate) fn can_commit_rehash(&self, state: &ShapeHandleRehash) -> bool {
        !state.failed
            && state.ready
            && self.revision() == Some(state.source_revision)
            && state.next.len == self.len
    }

    /// The caller holds exclusive ownership and has checked `can_commit_rehash`.
    pub(crate) fn publish_rehash_ready(&mut self, mut state: ShapeHandleRehash) {
        state.next.revision = self.revision.saturating_add(1);
        *self = state.next;
    }

    /// Publish only after all entries are copied and the source is unchanged.
    pub(crate) fn commit_rehash(
        &mut self,
        mut state: ShapeHandleRehash,
    ) -> Result<(), ProbeReserveError> {
        if !self.can_commit_rehash(&state) {
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        state.next.revision = self.revision.saturating_add(1);
        *self = state.next;
        Ok(())
    }

    fn poll_rehash_inner(
        &mut self,
        state: &mut ShapeHandleRehash,
        budget: &mut usize,
        fingerprint_of: &mut impl FnMut(u32) -> Option<u64>,
    ) -> Result<bool, ProbeReserveError> {
        if self.revision() != Some(state.source_revision) {
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        loop {
            if state.next.controls.len() < state.slots / GROUP_WIDTH {
                if *budget == 0 {
                    return Ok(false);
                }
                *budget -= 1;
                state.next.controls.push(ControlGroup::EMPTY);
                continue;
            }
            if state.next.handles.len() < state.slots {
                if *budget == 0 {
                    return Ok(false);
                }
                *budget -= 1;
                state.next.handles.push(0);
                continue;
            }
            if let Some(cursor) = &mut state.pending {
                let result = state.next.insert_slice_matching(cursor, budget, |_| {
                    ProbeKeyEqualityReceipt {
                        equal: false,
                        primitives: ProbePrimitiveReceipt::default(),
                        complete: true,
                    }
                })?;
                if result.is_none() {
                    return Ok(false);
                }
                state.pending = None;
            }
            if state.index == self.handles.len() {
                state.ready = true;
                return Ok(true);
            }
            if *budget == 0 {
                return Ok(false);
            }
            *budget -= 1;
            let index = state.index;
            state.index += 1;
            if is_full(self.control(index)) {
                let value = self.handle(index);
                let fingerprint = fingerprint_of(value).ok_or(ProbeReserveError::Full)?;
                state.pending = Some(state.next.begin_insert_slice(fingerprint, value)?);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ProbeReserveError, ShapeHandleTable};
    use crate::RequiredExt;
    #[test]
    fn sliced_rehash_preserves_old_table_until_commit_and_refuses_stale_cursor() {
        let mut table = ShapeHandleTable::new();
        for id in 0..200_u32 {
            table
                .try_reserve_with(1, |_| Some(17))
                .or_invariant("reserve");
            table.insert_reserved(id, 17).or_invariant("insert");
        }
        let before = table.allocated_bytes();
        let mut cancelled = table
            .begin_rehash(table.capacity())
            .or_invariant("begin")
            .or_invariant("growth");
        let mut short_budget = 1;
        assert!(
            !table
                .poll_rehash(&mut cancelled, &mut short_budget, &mut |_| Some(17))
                .or_invariant("initialization poll")
        );
        assert_eq!(short_budget, 0);
        assert_eq!(table.allocated_bytes(), before);
        let mut budget = 4096;
        assert!(
            !table
                .poll_rehash(&mut cancelled, &mut budget, &mut |_| Some(17))
                .or_invariant("poll")
        );
        assert!(budget <= 4096);
        assert_eq!(table.allocated_bytes(), before);
        drop(cancelled);
        for id in 0..200_u32 {
            assert_eq!(
                table.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
        let mut failed = table
            .begin_rehash(table.capacity())
            .or_invariant("begin")
            .or_invariant("growth");
        assert_eq!(
            table.poll_rehash(&mut failed, &mut 4096, &mut |_| None),
            Err(ProbeReserveError::Full)
        );
        assert_eq!(
            table.poll_rehash(&mut failed, &mut 4096, &mut |_| Some(17)),
            Err(ProbeReserveError::WorkLimitExceeded)
        );
        assert_eq!(table.len(), 200);
        let mut stale = table
            .begin_rehash(table.capacity())
            .or_invariant("begin")
            .or_invariant("growth");
        table.insert_reserved(999, 19).or_invariant("mutation");
        assert_eq!(
            table.poll_rehash(&mut stale, &mut 4096, &mut |_| Some(17)),
            Err(ProbeReserveError::WorkLimitExceeded)
        );
        assert_eq!(
            table.get_matching_fingerprint(19, |value| value == 999),
            Some(999)
        );
        let mut state = table
            .begin_rehash(table.capacity())
            .or_invariant("begin")
            .or_invariant("growth");
        let mut polls = 0;
        loop {
            let mut budget = 4096;
            polls += 1;
            let done = table
                .poll_rehash(&mut state, &mut budget, &mut |id| {
                    Some(if id == 999 { 19 } else { 17 })
                })
                .or_invariant("poll");
            assert!(budget <= 4096);
            if done {
                break;
            }
            assert_eq!(table.allocated_bytes(), before);
        }
        assert!(polls > 1);
        assert_eq!(table.allocated_bytes(), before);
        table.commit_rehash(state).or_invariant("commit");
        assert!(table.allocated_bytes() > before);
        for id in 0..200_u32 {
            assert_eq!(
                table.get_matching_fingerprint(17, |value| value == id),
                Some(id)
            );
        }
        assert_eq!(
            table.get_matching_fingerprint(19, |value| value == 999),
            Some(999)
        );
        let mut ready = table
            .begin_rehash(table.capacity())
            .or_invariant("begin")
            .or_invariant("growth");
        loop {
            if table
                .poll_rehash(&mut ready, &mut 4096, &mut |id| {
                    Some(if id == 999 { 19 } else { 17 })
                })
                .or_invariant("poll")
            {
                break;
            }
        }
        table.insert_reserved(1000, 23).or_invariant("mutation");
        assert_eq!(
            table.commit_rehash(ready),
            Err(ProbeReserveError::WorkLimitExceeded)
        );
        assert_eq!(
            table.get_matching_fingerprint(23, |value| value == 1000),
            Some(1000)
        );
    }
}
