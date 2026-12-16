//! Resumable least-eligible free-slot search for exclusive reserved joins.
#[cfg(test)]
use super::{CanonicalNodeRef, PopulationStat};
use super::{NODE_SEGMENT_LEN, NodeColumns, NodeId, RequiredExt, node_id};

const VALIDATION_UNITS: usize = 32;
const SEGMENT_UNITS: usize = 64;
pub(super) const MAX_SEGMENTS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum SlotSearchPoll {
    Pending,
    Complete(Option<NodeId>),
    Invalidated,
}

#[derive(Clone, Copy)]
struct Snapshot {
    len: usize,
    segments: usize,
    free_slots: usize,
    slot_revision: u64,
    free_epoch: u64,
    enabled: bool,
}

impl Snapshot {
    fn capture(columns: &NodeColumns) -> Self {
        Self {
            len: columns.len,
            segments: columns.segments.len(),
            free_slots: columns.free_slots,
            slot_revision: columns.slot_revision,
            free_epoch: columns.free_epoch,
            enabled: columns.free_index_enabled,
        }
    }
    fn matches(self, columns: &NodeColumns) -> bool {
        self.len == columns.len
            && self.segments == columns.segments.len()
            && self.free_slots == columns.free_slots
            && self.slot_revision == columns.slot_revision
            && self.free_epoch == columns.free_epoch
            && self.enabled == columns.free_index_enabled
    }
}

/// The owner must prevent reuse or publication while this state is suspended.
/// Every poll also checks the free-index epoch and slot revision before reading.
pub(in crate::hashlife) struct ReusableSlotCursor {
    minimum: usize,
    snapshot: Option<Snapshot>,
    first_segment: usize,
    first_row: usize,
    next_segment: usize,
    end_segment: usize,
    examined: usize,
    done: Option<Option<NodeId>>,
}

impl ReusableSlotCursor {
    pub(in crate::hashlife) fn new(minimum: usize) -> Self {
        Self {
            minimum,
            snapshot: None,
            first_segment: 0,
            first_row: 0,
            next_segment: 0,
            end_segment: 0,
            examined: 0,
            done: None,
        }
    }
    pub(in crate::hashlife) fn examined(&self) -> usize {
        self.examined
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        columns: &NodeColumns,
        budget: &mut usize,
    ) -> SlotSearchPoll {
        if *budget < VALIDATION_UNITS {
            return SlotSearchPoll::Pending;
        }
        *budget -= VALIDATION_UNITS;
        if let Some(snapshot) = self.snapshot {
            if !snapshot.matches(columns) {
                return SlotSearchPoll::Invalidated;
            }
        } else {
            self.snapshot = Some(Snapshot::capture(columns));
            if columns.free_slots == 0
                || !columns.free_index_enabled
                || columns.slot_revision.checked_add(1).is_none()
            {
                self.done = Some(None);
            } else if let Some(start) = self
                .minimum
                .checked_add(1)
                .filter(|start| *start < columns.len)
            {
                self.first_segment = start / NODE_SEGMENT_LEN;
                self.first_row = start % NODE_SEGMENT_LEN;
                self.next_segment = self.first_segment;
                self.end_segment = columns
                    .segments
                    .len()
                    .min(self.first_segment.saturating_add(MAX_SEGMENTS));
            } else {
                self.done = Some(None);
            }
        }
        if let Some(done) = self.done {
            return SlotSearchPoll::Complete(done);
        }
        while self.next_segment < self.end_segment && *budget >= SEGMENT_UNITS {
            *budget -= SEGMENT_UNITS;
            let segment_index = self.next_segment;
            self.next_segment += 1;
            self.examined += 1;
            let segment = &columns.segments[segment_index];
            if segment.free_epoch != columns.free_epoch {
                continue;
            }
            let first_row = if segment_index == self.first_segment {
                self.first_row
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
                let word =
                    usize::try_from(remaining.trailing_zeros()).or_invariant("free group index");
                (word, segment.free_words[word])
            };
            let bit = usize::try_from(bits.trailing_zeros()).or_invariant("free bit index");
            let node = node_id(segment_index * NODE_SEGMENT_LEN + word * 64 + bit);
            self.done = Some(Some(node));
            return SlotSearchPoll::Complete(Some(node));
        }
        if self.next_segment == self.end_segment {
            self.done = Some(None);
            SlotSearchPoll::Complete(None)
        } else {
            SlotSearchPoll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CanonicalNodeRef, NODE_SEGMENT_LEN, NodeColumns, PopulationStat, RequiredExt,
        ReusableSlotCursor, SEGMENT_UNITS, SlotSearchPoll, VALIDATION_UNITS, node_id,
    };

    #[test]
    fn successor_yields_at_segment_boundary_and_rejects_reuse() {
        let mut columns = NodeColumns::default();
        let total = NODE_SEGMENT_LEN + 3;
        columns
            .try_reserve_nodes_with_receipt(total)
            .0
            .or_invariant("fixture storage");
        for index in 0..total {
            let id = node_id(index);
            columns.push(0, PopulationStat::exact(0), [id; 4], CanonicalNodeRef::DEAD);
            if index != NODE_SEGMENT_LEN + 2 {
                columns.mark(id);
            }
        }
        let mut publication = 0;
        while !columns.publish_free_slots_slice(&mut publication, &mut 4096) {}
        let expected = node_id(NODE_SEGMENT_LEN + 2);
        let mut search = ReusableSlotCursor::new(0);
        let mut short = VALIDATION_UNITS - 1;
        assert_eq!(search.poll(&columns, &mut short), SlotSearchPoll::Pending);
        assert_eq!(short, VALIDATION_UNITS - 1);
        let mut first = VALIDATION_UNITS + SEGMENT_UNITS;
        assert_eq!(search.poll(&columns, &mut first), SlotSearchPoll::Pending);
        assert_eq!(first, 0);
        assert_eq!(search.examined(), 1);
        let mut second = VALIDATION_UNITS + SEGMENT_UNITS;
        assert_eq!(
            search.poll(&columns, &mut second),
            SlotSearchPoll::Complete(Some(expected))
        );
        assert_eq!(search.examined(), 2);
        assert_eq!(columns.reusable_node_after(0), (Some(expected), 2));
        columns.commit_reusable_node(
            expected,
            1,
            PopulationStat::exact(0),
            [node_id(0); 4],
            CanonicalNodeRef::DEAD,
        );
        let mut budget = 4096;
        assert_eq!(
            search.poll(&columns, &mut budget),
            SlotSearchPoll::Invalidated
        );
        assert_eq!(budget, 4096 - VALIDATION_UNITS);
    }
    #[cfg(feature = "future-memory-audit")]
    #[test]
    fn eligibility_audit_distinguishes_earlier_free_slots() {
        let mut columns = NodeColumns::default();
        let total = NODE_SEGMENT_LEN + 3;
        columns
            .try_reserve_nodes_with_receipt(total)
            .0
            .or_invariant("storage");
        for index in 0..total {
            let id = node_id(index);
            columns.push(0, PopulationStat::exact(0), [id; 4], CanonicalNodeRef::DEAD);
            if index != 1 && index != total - 1 {
                columns.mark(id);
            }
        }
        let mut publication = 0;
        while !columns.publish_free_slots_slice(&mut publication, &mut 4096) {}
        let mut eligible = ReusableSlotCursor::new(total - 2);
        assert_eq!(
            eligible.poll(&columns, &mut 4096),
            SlotSearchPoll::Complete(Some(node_id(total - 1)))
        );
        let mut too_late = ReusableSlotCursor::new(total - 1);
        assert_eq!(
            too_late.poll(&columns, &mut 4096),
            SlotSearchPoll::Complete(None)
        );
        assert_eq!(columns.audit_failed_slot_search(total - 1), (2, true, true));
    }
}
