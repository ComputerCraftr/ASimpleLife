//! Incremental initialization of one private arena segment.
use super::{
    NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeId, NodeSegment, zeroed_boxed_len,
    zeroed_boxed_slice,
};
use crate::RequiredExt;
use std::collections::TryReserveError;

#[derive(Default)]
pub(super) struct PreparedNodeSegment {
    step: u8,
    terminated: bool,
    levels: Option<Box<[u8]>>,
    population_los: Option<Box<[u64]>>,
    population_his: Option<Box<[u64]>>,
    flags: Option<Box<[u8]>>,
    nws: Option<Box<[NodeId]>>,
    nes: Option<Box<[NodeId]>>,
    sws: Option<Box<[NodeId]>>,
    ses: Option<Box<[NodeId]>>,
    fingerprints: Option<Box<[u64]>>,
    orbit_words: Option<Box<[u32]>>,
    mark_words: Option<Box<[u64]>>,
    remap: Option<Box<[NodeId]>>,
    generations: Option<Box<[u32]>>,
}

impl PreparedNodeSegment {
    /// Allocator calls are not bounded by work units. Each initialized element
    /// is charged before allocation, and no partial segment is published.
    pub(super) fn poll(
        &mut self,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<Option<NodeSegment>, TryReserveError> {
        if self.terminated {
            return Ok(None);
        }
        let result = self.poll_inner(budget, receipt);
        self.terminated = !result.as_ref().is_ok_and(Option::is_none);
        result
    }

    fn poll_inner(
        &mut self,
        budget: &mut usize,
        receipt: &mut NodeAllocationReceipt,
    ) -> Result<Option<NodeSegment>, TryReserveError> {
        macro_rules! column {
            ($field:ident, $count:expr, $value:expr) => {{
                let charge = $count;
                if *budget < charge {
                    return Ok(None);
                }
                *budget -= charge;
                self.$field = Some($value?);
                self.step += 1;
            }};
        }
        loop {
            match self.step {
                0 => column!(levels, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                1 => column!(
                    population_los,
                    NODE_SEGMENT_LEN,
                    zeroed_boxed_slice(receipt)
                ),
                2 => column!(
                    population_his,
                    NODE_SEGMENT_LEN,
                    zeroed_boxed_slice(receipt)
                ),
                3 => column!(flags, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                4 => column!(nws, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                5 => column!(nes, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                6 => column!(sws, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                7 => column!(ses, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                8 => column!(fingerprints, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                9 => column!(orbit_words, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                10 => column!(
                    mark_words,
                    NODE_SEGMENT_LEN / 64,
                    zeroed_boxed_len(NODE_SEGMENT_LEN / 64, 0, receipt)
                ),
                11 => column!(
                    remap,
                    NODE_SEGMENT_LEN,
                    zeroed_boxed_len(NODE_SEGMENT_LEN, NodeId::MAX, receipt)
                ),
                12 => column!(generations, NODE_SEGMENT_LEN, zeroed_boxed_slice(receipt)),
                _ => {
                    if *budget < NODE_SEGMENT_LEN / 64 {
                        return Ok(None);
                    }
                    *budget -= NODE_SEGMENT_LEN / 64;
                    return Ok(Some(NodeSegment {
                        levels: self.levels.take().or_invariant("prepared levels"),
                        population_los: self
                            .population_los
                            .take()
                            .or_invariant("prepared populations"),
                        population_his: self
                            .population_his
                            .take()
                            .or_invariant("prepared populations"),
                        flags: self.flags.take().or_invariant("prepared flags"),
                        nws: self.nws.take().or_invariant("prepared children"),
                        nes: self.nes.take().or_invariant("prepared children"),
                        sws: self.sws.take().or_invariant("prepared children"),
                        ses: self.ses.take().or_invariant("prepared children"),
                        fingerprints: self
                            .fingerprints
                            .take()
                            .or_invariant("prepared fingerprints"),
                        orbit_words: self.orbit_words.take().or_invariant("prepared orbits"),
                        mark_words: self.mark_words.take().or_invariant("prepared marks"),
                        remap: self.remap.take().or_invariant("prepared remap"),
                        generations: self.generations.take().or_invariant("prepared generations"),
                        free_words: [0; NODE_SEGMENT_LEN / 64],
                        free_summary: 0,
                        free_epoch: 0,
                    }));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeId, PreparedNodeSegment};
    use crate::RequiredExt;

    #[test]
    fn segment_initialization_yields_and_publishes_only_when_complete() {
        let mut preparation = PreparedNodeSegment::default();
        let mut receipt = NodeAllocationReceipt::default();
        let mut short = NODE_SEGMENT_LEN - 1;
        assert!(
            preparation
                .poll(&mut short, &mut receipt)
                .or_invariant("short poll")
                .is_none()
        );
        assert_eq!(short, NODE_SEGMENT_LEN - 1);
        assert_eq!(receipt.attempts, 0);
        let mut polls = 0;
        let segment = loop {
            let mut budget = NODE_SEGMENT_LEN;
            polls += 1;
            let result = preparation
                .poll(&mut budget, &mut receipt)
                .or_invariant("poll");
            assert!(budget <= NODE_SEGMENT_LEN);
            if let Some(segment) = result {
                break segment;
            }
        };
        assert!(polls > 1);
        assert_eq!(segment.levels.len(), NODE_SEGMENT_LEN);
        assert!(segment.levels.iter().all(|value| *value == 0));
        assert!(segment.remap.iter().all(|value| *value == NodeId::MAX));
        assert_eq!(segment.generations.len(), NODE_SEGMENT_LEN);
        assert_eq!(receipt.attempts, 13);
        assert!(
            preparation
                .poll(&mut { NODE_SEGMENT_LEN }, &mut receipt)
                .or_invariant("finished poll")
                .is_none()
        );
        assert_eq!(receipt.attempts, 13);
    }
}
