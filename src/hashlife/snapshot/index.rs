use super::{HashLifeEngine, NodeId};
use crate::RequiredExt;

const PAGE_LEN: usize = 256;
const MISSING: u32 = u32::MAX;

/// Wire record numbers associated with physical arena rows. Pages appear only
/// when traversal emits a record for a node in that page.
#[derive(Default)]
pub(super) struct SnapshotIndices {
    pages: Vec<Option<Vec<u32>>>,
}

impl SnapshotIndices {
    pub(super) fn get(&self, node: NodeId) -> Option<u32> {
        let page = self.pages.get(node.index() / PAGE_LEN)?.as_ref()?;
        let index = page[node.index() % PAGE_LEN];
        (index != MISSING).then_some(index)
    }

    pub(super) fn insert(&mut self, engine: &mut HashLifeEngine, node: NodeId, index: u32) -> bool {
        debug_assert_ne!(index, MISSING);
        let page_id = node.index() / PAGE_LEN;
        let required = page_id + 1;
        if required > self.pages.len() {
            let additional = required - self.pages.len();
            if !engine.try_reserve_transient_vec(&mut self.pages, additional) {
                return false;
            }
            self.pages.resize_with(required, || None);
        }
        let page = &mut self.pages[page_id];
        if page.is_none() {
            let Some(mut entries) = engine.try_transient_vec(PAGE_LEN) else {
                return false;
            };
            entries.resize(PAGE_LEN, MISSING);
            *page = Some(entries);
        }
        page.as_mut().or_invariant("reserved snapshot index page")[node.index() % PAGE_LEN] = index;
        true
    }
}
