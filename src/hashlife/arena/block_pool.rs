//! One typed allocation for loader tiles and the reserved join workspace.
//!
//! Tile blocks are initialized incrementally before use. The join block is
//! excluded from tile indexing; claiming it moves the value without aliasing
//! the tile blocks or reinterpreting the allocation.
use super::LoanTile;
use crate::hashlife::node::join_preflight::JoinWorkspace;
use std::ops::{Index, IndexMut};

#[cfg(feature = "future-memory-audit")]
use crate::hashlife::gc::relocation_plan::RelocationPlan;

#[cfg(feature = "future-memory-audit")]
const OWNER_BYTES: usize = if std::mem::size_of::<Option<RelocationPlan>>()
    > std::mem::size_of::<Option<JoinWorkspace>>()
{
    std::mem::size_of::<Option<RelocationPlan>>()
} else {
    std::mem::size_of::<Option<JoinWorkspace>>()
};
#[cfg(not(feature = "future-memory-audit"))]
const OWNER_BYTES: usize = std::mem::size_of::<Option<JoinWorkspace>>();
const TILES_PER_BLOCK: usize = OWNER_BYTES.div_ceil(std::mem::size_of::<LoanTile>());
const HEADER_BLOCKS: usize = if cfg!(feature = "future-memory-audit") {
    2
} else {
    1
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct JoinClaim {
    epoch: u64,
    serial: u64,
}

enum Block {
    Tiles([LoanTile; TILES_PER_BLOCK]),
    Join(Option<JoinWorkspace>),
    #[cfg(feature = "future-memory-audit")]
    Relocation(Option<RelocationPlan>),
}

impl std::fmt::Debug for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tiles(_) => f.write_str("Tiles"),
            Self::Join(_) => f.write_str("Join"),
            #[cfg(feature = "future-memory-audit")]
            Self::Relocation(_) => f.write_str("Relocation"),
        }
    }
}

// A whole typed block must fit in one GC work slice during initialization.
const _: () = assert!(std::mem::size_of::<Block>() <= 2048 * std::mem::size_of::<u64>());

#[cfg(feature = "future-memory-audit")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct RelocationClaim {
    epoch: u64,
    serial: u64,
}

#[derive(Debug, Default)]
pub(in crate::hashlife) struct BlockPool {
    blocks: Vec<Block>,
    legacy: Vec<LoanTile>,
    legacy_mode: bool,
    tile_len: usize,
    claim_serial: u64,
    outstanding: Option<JoinClaim>,
    #[cfg(feature = "future-memory-audit")]
    relocation_serial: u64,
    #[cfg(feature = "future-memory-audit")]
    relocation_outstanding: Option<RelocationClaim>,
}

impl BlockPool {
    pub(in crate::hashlife) fn has_join(&self) -> bool {
        matches!(self.blocks.first(), Some(Block::Join(Some(_))))
    }

    pub(in crate::hashlife) fn is_legacy(&self) -> bool {
        self.legacy_mode
    }

    pub(in crate::hashlife) fn select_legacy(&mut self) -> bool {
        if self.blocks.capacity() != 0 || self.tile_len != 0 {
            return false;
        }
        self.legacy_mode = true;
        true
    }

    pub(in crate::hashlife) fn legacy_required_bytes(tiles: usize) -> Option<usize> {
        tiles.checked_mul(std::mem::size_of::<LoanTile>())
    }

    pub(in crate::hashlife) fn len(&self) -> usize {
        self.tile_len
    }

    pub(in crate::hashlife) fn capacity(&self) -> usize {
        if self.legacy_mode {
            return self.legacy.capacity();
        }
        self.blocks
            .capacity()
            .saturating_sub(HEADER_BLOCKS)
            .saturating_mul(TILES_PER_BLOCK)
    }

    pub(in crate::hashlife) fn as_ptr(&self) -> *const () {
        if self.legacy_mode {
            self.legacy.as_ptr().cast()
        } else {
            self.blocks.as_ptr().cast()
        }
    }

    pub(in crate::hashlife) fn clear(&mut self) {
        self.tile_len = 0;
        self.legacy.clear();
    }

    /// After the loader has consumed its records, make the already-initialized
    /// spare tile blocks available to the exclusive pool owner.
    pub(in crate::hashlife) fn activate_initialized_spare(&mut self) {
        if !self.legacy_mode {
            self.tile_len = self.tile_capacity();
        }
    }

    pub(in crate::hashlife) fn swap(&mut self, a: usize, b: usize) {
        let first = self[a];
        self[a] = self[b];
        self[b] = first;
    }

    pub(in crate::hashlife) fn iter(&self) -> impl Iterator<Item = &LoanTile> {
        (0..self.tile_len).map(|index| &self[index])
    }

    pub(in crate::hashlife) fn reserved_bytes(&self) -> usize {
        self.blocks
            .capacity()
            .saturating_mul(std::mem::size_of::<Block>())
            .saturating_add(
                self.legacy
                    .capacity()
                    .saturating_mul(std::mem::size_of::<LoanTile>()),
            )
    }

    pub(in crate::hashlife) fn required_bytes(tiles: usize) -> Option<usize> {
        let blocks = tiles.checked_add(TILES_PER_BLOCK - 1)? / TILES_PER_BLOCK;
        blocks
            .checked_add(HEADER_BLOCKS)?
            .checked_mul(std::mem::size_of::<Block>())
    }

    pub(in crate::hashlife) fn reserve(&mut self, tiles: usize) -> Result<(), ()> {
        if tiles == 0 {
            return Ok(());
        }
        if self.legacy_mode {
            return self
                .legacy
                .try_reserve_exact(tiles.saturating_sub(self.legacy.len()))
                .map_err(|_| ());
        }
        let needed = tiles
            .div_ceil(TILES_PER_BLOCK)
            .checked_add(HEADER_BLOCKS)
            .ok_or(())?;
        if needed > self.blocks.capacity() {
            self.blocks
                .try_reserve_exact(needed.saturating_sub(self.blocks.len()))
                .map_err(|_| ())?;
        }
        Ok(())
    }

    /// Charge every initialized word, including the reserved join owner.
    pub(in crate::hashlife) fn initialize(&mut self, tiles: usize, budget: &mut usize) -> bool {
        if tiles == 0 || self.legacy_mode {
            return true;
        }
        let Some(needed) = tiles.div_ceil(TILES_PER_BLOCK).checked_add(HEADER_BLOCKS) else {
            return false;
        };
        if needed > self.blocks.capacity() {
            return false;
        }
        if self.blocks.is_empty() {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks
                .push(Block::Join(Some(JoinWorkspace::default())));
        }
        #[cfg(feature = "future-memory-audit")]
        if self.blocks.len() == 1 {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks.push(Block::Relocation(None));
        }
        let empty = LoanTile {
            key_words: [0; 2],
            payload: 0,
        };
        while self.blocks.len() < needed {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks.push(Block::Tiles([empty; TILES_PER_BLOCK]));
        }
        true
    }

    pub(in crate::hashlife) fn push(&mut self, tile: LoanTile) -> Option<()> {
        if self.tile_len >= self.tile_capacity() {
            return None;
        }
        let index = self.tile_len;
        self.tile_len += 1;
        if self.legacy_mode {
            self.legacy.push(tile);
        } else {
            self[index] = tile;
        }
        Some(())
    }

    pub(in crate::hashlife) fn tile_capacity(&self) -> usize {
        if self.legacy_mode {
            return self.legacy.capacity();
        }
        self.blocks
            .len()
            .saturating_sub(HEADER_BLOCKS)
            .saturating_mul(TILES_PER_BLOCK)
    }

    pub(in crate::hashlife) fn join_first(&self) -> Option<&JoinWorkspace> {
        match self.blocks.first()? {
            Block::Join(slot) => slot.as_ref(),
            Block::Tiles(_) => None,
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => None,
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn join_first_mut(&mut self) -> Option<&mut JoinWorkspace> {
        match self.blocks.first_mut()? {
            Block::Join(slot) => slot.as_mut(),
            Block::Tiles(_) => None,
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => None,
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn relocation_reserved(&self) -> bool {
        self.relocation_outstanding.is_some()
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn relocation_first(&self) -> Option<&RelocationPlan> {
        match self.blocks.get(1)? {
            Block::Relocation(slot) => slot.as_ref(),
            _ => None,
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn relocation_available(&self) -> bool {
        self.relocation_outstanding.is_none()
            && matches!(self.blocks.get(1), Some(Block::Relocation(None)))
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn install_relocation(
        &mut self,
        plan: &mut Option<RelocationPlan>,
    ) -> bool {
        if self.relocation_outstanding.is_some() || plan.is_none() {
            return false;
        }
        let Some(Block::Relocation(slot)) = self.blocks.get_mut(1) else {
            return false;
        };
        if slot.is_some() {
            return false;
        }
        *slot = plan.take();
        true
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn take_relocation(
        &mut self,
        epoch: u64,
    ) -> Option<(RelocationClaim, RelocationPlan)> {
        if self.relocation_outstanding.is_some() || self.outstanding.is_some() {
            return None;
        }
        let serial = self.relocation_serial.checked_add(1)?;
        let Block::Relocation(slot) = self.blocks.get_mut(1)? else {
            return None;
        };
        let plan = slot.take()?;
        let claim = RelocationClaim { epoch, serial };
        self.relocation_serial = serial;
        self.relocation_outstanding = Some(claim);
        Some((claim, plan))
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn return_relocation(
        &mut self,
        epoch: u64,
        claim: RelocationClaim,
        plan: &mut Option<RelocationPlan>,
    ) -> bool {
        if claim.epoch != epoch || self.relocation_outstanding != Some(claim) || plan.is_none() {
            return false;
        }
        let Some(Block::Relocation(slot)) = self.blocks.get_mut(1) else {
            return false;
        };
        if slot.is_some() {
            return false;
        }
        *slot = plan.take();
        self.relocation_outstanding = None;
        true
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn clear_relocation(&mut self) -> bool {
        if self.relocation_outstanding.is_some() {
            return false;
        }
        let Some(Block::Relocation(slot)) = self.blocks.get_mut(1) else {
            return false;
        };
        *slot = None;
        true
    }

    pub(in crate::hashlife) fn join_reserved(&self) -> bool {
        self.outstanding.is_some()
    }

    pub(in crate::hashlife) fn can_reserve_join(&self) -> bool {
        #[cfg(feature = "future-memory-audit")]
        if self.relocation_outstanding.is_some() {
            return false;
        }
        !self.legacy_mode
            && self.outstanding.is_none()
            && self.claim_serial.checked_add(1).is_some()
            && matches!(self.blocks.first(), Some(Block::Join(Some(_))))
    }

    pub(in crate::hashlife) fn reserve_join(&mut self, epoch: u64) -> Option<JoinClaim> {
        if !self.can_reserve_join() {
            return None;
        }
        let serial = self.claim_serial.checked_add(1)?;
        let claim = JoinClaim { epoch, serial };
        self.claim_serial = serial;
        self.outstanding = Some(claim);
        Some(claim)
    }
    pub(in crate::hashlife) fn take_join(
        &mut self,
        epoch: u64,
        claim: JoinClaim,
    ) -> Option<JoinWorkspace> {
        if claim.epoch != epoch || self.outstanding != Some(claim) {
            return None;
        }
        let Block::Join(slot) = self.blocks.first_mut()? else {
            return None;
        };
        slot.take()
    }
    pub(in crate::hashlife) fn put_join(
        &mut self,
        epoch: u64,
        claim: JoinClaim,
        workspace: &mut Option<JoinWorkspace>,
    ) -> bool {
        if claim.epoch != epoch || self.outstanding != Some(claim) {
            return false;
        }
        let Some(Block::Join(slot)) = self.blocks.first_mut() else {
            return false;
        };
        if slot.is_some() || workspace.is_none() {
            return false;
        }
        *slot = workspace.take();
        true
    }
    pub(in crate::hashlife) fn release_join(&mut self, epoch: u64, claim: JoinClaim) -> bool {
        if claim.epoch != epoch
            || self.outstanding != Some(claim)
            || !matches!(self.blocks.first(), Some(Block::Join(Some(_))))
        {
            return false;
        }
        self.outstanding = None;
        true
    }
}

impl Index<usize> for BlockPool {
    type Output = LoanTile;
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.tile_len);
        if self.legacy_mode {
            return &self.legacy[index];
        }
        match &self.blocks[HEADER_BLOCKS + index / TILES_PER_BLOCK] {
            Block::Tiles(tiles) => &tiles[index % TILES_PER_BLOCK],
            Block::Join(_) => crate::invariant_failure!("join block excluded from tile indexing"),
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => {
                crate::invariant_failure!("relocation block excluded from tile indexing")
            }
        }
    }
}

impl IndexMut<usize> for BlockPool {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.tile_len);
        if self.legacy_mode {
            return &mut self.legacy[index];
        }
        match &mut self.blocks[HEADER_BLOCKS + index / TILES_PER_BLOCK] {
            Block::Tiles(tiles) => &mut tiles[index % TILES_PER_BLOCK],
            Block::Join(_) => crate::invariant_failure!("join block excluded from tile indexing"),
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => {
                crate::invariant_failure!("relocation block excluded from tile indexing")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, BlockPool, LoanTile, TILES_PER_BLOCK};
    use crate::RequiredExt;

    #[test]
    fn only_initialized_typed_spare_becomes_reusable() {
        let mut pool = BlockPool::default();
        let requested = TILES_PER_BLOCK + 1;
        pool.reserve(requested).or_invariant("allocation");
        while !pool.initialize(requested, &mut 4096) {}
        pool.push(LoanTile {
            key_words: [7, 9],
            payload: 11,
        })
        .or_invariant("push");
        let initialized = pool.tile_capacity();
        pool.activate_initialized_spare();
        assert_eq!(pool.len(), initialized);
        assert_eq!(pool[0].key_words, [7, 9]);
        assert_eq!(pool[0].payload, 11);
        assert_eq!(pool[initialized - 1].key_words, [0, 0]);
        assert_eq!(pool[initialized - 1].payload, 0);

        let mut legacy = BlockPool::default();
        assert!(legacy.select_legacy());
        legacy.reserve(requested).or_invariant("legacy allocation");
        legacy
            .push(LoanTile {
                key_words: [1, 2],
                payload: 3,
            })
            .or_invariant("legacy push");
        legacy.activate_initialized_spare();
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].payload, 3);
    }

    #[test]
    fn tile_and_join_claims_are_disjoint_and_stale_returns_fail() {
        let mut pool = BlockPool::default();
        let tiles = TILES_PER_BLOCK + 1;
        pool.reserve(tiles).or_invariant("allocation");
        assert!(
            pool.reserved_bytes()
                >= BlockPool::required_bytes(tiles).or_invariant("required bytes")
        );
        let block_units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
        let mut budget = block_units - 1;
        assert!(!pool.initialize(tiles, &mut budget));
        loop {
            budget = 4096;
            if pool.initialize(tiles, &mut budget) {
                break;
            }
        }
        for i in 0..tiles {
            pool.push(LoanTile {
                key_words: [u64::try_from(i).or_invariant("tile index"), 0],
                payload: 0,
            })
            .or_invariant("tile push");
        }
        assert!(pool.has_join());
        assert!(pool.capacity() >= tiles);
        assert_eq!(pool.len(), tiles);
        let address = pool.as_ptr();
        pool.swap(0, tiles - 1);
        assert_eq!(
            pool.iter().next().or_invariant("first tile").key_words[0],
            u64::try_from(tiles - 1).or_invariant("last tile")
        );
        pool.swap(0, tiles - 1);
        let claim = pool.reserve_join(9).or_invariant("claim");
        assert!(pool.reserve_join(9).is_none());
        let workspace = pool.take_join(9, claim).or_invariant("take");
        assert!(pool.take_join(9, claim).is_none());
        let mut workspace = Some(workspace);
        assert!(!pool.put_join(10, claim, &mut workspace));
        assert_eq!(
            pool[tiles - 1].key_words[0],
            u64::try_from(tiles - 1).or_invariant("last tile")
        );
        assert!(pool.put_join(9, claim, &mut workspace));
        assert!(!pool.release_join(10, claim));
        assert!(pool.release_join(9, claim));
        let next = pool.reserve_join(9).or_invariant("next claim");
        assert_ne!(claim, next);
        assert!(!pool.release_join(9, claim));
        assert!(pool.release_join(9, next));
        pool.clear();
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.as_ptr(), address);
    }
}
