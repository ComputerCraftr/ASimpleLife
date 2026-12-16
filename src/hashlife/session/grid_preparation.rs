//! Owned, bounded preparation for an eventual grid-to-DAG load.
//!
//! This phase only scans and orders the source. It does not publish a root or
//! invoke the synchronous loader. The owner can always recover the original
//! session and grid, including after cancellation or refusal.
use super::{BitGrid, Coord, HashLifeSession, RootGeometry};
#[cfg(feature = "reserved-gc-step")]
use crate::RequiredExt;
use std::mem::size_of;

#[cfg(feature = "reserved-gc-step")]
mod admission;
#[cfg(feature = "reserved-gc-step")]
mod build;
#[cfg(feature = "reserved-gc-step")]
use super::NodeId;

const SLICE_UNITS: usize = 4096;
const CHUNK_UNITS: usize = 64;
const KEY_UNITS: usize = 128;

// Choose an aligned origin only when the same-sized root still contains the
// complete bounds. Use wide arithmetic before validating the final geometry.
fn aligned_axis(minimum: Coord, maximum: Coord, origin: Coord, span: i128) -> Option<Coord> {
    let lower = (i128::from(maximum) - span + 1).max(i128::from(Coord::MIN));
    let upper = i128::from(minimum).min(i128::from(Coord::MAX) - span + 1);
    let first = lower.checked_add(7)?.div_euclid(8).checked_mul(8)?;
    let last = upper.div_euclid(8).checked_mul(8)?;
    if first > last {
        return None;
    }
    let preferred = i128::from(origin).div_euclid(8).checked_mul(8)?;
    Coord::try_from(preferred.clamp(first, last)).ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPreparationError {
    Cancelled,
    MemoryBudgetExceeded,
    AllocationFailed,
    UnsupportedGeometry,
    CoordinateRangeExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPreparationPoll {
    Pending { work: usize },
    Prepared { work: usize },
}

#[cfg(feature = "pooled-loader-scratch")]
use crate::hashlife::arena::LoanTile as Tile;

#[cfg(not(feature = "pooled-loader-scratch"))]
#[derive(Clone, Copy)]
struct Tile {
    // Before key construction, these words store signed chunk coordinates.
    key_words: [u64; 2],
    // Once built, this holds a node ID; original bits remain in the owned grid.
    payload: u64,
}

impl Tile {
    fn key(&self) -> u128 {
        u128::from(self.key_words[0]) | (u128::from(self.key_words[1]) << 64)
    }

    fn set_key(&mut self, value: u128) {
        let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = value.to_le_bytes();
        self.key_words = [
            u64::from_le_bytes([a, b, c, d, e, f, g, h]),
            u64::from_le_bytes([i, j, k, l, m, n, o, p]),
        ];
    }

    fn pack_coordinates(x: Coord, y: Coord) -> u128 {
        u128::from(u64::from_ne_bytes(x.to_ne_bytes()))
            | (u128::from(u64::from_ne_bytes(y.to_ne_bytes())) << 64)
    }

    fn unpack_coordinates(packed: u128) -> (Coord, Coord) {
        let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = packed.to_le_bytes();
        (
            Coord::from_le_bytes([a, b, c, d, e, f, g, h]),
            Coord::from_le_bytes([i, j, k, l, m, n, o, p]),
        )
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Reserve,
    #[cfg(feature = "pooled-loader-scratch")]
    Initialize,
    Scan,
    Geometry,
    Keys,
    Sort,
    Prepared,
    Failed(GridPreparationError),
}

/// Owns the input and previous session while bounded source preparation runs.
/// `Prepared` means only that tiles are ordered; no Life state is published.
pub struct HashLifeGridPreparation {
    session: HashLifeSession,
    grid: BitGrid,
    #[cfg(not(feature = "pooled-loader-scratch"))]
    tiles: Vec<Tile>,
    #[cfg(feature = "pooled-loader-scratch")]
    tiles: crate::hashlife::arena::block_pool::BlockPool,
    #[cfg(feature = "pooled-loader-scratch")]
    pool_target: usize,
    phase: Phase,
    cursor: usize,
    pending: Option<((Coord, Coord), u64)>,
    bounds: Option<(Coord, Coord, Coord, Coord)>,
    geometry: Option<RootGeometry>,
    key_cursor: usize,
    heap_build: usize,
    heap_end: usize,
    sift_root: Option<usize>,
    peak_owned: u128,
    #[cfg(feature = "reserved-gc-step")]
    admission: Option<admission::GridAdmission>,
    #[cfg(feature = "reserved-gc-step")]
    admitted_limit: Option<u128>,
    #[cfg(feature = "reserved-gc-step")]
    build: Option<build::GridBuild>,
    #[cfg(feature = "reserved-gc-step")]
    converted_tiles: usize,
    #[cfg(feature = "reserved-gc-step")]
    loaded: bool,
    #[cfg(feature = "reserved-gc-step")]
    build_last_work: usize,
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    growth_events: usize,
}

impl HashLifeSession {
    /// Begin preparing an owned grid without changing the published universe.
    pub fn into_grid_preparation(self, grid: BitGrid) -> HashLifeGridPreparation {
        #[cfg(feature = "pooled-loader-scratch")]
        let mut session = self;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let session = self;
        #[cfg(feature = "pooled-loader-scratch")]
        let mut tiles = session.engine.node_columns.take_unused_loader_pool();
        #[cfg(feature = "pooled-loader-scratch")]
        tiles.clear();
        #[cfg(feature = "pooled-loader-scratch")]
        session
            .memory_budget
            .sync_retained(session.allocated_bytes());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let tiles = Vec::new();
        #[cfg(feature = "pooled-loader-scratch")]
        let scratch_bytes = tiles.reserved_bytes() as u128;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let scratch_bytes = (tiles.capacity() as u128).saturating_mul(size_of::<Tile>() as u128);
        let peak_owned = session
            .allocated_bytes()
            .saturating_add(grid.allocated_bytes() as u128)
            .saturating_add(scratch_bytes)
            .saturating_add(size_of::<HashLifeGridPreparation>() as u128);
        HashLifeGridPreparation {
            session,
            grid,
            tiles,
            #[cfg(feature = "pooled-loader-scratch")]
            pool_target: 0,
            phase: Phase::Reserve,
            cursor: 0,
            pending: None,
            bounds: None,
            geometry: None,
            key_cursor: 0,
            heap_build: 0,
            heap_end: 0,
            sift_root: None,
            peak_owned,
            #[cfg(feature = "reserved-gc-step")]
            admission: None,
            #[cfg(feature = "reserved-gc-step")]
            admitted_limit: None,
            #[cfg(feature = "reserved-gc-step")]
            build: None,
            #[cfg(feature = "reserved-gc-step")]
            converted_tiles: 0,
            #[cfg(feature = "reserved-gc-step")]
            loaded: false,
            #[cfg(feature = "reserved-gc-step")]
            build_last_work: 0,
            #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
            growth_events: 0,
        }
    }
}

impl HashLifeGridPreparation {
    /// Recover the unchanged session and input, dropping private scratch.
    pub fn into_parts(mut self) -> (HashLifeSession, BitGrid) {
        self.abort_admission();
        #[cfg(all(feature = "pooled-loader-scratch", feature = "reserved-gc-step"))]
        if self.loaded {
            self.tiles.activate_initialized_spare();
        }
        #[cfg(feature = "pooled-loader-scratch")]
        if self
            .session
            .engine
            .node_columns
            .install_unused_loader_pool(&mut self.tiles)
        {
            self.session
                .memory_budget
                .sync_retained(self.session.allocated_bytes());
        }
        (self.session, self.grid)
    }

    fn abort_admission(&mut self) {
        #[cfg(feature = "reserved-gc-step")]
        if let Some(mut admission) = self.admission.take() {
            let growing = self.build.is_some();
            admission.abort(&mut self.session);
            if growing {
                // Quota selection also holds the allocation transaction, even
                // before a replacement batch has been allocated.
                let _ = self.session.engine.take_allocation_failure();
                self.session.engine.allocation_hard_limit = self.session.limits.hard_memory_bytes;
            }
        }
        #[cfg(feature = "reserved-gc-step")]
        if self.build.take().is_some() {
            self.session.engine.scheduler_active = false;
        }
    }

    /// Read the still-committed state after a cancelled build for the audit.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_committed_cell(&mut self, x: Coord, y: Coord) -> Option<bool> {
        if self.build.is_some() || self.session.engine.scheduler_active {
            return None;
        }
        self.session.sample_cell(x, y)
    }

    /// Capacity-growth attempts within the same prepared source, for audit receipts.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_growth_events(&self) -> usize {
        self.growth_events
    }

    /// Number of tile payloads converted by the bounded build.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_converted_tiles(&self) -> usize {
        self.converted_tiles
    }

    /// Largest logical owned-capacity estimate observed by this preparation.
    /// This is not an RSS or kernel-enforced memory measurement.
    pub fn peak_owned_bytes(&self) -> u128 {
        self.peak_owned
    }

    pub fn prepared_tile_count(&self) -> Option<usize> {
        matches!(self.phase, Phase::Prepared).then_some(self.tiles.len())
    }

    /// Root level and origin for a nonempty prepared grid.
    pub fn prepared_geometry(&self) -> Option<(u32, Coord, Coord)> {
        if !matches!(self.phase, Phase::Prepared) {
            return None;
        }
        self.geometry
            .map(|value| (value.level.get(), value.origin_x, value.origin_y))
    }

    /// Ordered Morton keys and original row-major 8×8 words, after preparation.
    pub fn prepared_tiles(&self) -> Option<impl Iterator<Item = (u128, u64)> + '_> {
        matches!(self.phase, Phase::Prepared).then(|| {
            self.tiles
                .iter()
                .enumerate()
                .map(|(index, tile)| (tile.key(), self.tile_bits(index)))
        })
    }

    #[cfg(feature = "reserved-gc-step")]
    fn tile_coordinates(&self, index: usize) -> (Coord, Coord) {
        let key = self.tiles[index].key();
        let (mut x, mut y) = (0_u64, 0_u64);
        for bit in 0..64_u32 {
            x |= u64::try_from((key >> (2 * bit)) & 1).or_invariant("bit") << bit;
            y |= u64::try_from((key >> (2 * bit + 1)) & 1).or_invariant("bit") << bit;
        }
        let geometry = self.geometry.or_invariant("converted tile geometry");
        let cx = Coord::try_from((i128::from(geometry.origin_x) + i128::from(x)).div_euclid(8))
            .or_invariant("chunk x");
        let cy = Coord::try_from((i128::from(geometry.origin_y) + i128::from(y)).div_euclid(8))
            .or_invariant("chunk y");
        (cx, cy)
    }

    fn tile_bits(&self, index: usize) -> u64 {
        let tile = &self.tiles[index];
        #[cfg(feature = "reserved-gc-step")]
        if index < self.converted_tiles {
            let (cx, cy) = self.tile_coordinates(index);
            return self.grid.chunk_bits(cx, cy);
        }
        tile.payload
    }

    fn fail(
        &mut self,
        error: GridPreparationError,
    ) -> Result<GridPreparationPoll, GridPreparationError> {
        self.abort_admission();
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            self.tiles = Vec::new();
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.tiles.clear();
        self.pending = None;
        self.phase = Phase::Failed(error);
        Err(error)
    }

    fn owned_bytes(&self) -> u128 {
        #[cfg(feature = "pooled-loader-scratch")]
        let scratch_bytes = self.tiles.reserved_bytes() as u128;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let scratch_bytes =
            (self.tiles.capacity() as u128).saturating_mul(size_of::<Tile>() as u128);
        let retained = self
            .session
            .allocated_bytes()
            .saturating_add(self.grid.allocated_bytes() as u128)
            .saturating_add(size_of::<Self>() as u128)
            .saturating_add(scratch_bytes);
        #[cfg(feature = "reserved-gc-step")]
        let retained = retained.saturating_add(self.session.engine.allocation_transient_reserved);
        retained
    }

    /// Perform at most 4,096 work units. Allocator latency is not bounded.
    /// Cancellation is observed before the next slice and preserves both inputs.
    pub fn poll(&mut self, cancelled: bool) -> Result<GridPreparationPoll, GridPreparationError> {
        if cancelled {
            return self.fail(GridPreparationError::Cancelled);
        }
        let mut remaining = SLICE_UNITS;
        while remaining != 0 {
            match self.phase {
                Phase::Reserve => {
                    remaining -= 1;
                    // A recycled buffer is already included in owned_bytes. If it
                    // must grow, charge the complete new allocation alongside it.
                    #[cfg(feature = "pooled-loader-scratch")]
                    let mut target = self.grid.chunk_count();
                    #[cfg(feature = "pooled-loader-scratch")]
                    if target != 0 && self.tiles.reserved_bytes() == 0 {
                        let grown = target
                            .checked_add(target / 2)
                            .and_then(|value| value.checked_add(target.div_ceil(8)));
                        if let Some(grown) = grown
                            && let Some(bytes) =
                                crate::hashlife::arena::block_pool::BlockPool::required_bytes(grown)
                            && self
                                .owned_bytes()
                                .checked_add(bytes as u128)
                                .is_some_and(|total| {
                                    total <= self.session.limits().hard_memory_bytes
                                })
                        {
                            target = grown;
                        }
                    }
                    #[cfg(feature = "pooled-loader-scratch")]
                    let new_capacity = if self.tiles.capacity() >= target {
                        0
                    } else {
                        target
                    };
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    let new_capacity = if self.tiles.capacity() >= self.grid.chunk_count() {
                        0
                    } else {
                        self.grid.chunk_count()
                    };
                    #[cfg(feature = "pooled-loader-scratch")]
                    let requested = if new_capacity == 0 {
                        Some(0)
                    } else {
                        crate::hashlife::arena::block_pool::BlockPool::required_bytes(new_capacity)
                            .map(|bytes| bytes as u128)
                    };
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    let requested = (new_capacity as u128).checked_mul(size_of::<Tile>() as u128);
                    let Some(requested) = requested else {
                        return self.fail(GridPreparationError::MemoryBudgetExceeded);
                    };
                    #[cfg(feature = "pooled-loader-scratch")]
                    let requested = if requested != 0
                        && self
                            .owned_bytes()
                            .checked_add(requested)
                            .is_none_or(|total| total > self.session.limits().hard_memory_bytes)
                        && self.tiles.reserved_bytes() == 0
                    {
                        let Some(legacy) =
                            crate::hashlife::arena::block_pool::BlockPool::legacy_required_bytes(
                                new_capacity,
                            )
                        else {
                            return self.fail(GridPreparationError::MemoryBudgetExceeded);
                        };
                        if self
                            .owned_bytes()
                            .checked_add(legacy as u128)
                            .is_some_and(|total| total <= self.session.limits().hard_memory_bytes)
                            && self.tiles.select_legacy()
                        {
                            legacy as u128
                        } else {
                            requested
                        }
                    } else {
                        requested
                    };
                    if self
                        .owned_bytes()
                        .checked_add(requested)
                        .is_none_or(|total| total > self.session.limits().hard_memory_bytes)
                    {
                        return self.fail(GridPreparationError::MemoryBudgetExceeded);
                    }
                    #[cfg(feature = "pooled-loader-scratch")]
                    let reserved = if self.tiles.reserve(target).is_ok() {
                        true
                    } else if target > self.grid.chunk_count() {
                        target = self.grid.chunk_count();
                        self.tiles.reserve(target).is_ok()
                    } else {
                        false
                    };
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    let reserved = self
                        .tiles
                        .try_reserve_exact(self.grid.chunk_count())
                        .is_ok();
                    if !reserved {
                        return self.fail(GridPreparationError::AllocationFailed);
                    }
                    self.peak_owned = self.peak_owned.max(self.owned_bytes());
                    if self.peak_owned > self.session.limits().hard_memory_bytes {
                        return self.fail(GridPreparationError::MemoryBudgetExceeded);
                    }
                    #[cfg(feature = "pooled-loader-scratch")]
                    {
                        self.pool_target = target;
                        self.phase = Phase::Initialize;
                    }
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    {
                        self.phase = Phase::Scan;
                    }
                    // Allocation itself may be slow; do not combine it with scanning.
                    break;
                }
                #[cfg(feature = "pooled-loader-scratch")]
                Phase::Initialize => {
                    if self.tiles.initialize(self.pool_target, &mut remaining) {
                        self.phase = Phase::Scan;
                    } else {
                        break;
                    }
                }
                Phase::Scan => {
                    if self.pending.is_none() {
                        remaining -= 1;
                        match self.grid.next_chunk_slot(&mut self.cursor) {
                            Some(Some(chunk)) => self.pending = Some(chunk),
                            Some(None) => continue,
                            None => {
                                self.phase = Phase::Geometry;
                                continue;
                            }
                        }
                    }
                    if remaining < CHUNK_UNITS {
                        break;
                    }
                    remaining -= CHUNK_UNITS;
                    let Some(((cx, cy), bits)) = self.pending.take() else {
                        continue;
                    };
                    for bit in 0..64_u32 {
                        if bits & (1_u64 << bit) == 0 {
                            continue;
                        }
                        let x = i128::from(cx) * 8 + i128::from(bit % 8);
                        let y = i128::from(cy) * 8 + i128::from(bit / 8);
                        let (Ok(x), Ok(y)) = (Coord::try_from(x), Coord::try_from(y)) else {
                            return self.fail(GridPreparationError::CoordinateRangeExceeded);
                        };
                        self.bounds = Some(match self.bounds {
                            Some((min_x, min_y, max_x, max_y)) => {
                                (min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y))
                            }
                            None => (x, y, x, y),
                        });
                    }
                    if bits != 0 {
                        let mut tile = Tile {
                            key_words: [0; 2],
                            payload: bits,
                        };
                        tile.set_key(Tile::pack_coordinates(cx, cy));
                        #[cfg(feature = "pooled-loader-scratch")]
                        if self.tiles.push(tile).is_none() {
                            return self.fail(GridPreparationError::AllocationFailed);
                        }
                        #[cfg(not(feature = "pooled-loader-scratch"))]
                        self.tiles.push(tile);
                    }
                }
                Phase::Geometry => {
                    remaining -= 1;
                    let Some((min_x, min_y, max_x, max_y)) = self.bounds else {
                        self.phase = Phase::Prepared;
                        continue;
                    };
                    let width = i128::from(max_x) - i128::from(min_x) + 1;
                    let height = i128::from(max_y) - i128::from(min_y) + 1;
                    let Ok(span) = u128::try_from(width.max(height).max(1)) else {
                        return self.fail(GridPreparationError::CoordinateRangeExceeded);
                    };
                    let Some(root_size) = span.checked_next_power_of_two() else {
                        return self.fail(GridPreparationError::CoordinateRangeExceeded);
                    };
                    // A tile root must start on an 8-cell boundary.  A minimal
                    // bounding square can straddle that boundary; one larger
                    // power of two is enough if a representable root exists.
                    let minimum_level = root_size.max(8).trailing_zeros();
                    let geometry =
                        (minimum_level..=minimum_level.saturating_add(1)).find_map(|level| {
                            let centered =
                                RootGeometry::containing_bounds(level, min_x, min_y, max_x, max_y)
                                    .ok()?;
                            let span = 1_i128.checked_shl(level)?;
                            let x = aligned_axis(min_x, max_x, centered.origin_x, span)?;
                            let y = aligned_axis(min_y, max_y, centered.origin_y, span)?;
                            RootGeometry::new(level, x, y).ok()
                        });
                    let Some(geometry) = geometry else {
                        return self.fail(GridPreparationError::UnsupportedGeometry);
                    };
                    self.geometry = Some(geometry);
                    self.phase = Phase::Keys;
                }
                Phase::Keys => {
                    if self.key_cursor == self.tiles.len() {
                        self.heap_build = self.tiles.len() / 2;
                        self.heap_end = self.tiles.len();
                        self.phase = Phase::Sort;
                        continue;
                    }
                    if remaining < KEY_UNITS {
                        break;
                    }
                    remaining -= KEY_UNITS;
                    let Some(geometry) = self.geometry else {
                        return self.fail(GridPreparationError::UnsupportedGeometry);
                    };
                    let tile = &mut self.tiles[self.key_cursor];
                    let (cx, cy) = Tile::unpack_coordinates(tile.key());
                    let x = i128::from(cx) * 8 - i128::from(geometry.origin_x);
                    let y = i128::from(cy) * 8 - i128::from(geometry.origin_y);
                    let (Ok(x), Ok(y)) = (u64::try_from(x), u64::try_from(y)) else {
                        return self.fail(GridPreparationError::CoordinateRangeExceeded);
                    };
                    let mut key = 0_u128;
                    for bit in 0..64_u32 {
                        key |= u128::from((x >> bit) & 1) << (2 * bit);
                        key |= u128::from((y >> bit) & 1) << (2 * bit + 1);
                    }
                    tile.set_key(key);
                    self.key_cursor += 1;
                }
                Phase::Sort => {
                    remaining -= 1;
                    if let Some(root) = self.sift_root {
                        let Some(left) = root.checked_mul(2).and_then(|n| n.checked_add(1)) else {
                            return self.fail(GridPreparationError::CoordinateRangeExceeded);
                        };
                        if left >= self.heap_end {
                            self.sift_root = None;
                            continue;
                        }
                        let right = left + 1;
                        let child = if right < self.heap_end
                            && self.tiles[right].key() > self.tiles[left].key()
                        {
                            right
                        } else {
                            left
                        };
                        if self.tiles[child].key() > self.tiles[root].key() {
                            self.tiles.swap(child, root);
                            self.sift_root = Some(child);
                        } else {
                            self.sift_root = None;
                        }
                    } else if self.heap_build != 0 {
                        self.heap_build -= 1;
                        self.sift_root = Some(self.heap_build);
                    } else if self.heap_end > 1 {
                        self.tiles.swap(0, self.heap_end - 1);
                        self.heap_end -= 1;
                        self.sift_root = Some(0);
                    } else {
                        self.phase = Phase::Prepared;
                    }
                }
                Phase::Prepared => {
                    return Ok(GridPreparationPoll::Prepared {
                        work: SLICE_UNITS - remaining,
                    });
                }
                Phase::Failed(error) => return Err(error),
            }
        }
        Ok(GridPreparationPoll::Pending {
            work: SLICE_UNITS - remaining,
        })
    }
}

#[cfg(test)]
mod tests;
