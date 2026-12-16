use super::geometry::{HashLifeGeometryError, RootGeometry, ValidatedLevel};
#[cfg(test)]
use super::{EmbedLayoutCacheKey, EmbeddedJump};
use super::{EmbeddedCell, HashLifeEngine, NodeId};
use crate::RequiredExt;
use crate::bitgrid::{BitGrid, Coord};
use crate::hashing::morton_interleave_u64_batch;
use crate::simd_layout::{AlignedU64Batch, SIMD_BATCH_LANES};

const HASHLIFE_LINEAR_SPLIT_THRESHOLD: usize = 32;

trait EmbeddedItem: Copy {
    const LEVEL: u32;

    fn key(&self) -> u128;
    fn node(&self, engine: &HashLifeEngine) -> NodeId;
}

impl EmbeddedItem for EmbeddedCell {
    const LEVEL: u32 = 0;

    fn key(&self) -> u128 {
        self.key
    }

    fn node(&self, engine: &HashLifeEngine) -> NodeId {
        engine.live_leaf
    }
}

#[cfg(any(feature = "authoritative-d4", feature = "reserved-gc-step"))]
#[derive(Clone, Copy)]
struct EmbeddedTile {
    key: u128,
    node: NodeId,
}

#[cfg(any(feature = "authoritative-d4", feature = "reserved-gc-step"))]
impl EmbeddedItem for EmbeddedTile {
    const LEVEL: u32 = 3;

    fn key(&self) -> u128 {
        self.key
    }

    fn node(&self, _engine: &HashLifeEngine) -> NodeId {
        self.node
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HashLifeEmbedError {
    pub(super) axis: &'static str,
}

impl From<HashLifeGeometryError> for HashLifeEmbedError {
    fn from(error: HashLifeGeometryError) -> Self {
        let axis = match error {
            HashLifeGeometryError::LevelOutOfRange { .. } => "level",
            HashLifeGeometryError::CoordinateRangeExceeded { axis } => axis,
        };
        Self { axis }
    }
}

fn translated_embedded_cells(
    grid: &BitGrid,
    origin_x: Coord,
    origin_y: Coord,
    mut translated: Vec<EmbeddedCell>,
) -> Result<Vec<EmbeddedCell>, HashLifeEmbedError> {
    debug_assert!(translated.capacity() >= grid.population());
    let mut cell_batch = [(0_i64, 0_i64); SIMD_BATCH_LANES];
    let mut batch_len = 0;
    let flush_batch = |cell_batch: &[(i64, i64); SIMD_BATCH_LANES],
                       batch_len: usize,
                       translated: &mut Vec<EmbeddedCell>|
     -> Result<(), HashLifeEmbedError> {
        let mut xs = AlignedU64Batch::default();
        let mut ys = AlignedU64Batch::default();
        let mut lane = 0;
        while lane < batch_len {
            let (x, y) = cell_batch[lane];
            let translated_x = i128::from(x) - i128::from(origin_x);
            let translated_y = i128::from(y) - i128::from(origin_y);
            xs.0[lane] =
                u64::try_from(translated_x).map_err(|_| HashLifeEmbedError { axis: "x" })?;
            ys.0[lane] =
                u64::try_from(translated_y).map_err(|_| HashLifeEmbedError { axis: "y" })?;
            lane += 1;
        }
        let keys = morton_interleave_u64_batch(xs.0, ys.0);
        let mut lane = 0;
        while lane < batch_len {
            translated.push(EmbeddedCell { key: keys[lane] });
            lane += 1;
        }
        Ok(())
    };

    for ((chunk_x, chunk_y), mut bits) in grid.occupied_chunks() {
        if bits == 0 {
            continue;
        }
        let base_x = chunk_x * 8;
        let base_y = chunk_y * 8;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            let local_x = i64::from(bit % 8);
            let local_y = i64::from(bit / 8);
            cell_batch[batch_len] = (base_x + local_x, base_y + local_y);
            batch_len += 1;
            bits &= bits - 1;
            if batch_len == SIMD_BATCH_LANES {
                flush_batch(&cell_batch, batch_len, &mut translated)?;
                batch_len = 0;
            }
        }
    }
    if batch_len != 0 {
        flush_batch(&cell_batch, batch_len, &mut translated)?;
    }
    translated.sort_unstable_by_key(|cell| cell.key);
    Ok(translated)
}

impl HashLifeEngine {
    pub(super) fn try_embed_grid_state(
        &mut self,
        grid: &BitGrid,
    ) -> Result<(NodeId, Coord, Coord), HashLifeEmbedError> {
        if grid.is_empty() {
            return Ok((self.empty(2), 0, 0));
        }

        let (min_x, min_y, max_x, max_y) = grid.bounds().or_invariant("required value");
        let width = i128::from(max_x) - i128::from(min_x) + 1;
        let height = i128::from(max_y) - i128::from(min_y) + 1;
        let span = width.max(height).max(1);
        let span = u128::try_from(span).map_err(|_| HashLifeEmbedError { axis: "span" })?;
        let root_size = span
            .checked_next_power_of_two()
            .ok_or(HashLifeEmbedError { axis: "span" })?
            .max(4);
        let level = root_size.trailing_zeros();
        let geometry = RootGeometry::containing_bounds(level, min_x, min_y, max_x, max_y)?;
        debug_assert_eq!(geometry.level, ValidatedLevel::new(level)?);
        let origin_x = geometry.origin_x;
        let origin_y = geometry.origin_y;

        #[cfg(any(feature = "authoritative-d4", feature = "reserved-gc-step"))]
        if level >= EmbeddedTile::LEVEL
            && origin_x.rem_euclid(8) == 0
            && origin_y.rem_euclid(8) == 0
            && grid.chunk_count().saturating_mul(size_of::<EmbeddedTile>())
                <= grid.population().saturating_mul(size_of::<EmbeddedCell>())
        {
            let root = self.embed_aligned_tiles(grid, geometry)?;
            return Ok((root, origin_x, origin_y));
        }

        let Some(translated_workspace) = self.try_transient_vec(grid.population()) else {
            return Err(HashLifeEmbedError { axis: "allocation" });
        };
        let translated = translated_embedded_cells(grid, origin_x, origin_y, translated_workspace)?;
        let root = self.build_node_from_cells_iterative(&translated, level);
        Ok((root, origin_x, origin_y))
    }

    #[cfg(any(feature = "authoritative-d4", feature = "reserved-gc-step"))]
    fn embed_aligned_tiles(
        &mut self,
        grid: &BitGrid,
        geometry: RootGeometry,
    ) -> Result<NodeId, HashLifeEmbedError> {
        use super::scheduler::packed_parent;
        use crate::bitgrid::CHUNK_SIZE;

        let Some(mut tiles) = self.try_transient_vec(grid.chunk_count()) else {
            return Err(HashLifeEmbedError { axis: "allocation" });
        };
        #[cfg(feature = "reserved-gc-step")]
        let mut cursor = 0;
        #[cfg(feature = "reserved-gc-step")]
        let mut chunks = std::iter::from_fn(|| grid.next_chunk_slot(&mut cursor))
            .flatten()
            .filter(|(_, word)| *word != 0);
        #[cfg(not(feature = "reserved-gc-step"))]
        let mut chunks = grid.occupied_chunks().filter(|(_, word)| *word != 0);
        let size = i128::from(CHUNK_SIZE);
        let origin_x = i128::from(geometry.origin_x);
        let origin_y = i128::from(geometry.origin_y);
        loop {
            let mut xs = AlignedU64Batch::default();
            let mut ys = AlignedU64Batch::default();
            let mut words = [0; SIMD_BATCH_LANES];
            let mut count = 0;
            for ((cx, cy), word) in chunks.by_ref().take(SIMD_BATCH_LANES) {
                xs.0[count] = u64::try_from(i128::from(cx) * size - origin_x)
                    .map_err(|_| HashLifeEmbedError { axis: "x" })?;
                ys.0[count] = u64::try_from(i128::from(cy) * size - origin_y)
                    .map_err(|_| HashLifeEmbedError { axis: "y" })?;
                words[count] = word;
                count += 1;
            }
            if count == 0 {
                break;
            }
            let mut nodes = [self.dead_leaf; SIMD_BATCH_LANES];
            #[cfg(feature = "authoritative-d4")]
            packed_parent::tile_nodes_8x8(self, &words[..count], &mut nodes[..count]);
            #[cfg(not(feature = "authoritative-d4"))]
            for lane in 0..count {
                nodes[lane] = packed_parent::tile_node(self, words[lane], 8);
                if self.allocation_failed() {
                    break;
                }
            }
            if self.allocation_failed() {
                return Ok(self.dead_leaf);
            }
            let keys = morton_interleave_u64_batch(xs.0, ys.0);
            tiles.extend((0..count).map(|lane| EmbeddedTile {
                key: keys[lane],
                node: nodes[lane],
            }));
        }
        tiles.sort_unstable_by_key(EmbeddedItem::key);
        Ok(self.build_node_from_items(&tiles, geometry.level.get()))
    }

    pub(super) fn build_node_from_cells_iterative(
        &mut self,
        cells: &[EmbeddedCell],
        level: u32,
    ) -> NodeId {
        self.build_node_from_items(cells, level)
    }

    fn build_node_from_items<T: EmbeddedItem>(&mut self, cells: &[T], level: u32) -> NodeId {
        let depth_capacity = usize::try_from(level.saturating_sub(T::LEVEL))
            .unwrap_or(usize::MAX)
            .saturating_add(1)
            .saturating_mul(5)
            .max(8);
        let Some(mut ops) = self.try_transient_vec(depth_capacity) else {
            return self.dead_leaf;
        };
        ops.push(BuildOp::Enter {
            start: 0,
            end: cells.len(),
            level,
            bit_shift: level.saturating_sub(1) * 2,
        });
        let Some(mut results) = self.try_transient_vec(depth_capacity) else {
            return self.dead_leaf;
        };

        while let Some(op) = ops.pop() {
            if ops.len() > self.stats.scheduler.builder_max_stack {
                self.stats.scheduler.builder_max_stack = ops.len();
            }
            match op {
                BuildOp::Enter {
                    start,
                    end,
                    level,
                    bit_shift,
                } => {
                    process_build_enter_impl(
                        self,
                        cells,
                        BuildFrame {
                            start,
                            end,
                            level,
                            bit_shift,
                        },
                        &mut ops,
                        &mut results,
                    );
                    if matches!(ops.last(), Some(BuildOp::Enter { .. })) {
                        let BuildOp::Enter {
                            start,
                            end,
                            level,
                            bit_shift,
                        } = ops.pop().or_invariant("required value")
                        else {
                            crate::invariant_failure!()
                        };
                        process_build_enter_impl(
                            self,
                            cells,
                            BuildFrame {
                                start,
                                end,
                                level,
                                bit_shift,
                            },
                            &mut ops,
                            &mut results,
                        );
                    }
                    if ops.len() > self.stats.scheduler.builder_max_stack {
                        self.stats.scheduler.builder_max_stack = ops.len();
                    }
                }
                BuildOp::Combine => {
                    let se = results.pop().or_invariant("required value");
                    let sw = results.pop().or_invariant("required value");
                    let ne = results.pop().or_invariant("required value");
                    let nw = results.pop().or_invariant("required value");
                    results.push(self.join(nw, ne, sw, se));
                }
            }
        }

        results.pop().or_invariant("required value")
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(super) fn required_root_size(span: Coord, jump: u64) -> Coord {
        let span = u128::try_from(span.max(0)).or_invariant("nonnegative span should fit u128");
        let jump = u128::from(jump);
        let needed = span
            .saturating_mul(2)
            .saturating_add(jump.saturating_add(2).saturating_mul(4))
            .max(jump.saturating_mul(4).saturating_add(4))
            .max(4);
        let size = needed.next_power_of_two();
        assert!(
            size <= Coord::MAX as u128,
            "hashlife root size overflow span={span} jump={jump} size={size}"
        );
        Coord::try_from(size).or_invariant("hashlife root size exceeded Coord range")
    }

    pub(super) fn embed_for_jump_with_bounds(
        &mut self,
        grid: &BitGrid,
        (min_x, min_y, max_x, max_y): (Coord, Coord, Coord, Coord),
        step_exp: u32,
    ) -> EmbeddedJump {
        let jump = 1_u64 << step_exp;
        let width = max_x - min_x + 1;
        let height = max_y - min_y + 1;
        let span = width.max(height);
        let size = *self
            .embed_layout_cache
            .entry(EmbedLayoutCacheKey {
                step_exp,
                width,
                height,
                span,
            })
            .or_insert_with(|| Self::required_root_size(span, jump));
        let level = u128::try_from(size)
            .or_invariant("hashlife root size became negative")
            .trailing_zeros();
        let root_size = size;
        let shift_x = (root_size - width) / 2 - min_x;
        let shift_y = (root_size - height) / 2 - min_y;
        let origin_x = shift_x
            .checked_neg()
            .or_invariant("test embedding origin x must be representable");
        let origin_y = shift_y
            .checked_neg()
            .or_invariant("test embedding origin y must be representable");
        let translated = translated_embedded_cells(
            grid,
            origin_x,
            origin_y,
            Vec::with_capacity(grid.population()),
        )
        .or_invariant("test embedding geometry must be representable");
        let root = self.build_node_from_cells_iterative(&translated, level);
        EmbeddedJump {
            root,
            root_level: level,
            root_size,
            world_to_root_x: shift_x,
            world_to_root_y: shift_y,
            result_origin_x: root_size / 4 - shift_x,
            result_origin_y: root_size / 4 - shift_y,
        }
    }

    pub(super) fn extract_embedded_result(
        &mut self,
        embedded: EmbeddedJump,
        result: NodeId,
    ) -> BitGrid {
        debug_assert_eq!(self.node_columns.level(result) + 1, embedded.root_level);
        debug_assert_eq!(
            embedded.root_size / 2,
            1_i64 << self.node_columns.level(result)
        );
        debug_assert_eq!(
            embedded.result_origin_x,
            embedded.root_size / 4 - embedded.world_to_root_x
        );
        debug_assert_eq!(
            embedded.result_origin_y,
            embedded.root_size / 4 - embedded.world_to_root_y
        );
        if self.node_columns.population(result) == 0 {
            BitGrid::empty()
        } else {
            self.stats.materialization.embedded_result_full_extractions += 1;
            self.node_to_grid_all(result, embedded.result_origin_x, embedded.result_origin_y)
        }
    }

    pub(super) fn embed_for_jump(&mut self, grid: &BitGrid, step_exp: u32) -> EmbeddedJump {
        self.embed_for_jump_with_bounds(
            grid,
            grid.bounds()
                .or_invariant("cannot embed an empty HashLife jump"),
            step_exp,
        )
    }
}

#[derive(Clone, Copy)]
enum BuildOp {
    Enter {
        start: usize,
        end: usize,
        level: u32,
        bit_shift: u32,
    },
    Combine,
}

#[derive(Clone, Copy)]
struct BuildFrame {
    start: usize,
    end: usize,
    level: u32,
    bit_shift: u32,
}

fn process_build_enter_impl<T: EmbeddedItem>(
    oracle: &mut HashLifeEngine,
    cells: &[T],
    frame: BuildFrame,
    ops: &mut Vec<BuildOp>,
    results: &mut Vec<NodeId>,
) {
    oracle.stats.scheduler.builder_frames += 1;
    let BuildFrame {
        start,
        end,
        level,
        bit_shift,
    } = frame;
    if start == end {
        results.push(oracle.empty(level));
        return;
    }

    if level == T::LEVEL {
        debug_assert!(T::LEVEL == 0 || end - start == 1);
        results.push(cells[start].node(oracle));
        return;
    }

    oracle.stats.scheduler.builder_partitions += 1;
    let (q0_end, q1_end, q2_end) = split_quadrants(cells, start, end, bit_shift);

    ops.push(BuildOp::Combine);
    ops.push(BuildOp::Enter {
        start: q2_end,
        end,
        level: level - 1,
        bit_shift: bit_shift.saturating_sub(2),
    });
    ops.push(BuildOp::Enter {
        start: q1_end,
        end: q2_end,
        level: level - 1,
        bit_shift: bit_shift.saturating_sub(2),
    });
    ops.push(BuildOp::Enter {
        start: q0_end,
        end: q1_end,
        level: level - 1,
        bit_shift: bit_shift.saturating_sub(2),
    });
    ops.push(BuildOp::Enter {
        start,
        end: q0_end,
        level: level - 1,
        bit_shift: bit_shift.saturating_sub(2),
    });
}

fn split_quadrants<T: EmbeddedItem>(
    cells: &[T],
    start: usize,
    end: usize,
    bit_shift: u32,
) -> (usize, usize, usize) {
    let quadrant = |cell: &T| (cell.key() >> bit_shift) & 0b11;
    let len = end - start;
    let mut q0_end;
    let mut q1_end;
    let mut q2_end;
    if len <= HASHLIFE_LINEAR_SPLIT_THRESHOLD {
        q0_end = start;
        while q0_end < end && quadrant(&cells[q0_end]) == 0 {
            q0_end += 1;
        }
        q1_end = q0_end;
        while q1_end < end && quadrant(&cells[q1_end]) == 1 {
            q1_end += 1;
        }
        q2_end = q1_end;
        while q2_end < end && quadrant(&cells[q2_end]) == 2 {
            q2_end += 1;
        }
    } else {
        q0_end = start + cells[start..end].partition_point(|cell| quadrant(cell) < 1);
        q1_end = q0_end + cells[q0_end..end].partition_point(|cell| quadrant(cell) < 2);
        q2_end = q1_end + cells[q1_end..end].partition_point(|cell| quadrant(cell) < 3);
    }
    (q0_end, q1_end, q2_end)
}

#[cfg(all(test, any(feature = "authoritative-d4", feature = "reserved-gc-step")))]
mod packed_tests {
    use super::{BitGrid, HashLifeEngine, RequiredExt, translated_embedded_cells};

    #[test]
    fn packed_embedding_matches_cell_builder_at_aligned_and_unaligned_origins() {
        for (x, y) in [(-24, 40), (-23, 40)] {
            let grid = BitGrid::from_cells(&[
                (x, y),
                (x + 1, y + 3),
                (x + 6, y + 7),
                (x + 15, y),
                (x + 13, y + 2),
                (x + 14, y + 4),
                (x, y + 15),
                (x + 3, y + 9),
                (x + 4, y + 11),
            ]);
            let mut engine = HashLifeEngine::default();
            let (node, root_x, root_y) = engine
                .try_embed_grid_state(&grid)
                .or_invariant("fixture fits an exact 16 by 16 root");
            let packed_frames = engine.stats.scheduler.builder_frames;
            assert_eq!((root_x, root_y), (x, y));
            let cells =
                translated_embedded_cells(&grid, x, y, Vec::with_capacity(grid.population()))
                    .or_invariant("fixture cells fit the root");
            let legacy = engine.build_node_from_cells_iterative(&cells, 4);
            let legacy_frames = engine.stats.scheduler.builder_frames - packed_frames;
            if x.rem_euclid(8) == 0 {
                assert_eq!(grid.chunk_count(), 3, "one pair and one scalar tail");
                assert!(packed_frames < legacy_frames, "use whole aligned tiles");
            } else {
                assert_eq!(
                    packed_frames, legacy_frames,
                    "unaligned geometry uses cells"
                );
            }
            assert_eq!(node, legacy);
            assert_eq!(engine.node_to_grid_all(node, x, y), grid);
        }
    }
}
