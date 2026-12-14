use super::{
    GridExtractionError, GridExtractionPolicy, HashLifeEngine, NodeId, PackedNodeKey,
    RelativeBounds,
};
use crate::RequiredExt;
use crate::bitgrid::{BitGrid, CHUNK_SIZE, Cell, Coord};
use crate::probe_table::ProbeKey;

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) mod join_preflight;
#[cfg(feature = "packed-leaf")]
mod packed_leaf;
#[cfg(all(test, feature = "packed-leaf", feature = "experimental-future"))]
pub(super) use packed_leaf::CELL_READS;
#[cfg(feature = "resumable-gc")]
mod reuse;

#[derive(Clone, Copy)]
struct BoundsFrame {
    node: NodeId,
    next_child: usize,
    bounds: RelativeBounds,
}

impl HashLifeEngine {
    pub(super) fn node_cell_alive(
        &self,
        mut node: NodeId,
        origin_x: Coord,
        origin_y: Coord,
        x: Coord,
        y: Coord,
    ) -> bool {
        #[cfg(all(test, feature = "packed-leaf"))]
        packed_leaf::assert_coordinate_unpacking_allowed();
        let mut level = self.node_columns.level(node);
        let mut relative_x = i128::from(x) - i128::from(origin_x);
        let mut relative_y = i128::from(y) - i128::from(origin_y);
        let size = 1_i128 << level;
        if relative_x < 0 || relative_y < 0 || relative_x >= size || relative_y >= size {
            return false;
        }

        while level != 0 {
            if self.node_columns.population(node) == 0 {
                return false;
            }
            let half = 1_i128 << (level - 1);
            let east = relative_x >= half;
            let south = relative_y >= half;
            if east {
                relative_x -= half;
            }
            if south {
                relative_y -= half;
            }
            let quadrants = self.node_columns.quadrants(node);
            node = quadrants[usize::from(south) * 2 + usize::from(east)];
            level -= 1;
        }
        self.node_columns.population(node) != 0
    }

    pub(super) fn centered_shell(&mut self, node: NodeId) -> NodeId {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        let level = self.node_columns.level(node);
        let key = super::ShellKey {
            node,
            target_level: u8::try_from(level + if level == 0 { 2 } else { 1 })
                .or_invariant("HashLife shell level exceeded u8 capacity"),
        };
        if let Some(shell) = self.result_caches.shells.get(&key) {
            return shell;
        }
        let shell = if level == 0 {
            let empty = self.dead_leaf;
            let nw = self.join(empty, empty, empty, node);
            let other = self.join(empty, empty, empty, empty);
            self.join(nw, other, other, other)
        } else {
            let empty = self.empty(level - 1);
            let [nw, ne, sw, se] = self.node_columns.quadrants(node);
            let upper_left = self.join(empty, empty, empty, nw);
            let upper_right = self.join(empty, empty, ne, empty);
            let lower_left = self.join(empty, sw, empty, empty);
            let lower_right = self.join(se, empty, empty, empty);
            self.join(upper_left, upper_right, lower_left, lower_right)
        };
        self.publish_optional_cache(
            |engine| &engine.result_caches.shells,
            |engine| &mut engine.result_caches.shells,
            key,
            ProbeKey::fingerprint(&key),
            shell,
        );
        shell
    }

    pub(super) fn base_transition_batch(
        &mut self,
        nodes: [NodeId; super::SIMD_BATCH_LANES],
        active_lanes: usize,
    ) -> [NodeId; super::SIMD_BATCH_LANES] {
        let mut masks = [0_u16; super::SIMD_BATCH_LANES];
        for lane in 0..active_lanes {
            masks[lane] = self.level2_to_4x4_mask(nodes[lane]);
        }
        let (centered, accounting) =
            super::kernels::KernelSet::selected().base_transition(&masks, active_lanes);
        self.record_kernel_accounting(accounting);

        let mut results = [self.dead_leaf; super::SIMD_BATCH_LANES];
        for (result, &bits) in results[..active_lanes].iter_mut().zip(&centered) {
            #[cfg(feature = "packed-leaf")]
            {
                *result = self.intern_level_one_mask(bits);
            }
            #[cfg(not(feature = "packed-leaf"))]
            {
                let leaves = [self.dead_leaf, self.live_leaf];
                let [nw, ne, sw, se] =
                    [0, 1, 2, 3].map(|shift| leaves[usize::from((bits >> shift) & 1)]);
                *result = self.join(nw, ne, sw, se);
            }
        }
        results
    }

    #[cfg(any(feature = "packed-leaf", feature = "authoritative-d4"))]
    pub(in crate::hashlife) fn intern_level_one_mask(&mut self, bits: u8) -> NodeId {
        debug_assert!(bits < 16);
        let leaves = [self.dead_leaf, self.live_leaf];
        let children = [0, 1, 2, 3].map(|shift| leaves[usize::from((bits >> shift) & 1)]);
        self.intern_parent(PackedNodeKey::new(1, children))
    }

    pub(super) fn level2_to_4x4_mask(&self, node: NodeId) -> u16 {
        #[cfg(feature = "packed-leaf")]
        let mask = self.packed_level_two_mask(node);
        #[cfg(not(feature = "packed-leaf"))]
        let mask = self.unpack_level_two_mask(node);
        mask
    }

    #[cfg(any(test, not(feature = "packed-leaf")))]
    fn unpack_level_two_mask(&self, node: NodeId) -> u16 {
        #[cfg(all(test, feature = "packed-leaf"))]
        packed_leaf::assert_coordinate_unpacking_allowed();
        let [nw_node, ne_node, sw_node, se_node] = self.node_columns.quadrants(node);
        self.level1_to_4x4_mask(nw_node, 0, 0)
            | self.level1_to_4x4_mask(ne_node, 2, 0)
            | self.level1_to_4x4_mask(sw_node, 0, 2)
            | self.level1_to_4x4_mask(se_node, 2, 2)
    }

    #[cfg(any(test, not(feature = "packed-leaf")))]
    fn level1_to_4x4_mask(&self, node: NodeId, base_x: u16, base_y: u16) -> u16 {
        let [nw, ne, sw, se] = self.node_columns.quadrants(node);
        debug_assert_eq!(self.node_columns.level(node), 1);
        (u16::from(self.node_columns.population(nw) != 0) << (base_y * 4 + base_x))
            | (u16::from(self.node_columns.population(ne) != 0) << (base_y * 4 + base_x + 1))
            | (u16::from(self.node_columns.population(sw) != 0) << ((base_y + 1) * 4 + base_x))
            | (u16::from(self.node_columns.population(se) != 0) << ((base_y + 1) * 4 + base_x + 1))
    }

    pub(super) fn node_to_grid(
        &mut self,
        node: NodeId,
        offset_x: Coord,
        offset_y: Coord,
        policy: GridExtractionPolicy,
    ) -> Result<BitGrid, GridExtractionError> {
        let size = 1_i64
            .checked_shl(self.node_columns.level(node))
            .or_invariant("validated HashLife level must fit coordinate geometry");
        let limits = extraction_limits(self, node, offset_x, offset_y, policy)?;
        let (min_x, min_y, max_x, max_y) = limits.clip_bounds;
        if min_x > max_x || min_y > max_y {
            return Ok(BitGrid::empty());
        }
        let chunk_columns = max_x
            .div_euclid(CHUNK_SIZE)
            .abs_diff(min_x.div_euclid(CHUNK_SIZE))
            + 1;
        let chunk_rows = max_y
            .div_euclid(CHUNK_SIZE)
            .abs_diff(min_y.div_euclid(CHUNK_SIZE))
            + 1;
        let clip_chunks = u128::from(chunk_columns) * u128::from(chunk_rows);
        let estimated_chunks = usize::try_from(
            self.node_columns
                .population(node)
                .div_ceil(64)
                .min(clip_chunks)
                .min(limits.max_chunks.unwrap_or(usize::MAX) as u128),
        )
        .unwrap_or(usize::MAX);
        let mut grid = BitGrid::try_with_chunk_capacity(estimated_chunks.max(1))
            .map_err(|_| GridExtractionError::AllocationFailed)?;
        self.collect_chunks_iterative(
            node,
            (offset_x, offset_y),
            size,
            limits.clip_bounds,
            limits.max_chunks,
            &mut grid,
        )?;
        Ok(grid)
    }

    #[cfg(test)]
    pub(super) fn node_to_grid_all(
        &self,
        node: NodeId,
        offset_x: Coord,
        offset_y: Coord,
    ) -> BitGrid {
        if self.node_columns.population(node) == 0 {
            return BitGrid::empty();
        }
        let size = 1_i64 << self.node_columns.level(node);
        let estimated_chunks =
            usize::try_from(self.node_columns.population(node).div_ceil(64)).unwrap_or(usize::MAX);
        let mut grid = BitGrid::try_with_chunk_capacity(estimated_chunks.max(1))
            .or_invariant("test extraction allocation failed");
        self.collect_all_chunks_iterative(node, offset_x, offset_y, size, &mut grid);
        grid
    }

    pub(super) fn node_bounds(
        &mut self,
        node: NodeId,
        origin_x: Coord,
        origin_y: Coord,
    ) -> Option<(Coord, Coord, Coord, Coord)> {
        let bounds = self.node_relative_bounds(node)?;
        Some((
            origin_x
                .checked_add(bounds.min_x)
                .or_invariant("HashLife bounds min x overflow"),
            origin_y
                .checked_add(bounds.min_y)
                .or_invariant("HashLife bounds min y overflow"),
            origin_x
                .checked_add(bounds.max_x)
                .or_invariant("HashLife bounds max x overflow"),
            origin_y
                .checked_add(bounds.max_y)
                .or_invariant("HashLife bounds max y overflow"),
        ))
    }

    fn node_relative_bounds(&mut self, node: NodeId) -> Option<RelativeBounds> {
        if self.node_columns.population(node) == 0 {
            return None;
        }
        if let Some(bounds) = self.result_caches.bounds.get(&node) {
            return Some(bounds);
        }

        let empty_bounds = RelativeBounds {
            min_x: Coord::MAX,
            min_y: Coord::MAX,
            max_x: Coord::MIN,
            max_y: Coord::MIN,
        };
        let mut stack = [BoundsFrame {
            node,
            next_child: 0,
            bounds: empty_bounds,
        }; 64];
        let mut stack_len = 1;
        let mut completed = None;
        while stack_len != 0 {
            if let Some(child_bounds) = completed.take() {
                let parent = &mut stack[stack_len - 1];
                merge_child_bounds(
                    &mut parent.bounds,
                    child_bounds,
                    parent.next_child - 1,
                    self.node_columns.level(parent.node),
                );
            }
            let frame = &mut stack[stack_len - 1];
            let level = self.node_columns.level(frame.node);
            if level == 0 || frame.next_child == 4 {
                let bounds = if level == 0 {
                    RelativeBounds {
                        min_x: 0,
                        min_y: 0,
                        max_x: 0,
                        max_y: 0,
                    }
                } else {
                    frame.bounds
                };
                let current = frame.node;
                if !self.publish_optional_cache(
                    |engine| &engine.result_caches.bounds,
                    |engine| &mut engine.result_caches.bounds,
                    current,
                    ProbeKey::fingerprint(&current),
                    bounds,
                ) {
                    // Partial cached results remain valid. Restart using the
                    // allocation-free DAG frontier before repeated subtrees
                    // can unfold when optional memoization is unavailable.
                    return Some(self.node_bounds_without_cache(node, &mut 0));
                }
                stack_len -= 1;
                if stack_len == 0 {
                    return Some(bounds);
                }
                completed = Some(bounds);
                continue;
            }

            let child_index = frame.next_child;
            frame.next_child += 1;
            let child = self.node_columns.quadrants(frame.node)[child_index];
            if self.node_columns.population(child) == 0 {
                continue;
            }
            if let Some(bounds) = self.result_caches.bounds.get(&child) {
                merge_child_bounds(&mut frame.bounds, bounds, child_index, level);
                continue;
            }
            if stack_len == stack.len() {
                crate::invariant_failure!("validated bounds depth exceeded fixed workspace");
            }
            stack[stack_len] = BoundsFrame {
                node: child,
                next_child: 0,
                bounds: empty_bounds,
            };
            stack_len += 1;
        }
        crate::invariant_failure!("bounds traversal produced no result")
    }

    /// Exact extrema in O(reachable nodes), without allocating or disturbing
    /// fingerprints. Each frontier contains unique nodes at one level with
    /// the same chosen coordinate prefix; a node's remap slot links the list.
    /// GC clears all remap slots at the end of compaction and cannot overlap
    /// this exclusive engine borrow. Every link below is cleared before return.
    fn node_bounds_without_cache(&mut self, root: NodeId, work: &mut usize) -> RelativeBounds {
        let min_x = self.bounds_extreme(root, false, false, work);
        let min_y = self.bounds_extreme(root, true, false, work);
        let max_x = self.bounds_extreme(root, false, true, work);
        let max_y = self.bounds_extreme(root, true, true, work);
        RelativeBounds {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    fn bounds_extreme(
        &mut self,
        root: NodeId,
        vertical: bool,
        maximum: bool,
        work: &mut usize,
    ) -> Coord {
        #[cfg(not(test))]
        let _ = work;
        debug_assert!(self.node_columns.remap(root).is_none());
        self.node_columns.set_remap(root.index(), root);
        let mut frontier = root;
        let mut coordinate = 0_i64;
        let mut level = self.node_columns.level(root);
        while level != 0 {
            let preferred = usize::from(maximum);
            let mut preferred_nonempty = false;
            let mut current = frontier;
            loop {
                #[cfg(test)]
                {
                    *work = work.saturating_add(1);
                }
                for (slot, child) in self.node_columns.quadrants(current).into_iter().enumerate() {
                    let half = if vertical { slot / 2 } else { slot % 2 };
                    preferred_nonempty |=
                        half == preferred && self.node_columns.population(child) != 0;
                }
                let next = self
                    .node_columns
                    .remap(current)
                    .or_invariant("bounds frontier link");
                if next == current {
                    break;
                }
                current = next;
            }
            let selected = if preferred_nonempty {
                preferred
            } else {
                1 - preferred
            };
            if selected != 0 {
                coordinate += 1_i64 << (level - 1);
            }
            let mut next_frontier = None;
            current = frontier;
            loop {
                #[cfg(test)]
                {
                    *work = work.saturating_add(1);
                }
                let next = self
                    .node_columns
                    .remap(current)
                    .or_invariant("bounds frontier link");
                self.node_columns.clear_node_remap(current);
                for (slot, child) in self.node_columns.quadrants(current).into_iter().enumerate() {
                    let half = if vertical { slot / 2 } else { slot % 2 };
                    if half != selected
                        || self.node_columns.population(child) == 0
                        || self.node_columns.remap(child).is_some()
                    {
                        continue;
                    }
                    self.node_columns
                        .set_remap(child.index(), next_frontier.unwrap_or(child));
                    next_frontier = Some(child);
                }
                if next == current {
                    break;
                }
                current = next;
            }
            frontier = next_frontier.or_invariant("live bounds frontier has a child");
            level -= 1;
        }
        let mut current = frontier;
        loop {
            #[cfg(test)]
            {
                *work = work.saturating_add(1);
            }
            let next = self
                .node_columns
                .remap(current)
                .or_invariant("bounds frontier link");
            self.node_columns.clear_node_remap(current);
            if next == current {
                break;
            }
            current = next;
        }
        coordinate
    }

    fn collect_chunks_iterative(
        &self,
        node: NodeId,
        origin: Cell,
        size: Coord,
        clip_bounds: (Coord, Coord, Coord, Coord),
        max_chunks: Option<usize>,
        out: &mut BitGrid,
    ) -> Result<(), GridExtractionError> {
        const MAX_EXTRACTION_STACK: usize = 256;
        let (clip_min_x, clip_min_y, clip_max_x, clip_max_y) = clip_bounds;
        let mut stack = [(NodeId::ZERO, 0, 0, 0); MAX_EXTRACTION_STACK];
        stack[0] = (node, origin.0, origin.1, size);
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (node, origin_x, origin_y, size) = stack[stack_len];
            let level = self.node_columns.level(node);
            if self.node_columns.population(node) == 0 {
                continue;
            }

            let node_max_x = i128::from(origin_x) + i128::from(size) - 1;
            let node_max_y = i128::from(origin_y) + i128::from(size) - 1;
            if node_max_x < i128::from(clip_min_x)
                || node_max_y < i128::from(clip_min_y)
                || i128::from(origin_x) > i128::from(clip_max_x)
                || i128::from(origin_y) > i128::from(clip_max_y)
            {
                continue;
            }

            if level == 0 {
                let cx = origin_x.div_euclid(CHUNK_SIZE);
                let cy = origin_y.div_euclid(CHUNK_SIZE);
                let lx = origin_x.rem_euclid(CHUNK_SIZE);
                let ly = origin_y.rem_euclid(CHUNK_SIZE);
                let bit = u32::try_from(ly * CHUNK_SIZE + lx)
                    .or_invariant("chunk bit index exceeded u32");
                let is_new_chunk = out.chunk_bits(cx, cy) == 0;
                if is_new_chunk
                    && let Some(limit) = max_chunks
                    && out.chunk_count() >= limit
                {
                    return Err(GridExtractionError::ChunkLimitExceeded {
                        chunks: out.chunk_count() + 1,
                        limit,
                    });
                }
                let bits = out.chunk_bits(cx, cy) | (1_u64 << bit);
                out.try_set_chunk_bits(cx, cy, bits)
                    .map_err(|_| GridExtractionError::AllocationFailed)?;
                continue;
            }

            let half = size / 2;
            let [nw, ne, sw, se] = self.node_columns.quadrants(node);
            if stack_len + 4 > stack.len() {
                crate::invariant_failure!(
                    "validated extraction depth exceeded fixed traversal workspace"
                );
            }
            for child in [
                (se, origin_x + half, origin_y + half, half),
                (sw, origin_x, origin_y + half, half),
                (ne, origin_x + half, origin_y, half),
                (nw, origin_x, origin_y, half),
            ] {
                stack[stack_len] = child;
                stack_len += 1;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn collect_all_chunks_iterative(
        &self,
        node: NodeId,
        origin_x: Coord,
        origin_y: Coord,
        size: Coord,
        out: &mut BitGrid,
    ) {
        const MAX_EXTRACTION_STACK: usize = 256;
        let mut stack = [(NodeId::ZERO, 0, 0, 0); MAX_EXTRACTION_STACK];
        stack[0] = (node, origin_x, origin_y, size);
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (node, origin_x, origin_y, size) = stack[stack_len];
            let level = self.node_columns.level(node);
            if self.node_columns.population(node) == 0 {
                continue;
            }
            if level == 0 {
                let cx = origin_x.div_euclid(CHUNK_SIZE);
                let cy = origin_y.div_euclid(CHUNK_SIZE);
                let lx = origin_x.rem_euclid(CHUNK_SIZE);
                let ly = origin_y.rem_euclid(CHUNK_SIZE);
                let bit = u32::try_from(ly * CHUNK_SIZE + lx)
                    .or_invariant("chunk bit index exceeded u32");
                let bits = out.chunk_bits(cx, cy) | (1_u64 << bit);
                out.try_set_chunk_bits(cx, cy, bits)
                    .or_invariant("test extraction allocation failed");
                continue;
            }

            let half = size / 2;
            let [nw, ne, sw, se] = self.node_columns.quadrants(node);
            if stack_len + 4 > stack.len() {
                crate::invariant_failure!(
                    "validated extraction depth exceeded fixed traversal workspace"
                );
            }
            for child in [
                (se, origin_x + half, origin_y + half, half),
                (sw, origin_x, origin_y + half, half),
                (ne, origin_x + half, origin_y, half),
                (nw, origin_x, origin_y, half),
            ] {
                stack[stack_len] = child;
                stack_len += 1;
            }
        }
    }

    pub(super) fn empty(&mut self, level: u32) -> NodeId {
        while self.empty_by_level.len() <= level as usize {
            if !self.reserve_empty_level_slot() {
                return self.dead_leaf;
            }
            let child = *self.empty_by_level.last().or_invariant("required value");
            let node = self.join(child, child, child, child);
            if self.allocation_failed() {
                return self.dead_leaf;
            }
            self.empty_by_level.push(node);
        }
        self.empty_by_level[level as usize]
    }

    pub(super) fn select_reusable_parent_slot(&mut self, children: [NodeId; 4]) -> Option<NodeId> {
        #[cfg(feature = "resumable-gc")]
        {
            let minimum = children.map(NodeId::index).into_iter().max().unwrap_or(0);
            let (reusable, examined) = self.node_columns.reusable_node_after(minimum);
            self.record_reusable_slot_search(examined);
            reusable
        }
        #[cfg(not(feature = "resumable-gc"))]
        {
            let _ = children;
            None
        }
    }

    pub(super) fn join(&mut self, nw: NodeId, ne: NodeId, sw: NodeId, se: NodeId) -> NodeId {
        let level = self.node_columns.level(nw) + 1;
        let key = PackedNodeKey::new(level, [nw, ne, sw, se]);
        #[cfg(feature = "reserved-gc-step")]
        if self.scheduler_active
            && let Some(node) = join_preflight::existing(self, key)
        {
            return node;
        }
        self.intern_parent(key)
    }

    fn intern_parent(&mut self, key: PackedNodeKey) -> NodeId {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        if let Some(existing) = self.find_node(&key) {
            return existing;
        }
        let level = key.level;
        let [nw, ne, sw, se] = key.children;
        let population = super::PopulationStat::sum([
            self.node_columns.population_stat(nw),
            self.node_columns.population_stat(ne),
            self.node_columns.population_stat(sw),
            self.node_columns.population_stat(se),
        ]);

        let children = [nw, ne, sw, se];
        let Ok(reusable) = self.prepare_mandatory_node_for_children(children) else {
            return self.dead_leaf;
        };
        let identity = self.build_node_identity_ref(level, children, population.value());
        let node_id = self.push_node_with_identity(level, population, children, identity, reusable);
        self.insert_node_index(key, node_id)
            .or_invariant("reserved HashLife structural index insertion failed");
        node_id
    }

    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn join_packed_tile8(
        &mut self,
        children: [NodeId; 4],
        morton: u64,
        minimum: super::kernels::d4_tile::TileMinimum,
    ) -> NodeId {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        let key = PackedNodeKey::new(3, children);
        if let Some(existing) = self.find_node(&key) {
            return existing;
        }
        let population = super::PopulationStat::sum(
            children.map(|child| self.node_columns.population_stat(child)),
        );
        let Ok(reusable) = self.prepare_mandatory_node_for_children(children) else {
            return self.dead_leaf;
        };
        let structural = self.canonical_parent_key(
            3,
            children.map(|child| self.node_columns.identity_ref(child)),
        );
        let identity = self.intern_d4_packed_tile(structural, morton, minimum);
        if self.allocation_failed() {
            return self.dead_leaf;
        }
        let node = self.push_node_with_identity(3, population, children, identity, reusable);
        self.insert_node_index(key, node)
            .or_invariant("reserved tile index insertion failed");
        node
    }

    pub(super) fn intern_leaf(&mut self, alive: bool) -> NodeId {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        let key = HashLifeEngine::packed_leaf_key(alive);
        if let Some(existing) = self.find_node(&key) {
            return existing;
        }

        if !self.prepare_mandatory_node_growth() {
            return self.dead_leaf;
        }
        let node_id = NodeId::try_from(self.node_count())
            .or_invariant("HashLife node arena exceeded u32 capacity");
        let node_id = self.push_node(
            0,
            super::PopulationStat::exact(u128::from(alive)),
            node_id,
            node_id,
            node_id,
            node_id,
        );
        self.insert_node_index(key, node_id)
            .or_invariant("reserved HashLife leaf index insertion failed");
        node_id
    }
}

pub(super) fn merge_child_bounds(
    bounds: &mut RelativeBounds,
    child: RelativeBounds,
    child_index: usize,
    parent_level: u32,
) {
    let half = 1_i64 << (parent_level - 1);
    let offset_x = if child_index.is_multiple_of(2) {
        0
    } else {
        half
    };
    let offset_y = if child_index < 2 { 0 } else { half };
    bounds.min_x = bounds.min_x.min(child.min_x + offset_x);
    bounds.min_y = bounds.min_y.min(child.min_y + offset_y);
    bounds.max_x = bounds.max_x.max(child.max_x + offset_x);
    bounds.max_y = bounds.max_y.max(child.max_y + offset_y);
}

struct ExtractionLimits {
    clip_bounds: (Coord, Coord, Coord, Coord),
    max_chunks: Option<usize>,
}

fn extraction_limits(
    engine: &mut HashLifeEngine,
    node: NodeId,
    offset_x: Coord,
    offset_y: Coord,
    policy: GridExtractionPolicy,
) -> Result<ExtractionLimits, GridExtractionError> {
    match policy {
        GridExtractionPolicy::ViewportOnly => Ok(ExtractionLimits {
            clip_bounds: (0, 0, -1, -1),
            max_chunks: Some(0),
        }),
        GridExtractionPolicy::BoundedRegion {
            min_x,
            min_y,
            max_x,
            max_y,
        } => Ok(ExtractionLimits {
            clip_bounds: (min_x, min_y, max_x, max_y),
            max_chunks: None,
        }),
        GridExtractionPolicy::FullGridIfUnder {
            max_population,
            max_chunks,
            max_bounds_span,
        } => {
            let population = engine.node_columns.population(node);
            if population == 0 {
                return Ok(ExtractionLimits {
                    clip_bounds: (0, 0, -1, -1),
                    max_chunks: Some(max_chunks),
                });
            }
            if population > max_population {
                return Err(GridExtractionError::PopulationLimitExceeded {
                    population,
                    limit: max_population,
                });
            }
            let bounds = engine
                .node_bounds(node, offset_x, offset_y)
                .or_invariant("non-empty node should have bounds");
            let (min_x, min_y, max_x, max_y) = bounds;
            let bounds_span = (max_x - min_x + 1).max(max_y - min_y + 1);
            if bounds_span > max_bounds_span {
                return Err(GridExtractionError::BoundsSpanLimitExceeded {
                    bounds_span,
                    limit: max_bounds_span,
                });
            }
            Ok(ExtractionLimits {
                clip_bounds: bounds,
                max_chunks: Some(max_chunks),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GridExtractionPolicy, HashLifeEngine, NodeId, RelativeBounds, RequiredExt};
    use crate::hashlife::{EngineAllocationFailure, EngineIdCapacity};

    #[test]
    fn bounded_extraction_reserves_for_the_clip_of_a_huge_shared_root() {
        let mut engine = HashLifeEngine::default();
        let mut root = engine.live_leaf;
        for _ in 0..32 {
            root = engine.join(root, root, root, root);
        }
        assert_eq!(engine.node_columns.population(root), 1_u128 << 64);
        let origin = -(1_i64 << 31);
        let grid = engine
            .node_to_grid(
                root,
                origin,
                origin,
                GridExtractionPolicy::BoundedRegion {
                    min_x: -9,
                    min_y: -1,
                    max_x: -7,
                    max_y: 1,
                },
            )
            .or_invariant("the clip fits in four chunks");
        assert_eq!(grid.population(), 9);
        assert_eq!(grid.chunk_count(), 4);
        assert_eq!(grid.bounds(), Some((-9, -1, -7, 1)));
    }

    #[test]
    fn failed_empty_chain_never_caches_a_leaf_sentinel_as_a_higher_level_node() {
        let mut engine = HashLifeEngine::default();
        engine.id_capacity.node_count = engine.node_count() + 2;
        engine.begin_allocation_transaction(u128::MAX);
        engine.empty(4);
        assert_eq!(
            engine.take_allocation_failure(),
            Some(EngineAllocationFailure::NodeIdExhausted)
        );
        assert_eq!(
            engine.empty_by_level.len(),
            3,
            "failed levels must not be published"
        );
        for (level, node) in engine.empty_by_level.iter().enumerate() {
            assert_eq!(
                engine.node_columns.level(*node) as usize,
                level,
                "failure cached a node at the wrong level"
            );
        }

        engine.id_capacity = EngineIdCapacity::FULL;
        engine.begin_allocation_transaction(u128::MAX);
        let root = engine.empty(4);
        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(
            engine.node_columns.level(root),
            4,
            "retry reused a failure sentinel"
        );
        assert_eq!(engine.node_columns.population(root), 0);
        let nodes = engine.node_count();
        assert_eq!(engine.empty(4), root);
        assert_eq!(
            engine.node_count(),
            nodes,
            "valid retry must still intern empty levels uniquely"
        );
    }

    #[test]
    fn pressured_shell_and_bounds_publication_preserve_exact_results() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let source = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let expected_shell = engine.centered_shell(source);
        assert_eq!(engine.take_allocation_failure(), None);

        engine.result_caches.shells.release_storage();
        engine.result_caches.bounds.release_storage();
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        let shell = engine.centered_shell(source);
        let bounds = engine.node_relative_bounds(source);

        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(shell, expected_shell);
        assert_eq!(
            bounds,
            Some(RelativeBounds {
                min_x: 0,
                min_y: 0,
                max_x: 0,
                max_y: 0,
            })
        );
        assert_eq!(engine.result_caches.shells.len(), 0);
        assert_eq!(engine.result_caches.bounds.len(), 0);
    }
    #[test]
    fn pressured_bounds_visit_shared_dag_linearly_without_arena_damage() {
        let mut engine = HashLifeEngine::default();
        let mut a = engine.join(
            engine.live_leaf,
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let mut b = engine.join(
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.live_leaf,
        );
        for _ in 1..18 {
            let next_a = engine.join(a, b, a, b);
            let next_b = engine.join(b, a, b, a);
            a = next_a;
            b = next_b;
        }
        assert_eq!(engine.take_allocation_failure(), None);
        engine.result_caches.bounds.release_storage();
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        let fingerprints: Vec<_> = (0..engine.node_count())
            .map(|i| {
                let node = NodeId::try_from(i).or_invariant("fixture node index");
                (
                    node,
                    engine.node_columns.fingerprint(node),
                    engine.node_columns.is_marked(i),
                )
            })
            .collect();
        engine.begin_allocation_transaction(retained);
        let mut work = 0;
        let actual = engine.node_bounds_without_cache(a, &mut work);
        assert_eq!(
            actual,
            RelativeBounds {
                min_x: 0,
                min_y: 0,
                max_x: (1 << 18) - 1,
                max_y: (1 << 18) - 1,
            }
        );
        assert!(work <= engine.node_count() * 8 + 4, "frontier work {work}");
        assert_eq!(engine.node_relative_bounds(a), Some(actual));
        assert_eq!(engine.result_caches.bounds.len(), 0);
        assert_eq!(engine.take_allocation_failure(), None);
        for (node, fingerprint, marked) in fingerprints {
            assert_eq!(engine.node_columns.fingerprint(node), fingerprint);
            assert_eq!(engine.node_columns.is_marked(node.index()), marked);
            assert!(engine.node_columns.remap(node).is_none());
        }
    }
    #[test]
    fn pressured_bounds_frontier_keeps_axis_offsets_exact() {
        let mut engine = HashLifeEngine::default();
        let live = engine.live_leaf;
        let dead = engine.dead_leaf;
        let corner_nw = engine.join(live, dead, dead, dead);
        let corner_se = engine.join(dead, dead, dead, live);
        let empty = engine.join(dead, dead, dead, dead);
        let root = engine.join(empty, corner_nw, corner_se, empty);
        assert_eq!(engine.take_allocation_failure(), None);
        let expected = engine.node_bounds(root, -5, 7);
        assert_eq!(expected, Some((-4, 7, -3, 10)));
        engine.result_caches.bounds.release_storage();
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        assert_eq!(engine.node_bounds(root, -5, 7), expected);
        assert_eq!(engine.result_caches.bounds.len(), 0);
        assert_eq!(engine.take_allocation_failure(), None);
        engine.record_retained_root(root);
        let _unused = engine.join(dead, live, live, live);
        let previous_epoch = engine.arena_epoch;
        engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
        assert!(
            engine.arena_epoch > previous_epoch,
            "fixture should compact"
        );
        let remapped_root = engine.retained_roots[0];
        engine.result_caches.bounds.release_storage();
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        assert_eq!(engine.node_bounds(remapped_root, -5, 7), expected);
        assert_eq!(engine.result_caches.bounds.len(), 0);
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
