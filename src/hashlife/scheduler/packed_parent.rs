//! Guarded exact parent joins. No exterior is needed for the admitted crops.
use crate::hashlife::{HashLifeEngine, NodeId};

mod closed_action;
#[cfg(test)]
mod combined_constraint_tests;
#[cfg(any(test, feature = "experimental-future"))]
mod constraint_separator;
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) mod deep_constraint;
#[cfg(feature = "packed-eight-crop")]
pub(super) mod eight_crop;
pub(in crate::hashlife) mod faq_four_tick;
#[cfg(feature = "experimental-future")]
pub(in crate::hashlife) mod faq_six_tick;
#[cfg(all(
    feature = "experimental-future",
    feature = "packed-leaf",
    feature = "authoritative-d4",
    not(feature = "pressure-short-prefix")
))]
mod parent_extinction;

// The explicit marked-query API needs only these existing shared donors.
// The experimental parent is used unchanged when that feature is enabled.
#[cfg(not(any(test, feature = "experimental-future")))]
pub(in crate::hashlife) mod deep_constraint {
    pub(in crate::hashlife) mod faq_ai;
    pub(in crate::hashlife) mod monge;
    pub(in crate::hashlife) mod monge_four_tick;
}
#[cfg(test)]
mod independent_port_tests;
#[cfg(feature = "parent-miss-kernel")]
mod parent_miss;
#[cfg(any(test, feature = "experimental-future"))]
mod port_transport;
mod separator;
#[cfg(any(test, feature = "experimental-future", feature = "spatial-jump"))]
mod separator_candidate;
#[cfg(test)]
mod separator_dispatch_tests;
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) mod through_glider;
#[cfg(feature = "through-first-hit-masks")]
pub(in crate::hashlife) mod through_mask;
#[cfg(test)]
mod validation;

/// NW, NE, SW, SE row-major 4x4 words to a row-major centered 4x4 successor.
fn packed_parent_tile(children: [u16; 4]) -> u64 {
    let mut tile = 0_u64;
    for y in 0..4 {
        let shift = y * 4;
        tile |= u64::from((children[0] >> shift) & 15) << (y * 8);
        tile |= u64::from((children[1] >> shift) & 15) << (y * 8 + 4);
        tile |= u64::from((children[2] >> shift) & 15) << ((y + 4) * 8);
        tile |= u64::from((children[3] >> shift) & 15) << ((y + 4) * 8 + 4);
    }
    tile
}

/// The outer state and saturated local counts need exterior contributions
/// before they can determine the terminal boundary.
pub(super) fn packed_parent_h1_observation(
    children: [u16; 4],
) -> crate::hashlife::kernels::H1Signature {
    crate::hashlife::kernels::scalar_h1(packed_parent_tile(children))
}

pub(super) fn packed_parent_h1(children: [u16; 4]) -> u16 {
    let interior = packed_parent_h1_observation(children).interior;
    let mut crop = 0_u16;
    for y in 0..4 {
        let nibble = ((interior >> ((y + 2) * 8 + 2)) & 15) as u16;
        crop |= nibble << (y * 4);
    }
    crop
}

/// Materialize already-packed row-major tiles in input order. A complete
/// pair uses the selected native kernel; a singleton uses the scalar tail.
#[cfg(feature = "authoritative-d4")]
pub(in crate::hashlife) fn tile_nodes_8x8(
    engine: &mut HashLifeEngine,
    input: &[u64],
    output: &mut [NodeId],
) {
    assert!(output.len() >= input.len());
    // This is local to one acquisition call. Nodes belong to the existing
    // physical interner and the table is discarded on any epoch change.
    let mut low_nodes = [None; 16];
    let mut epoch = engine.arena_epoch;
    let mut first_valid = 0;
    for (pair, words) in input.chunks(2).enumerate() {
        let mut morton = [0_u64; 2];
        let mut minimum = [crate::hashlife::kernels::d4_tile::TileMinimum::default(); 2];
        for (i, word) in words.iter().enumerate() {
            morton[i] = crate::hashlife::kernels::d4_tile::row_major_to_morton(*word);
        }
        crate::hashlife::kernels::KernelSet::selected()
            .normalize_d4_tiles(&morton[..words.len()], &mut minimum[..words.len()]);
        for i in 0..words.len() {
            let lane = pair * 2 + i;
            if engine.arena_epoch != epoch {
                low_nodes = [None; 16];
                first_valid = lane;
                epoch = engine.arena_epoch;
            }
            // Only identical physical words may share handles. Equal minima
            // alone would lose the relative frame at a seam.
            let start = first_valid.max(lane.saturating_sub(8));
            if let Some(previous) = input[start..lane].iter().position(|&w| w == words[i]) {
                output[lane] = output[start + previous];
                continue;
            }
            output[lane] = intern_morton_tile(engine, morton[i], minimum[i], &mut low_nodes);
            if engine.allocation_failed() {
                return;
            }
        }
    }
}

/// Morton order groups each 4×4 quadrant into four consecutive 2×2
/// nibbles. Reverse once so the first quadrant and its NW cell are low.
#[cfg(feature = "authoritative-d4")]
fn intern_morton_tile(
    engine: &mut HashLifeEngine,
    morton: u64,
    minimum: crate::hashlife::kernels::d4_tile::TileMinimum,
    low_nodes: &mut [Option<NodeId>; 16],
) -> NodeId {
    let mut digits = morton.reverse_bits();
    let mut children = [engine.dead_leaf; 4];
    for quadrant in &mut children {
        let mut pieces = [engine.dead_leaf; 4];
        for piece in &mut pieces {
            let bits = digits.to_le_bytes()[0] & 15;
            digits >>= 4;
            let slot = &mut low_nodes[usize::from(bits)];
            *piece = if let Some(id) = *slot {
                #[cfg(any(test, feature = "future-memory-audit"))]
                {
                    engine.stats.scheduler.frames.packed_nibble_reuses += 1;
                }
                id
            } else {
                let id = engine.intern_level_one_mask(bits);
                if engine.allocation_failed() {
                    return engine.dead_leaf;
                }
                *slot = Some(id);
                id
            };
        }
        let [nw, ne, sw, se] = pieces;
        *quadrant = engine.join(nw, ne, sw, se);
        if engine.allocation_failed() {
            return engine.dead_leaf;
        }
    }
    engine.join_packed_tile8(children, morton, minimum)
}

pub(in crate::hashlife) fn tile_node(
    engine: &mut HashLifeEngine,
    bits: u64,
    width: usize,
) -> NodeId {
    #[cfg(feature = "authoritative-d4")]
    if width == 8 {
        let mut output = [engine.dead_leaf];
        tile_nodes_8x8(engine, &[bits], &mut output);
        return output[0];
    }
    tile_node_impl(engine, bits, width)
}

fn tile_node_impl(engine: &mut HashLifeEngine, bits: u64, width: usize) -> NodeId {
    let mut rows = [engine.dead_leaf; 64];
    for (index, node) in rows[..width * width].iter_mut().enumerate() {
        if bits & (1 << index) != 0 {
            *node = engine.live_leaf;
        }
    }
    let mut side = width;
    while side > 1 {
        let next = side / 2;
        for y in 0..next {
            for x in 0..next {
                let offset = 2 * y * side + 2 * x;
                let children = [
                    rows[offset],
                    rows[offset + 1],
                    rows[offset + side],
                    rows[offset + side + 1],
                ];
                let value = engine.join(children[0], children[1], children[2], children[3]);
                rows[y * next + x] = value;
            }
        }
        side = next;
    }
    rows[0]
}

impl HashLifeEngine {
    /// An early level-five probe. Ordinary miss canonicalization may open the
    /// packed source. An empty crop has a known representation in every frame.
    #[cfg(all(
        feature = "experimental-future",
        feature = "packed-leaf",
        feature = "authoritative-d4",
        not(feature = "pressure-short-prefix")
    ))]
    pub(in crate::hashlife::scheduler) fn try_level_five_answer(
        &mut self,
        node: NodeId,
    ) -> Option<NodeId> {
        use crate::hashlife::{
            CanonicalJumpKey, PackedNodeKey, PackedSymmetryKey, ProbeKey, Symmetry,
        };
        let options = &self.future_state.experimental;
        if !options.constraint_separator.miter_parent
            || !options.exact_separator_join
            || self.node_columns.level(node) != 5
            || !self.should_symmetry_canonicalize_jump_node(node)
            || self.poll_advance_cancellation()
        {
            return None;
        }
        if let Some(hit) = self.try_owned_exact_jump_hit((node, 0)) {
            return hit;
        }
        let result = self.try_parent_extinction(node)?;
        let empty = *self.empty_by_level.get(3)?;
        let owner = self.node_columns.identity_ref(node);
        let key = CanonicalJumpKey {
            structural: self.canonical_caches.shapes[owner.index()].key,
            step_exp: 0,
            symmetry_admitted: true,
        };
        self.record_and_publish_jump_entry(
            key,
            key.fingerprint(),
            PackedSymmetryKey {
                packed: PackedNodeKey::new(4, [empty; 4]),
                symmetry: Symmetry::Identity,
            },
        );
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        self.stats.scheduler.packed_parent_cold_joins += 1;
        Some(result)
    }

    pub(in crate::hashlife::scheduler) fn dispatch_packed_parent_h1(
        &mut self,
        node: NodeId,
        step_exp: u32,
    ) -> Option<NodeId> {
        #[cfg(test)]
        super::discovery::packed::PACKED_PARENT_ATTEMPTS.with(|count| count.set(count.get() + 1));
        self.try_packed_parent_h1(node, step_exp)
    }

    fn try_packed_parent_h1(&mut self, node: NodeId, step_exp: u32) -> Option<NodeId> {
        #[cfg(not(any(test, feature = "experimental-future")))]
        let (ordered, packed) = super::DEFAULT_EXACT_JOINS;
        #[cfg(any(test, feature = "experimental-future"))]
        let (ordered, packed) = (
            self.future_state.experimental.exact_separator_join,
            self.future_state.experimental.exact_parent_join_h1,
        );
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.constraint_separator.enabled
            && step_exp == 1
            && self.node_columns.level(node) == 4
            && let Some(result) = self.try_constraint_separator_parent(node)
        {
            return Some(result);
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.constraint_separator.enabled
            && step_exp == 2
            && self.node_columns.level(node) == 5
            && let Some(result) = self.try_deep_constraint_parent(node)
        {
            return Some(result);
        }
        if step_exp == 2
            && self.node_columns.level(node) == 4
            && (1..=16).contains(&self.node_columns.population(node))
            && let Some(result) = self.try_closed_parent_action(node)
        {
            return Some(result);
        }
        #[cfg(all(
            feature = "experimental-future",
            feature = "packed-leaf",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        ))]
        if ordered
            && step_exp == 0
            && self.node_columns.level(node) == 4
            && self
                .future_state
                .experimental
                .constraint_separator
                .miter_parent
        {
            if let Some(result) = self.try_parent_extinction(node) {
                return Some(result);
            }
            if self.allocation_failed() {
                return Some(self.dead_leaf);
            }
        }
        if ordered && step_exp <= 1 && self.node_columns.level(node) == 4 {
            return self.try_exact_separator_parent(node, if step_exp == 0 { 1 } else { 2 });
        }
        if !packed || self.node_columns.level(node) != 3 || step_exp != 0 {
            return None;
        }
        let children = self.node_columns.quadrants(node);
        let inputs = children.map(|child| self.level2_to_4x4_mask(child));
        #[cfg(feature = "parent-miss-kernel")]
        let crop = if cfg!(feature = "packed-leaf") {
            self.stats.scheduler.packed_parent_word_kernel_lanes += 1;
            parent_miss::step(packed_parent_tile(inputs))
        } else {
            packed_parent_h1(inputs)
        };
        #[cfg(not(feature = "parent-miss-kernel"))]
        let crop = packed_parent_h1(inputs);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let leaves = [self.dead_leaf, self.live_leaf];
        let mut quadrants = [self.dead_leaf; 4];
        for (q, out) in quadrants.iter_mut().enumerate() {
            let x = (q % 2) * 2;
            let y = (q / 2) * 2;
            let at =
                |dx: usize, dy: usize| leaves[usize::from((crop >> ((y + dy) * 4 + x + dx)) & 1)];
            *out = self.join(at(0, 0), at(1, 0), at(0, 1), at(1, 1));
            if self.allocation_failed() {
                return Some(self.dead_leaf);
            }
        }
        let result = self.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3]);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        Some(result)
    }

    // The existing SAT, alias and exact dispatchers have already declined.
    // Two full joined steps leave two more ticks before the center halo ends.
    pub(in crate::hashlife::scheduler) fn spatial_four_tick(
        &mut self,
        node: NodeId,
        exponent: u32,
        root_level: usize,
    ) -> Option<NodeId> {
        #[cfg(feature = "spatial-jump")]
        if root_level >= 16 && exponent == 2 && self.node_columns.level(node) == 4 {
            return self.try_exact_separator_parent(node, 4);
        }
        #[cfg(feature = "packed-eight-crop")]
        if root_level >= 16 && exponent == 3 && self.node_columns.level(node) == 5 {
            return Some(self.packed_eight_crop(node));
        }
        let _ = (node, exponent, root_level);
        None
    }

    fn packed_parent_words(&self, node: NodeId) -> [u64; 4] {
        #[cfg(test)]
        assert!(
            !faq_four_tick::POISON_FAQ_PACKED.with(|poison| poison.get()),
            "marked seam opened a packed source"
        );
        self.node_columns.quadrants(node).map(|child| {
            #[cfg(feature = "packed-leaf")]
            let word = self.packed_level_three_word(child);
            #[cfg(not(feature = "packed-leaf"))]
            let word = packed_parent_tile(
                self.node_columns
                    .quadrants(child)
                    .map(|grandchild| self.level2_to_4x4_mask(grandchild)),
            );
            word
        })
    }

    /// A bounded marked response, distinct from a complete successor crop.
    /// The exact owner remains borrowed for all six physical source reads.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_faq_marked_seam(
        &mut self,
        node: NodeId,
        demand: deep_constraint::faq_ai::Demand,
    ) -> Option<deep_constraint::faq_ai::Readout> {
        let options = &self.future_state.experimental.constraint_separator;
        if !options.enabled
            || options.read_limit < 6
            || self.node_columns.level(node) != 4
            || self.poll_advance_cancellation()
        {
            return None;
        }
        let epoch = self.arena_epoch;
        let result = deep_constraint::faq_ai::bind(demand, |x, y| {
            self.node_cell_alive(node, 0, 0, i64::from(x), i64::from(y))
        })?;
        if self.arena_epoch != epoch || self.poll_advance_cancellation() {
            return None;
        }
        Some(result)
    }

    fn try_closed_parent_action(&mut self, node: NodeId) -> Option<NodeId> {
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        self.stats.scheduler.closed_action_guards += 1;
        let scalar = crate::hashlife::kernels::KernelSet::selected().is_scalar();
        let crop = closed_action::centered_crop(self.packed_parent_words(node), 4, scalar)?;
        self.stats.scheduler.closed_action_hits += 1;
        let result = tile_node(self, crop, 8);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        Some(result)
    }

    #[cfg(any(test, feature = "experimental-future", feature = "packed-eight-crop"))]
    fn packed_level_five_words(&self, node: NodeId) -> [u64; 16] {
        let mut words = [0_u64; 16];
        for (quadrant, child) in self.node_columns.quadrants(node).into_iter().enumerate() {
            for (local, word) in self.packed_parent_words(child).into_iter().enumerate() {
                let x = (quadrant % 2) * 2 + local % 2;
                let y = (quadrant / 2) * 2 + local / 2;
                words[y * 4 + x] = word;
            }
        }
        words
    }

    /// Explicit bounded observation demand, acquired from this engine's
    /// exact source before opening any successor dependency or factor graph.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_through_first_hit(
        &mut self,
        node: NodeId,
        demand: through_glider::Demand,
    ) -> Option<(through_glider::FirstHit, bool)> {
        let options = &self.future_state.experimental.constraint_separator;
        if !options.enabled
            || !options.through_sector
            || options.read_limit < deep_constraint::VALUE_READ_BOUND
            || self.node_columns.level(node) != 5
        {
            return None;
        }
        if self.poll_advance_cancellation() {
            return None;
        }
        // Reject unsupported physical maps and invalid priors before opening
        // the source words.
        if through_glider::physical::admit_seam(demand.physical_seam).is_none()
            || demand.prior == 0
            || demand.prior >= demand.modulus
        {
            return None;
        }
        let epoch = self.arena_epoch;
        let words = self.packed_level_five_words(node);
        let result = if demand.physical_seam == [0, 1, 2, 3] {
            #[cfg(feature = "through-first-hit-masks")]
            {
                through_mask::first_hit_or_fallback(words, demand)?
            }
            #[cfg(not(feature = "through-first-hit-masks"))]
            {
                (through_glider::first_hit(words, demand)?, false)
            }
        } else {
            (through_glider::physical::first_hit(words, demand)?, false)
        };
        if self.arena_epoch != epoch || self.poll_advance_cancellation() {
            return None;
        }
        Some(result)
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_through_eight_parent(&mut self, node: NodeId) -> Option<NodeId> {
        let options = &self.future_state.experimental.constraint_separator;
        if !options.enabled
            || !options.through_sector
            || options.read_limit < deep_constraint::VALUE_READ_BOUND
            || self.node_columns.level(node) != 5
        {
            return None;
        }
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let epoch = self.arena_epoch;
        let (crop, _) = through_glider::solve(self.packed_level_five_words(node), 8)?;
        if self.arena_epoch != epoch || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let mut children = [self.dead_leaf; 4];
        for (out, bits) in children.iter_mut().zip(crop) {
            *out = tile_node(self, bits, 8);
            if self.allocation_failed() {
                return Some(self.dead_leaf);
            }
        }
        let result = self.join(children[0], children[1], children[2], children[3]);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        #[cfg(test)]
        if let Some(target) = crate::hashlife::future::POISON_DEEP_KEY.with(|slot| slot.get())
            && self.canonical_jump_probe((node, 3)).key == target
        {
            crate::hashlife::future::DEEP_TARGET_SOLVED.with(|slot| slot.set(true));
            crate::hashlife::future::DEEP_TARGET_THROUGH.with(|slot| slot.set(true));
        }
        self.stats
            .scheduler
            .constraint_separator
            .through_sector_hits += 1;
        Some(result)
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_deep_constraint_parent(
        &mut self,
        node: NodeId,
    ) -> Option<NodeId> {
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        self.stats.scheduler.constraint_separator.deep_attempts += 1;
        if self
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            < deep_constraint::VALUE_READ_BOUND
        {
            self.stats.scheduler.constraint_separator.refusals += 1;
            return None;
        }
        let words = self.packed_level_five_words(node);
        let epoch = self.arena_epoch;
        let binding = deep_constraint::SourceBinding {
            owner: node,
            epoch,
            level: self.node_columns.level(node),
            exponent: 2,
            words,
        };
        let read_limit = self
            .future_state
            .experimental
            .constraint_separator
            .read_limit;
        let through = self
            .future_state
            .experimental
            .constraint_separator
            .through_sector
            && binding.level == 5;
        let selected = if through {
            through_glider::solve(words, 4).map(|(crop, _)| {
                (
                    crop,
                    deep_constraint::Receipt {
                        through_hit: true,
                        ..deep_constraint::Receipt::default()
                    },
                )
            })
        } else {
            None
        };
        let selected = selected.or_else(|| {
            deep_constraint::solve_with_memo(
                binding,
                node,
                epoch,
                deep_constraint::GuardedPlacement::identity(),
                read_limit,
                &mut self
                    .future_state
                    .experimental
                    .constraint_separator
                    .deep_memo,
            )
        });
        let Some((crop, receipt)) = selected else {
            self.stats.scheduler.constraint_separator.refusals += 1;
            return None;
        };
        if self.arena_epoch != epoch || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let mut children = [self.dead_leaf; 4];
        for (out, bits) in children.iter_mut().zip(crop) {
            *out = tile_node(self, bits, 8);
            if self.allocation_failed() {
                return Some(self.dead_leaf);
            }
        }
        let result = self.join(children[0], children[1], children[2], children[3]);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        #[cfg(test)]
        if let Some(target) = crate::hashlife::future::POISON_DEEP_KEY.with(|slot| slot.get()) {
            let solved = self.canonical_jump_probe((node, 2)).key;
            if solved == target {
                crate::hashlife::future::DEEP_TARGET_SOLVED.with(|slot| slot.set(true));
                crate::hashlife::future::DEEP_TARGET_THROUGH
                    .with(|slot| slot.set(receipt.through_hit));
                crate::hashlife::future::DEEP_TARGET_NORMALIZED
                    .with(|slot| slot.set(receipt.normalized_pair));
            }
        }
        let stats = &mut self.stats.scheduler.constraint_separator;
        stats.deep_hits += 1;
        stats.demand_source_variables += receipt.source_variables;
        stats.demand_factors += receipt.demand_factors;
        stats.demand_max_width = stats.demand_max_width.max(receipt.max_demand_width);
        stats.demand_reads += receipt.demand_reads;
        stats.successor_factors += receipt.successor_factors;
        stats.successor_reads += receipt.successor_reads;
        stats.reused_nonempty += receipt.reused_nonempty;
        stats.transports += receipt.transports;
        stats.last_derivative = receipt.derivative;
        stats.normalized_pairs += usize::from(receipt.normalized_pair);
        stats.deep_memo_hits += usize::from(receipt.memo_hit);
        stats.deep_transposed_hits += usize::from(receipt.transposed_hit);
        stats.through_sector_hits += usize::from(receipt.through_hit);
        Some(result)
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_constraint_separator_parent(
        &mut self,
        node: NodeId,
    ) -> Option<NodeId> {
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let mut limits = constraint_separator::Limits::exact();
        limits.reads = limits.reads.min(
            self.future_state
                .experimental
                .constraint_separator
                .read_limit,
        );
        self.stats.scheduler.constraint_separator.attempts += 1;
        if limits.reads < constraint_separator::Limits::exact().reads {
            self.stats.scheduler.constraint_separator.refusals += 1;
            return None;
        }
        let words = self.packed_parent_words(node);
        let (crop, receipt) = match constraint_separator::solve(words, &[], limits) {
            Ok(solved) => solved,
            Err(_) => {
                self.stats.scheduler.constraint_separator.refusals += 1;
                return None;
            }
        };
        let stats = &mut self.stats.scheduler.constraint_separator;
        stats.variables = stats.variables.saturating_add(receipt.variables);
        stats.life_factors = stats.life_factors.saturating_add(receipt.life_factors);
        stats.seam_factors = stats.seam_factors.saturating_add(receipt.seam_factors);
        stats.propagated = stats.propagated.saturating_add(receipt.propagated);
        stats.variable_reads = stats.variable_reads.saturating_add(receipt.variable_reads);
        stats.storage_bytes = stats.storage_bytes.max(receipt.storage_bytes);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let result = tile_node(self, crop, 8);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        // Publish the physical result we just created to the existing weak
        // materialization cache. A result with a nontrivial stabilizer can
        // serve a later framed hit without opening its child rows. Refused
        // optional storage simply leaves the exact lookup fallback in place.
        #[cfg(all(feature = "authoritative-d4", feature = "compact-node-index"))]
        if self.shape_stabilizer(self.node_columns.identity_ref(result)) != 1 {
            use crate::probe_table::ProbeKey;
            let packed = self.node_columns.packed_key(result);
            let _published = self.publish_optional_cache(
                |engine| &engine.result_caches.materialized_packed,
                |engine| &mut engine.result_caches.materialized_packed,
                packed,
                packed.fingerprint(),
                result,
            );
            #[cfg(feature = "future-memory-audit")]
            if _published {
                self.stats.result_cache.symmetric_publications += 1;
            }
            if self.poll_advance_cancellation() {
                return Some(self.dead_leaf);
            }
        }
        self.stats.scheduler.constraint_separator.hits += 1;
        Some(result)
    }

    fn try_exact_separator_parent(&mut self, node: NodeId, ticks: u8) -> Option<NodeId> {
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let words = self.packed_parent_words(node);
        let stats = &mut self.stats.scheduler;
        stats.packed_separator_inputs = stats.packed_separator_inputs.saturating_add(words.len());
        #[cfg(all(
            feature = "parent-miss-kernel",
            any(test, feature = "experimental-future")
        ))]
        let use_word = ticks == 1 && !self.future_state.experimental.exact_separator_candidate;
        #[cfg(all(
            feature = "parent-miss-kernel",
            not(any(test, feature = "experimental-future"))
        ))]
        let use_word = ticks == 1;
        #[cfg(feature = "parent-miss-kernel")]
        let word_crop = if use_word {
            self.stats.scheduler.packed_parent_word_kernel_lanes += 4;
            Some(parent_miss::step_parent(words))
        } else {
            None
        };
        #[cfg(not(feature = "parent-miss-kernel"))]
        let word_crop: Option<u64> = None;
        #[cfg(feature = "spatial-jump")]
        let word_crop = if ticks == 4 {
            Some(separator_candidate::four_tick_center(words)?)
        } else {
            word_crop
        };
        let crop = if let Some(crop) = word_crop {
            crop
        } else {
            #[cfg(any(test, feature = "experimental-future"))]
            {
                if self.future_state.experimental.exact_separator_candidate {
                    separator_candidate::separator_center_16_candidate(words, ticks)?
                } else {
                    separator::separator_center_16(words, ticks)?
                }
            }
            #[cfg(not(any(test, feature = "experimental-future")))]
            {
                separator::separator_center_16(words, ticks)?
            }
        };
        let stats = &mut self.stats.scheduler;
        stats.packed_separator_ticks = stats
            .packed_separator_ticks
            .saturating_add(usize::from(ticks));
        let port_bound =
            words.len() * usize::from(ticks) * separator::SEPARATOR_PORT_PROBES_PER_TILE_BOUND;
        stats.packed_separator_port_probe_bound = stats
            .packed_separator_port_probe_bound
            .saturating_add(port_bound);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let result = tile_node(self, crop, 8);
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        Some(result)
    }
}

#[cfg(all(test, feature = "authoritative-d4"))]
mod tile_batch_tests;

#[cfg(test)]
mod tests {
    use super::{HashLifeEngine, packed_parent_h1, packed_parent_h1_observation};
    use crate::hashlife::future::runtime::tile_node;

    pub(super) fn fixture_engine(packed: bool) -> HashLifeEngine {
        let mut engine = HashLifeEngine::default();
        engine.future_state.experimental.exact_separator_join = false;
        engine.future_state.experimental.exact_parent_join_h1 = packed;
        engine.future_state.experimental.direct_canonical_probe = packed;
        engine
    }

    fn inputs(bits: u64) -> [u16; 4] {
        let mut result = [0; 4];
        for y in 0..8 {
            for x in 0..8 {
                let q = (y / 4) * 2 + x / 4;
                result[q] |= (((bits >> (y * 8 + x)) & 1) as u16) << ((y % 4) * 4 + x % 4);
            }
        }
        result
    }

    pub(super) fn reference(bits: u64) -> u16 {
        let mut result = 0;
        for y in 2..6_i32 {
            for x in 2..6_i32 {
                let mut count = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx != 0 || dy != 0 {
                            count += (bits >> ((y + dy) * 8 + x + dx)) & 1;
                        }
                    }
                }
                let alive = (bits >> (y * 8 + x)) & 1;
                if count == 3 || (count == 2 && alive != 0) {
                    result |= 1 << ((y - 2) * 4 + x - 2);
                }
            }
        }
        result
    }

    fn transform(bits: u64, rotation: usize, reflect: bool) -> u64 {
        let mut output = 0;
        for y in 0..8 {
            for x in 0..8 {
                let (mut xx, mut yy) = (if reflect { 7 - x } else { x }, y);
                for _ in 0..rotation {
                    (xx, yy) = (7 - yy, xx);
                }
                output |= ((bits >> (y * 8 + x)) & 1) << (yy * 8 + xx);
            }
        }
        output
    }

    #[test]
    fn packed_parent_matches_scalar_across_seams_and_corners() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..20000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let bits = if i < 64 { 1_u64 << i } else { seed };
            assert_eq!(
                packed_parent_h1(inputs(bits)),
                reference(bits),
                "tile {bits:016x}"
            );
        }
    }

    #[test]
    fn guard_rejects_other_contexts() {
        let mut engine = fixture_engine(false);
        let empty = engine.empty(3);
        assert!(engine.try_packed_parent_h1(empty, 0).is_none());
        engine.future_state.experimental.profile =
            crate::hashlife::future::runtime::ExecutionProfile::ComposedParentH1;
        assert!(engine.try_packed_parent_h1(empty, 0).is_none());
        engine.future_state.experimental.exact_parent_join_h1 = true;
        assert!(engine.try_packed_parent_h1(empty, 1).is_none());
        let smaller = engine.empty(2);
        assert!(engine.try_packed_parent_h1(smaller, 0).is_none());
        assert!(engine.try_packed_parent_h1(empty, 0).is_some());
        assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 0);
    }

    #[test]
    fn emitted_boundary_requires_exterior_but_center_does_not() {
        let children = [0; 4];
        let signature = packed_parent_h1_observation(children);
        let mut outside = [false; 100];
        for y in 3..=5 {
            outside[y * 10] = true;
        }
        let mut boundary = 0_u64;
        for y in 0..8 {
            for x in 0..8 {
                if x != 0 && x != 7 && y != 0 && y != 7 {
                    continue;
                }
                let bit = 1_u64 << (y * 8 + x);
                let local = usize::from(signature.counts[0] & bit != 0)
                    + 2 * usize::from(signature.counts[1] & bit != 0)
                    + 4 * usize::from(signature.counts[2] & bit != 0);
                let mut count = local;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let (xx, yy) = (x + dx, y + dy);
                        if (xx == 0 || xx == 9 || yy == 0 || yy == 9) && outside[yy * 10 + xx] {
                            count += 1;
                        }
                    }
                }
                if count == 3 || (count == 2 && signature.outer & bit != 0) {
                    boundary |= bit;
                }
            }
        }
        assert_ne!(boundary, 0);
        assert_eq!(boundary & (1 << (3 * 8)), 1 << (3 * 8));
        assert_eq!(packed_parent_h1(children), 0);
        assert_eq!(signature.interior, 0);
    }

    #[test]
    fn cold_publication_and_warm_reuse_match_ordinary_all_frames() {
        for reflect in [false, true] {
            for rotation in 0..4 {
                let bits = transform(0xa51b_738e_49c2_3f80, rotation, reflect);
                let mut engine = fixture_engine(true);
                let root = tile_node(&mut engine, bits, 8);
                let expected = tile_node(&mut engine, u64::from(reference(bits)), 4);
                let actual = engine.advance_one_generation_centered(root);
                assert_eq!(actual, expected);
                assert!(!engine.allocation_failed());
                assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 1);
                assert_eq!(engine.advance_one_generation_centered(root), expected);
                assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 1);
            }
        }
    }
}
