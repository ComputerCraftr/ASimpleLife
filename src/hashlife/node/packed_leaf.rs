use super::*;

impl HashLifeEngine {
    pub(super) fn packed_level_two_mask(&self, node: NodeId) -> u16 {
        #[cfg(test)]
        PACKED_ACQUISITIONS.with(|count| count.set(count.get() + 1));
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(node));
        debug_assert!(prefix.complete && prefix.bit_len == 16);
        let morton = u16::try_from(prefix.words[0] >> 48)
            .or_invariant("complete level-two Morton prefix")
            .reverse_bits();
        // In each byte, swap the two middle pairs to get row-major order.
        (morton & 0xc3c3) | ((morton & 0x0c0c) << 2) | ((morton & 0x3030) >> 2)
    }

    pub(in crate::hashlife) fn packed_level_three_word(&self, node: NodeId) -> u64 {
        #[cfg(test)]
        PACKED_ACQUISITIONS.with(|count| count.set(count.get() + 1));
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(node));
        debug_assert!(prefix.complete && prefix.bit_len == 64);
        let morton = prefix.words[0].reverse_bits();
        // Move address bits [x0,y0,x1,y1,x2,y2] to [x0,x1,x2,y0,y1,y2].
        let swap = |word: u64, shift: u32, mask: u64| {
            let moved = (word ^ (word >> shift)) & mask;
            word ^ moved ^ (moved << shift)
        };
        let columns = swap(morton, 2, 0x0c0c_0c0c_0c0c_0c0c);
        let columns = swap(columns, 8, 0x0000_ff00_0000_ff00);
        swap(columns, 4, 0x00f0_00f0_00f0_00f0)
    }

    pub(super) fn intern_level_one_mask(&mut self, bits: u8) -> NodeId {
        debug_assert!(bits < 16);
        let leaves = [self.dead_leaf, self.live_leaf];
        let children = [0, 1, 2, 3].map(|shift| leaves[usize::from((bits >> shift) & 1)]);
        self.intern_parent(PackedNodeKey::new(1, children))
    }
}

#[cfg(test)]
thread_local! {
    static PACKED_ACQUISITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REJECT_COORDINATE_UNPACKING: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
}

#[cfg(test)]
pub(super) fn assert_coordinate_unpacking_allowed() {
    REJECT_COORDINATE_UNPACKING.with(|reject| {
        assert!(
            !reject.get(),
            "base tiles must use the complete packed shape"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::session::HashLifeSession;

    fn center_tick(bits: u16) -> u8 {
        (0..4).fold(0, |result, cell| {
            let corner = cell % 2 + 4 * (cell / 2);
            let neighbors: u16 = [0, 1, 2, 4, 6, 8, 9, 10]
                .map(|port| (bits >> (corner + port)) & 1)
                .into_iter()
                .sum();
            let alive = (bits >> (corner + 5)) & 1 != 0;
            result | (u8::from(neighbors == 3 || (alive && neighbors == 2)) << cell)
        })
    }

    #[test]
    fn packed_simd_handoff_checks_all_level_two_shapes_through_the_interner() {
        const LANES: usize = crate::hashlife::SIMD_BATCH_LANES;
        let mut engine = HashLifeEngine::default();
        let nibbles: [NodeId; 16] = std::array::from_fn(|bits| {
            engine.intern_level_one_mask(u8::try_from(bits).or_invariant("one nibble"))
        });
        let empty = engine.empty(2);
        assert_eq!(engine.unpack_level_two_mask(empty), 0);
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        for first in (0..=usize::from(u16::MAX)).step_by(LANES) {
            let words = std::array::from_fn(|lane| {
                u16::try_from(first + lane).or_invariant("one complete level-two tile")
            });
            let sources = words.map(|bits| {
                let mut masks = [0; 4];
                for y in 0..4 {
                    for x in 0..4 {
                        let cell = usize::from((bits >> (4 * y + x)) & 1);
                        masks[x / 2 + 2 * (y / 2)] |= cell << (x % 2 + 2 * (y % 2));
                    }
                }
                let [nw, ne, sw, se] = masks.map(|mask| nibbles[mask]);
                engine.join(nw, ne, sw, se)
            });
            let actual = engine.base_transition_batch(sources, LANES);
            for ((source, bits), result) in sources.into_iter().zip(words).zip(actual) {
                assert_eq!(engine.level2_to_4x4_mask(source), bits);
                assert_eq!(result, nibbles[usize::from(center_tick(bits))]);
            }
        }
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
        assert_eq!(engine.take_allocation_failure(), None);
    }

    #[test]
    fn packed_level_three_inlet_matches_physical_word_order() {
        let mut engine = HashLifeEngine::default();
        let tile_node = crate::hashlife::scheduler::packed_parent::tile_node;
        let basis = (0..64).map(|bit| 1_u64 << bit);
        let dense = (0..512_u64).map(|value| value.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for word in basis.chain(dense) {
            let node = tile_node(&mut engine, word, 8);
            assert_eq!(engine.packed_level_three_word(node), word);
        }
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn packed_leaf_intern_hit_invalidates_completed_mark() {
        let mut engine = HashLifeEngine::default();
        let existing = engine.intern_level_one_mask(0b1001);
        let count = engine.node_count();
        while engine.poll_incremental_mark().is_none() {}
        assert!(!engine.node_columns.is_marked(existing.index()));
        assert_eq!(engine.intern_level_one_mask(0b1001), existing);
        assert_eq!(engine.node_count(), count);
        assert!(engine.last_collection.pending_mark.is_none());
        engine.record_retained_root(existing);
        while engine.poll_incremental_mark().is_none() {}
        assert!(engine.node_columns.is_marked(existing.index()));
    }

    #[test]
    fn packed_leaves_drive_the_public_scheduler_and_leave_guard_hits_alone() {
        let seed = BitGrid::from_cells(&[
            (-5, 2),
            (-4, 3),
            (-6, 4),
            (-5, 4),
            (-4, 4),
            (1, -1),
            (2, -1),
            (3, -1),
            (2, 0),
            (3, 1),
        ]);
        let expected = crate::life::step_grid(&seed);
        let mut session = HashLifeSession::new();
        session.future_cutover_controls(true, false, false, false, true, false);
        session
            .try_load_grid(&seed)
            .or_invariant("public source loads");
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        let before = PACKED_ACQUISITIONS.with(std::cell::Cell::get);
        session.advance_root(1).or_invariant("public advance");
        assert!(PACKED_ACQUISITIONS.with(std::cell::Cell::get) > before);
        assert_eq!(session.sample_grid(), Ok(expected));

        let mut guarded = HashLifeSession::new();
        guarded
            .load_macrocell_reader(&b"[M2]\n#R B3/S23\n$$..*$...*$....*$\n4 1 0 0 1\n"[..])
            .or_invariant("two aligned certified tiles load");
        let before = PACKED_ACQUISITIONS.with(std::cell::Cell::get);
        guarded
            .advance_root(2)
            .or_invariant("certified public advance");
        assert_eq!(PACKED_ACQUISITIONS.with(std::cell::Cell::get), before);
        let measured = guarded
            .future_measurement(
                ExecutionProfile::StructuralOnly,
                "packed-leaf-guard",
                0,
                &[],
            )
            .or_invariant("public guard receipt");
        assert!(measured.cutover_counters.h2_empty_guard_hits > 0);
        assert_eq!(measured.cutover_counters.h2_table_builds, 0);
        assert_eq!(guarded.sample_grid(), Ok(BitGrid::empty()));
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
    }
}
