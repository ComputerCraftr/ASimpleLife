#[cfg(test)]
use super::{BitGrid, HashLifeSession};
use super::{
    Coord, HashLifeEngine, HashLifeSnapshotError, MAX_COORD_ROOT_LEVEL, NodeId, PackedNodeKey,
    PopulationCount, RequiredExt, Write,
};

const TILE_LEVEL: u32 = 3;

impl HashLifeEngine {
    /// Align the existing root by adding whole empty quadrants only.
    fn macrocell_centered_root(
        &mut self,
        mut root: NodeId,
        origin_x: Coord,
        origin_y: Coord,
    ) -> Result<NodeId, HashLifeSnapshotError> {
        let initial_level = self.node_columns.level(root);
        let span = 1_i128 << initial_level;
        let (ox, oy) = (i128::from(origin_x), i128::from(origin_y));
        let mut target = None;
        for level in initial_level.max(TILE_LEVEL)..=MAX_COORD_ROOT_LEVEL {
            let half = 1_i128 << (level - 1);
            let (left, top) = (-half, 1 - half);
            let (dx, dy) = (ox - left, oy - top);
            if dx >= 0
                && dy >= 0
                && dx + span <= half * 2
                && dy + span <= half * 2
                && dx % span == 0
                && dy % span == 0
            {
                target = Some((level, dx, dy));
                break;
            }
        }
        let (target_level, dx, dy) = target.ok_or_else(|| HashLifeSnapshotError::new(
            "Macrocell cannot represent this root origin using whole-quadrant padding; save a native snapshot or XRLE instead"
        ))?;
        for level in initial_level..target_level {
            if self.poll_advance_cancellation() {
                return Err(HashLifeSnapshotError::new("Macrocell export cancelled"));
            }
            let empty = self.empty(level);
            if self.allocation_failed() {
                return Err(HashLifeSnapshotError::allocation(0));
            }
            let slot =
                usize::from(((dx >> level) & 1) != 0) + 2 * usize::from(((dy >> level) & 1) != 0);
            let mut children = [empty; 4];
            children[slot] = root;
            root = self.join(children[0], children[1], children[2], children[3]);
            if self.allocation_failed() {
                return Err(HashLifeSnapshotError::allocation(0));
            }
        }
        Ok(root)
    }

    pub(in crate::hashlife) fn write_macrocell(
        &mut self,
        root: NodeId,
        origin_x: Coord,
        origin_y: Coord,
        generation: u64,
        writer: &mut dyn Write,
    ) -> Result<(), HashLifeSnapshotError> {
        self.with_transient_allocation_scope(|engine| {
            engine.write_macrocell_inner(root, origin_x, origin_y, generation, writer)
        })
    }

    fn write_macrocell_inner(
        &mut self,
        root: NodeId,
        origin_x: Coord,
        origin_y: Coord,
        generation: u64,
        writer: &mut dyn Write,
    ) -> Result<(), HashLifeSnapshotError> {
        let empty = matches!(
            self.node_columns.population_stat(root).count(),
            PopulationCount::Exact(0)
        );
        let root = if empty {
            root
        } else {
            self.macrocell_centered_root(root, origin_x, origin_y)?
        };
        writeln!(writer, "[M2] (ASimpleLife)\n#R B3/S23\n#G {generation}")?;
        if empty {
            writeln!(writer, ".")?;
            return Ok(());
        }
        enum Work {
            Visit(NodeId),
            Finish(PackedNodeKey),
        }
        let level =
            usize::try_from(self.node_columns.level(root)).or_invariant("validated root level");
        let mut work = self
            .try_transient_vec(level.saturating_add(1).saturating_mul(5))
            .ok_or_else(|| HashLifeSnapshotError::allocation(0))?;
        let mut done = self
            .try_transient_vec::<u32>(level.saturating_add(1).saturating_mul(4))
            .ok_or_else(|| HashLifeSnapshotError::allocation(0))?;
        let mut indices = self
            .try_transient_probe_table::<PackedNodeKey, u32>(16)
            .ok_or_else(|| HashLifeSnapshotError::allocation(0))?;
        let mut next_index = 1_u32;
        if !self.try_push_transient(&mut work, Work::Visit(root)) {
            return Err(HashLifeSnapshotError::allocation(0));
        }
        while let Some(item) = work.pop() {
            if self.poll_advance_cancellation() {
                return Err(HashLifeSnapshotError::new("Macrocell export cancelled"));
            }
            match item {
                Work::Visit(node) => {
                    if matches!(
                        self.node_columns.population_stat(node).count(),
                        PopulationCount::Exact(0)
                    ) {
                        if !self.try_push_transient(&mut done, 0) {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                        continue;
                    }
                    let key = self.node_columns.packed_key(node);
                    if let Some(index) = indices.get(&key) {
                        if !self.try_push_transient(&mut done, index) {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                    } else if key.level == TILE_LEVEL {
                        for y in 0..8 {
                            for x in 0..8 {
                                writer.write_all(if self.node_cell_alive(node, 0, 0, x, y) {
                                    b"*"
                                } else {
                                    b"."
                                })?;
                            }
                            writer.write_all(b"$")?;
                        }
                        writer.write_all(b"\n")?;
                        let index = next_index;
                        next_index = next_index.checked_add(1).ok_or_else(|| {
                            HashLifeSnapshotError::new("Macrocell node count exceeds u32")
                        })?;
                        if !self.try_insert_transient_table(&mut indices, key, index)
                            || !self.try_push_transient(&mut done, index)
                        {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                    } else {
                        if key.level < TILE_LEVEL
                            || !self.try_push_transient(&mut work, Work::Finish(key))
                        {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                        for child in key.children.into_iter().rev() {
                            if !self.try_push_transient(&mut work, Work::Visit(child)) {
                                return Err(HashLifeSnapshotError::allocation(0));
                            }
                        }
                    }
                }
                Work::Finish(key) => {
                    let se = done.pop().or_invariant("Macrocell southeast child");
                    let sw = done.pop().or_invariant("Macrocell southwest child");
                    let ne = done.pop().or_invariant("Macrocell northeast child");
                    let nw = done.pop().or_invariant("Macrocell northwest child");
                    writeln!(writer, "{} {nw} {ne} {sw} {se}", key.level)?;
                    let index = next_index;
                    next_index = next_index.checked_add(1).ok_or_else(|| {
                        HashLifeSnapshotError::new("Macrocell node count exceeds u32")
                    })?;
                    if !self.try_insert_transient_table(&mut indices, key, index)
                        || !self.try_push_transient(&mut done, index)
                    {
                        return Err(HashLifeSnapshotError::allocation(0));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{BitGrid, HashLifeSession, PopulationCount, RequiredExt};

    #[test]
    fn centered_and_aligned_negative_roots_roundtrip() {
        let input = b"[M2] (Golly)\n#R B3/S23\n#G 17\n$$$......*$.......*$.....***$\n4 0 0 1 0\n";
        let mut original = HashLifeSession::new();
        original
            .load_macrocell_reader(&input[..])
            .or_invariant("load centered source");
        let mut output = Vec::new();
        assert!(
            original
                .write_macrocell(&mut output)
                .or_invariant("export centered source")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_macrocell_reader(&output[..])
            .or_invariant("reimport centered source");
        assert_eq!(restored.generation(), 17);
        for y in -10..10 {
            for x in -10..10 {
                assert_eq!(restored.sample_cell(x, y), original.sample_cell(x, y));
            }
        }
        assert_eq!(original.execution_stats().materializations, 0);
        let grid = BitGrid::from_cells(&[(-7, 2), (-6, 2), (-7, 3), (-6, 3)]);
        let mut negative = HashLifeSession::new();
        negative
            .try_load_grid_at_generation(&grid, 9)
            .or_invariant("load negative block");
        output.clear();
        assert!(
            negative
                .write_macrocell(&mut output)
                .or_invariant("export aligned negative root")
        );
        restored
            .load_macrocell_reader(&output[..])
            .or_invariant("reimport negative root");
        assert_eq!(restored.generation(), 9);
        for (x, y) in [(-7, 2), (-6, 2), (-7, 3), (-6, 3)] {
            assert_eq!(restored.sample_cell(x, y), Some(true));
        }
        assert_eq!(restored.population_count(), Some(PopulationCount::Exact(4)));
    }

    #[test]
    fn all_physical_frames_preserve_each_cell() {
        let cells = [(0_usize, 1_usize), (2, 0), (5, 3), (6, 7)];
        for frame in crate::symmetry::D4Symmetry::ALL {
            let transformed: Vec<_> = cells
                .iter()
                .map(|&(x, y)| frame.transform_coords(x, y, 7))
                .collect();
            let mut input = String::from("[M2]\n#R B3/S23\n#G 13\n");
            for y in 0..8 {
                for x in 0..8 {
                    input.push(if transformed.contains(&(x, y)) {
                        '*'
                    } else {
                        '.'
                    });
                }
                input.push('$');
            }
            input.push('\n');
            let mut session = HashLifeSession::new();
            session
                .load_macrocell_reader(input.as_bytes())
                .or_invariant("frame source");
            let mut output = Vec::new();
            assert!(
                session
                    .write_macrocell(&mut output)
                    .or_invariant("frame export")
            );
            let mut loaded = HashLifeSession::new();
            loaded
                .load_macrocell_reader(&output[..])
                .or_invariant("frame reload");
            assert_eq!(loaded.generation(), 13);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(
                        loaded.sample_cell(
                            i64::try_from(x).or_invariant("x") - 4,
                            i64::try_from(y).or_invariant("y") - 3
                        ),
                        Some(transformed.contains(&(x, y)))
                    );
                }
            }
        }
    }

    #[test]
    fn unaligned_is_rejected_and_empty_is_supported() {
        let grid = BitGrid::from_cells(&[(-3, 4), (-2, 5), (-3, 6), (-2, 6), (-1, 6)]);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .or_invariant("load unaligned glider");
        let mut output = Vec::new();
        assert!(session.write_macrocell(&mut output).is_err());
        assert!(output.is_empty());
        assert_eq!(session.sample_cell(-3, 4), Some(true));
        session
            .try_load_grid(&BitGrid::empty())
            .or_invariant("load empty");
        assert!(
            session
                .write_macrocell(&mut output)
                .or_invariant("export empty")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_macrocell_reader(&output[..])
            .or_invariant("restore empty");
        assert_eq!(restored.population_count(), Some(PopulationCount::Exact(0)));
    }

    #[test]
    fn enormous_shared_dag_is_not_expanded() {
        let mut wire = String::from("[M2]\n#R B3/S23\n#G 77\n");
        for _ in 0..8 {
            wire.push_str("********$");
        }
        wire.push('\n');
        for level in 4..=32 {
            let child = level - 3;
            wire.push_str(&format!("{level} {child} {child} {child} {child}\n"));
        }
        let mut session = HashLifeSession::new();
        session
            .load_macrocell_reader(wire.as_bytes())
            .or_invariant("shared source");
        let mut output = Vec::new();
        assert!(
            session
                .write_macrocell(&mut output)
                .or_invariant("shared export")
        );
        assert!(output.len() < 2048);
        assert_eq!(session.execution_stats().materializations, 0);
        let mut restored = HashLifeSession::new();
        restored
            .load_macrocell_reader(&output[..])
            .or_invariant("shared reload");
        assert_eq!(restored.generation(), 77);
        assert_eq!(
            restored.population_count(),
            Some(PopulationCount::Exact(1_u128 << 64))
        );
        assert_eq!(restored.sample_cell(i64::from(i32::MIN), 1), Some(true));
    }
}
