//! A bounded physical source read from an authenticated parent prefix.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use crate::hashlife::{NodeId, Symmetry};

#[derive(Clone, Copy)]
pub(super) struct PeriodicSource {
    words: [u64; 2],
    frame: Symmetry,
    level: u32,
}

impl HashLifeSession {
    /// A level-four root whose lower two framed quadrants equal its upper two
    /// is completely determined by its existing 128-bit parent prefix.
    pub(super) fn periodic_source_16(
        &self,
        root: NodeId,
        origin: (Coord, Coord),
    ) -> Option<PeriodicSource> {
        if origin != (self.current_origin_x, self.current_origin_y) {
            return None;
        }
        let level = self.engine.node_columns.level(root);
        if level != 4 && level != 5 {
            return None;
        }
        let identity = self.engine.node_columns.identity_ref(root);
        let frame = identity.frame();
        let meta = self.engine.canonical_caches.shapes[identity.index()];
        let children = meta.key.children;
        if meta.prefix.bit_len != 128 {
            return None;
        }
        if level == 4 {
            if children[0] != children[2] || children[1] != children[3] {
                return None;
            }
        } else if children.iter().any(|child| *child != children[0])
            || meta.stabilizer & (1 << (Symmetry::MirrorXRotate180 as u8)) == 0
        {
            return None;
        }
        Some(PeriodicSource {
            words: meta.prefix.words,
            frame,
            level,
        })
    }
}

#[cfg(feature = "packed-leaf")]
pub(super) fn packed_source_16(session: &HashLifeSession, root: NodeId) -> [u64; 4] {
    let parent = if session.engine.node_columns.level(root) == 5 {
        session.engine.node_columns.quadrants(root)[0]
    } else {
        root
    };
    session
        .engine
        .node_columns
        .quadrants(parent)
        .map(|child| session.engine.packed_level_three_word(child))
}

#[cfg(feature = "packed-leaf")]
pub(super) fn read_packed_16(words: [u64; 4], x: u8, y: u8) -> bool {
    let x = usize::from(x);
    let y = usize::from(y);
    let quadrant = (y / 8) * 2 + x / 8;
    words[quadrant] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
}

pub(super) fn read_periodic_16(source: PeriodicSource, x: u8, y: u8) -> bool {
    let side = 1_usize << source.level;
    let (x, y) = source
        .frame
        .transform_coords(usize::from(x), usize::from(y), side - 1);
    let x = x % 16;
    let mut y = y % 16;
    if source.level == 4 {
        y %= 8;
    } else if y >= 8 {
        y = 15 - y;
    }
    let x_local = x & 7;
    let morton = (x_local & 1)
        | ((y & 1) << 1)
        | ((x_local & 2) << 1)
        | ((y & 2) << 2)
        | ((x_local & 4) << 2)
        | ((y & 4) << 3);
    source.words[x / 8] & (1_u64 << (63 - morton)) != 0
}

#[cfg(test)]
mod tests {
    use super::{HashLifeSession, read_periodic_16};
    use crate::RequiredExt;
    use crate::bitgrid::BitGrid;
    use crate::hashlife::{CostChart, CostSector};

    fn scalar_cost(board: &BitGrid, origin: (i64, i64)) -> (u16, u32, [u8; 4]) {
        let mut costs = [[[0_u16; 2]; 4]; 4];
        let ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
        for (row, columns) in costs.iter_mut().enumerate() {
            for (column, latent_costs) in columns.iter_mut().enumerate() {
                for (latent, cost) in latent_costs.iter_mut().enumerate() {
                    let mut cells = [[false; 16]; 16];
                    for (y, line) in cells.iter_mut().enumerate() {
                        for (x, cell) in line.iter_mut().enumerate() {
                            *cell = board.get(
                                origin.0 + i64::try_from(x).or_invariant("bounded x"),
                                origin.1 + i64::try_from(y).or_invariant("bounded y"),
                            );
                        }
                    }
                    let inlet = [
                        row & 1 != 0,
                        column & 1 != 0,
                        row & 2 != 0,
                        column & 2 != 0,
                        false,
                        false,
                    ];
                    for ((x, y), alive) in ports.into_iter().zip(inlet) {
                        cells[y][x] = alive;
                    }
                    cells[6][6] = latent != 0;
                    for _ in 0..4 {
                        let mut next = [[false; 16]; 16];
                        for (y, line) in next.iter_mut().enumerate() {
                            for (x, cell) in line.iter_mut().enumerate() {
                                let mut neighbors = 0;
                                for dy in -1_i32..=1 {
                                    for dx in -1_i32..=1 {
                                        let xx = i32::try_from(x).or_invariant("bounded x") + dx;
                                        let yy = i32::try_from(y).or_invariant("bounded y") + dy;
                                        if (dx != 0 || dy != 0)
                                            && (0..16).contains(&xx)
                                            && (0..16).contains(&yy)
                                            && cells[usize::try_from(yy).or_invariant("bounded y")]
                                                [usize::try_from(xx).or_invariant("bounded x")]
                                        {
                                            neighbors += 1;
                                        }
                                    }
                                }
                                *cell = neighbors == 3 || (cells[y][x] && neighbors == 2);
                            }
                        }
                        cells = next;
                    }
                    *cost = 3 * u16::from(cells[7][6]) + 5 * u16::from(cells[7][8]);
                }
            }
        }
        let mut witnesses = 0_u32;
        for (row, columns) in costs.iter().enumerate() {
            for (column, values) in columns.iter().enumerate() {
                if values[0] <= values[1] {
                    witnesses |= 1 << (2 * (row * 4 + column));
                }
                if values[1] <= values[0] {
                    witnesses |= 1 << (2 * (row * 4 + column) + 1);
                }
            }
        }
        let rows = [1_usize, 0, 2, 3];
        let columns = [1_usize, 3, 2, 0];
        let mut minima = [0_u8; 4];
        let mut global = u16::MAX;
        for (i, row) in rows.into_iter().enumerate() {
            let mut best = u16::MAX;
            for column in columns {
                let cost = costs[row][column][0].min(costs[row][column][1]);
                if cost < best {
                    best = cost;
                    minima[i] = u8::try_from(column).or_invariant("bounded column");
                }
            }
            global = global.min(best);
        }
        (global, witnesses, minima)
    }

    #[test]
    fn all_band_preserving_frames_transport_the_physical_source() -> Result<(), String> {
        use crate::hashlife::Symmetry;
        let mut state = 1_u64;
        let mut base = BitGrid::from_cells(&[(0, 0), (0, 8), (15, 7), (15, 15)]);
        for y in 0..8 {
            for x in 0..16 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state & 7 == 0 {
                    base.set(x, y, true);
                    base.set(x, y + 8, true);
                }
            }
        }
        let frames = [
            Symmetry::Identity,
            Symmetry::Rotate180,
            Symmetry::MirrorX,
            Symmetry::MirrorXRotate180,
        ];
        let mut seen = [false; 4];
        // Keep the child orbit IDs fixed across the four physical placements.
        let mut session = HashLifeSession::new();
        session.try_load_grid(&base).map_err(|e| format!("{e:?}"))?;
        let original = session.current_root.ok_or("missing root")?;
        for action in frames {
            let mut cells = Vec::new();
            for y in 0..16 {
                for x in 0..16 {
                    if base.get(
                        i64::try_from(x).or_invariant("bounded x"),
                        i64::try_from(y).or_invariant("bounded y"),
                    ) {
                        let (a, b) = action.transform_coords(x, y, 15);
                        cells.push((
                            i64::try_from(a).or_invariant("bounded x"),
                            i64::try_from(b).or_invariant("bounded y"),
                        ));
                    }
                }
            }
            let board = BitGrid::from_cells(&cells);
            let root = session.engine.transform_node(original, action);
            let origin = (session.current_origin_x, session.current_origin_y);
            let source = session
                .periodic_source_16(root, origin)
                .ok_or("frame refused")?;
            let index = frames
                .iter()
                .position(|frame| *frame == source.frame)
                .ok_or("wrong frame")?;
            seen[index] = true;
            for y in 0..16_u8 {
                for x in 0..16_u8 {
                    assert_eq!(
                        read_periodic_16(source, x, y),
                        board.get(origin.0 + i64::from(x), origin.1 + i64::from(y))
                    );
                }
            }
        }
        assert_eq!(seen, [true; 4]);
        Ok(())
    }

    #[test]
    fn quarter_turn_source_uses_owner_frame_not_its_inverse() -> Result<(), String> {
        let mut state = 11881_u64;
        let mut tile = [[false; 8]; 8];
        for row in &mut tile {
            for cell in row {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *cell = state & 3 == 0;
            }
        }
        tile[0][0] = true;
        tile[7][7] = true;
        let mut board = BitGrid::from_cells(&[]);
        for y in 0_usize..16 {
            for x in 0_usize..16 {
                if tile[y % 8][x % 8] {
                    board.set(
                        i64::try_from(x).or_invariant("bounded x"),
                        i64::try_from(y).or_invariant("bounded y"),
                        true,
                    );
                }
            }
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&board)
            .map_err(|e| format!("{e:?}"))?;
        let root = session.current_root.ok_or("missing root")?;
        let origin = (session.current_origin_x, session.current_origin_y);
        let source = session
            .periodic_source_16(root, origin)
            .ok_or("quarter-turn source refused")?;
        assert!(matches!(
            source.frame,
            crate::hashlife::Symmetry::Rotate90 | crate::hashlife::Symmetry::Rotate270
        ));
        for y in 0_u8..16 {
            for x in 0_u8..16 {
                assert_eq!(
                    read_periodic_16(source, x, y),
                    board.get(origin.0 + i64::from(x), origin.1 + i64::from(y))
                );
            }
        }
        let at = |(x, y): (i64, i64)| (origin.0 + x, origin.1 + y);
        let chart = CostChart {
            origin,
            ports: [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(at),
            marks: [(6, 7), (8, 7)].map(at),
            weights: [3, 5],
            sector: CostSector::Latent {
                rows: [1, 0, 2, 3],
                columns: [1, 3, 2, 0],
            },
        };
        #[cfg(feature = "future-memory-audit")]
        let before = session.engine.node_columns.quadrant_reads();
        let result = session.four_tick_cost(chart, 20_000).ok_or("query")?;
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(session.engine.node_columns.quadrant_reads(), before);
        let (minimum, witnesses, rows) = scalar_cost(&board, origin);
        assert_eq!(
            (result.minimum, result.witnesses, result.row_minima),
            (minimum, witnesses, Some(rows))
        );
        Ok(())
    }

    #[test]
    fn quarter_turn_tiled_parent_uses_owner_frame() -> Result<(), String> {
        let mut found = false;
        for seed in 1_u64..=256 {
            let mut state = seed;
            let mut top = [[false; 16]; 8];
            for row in &mut top {
                for cell in row {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    *cell = state & 3 == 0;
                }
            }
            top[0][0] = true;
            top[0][15] = true;
            let mut board = BitGrid::from_cells(&[]);
            for y in 0_usize..32 {
                for x in 0_usize..32 {
                    let xx = x % 16;
                    let yy = (y % 16).min(15 - y % 16);
                    if top[yy][xx] {
                        board.set(
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y"),
                            true,
                        );
                    }
                }
            }
            let mut rotated = BitGrid::from_cells(&[]);
            for y in 0_usize..32 {
                for x in 0_usize..32 {
                    if board.get(
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y"),
                    ) {
                        let (a, b) = crate::hashlife::Symmetry::Rotate90.transform_coords(x, y, 31);
                        rotated.set(
                            i64::try_from(a).or_invariant("x"),
                            i64::try_from(b).or_invariant("y"),
                            true,
                        );
                    }
                }
            }
            let board = rotated;
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&board)
                .map_err(|e| format!("{e:?}"))?;
            let root = session.current_root.ok_or("root")?;
            let origin = (session.current_origin_x, session.current_origin_y);
            let Some(source) = session.periodic_source_16(root, origin) else {
                continue;
            };
            if !matches!(
                source.frame,
                crate::hashlife::Symmetry::Rotate90 | crate::hashlife::Symmetry::Rotate270
            ) {
                continue;
            }
            assert_eq!(session.engine.node_columns.level(root), 5);
            for y in 0_u8..32 {
                for x in 0_u8..32 {
                    assert_eq!(
                        read_periodic_16(source, x, y),
                        board.get(origin.0 + i64::from(x), origin.1 + i64::from(y))
                    );
                }
            }
            found = true;
            break;
        }
        assert!(found, "no non-self-inverse tiled frame");
        Ok(())
    }

    #[test]
    fn tiled_reflected_32_parent_answers_without_opening_children() -> Result<(), String> {
        let mut state = 0x1234_u64;
        let mut octant = [[false; 8]; 8];
        for row in &mut octant {
            for value in row {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *value = state & 3 == 0;
            }
        }
        octant[0][0] = true;
        let mut cells = Vec::new();
        for y in 0_usize..32 {
            for x in 0_usize..32 {
                let a = (x % 16).min(15 - x % 16);
                let b = (y % 16).min(15 - y % 16);
                if octant[b][a] {
                    cells.push((
                        i64::try_from(x).or_invariant("bounded x"),
                        i64::try_from(y).or_invariant("bounded y"),
                    ));
                }
            }
        }
        let board = BitGrid::from_cells(&cells);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&board)
            .map_err(|e| format!("{e:?}"))?;
        let root = session.current_root.ok_or("missing root")?;
        assert_eq!(session.engine.node_columns.level(root), 5);
        let origin = (session.current_origin_x, session.current_origin_y);
        let source = session
            .periodic_source_16(root, origin)
            .ok_or("32 parent refused")?;
        for y in 0_u8..32 {
            for x in 0_u8..32 {
                assert_eq!(
                    read_periodic_16(source, x, y),
                    board.get(origin.0 + i64::from(x), origin.1 + i64::from(y))
                );
            }
        }
        for action in [
            crate::hashlife::Symmetry::Rotate90,
            crate::hashlife::Symmetry::Rotate270,
        ] {
            let transformed: Vec<_> = cells
                .iter()
                .map(|&(x, y)| {
                    let (x, y) = action.transform_coords(
                        usize::try_from(x).or_invariant("bounded x"),
                        usize::try_from(y).or_invariant("bounded y"),
                        31,
                    );
                    (
                        i64::try_from(x).or_invariant("bounded x"),
                        i64::try_from(y).or_invariant("bounded y"),
                    )
                })
                .collect();
            let rotated = BitGrid::from_cells(&transformed);
            let mut rotated_session = HashLifeSession::new();
            rotated_session
                .try_load_grid(&rotated)
                .map_err(|e| format!("{e:?}"))?;
            let rotated_root = rotated_session.current_root.ok_or("rotated root")?;
            let rotated_origin = (
                rotated_session.current_origin_x,
                rotated_session.current_origin_y,
            );
            let rotated_source = rotated_session
                .periodic_source_16(rotated_root, rotated_origin)
                .ok_or("quarter-turn refused")?;
            for y in 0_u8..32 {
                for x in 0_u8..32 {
                    assert_eq!(
                        read_periodic_16(rotated_source, x, y),
                        rotated.get(
                            rotated_origin.0 + i64::from(x),
                            rotated_origin.1 + i64::from(y)
                        )
                    );
                }
            }
        }
        let mut wrong_child = board.clone();
        wrong_child.set(3, 2, !wrong_child.get(3, 2));
        let mut bad = HashLifeSession::new();
        bad.try_load_grid(&wrong_child)
            .map_err(|e| format!("{e:?}"))?;
        assert!(
            bad.periodic_source_16(bad.current_root.ok_or("bad root")?, origin)
                .is_none()
        );
        let at = |(x, y): (i64, i64)| (origin.0 + x, origin.1 + y);
        let chart = CostChart {
            origin,
            ports: [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(at),
            marks: [(6, 7), (8, 7)].map(at),
            weights: [3, 5],
            sector: CostSector::Latent {
                rows: [1, 0, 2, 3],
                columns: [1, 3, 2, 0],
            },
        };
        #[cfg(feature = "future-memory-audit")]
        let bad_before = bad.engine.node_columns.quadrant_reads();
        let bad_query = bad
            .four_tick_cost(chart, 20_000)
            .ok_or("bad fallback refused")?;
        #[cfg(all(feature = "future-memory-audit", feature = "packed-leaf"))]
        assert_eq!(bad.engine.node_columns.quadrant_reads() - bad_before, 2);
        #[cfg(all(feature = "future-memory-audit", not(feature = "packed-leaf")))]
        assert!(bad.engine.node_columns.quadrant_reads() > bad_before);
        let (bad_minimum, bad_witnesses, bad_rows) = scalar_cost(&wrong_child, origin);
        assert_eq!(
            (bad_query.minimum, bad_query.witnesses, bad_query.row_minima),
            (bad_minimum, bad_witnesses, Some(bad_rows))
        );
        let bad_direct = bad
            .four_tick_cost_direct(chart, 20_000)
            .ok_or("bad direct refused")?;
        assert_eq!(
            (bad_query.minimum, bad_query.witnesses, bad_query.row_minima),
            (
                bad_direct.minimum,
                bad_direct.witnesses,
                bad_direct.row_minima
            )
        );
        let baseline = session
            .four_tick_cost_direct(chart, 20_000)
            .ok_or("direct refused")?;
        #[cfg(feature = "future-memory-audit")]
        let before = session.engine.node_columns.quadrant_reads();
        let actual = session
            .four_tick_cost(chart, 20_000)
            .ok_or("query refused")?;
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(session.engine.node_columns.quadrant_reads(), before);
        let (minimum, witnesses, rows) = scalar_cost(&board, origin);
        assert_eq!(
            (actual.minimum, actual.witnesses, actual.row_minima),
            (minimum, witnesses, Some(rows))
        );
        assert_eq!(
            (actual.minimum, actual.witnesses, actual.row_minima),
            (baseline.minimum, baseline.witnesses, baseline.row_minima)
        );
        Ok(())
    }

    #[test]
    fn aligned_periodic_parent_matches_real_session_and_refuses_other_sources() -> Result<(), String>
    {
        let mut selected = None;
        for seed in 1_u64..=256 {
            let mut state = seed;
            let mut cells = vec![(0, 0), (0, 8), (15, 7), (15, 15)];
            for y in 0..8 {
                for x in 0..16 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    if state & 7 == 0 {
                        cells.extend([(x, y), (x, y + 8)]);
                    }
                }
            }
            let board = BitGrid::from_cells(&cells);
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&board)
                .map_err(|e| format!("{e:?}"))?;
            let root = session.current_root.ok_or("missing root")?;
            let origin = (session.current_origin_x, session.current_origin_y);
            if let Some(words) = session.periodic_source_16(root, origin) {
                selected = Some((session, board, words, origin));
                break;
            }
        }
        let (mut session, board, words, origin) = selected.ok_or("no admitted parent")?;
        for y in 0_u8..16 {
            for x in 0_u8..16 {
                assert_eq!(
                    read_periodic_16(words, x, y),
                    board.get(origin.0 + i64::from(x), origin.1 + i64::from(y))
                );
            }
        }
        let at = |(x, y): (i64, i64)| (origin.0 + x, origin.1 + y);
        let chart = CostChart {
            origin,
            ports: [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(at),
            marks: [(6, 7), (8, 7)].map(at),
            weights: [3, 5],
            sector: CostSector::Latent {
                rows: [1, 0, 2, 3],
                columns: [1, 3, 2, 0],
            },
        };
        let baseline = session
            .four_tick_cost_direct(chart, 20_000)
            .ok_or("direct refused")?;
        #[cfg(feature = "future-memory-audit")]
        let before = session.engine.node_columns.quadrant_reads();
        let actual = session
            .four_tick_cost(chart, 20_000)
            .ok_or("guarded refused")?;
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(session.engine.node_columns.quadrant_reads(), before);
        let (minimum, witnesses, rows) = scalar_cost(&board, origin);
        assert_eq!(
            (actual.minimum, actual.witnesses, actual.row_minima),
            (minimum, witnesses, Some(rows))
        );
        assert_eq!(
            (actual.minimum, actual.witnesses, actual.row_minima),
            (baseline.minimum, baseline.witnesses, baseline.row_minima)
        );
        for action in crate::hashlife::Symmetry::ALL {
            let physical = |(x, y): (usize, usize)| {
                let (x, y) = action.transform_coords(x, y, 15);
                (
                    origin.0 + i64::try_from(x).or_invariant("bounded x"),
                    origin.1 + i64::try_from(y).or_invariant("bounded y"),
                )
            };
            let rotated = CostChart {
                origin,
                ports: [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(physical),
                marks: [(6, 7), (8, 7)].map(physical),
                ..chart
            };
            let exact = session
                .four_tick_cost_direct(rotated, 20_000)
                .ok_or("framed direct refused")?;
            #[cfg(feature = "future-memory-audit")]
            let before = session.engine.node_columns.quadrant_reads();
            let fast = session
                .four_tick_cost(rotated, 20_000)
                .ok_or("framed query refused")?;
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(session.engine.node_columns.quadrant_reads(), before);
            assert_eq!(
                (fast.minimum, fast.witnesses, fast.row_minima),
                (exact.minimum, exact.witnesses, exact.row_minima)
            );
        }
        let mut changed = board.clone();
        let changed_point = (origin.0 + 3, origin.1 + 11);
        changed.set(
            changed_point.0,
            changed_point.1,
            !changed.get(changed_point.0, changed_point.1),
        );
        let mut other = HashLifeSession::new();
        other
            .try_load_grid(&changed)
            .map_err(|e| format!("{e:?}"))?;
        let other_root = other.current_root.ok_or("changed root")?;
        assert!(other.periodic_source_16(other_root, origin).is_none());
        #[cfg(feature = "future-memory-audit")]
        let before_refusal = other.engine.node_columns.quadrant_reads();
        let invalid = CostChart {
            sector: CostSector::Latent {
                rows: [0, 0, 2, 3],
                columns: [0, 1, 2, 3],
            },
            ..chart
        };
        assert!(other.four_tick_cost(invalid, 20_000).is_none());
        assert!(other.four_tick_cost(chart, 1).is_none());
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(other.engine.node_columns.quadrant_reads(), before_refusal);
        #[cfg(feature = "future-memory-audit")]
        let fallback_before = other.engine.node_columns.quadrant_reads();
        let fallback = other
            .four_tick_cost(chart, 20_000)
            .ok_or("fallback refused")?;
        #[cfg(all(feature = "future-memory-audit", feature = "packed-leaf"))]
        assert_eq!(
            other.engine.node_columns.quadrant_reads() - fallback_before,
            1
        );
        let (fallback_minimum, fallback_witnesses, fallback_rows) = scalar_cost(&changed, origin);
        assert_eq!(
            (fallback.minimum, fallback.witnesses, fallback.row_minima),
            (fallback_minimum, fallback_witnesses, Some(fallback_rows))
        );
        let direct = other
            .four_tick_cost_direct(chart, 20_000)
            .ok_or("changed direct refused")?;
        assert_eq!(
            (fallback.minimum, fallback.witnesses, fallback.row_minima),
            (direct.minimum, direct.witnesses, direct.row_minima)
        );
        assert!(
            session
                .periodic_source_16(
                    session.current_root.ok_or("root")?,
                    (origin.0 + 1, origin.1)
                )
                .is_none()
        );
        Ok(())
    }
}
