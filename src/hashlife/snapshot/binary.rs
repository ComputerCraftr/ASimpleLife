use super::*;
use crate::persistence::HASHLIFE_BINARY_MAGIC;

// Binary v1 uses a newline-terminated magic, fixed little-endian metadata,
// postorder records, and a terminal root. Node references name only earlier records.

// Stable on-disk frame numbers; independent of Rust enum layout.
fn frame_byte(frame: Symmetry) -> u8 {
    match frame {
        Symmetry::Identity => 0,
        Symmetry::Rotate90 => 1,
        Symmetry::Rotate180 => 2,
        Symmetry::Rotate270 => 3,
        Symmetry::MirrorX => 4,
        Symmetry::MirrorXRotate90 => 5,
        Symmetry::MirrorXRotate180 => 6,
        Symmetry::MirrorXRotate270 => 7,
    }
}

fn frame_from_byte(value: u8) -> Result<Symmetry, HashLifeSnapshotError> {
    match value {
        0 => Ok(Symmetry::Identity),
        1 => Ok(Symmetry::Rotate90),
        2 => Ok(Symmetry::Rotate180),
        3 => Ok(Symmetry::Rotate270),
        4 => Ok(Symmetry::MirrorX),
        5 => Ok(Symmetry::MirrorXRotate90),
        6 => Ok(Symmetry::MirrorXRotate180),
        7 => Ok(Symmetry::MirrorXRotate270),
        _ => Err(HashLifeSnapshotError::new("invalid binary symmetry")),
    }
}

fn write_binary_ref(
    out: &mut dyn Write,
    child: SnapshotChildRef,
) -> Result<(), HashLifeSnapshotError> {
    let value = match child.node {
        SnapshotNodeRef::DeadLeaf => 0_u32,
        SnapshotNodeRef::LiveLeaf => 1,
        SnapshotNodeRef::Node(index) => index
            .checked_add(2)
            .ok_or_else(|| HashLifeSnapshotError::new("binary reference overflow"))?,
    };
    out.write_all(&value.to_le_bytes())?;
    out.write_all(&[frame_byte(child.symmetry)])?;
    Ok(())
}

pub(super) fn write_binary_uniform(
    out: &mut dyn Write,
    level: u32,
    alive: bool,
) -> Result<(), HashLifeSnapshotError> {
    let level =
        u8::try_from(level).map_err(|_| HashLifeSnapshotError::new("binary level overflow"))?;
    out.write_all(&[4, level, u8::from(alive)])?;
    Ok(())
}

pub(super) fn write_binary_node(
    out: &mut dyn Write,
    node: SnapshotNode,
) -> Result<(), HashLifeSnapshotError> {
    if node.level.get() == 1 {
        let mut bits = 0_u8;
        for (i, child) in node.children.iter().enumerate() {
            match child.node {
                SnapshotNodeRef::DeadLeaf => {}
                SnapshotNodeRef::LiveLeaf => bits |= 1 << i,
                SnapshotNodeRef::Node(_) => {
                    return Err(HashLifeSnapshotError::new("invalid packed leaf"));
                }
            }
        }
        out.write_all(&[1, bits])?;
    } else {
        out.write_all(&[
            2,
            u8::try_from(node.level.get())
                .map_err(|_| HashLifeSnapshotError::new("binary level overflow"))?,
        ])?;
        for child in node.children {
            write_binary_ref(out, child)?;
        }
    }
    Ok(())
}

fn read_binary_ref(reader: &mut impl Read) -> Result<SnapshotChildRef, HashLifeSnapshotError> {
    let mut bytes = [0_u8; 5];
    reader.read_exact(&mut bytes)?;
    let code = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let symmetry = frame_from_byte(bytes[4])?;
    Ok(SnapshotChildRef {
        node: match code {
            0 => SnapshotNodeRef::DeadLeaf,
            1 => SnapshotNodeRef::LiveLeaf,
            n => SnapshotNodeRef::Node(n - 2),
        },
        symmetry,
    })
}

fn read_binary_integer(reader: &mut impl Read) -> Result<[u8; 8], HashLifeSnapshotError> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn write_binary_snapshot(
        &mut self,
        root: NodeId,
        origin_x: Coord,
        origin_y: Coord,
        generation: u64,
        writer: &mut dyn Write,
    ) -> Result<(), HashLifeSnapshotError> {
        writeln!(writer, "{HASHLIFE_BINARY_MAGIC}")?;
        writer.write_all(b"B3/S23\0")?;
        writer.write_all(&generation.to_le_bytes())?;
        writer.write_all(&origin_x.to_le_bytes())?;
        writer.write_all(&origin_y.to_le_bytes())?;
        let capacity = 16;
        let mut indices = self
            .try_transient_probe_table(capacity)
            .ok_or_else(|| HashLifeSnapshotError::allocation(capacity as u128))?;
        let mut unused = Vec::new();
        let root_ref =
            self.snapshot_child_ref_for_node(root, &mut indices, &mut unused, Some(&mut *writer))?;
        writer.write_all(&[3])?;
        write_binary_ref(writer, root_ref)
    }

    pub(in crate::hashlife) fn import_binary_snapshot(
        &mut self,
        reader: &mut impl Read,
    ) -> Result<(NodeId, Coord, Coord, u64), HashLifeSnapshotError> {
        self.with_transient_allocation_scope(|engine| engine.import_binary_snapshot_inner(reader))
    }

    fn import_binary_snapshot_inner(
        &mut self,
        reader: &mut impl Read,
    ) -> Result<(NodeId, Coord, Coord, u64), HashLifeSnapshotError> {
        let mut rule = [0_u8; 7];
        reader.read_exact(&mut rule)?;
        if &rule != b"B3/S23\0" {
            return Err(HashLifeSnapshotError::new(
                "unsupported binary snapshot rule",
            ));
        }
        let generation = u64::from_le_bytes(read_binary_integer(reader)?);
        let origin_x = i64::from_le_bytes(read_binary_integer(reader)?);
        let origin_y = i64::from_le_bytes(read_binary_integer(reader)?);
        let mut nodes: Vec<NodeId> = self
            .try_transient_vec(0)
            .ok_or_else(|| HashLifeSnapshotError::allocation(0))?;
        loop {
            let mut tag = [0_u8; 1];
            reader.read_exact(&mut tag)?;
            let children = match tag[0] {
                1 => {
                    let mut bits = [0_u8; 1];
                    reader.read_exact(&mut bits)?;
                    if bits[0] & 0xf0 != 0 {
                        return Err(HashLifeSnapshotError::new("invalid packed leaf bits"));
                    }
                    std::array::from_fn(|i| {
                        if bits[0] & (1 << i) == 0 {
                            self.dead_leaf
                        } else {
                            self.live_leaf
                        }
                    })
                }
                2 => {
                    let mut level = [0_u8; 1];
                    reader.read_exact(&mut level)?;
                    let valid = ValidatedLevel::new(u32::from(level[0]))
                        .map_err(|_| HashLifeSnapshotError::new("invalid binary node level"))?;
                    if valid.get() < 2 {
                        return Err(HashLifeSnapshotError::new("invalid binary node level"));
                    }
                    let mut children = [self.dead_leaf; 4];
                    for child in &mut children {
                        let reference = read_binary_ref(reader)?;
                        *child = self.import_snapshot_child_ref(reference, &nodes)?;
                        if self.allocation_failed() {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                        if self.node_columns.level(*child) + 1 != valid.get() {
                            return Err(HashLifeSnapshotError::new("binary child level mismatch"));
                        }
                    }
                    children
                }
                4 => {
                    let mut record = [0_u8; 2];
                    reader.read_exact(&mut record)?;
                    let level = ValidatedLevel::new(u32::from(record[0]))
                        .map_err(|_| HashLifeSnapshotError::new("invalid uniform level"))?;
                    if level.get() < 2 || record[1] > 1 {
                        return Err(HashLifeSnapshotError::new("invalid uniform record"));
                    }
                    let mut node = if record[1] == 0 {
                        self.dead_leaf
                    } else {
                        self.live_leaf
                    };
                    for _ in 0..level.get() {
                        node = self.join(node, node, node, node);
                        if self.allocation_failed() {
                            return Err(HashLifeSnapshotError::allocation(0));
                        }
                    }
                    if !self.try_push_transient(&mut nodes, node) {
                        return Err(HashLifeSnapshotError::allocation(0));
                    }
                    continue;
                }
                3 => {
                    let reference = read_binary_ref(reader)?;
                    let root = self.import_snapshot_child_ref(reference, &nodes)?;
                    if self.allocation_failed() {
                        return Err(HashLifeSnapshotError::allocation(0));
                    }
                    RootGeometry::new(self.node_columns.level(root), origin_x, origin_y)
                        .map_err(|_| HashLifeSnapshotError::new("invalid binary root geometry"))?;
                    let mut extra = [0_u8; 1];
                    if reader.read(&mut extra)? != 0 {
                        return Err(HashLifeSnapshotError::new("trailing binary snapshot data"));
                    }
                    return Ok((root, origin_x, origin_y, generation));
                }
                _ => return Err(HashLifeSnapshotError::new("unknown binary snapshot record")),
            };
            let node = self.join(children[0], children[1], children[2], children[3]);
            if !self.try_push_transient(&mut nodes, node) {
                return Err(HashLifeSnapshotError::allocation(0));
            }
        }
    }
}

#[cfg(test)]
mod binary_tests {
    use super::*;

    #[test]
    fn binary_export_uses_only_existing_dag_nodes_under_a_tight_budget() {
        let grid = crate::generators::random_soup(128, 128, 37, 0x9c31_b927_a894_b3b1);
        let mut source = HashLifeSession::new();
        source
            .try_load_grid_at_generation(&grid, 37)
            .or_invariant("source loads");
        let retained = source.allocated_bytes();
        let nodes = source.execution_stats().nodes;
        let hard = retained + 96 * 1024;
        source.set_limits(HashLifeLimits {
            soft_memory_bytes: hard,
            hard_memory_bytes: hard,
        });

        let mut bytes = Vec::new();
        assert!(
            source
                .write_binary_snapshot(&mut bytes)
                .or_invariant("bounded binary export")
        );
        assert_eq!(source.execution_stats().nodes, nodes);
        assert_eq!(source.allocated_bytes(), retained);

        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(Cursor::new(bytes))
            .or_invariant("snapshot loads");
        assert_eq!(restored.generation(), 37);
        assert_eq!(restored.sample_grid(), Ok(grid));
    }

    #[test]
    fn older_binary_frame_references_keep_their_physical_meaning() {
        let mut bytes = b"# hashlife-binary v1\nB3/S23\0".to_vec();
        bytes.extend_from_slice(&19_u64.to_le_bytes());
        bytes.extend_from_slice(&(-11_i64).to_le_bytes());
        bytes.extend_from_slice(&(-9_i64).to_le_bytes());
        // A reference to the stored Rotate90 frame places the NW bit at SW.
        bytes.extend_from_slice(&[1, 1, 3, 2, 0, 0, 0, 1]);
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(Cursor::new(bytes))
            .or_invariant("framed binary snapshot loads");
        assert_eq!(restored.generation(), 19);
        assert_eq!(
            restored.sample_grid(),
            Ok(BitGrid::from_cells(&[(-11, -8)]))
        );
    }

    #[test]
    fn enormous_uniform_dag_stays_compressed() {
        let mut source = HashLifeEngine::default();
        source.begin_allocation_transaction(
            super::super::super::session_types::DEFAULT_HARD_MEMORY_BYTES,
        );
        let mut root = source.intern_leaf(true);
        for _ in 0..32 {
            root = source.join(root, root, root, root);
        }
        let mut bytes = Vec::new();
        source
            .write_binary_snapshot(root, 0, 0, 77, &mut bytes)
            .or_invariant("export compressed DAG");
        assert!(bytes.len() < 64, "binary size {}", bytes.len());
        let mut loaded = HashLifeSession::new();
        loaded
            .load_binary_snapshot_reader(Cursor::new(bytes))
            .or_invariant("load compressed DAG");
        assert_eq!(loaded.generation(), 77);
        assert_eq!(loaded.sample_cell(0, 0), Some(true));
        assert_eq!(loaded.sample_cell(4_000_000_000, 4_000_000_000), Some(true));
        assert_eq!(loaded.sample_cell(4_294_967_296, 0), Some(false));
    }

    #[test]
    fn binary_dag_roundtrip_and_reject_invalid_without_publication() {
        let cells = [
            (-1_000_000, -2),
            (1_000_000, 4),
            (-4, -3),
            (-3, -3),
            (-4, -2),
            (-3, -2),
        ];
        let grid = BitGrid::from_cells(&cells);
        let mut source = HashLifeSession::new();
        source
            .try_load_grid_at_generation(&grid, 37)
            .or_invariant("fixture grid");
        let mut bytes = Vec::new();
        assert!(
            source
                .write_binary_snapshot(&mut bytes)
                .or_invariant("binary export")
        );
        assert!(bytes.starts_with(b"# hashlife-binary v1\nB3/S23\0"));
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(Cursor::new(&bytes))
            .or_invariant("binary import");
        assert_eq!(restored.generation(), 37);
        for (x, y) in cells {
            assert_eq!(restored.sample_cell(x, y), Some(true));
        }
        assert_eq!(restored.sample_cell(0, 0), Some(false));
        let mut invalid = bytes.clone();
        invalid.pop();
        assert!(
            restored
                .load_binary_snapshot_reader(Cursor::new(invalid))
                .is_err()
        );
        assert_eq!(restored.generation(), 37);
        assert_eq!(restored.sample_cell(-1_000_000, -2), Some(true));
        let mut bad_root = bytes.clone();
        let root = bad_root.len() - 5;
        bad_root[root..root + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            restored
                .load_binary_snapshot_reader(Cursor::new(bad_root))
                .is_err()
        );
        let mut bad_rule = bytes.clone();
        bad_rule[21] = b'X';
        assert!(
            restored
                .load_binary_snapshot_reader(Cursor::new(bad_rule))
                .is_err()
        );
        let mut trailing = bytes.clone();
        trailing.push(9);
        assert!(
            restored
                .load_binary_snapshot_reader(Cursor::new(trailing))
                .is_err()
        );
        let mut version = bytes;
        version[19] = b'2';
        assert!(
            restored
                .load_binary_snapshot_reader(Cursor::new(version))
                .is_err()
        );
        assert_eq!(restored.sample_cell(-1_000_000, -2), Some(true));
    }
}

#[cfg(test)]
#[path = "binary_benchmark.rs"]
mod binary_benchmark;
