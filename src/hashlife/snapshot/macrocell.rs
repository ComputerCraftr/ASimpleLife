use super::{
    BufRead, BufReader, Coord, HashLifeEngine, HashLifeSnapshotError, NodeId, Read,
    SNAPSHOT_PARSE_SCRATCH_BYTES, ValidatedLevel, read_bounded_line,
};
#[cfg(test)]
use super::{HashLifeLimits, HashLifeSession, PopulationCount, RequiredExt};

const TILE_LEVEL: u32 = 3;

impl HashLifeEngine {
    pub(in crate::hashlife) fn import_macrocell(
        &mut self,
        reader: impl Read,
    ) -> Result<(NodeId, Coord, Coord, u64), HashLifeSnapshotError> {
        self.with_transient_allocation_scope(|engine| engine.read_macrocell(BufReader::new(reader)))
    }

    fn read_macrocell(
        &mut self,
        mut reader: impl BufRead,
    ) -> Result<(NodeId, Coord, Coord, u64), HashLifeSnapshotError> {
        if !self.reserve_transient_bytes(SNAPSHOT_PARSE_SCRATCH_BYTES) {
            return Err(HashLifeSnapshotError::allocation(
                SNAPSHOT_PARSE_SCRATCH_BYTES,
            ));
        }
        let mut scratch = Vec::new();
        if !read_bounded_line(&mut reader, &mut scratch)?
            .is_some_and(|line| crate::persistence::is_macrocell_header(&line))
        {
            return Err(HashLifeSnapshotError::new("unsupported Macrocell version"));
        }
        let mut nodes = self
            .try_transient_vec::<NodeId>(0)
            .ok_or_else(|| HashLifeSnapshotError::allocation(0))?;
        let mut generation = None;
        let mut rule_seen = false;
        let mut largest = 0;
        let mut unique_largest = true;
        while let Some(line) = read_bounded_line(&mut reader, &mut scratch)? {
            if self.poll_advance_cancellation() {
                return Err(HashLifeSnapshotError::new("Macrocell load cancelled"));
            }
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                if let Some(rule) = comment.strip_prefix('R') {
                    if !nodes.is_empty() || rule_seen || !matches!(rule.trim(), "B3/S23" | "23/3") {
                        return Err(HashLifeSnapshotError::new(
                            "unsupported or misplaced Macrocell rule",
                        ));
                    }
                    rule_seen = true;
                } else if let Some(value) = comment.strip_prefix('G') {
                    if !nodes.is_empty() || generation.is_some() {
                        return Err(HashLifeSnapshotError::new(
                            "misplaced or duplicate Macrocell generation",
                        ));
                    }
                    generation =
                        Some(value.trim().parse::<u64>().map_err(|_| {
                            HashLifeSnapshotError::new("invalid Macrocell generation")
                        })?);
                }
                continue;
            }
            let node = if line.starts_with(['.', '*', '$']) {
                self.macrocell_leaf(&line)?
            } else {
                self.macrocell_parent(&line, &nodes)?
            };
            let level = self.node_columns.level(node);
            if level >= largest {
                unique_largest = level > largest;
                largest = level;
            }
            if !self.try_push_transient(&mut nodes, node) {
                return Err(HashLifeSnapshotError::allocation(0));
            }
        }
        let root = if let Some(&root) = nodes.last() {
            if !unique_largest || self.node_columns.level(root) != largest {
                return Err(HashLifeSnapshotError::new(
                    "Macrocell root must be the final unique largest node",
                ));
            }
            root
        } else {
            self.empty(TILE_LEVEL)
        };
        if self.allocation_failed() {
            return Err(HashLifeSnapshotError::allocation(0));
        }
        // Golly places the southeast child's northwest corner at (0, 1).
        let half = 1_i64 << (self.node_columns.level(root) - 1);
        Ok((root, -half, 1 - half, generation.unwrap_or(0)))
    }

    fn macrocell_leaf(&mut self, line: &str) -> Result<NodeId, HashLifeSnapshotError> {
        let mut nodes = [self.dead_leaf; 64];
        let (mut x, mut y) = (0, 0);
        for token in line.bytes() {
            match token {
                b'.' | b'*' if x < 8 && y < 8 => {
                    if token == b'*' {
                        nodes[y * 8 + x] = self.live_leaf;
                    }
                    x += 1;
                }
                b'$' if y < 8 => {
                    y += 1;
                    x = 0;
                }
                _ => return Err(HashLifeSnapshotError::new("invalid 8x8 Macrocell leaf")),
            }
        }
        for side in [8, 4, 2] {
            for y in 0..side / 2 {
                for x in 0..side / 2 {
                    let top = 2 * y * side + 2 * x;
                    let bottom = top + side;
                    nodes[y * (side / 2) + x] =
                        self.join(nodes[top], nodes[top + 1], nodes[bottom], nodes[bottom + 1]);
                    if self.allocation_failed() {
                        return Err(HashLifeSnapshotError::allocation(0));
                    }
                }
            }
        }
        Ok(nodes[0])
    }

    fn macrocell_parent(
        &mut self,
        line: &str,
        nodes: &[NodeId],
    ) -> Result<NodeId, HashLifeSnapshotError> {
        let mut fields = line.split_ascii_whitespace();
        let level = fields
            .next()
            .and_then(|field| field.parse::<u32>().ok())
            .and_then(|level| ValidatedLevel::new(level).ok())
            .filter(|level| level.get() > TILE_LEVEL)
            .ok_or_else(|| HashLifeSnapshotError::new("invalid Macrocell parent level"))?;
        let child_level = level.get() - 1;
        let mut children = [self.dead_leaf; 4];
        for child in &mut children {
            let index = fields
                .next()
                .and_then(|field| field.parse::<usize>().ok())
                .ok_or_else(|| HashLifeSnapshotError::new("invalid Macrocell back reference"))?;
            *child = match index.checked_sub(1) {
                None => self.empty(child_level),
                Some(index) => *nodes.get(index).ok_or_else(|| {
                    HashLifeSnapshotError::new("Macrocell reference must name an earlier node")
                })?,
            };
            if self.allocation_failed() {
                return Err(HashLifeSnapshotError::allocation(0));
            }
            if self.node_columns.level(*child) != child_level {
                return Err(HashLifeSnapshotError::new("Macrocell child level mismatch"));
            }
        }
        if fields.next().is_some() {
            return Err(HashLifeSnapshotError::new("extra Macrocell parent fields"));
        }
        let parent = self.join(children[0], children[1], children[2], children[3]);
        if self.allocation_failed() {
            return Err(HashLifeSnapshotError::allocation(0));
        }
        Ok(parent)
    }
}

#[cfg(test)]
mod tests {
    use super::{HashLifeLimits, HashLifeSession, PopulationCount, RequiredExt};

    #[test]
    fn macrocell_import_keeps_a_repeated_dag_compact_and_rejects_invalid_input() {
        let mut wire = String::from("[M2] (two-state)\n#R B3/S23\n#G 77\n");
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
            .or_invariant("shared DAG loads directly");
        assert_eq!(session.generation(), 77);
        assert_eq!(
            session.population_count(),
            Some(PopulationCount::Exact(1_u128 << 64))
        );
        assert_eq!(session.sample_cell(i64::from(i32::MIN), 1), Some(true));
        assert_eq!(session.sample_cell(0, 0), Some(true));
        assert_eq!(session.execution_stats().materializations, 0);
        assert!(session.execution_stats().nodes < 100);

        for input in [
            "[M3]\n*\n",
            "[M2]\n#R B36/S23\n*\n",
            "[M2]\n*\n4 0 0 2 0\n",
            "[M2]\n*\n5 1 0 0 0\n",
            "[M2]\n*********\n",
            "[M2]\n*\n4 1 1 1 1\n*\n",
        ] {
            assert!(session.load_macrocell_reader(input.as_bytes()).is_err());
            assert_eq!(session.generation(), 77);
            assert_eq!(session.sample_cell(0, 0), Some(true));
        }

        let limits = session.limits();
        session.set_limits(HashLifeLimits {
            hard_memory_bytes: 1,
            ..limits
        });
        assert!(session.load_macrocell_reader(wire.as_bytes()).is_err());
        assert_eq!(session.generation(), 77);
        assert_eq!(session.sample_cell(0, 0), Some(true));
    }
}
