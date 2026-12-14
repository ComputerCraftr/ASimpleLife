#[cfg(test)]
use super::{BitGrid, HashLifeLimits};
use super::{
    Coord, HashLifeEngine, HashLifeSession, MAX_COORD_ROOT_LEVEL, NodeId, RequiredExt, Write,
};

const SPARSE_CELLS_MAX: usize = 8_192;

trait LiveSpan {
    fn live_span(&mut self, start: i128, end: i128, y: Coord) -> Result<(), String>;
}

impl LiveSpan for crate::rle::Stream<'_> {
    fn live_span(&mut self, start: i128, end: i128, y: Coord) -> Result<(), String> {
        crate::rle::Stream::live_span(self, start, end, y)
    }
}

impl HashLifeSession {
    pub(crate) fn write_rle(&mut self, writer: &mut dyn Write) -> Result<bool, String> {
        let Some(root) = self.current_root else {
            return Ok(false);
        };
        let population = self.engine.node_columns.population(root);
        if population > u128::from(crate::rle::MAX_PATTERN_CELLS) {
            return Err("RLE population exceeds limit".into());
        }
        let bounds = self.try_bounds().map_err(|error| format!("{error:?}"))?;
        let mut stream = crate::rle::Stream::new(
            writer,
            self.current_generation,
            bounds.unwrap_or((0, 0, 0, 0)),
        )?;
        if let Some((_, min_y, _, max_y)) = bounds {
            let size = 1_i64 << self.engine.node_columns.level(root);
            let cell_count = usize::try_from(population).or_invariant("bounded RLE population");
            if !self.try_write_sparse_rle(root, size, cell_count, &mut stream)? {
                let rows = RleRows {
                    engine: &self.engine,
                    origin: (self.current_origin_x, self.current_origin_y),
                };
                rows.write_rows(
                    (root, 0, 0, size),
                    min_y - self.current_origin_y,
                    max_y - self.current_origin_y,
                    &mut stream,
                )?;
            }
        }
        stream.finish()?;
        Ok(true)
    }

    pub(crate) fn write_legacy(
        &mut self,
        writer: &mut dyn Write,
        plaintext: bool,
    ) -> Result<bool, String> {
        let Some(root) = self.current_root else {
            return Ok(false);
        };
        if self.current_generation != 0 {
            return Err("legacy formats cannot preserve generation; use XRLE or .hldb".into());
        }
        let population = self.engine.node_columns.population(root);
        if population > u128::from(crate::rle::MAX_PATTERN_CELLS) {
            return Err("legacy pattern population exceeds limit".into());
        }
        let bounds = self.try_bounds().map_err(|error| format!("{error:?}"))?;
        if plaintext && let Some((min_x, min_y, max_x, max_y)) = bounds {
            if min_x < 0 || min_y < 0 {
                return Err(
                    "plaintext cannot preserve negative coordinates; use XRLE or .hldb".into(),
                );
            }
            let size = (i128::from(max_x) + 2) * (i128::from(max_y) + 1);
            if size
                > i128::try_from(crate::rle::MAX_RLE_BYTES)
                    .map_err(|_| "legacy output limit overflow")?
            {
                return Err("plaintext output exceeds limit; use XRLE or .hldb".into());
            }
        }
        let mut stream = LegacyStream::new(writer, plaintext)?;
        if let Some((_, min_y, _, max_y)) = bounds {
            let size = 1_i64 << self.engine.node_columns.level(root);
            let count = usize::try_from(population).map_err(|_| "legacy population overflow")?;
            if !self.try_write_sparse_rle(root, size, count, &mut stream)? {
                let rows = RleRows {
                    engine: &self.engine,
                    origin: (self.current_origin_x, self.current_origin_y),
                };
                rows.write_rows(
                    (root, 0, 0, size),
                    min_y - self.current_origin_y,
                    max_y - self.current_origin_y,
                    &mut stream,
                )?;
            }
        }
        stream.finish()?;
        Ok(true)
    }

    fn try_write_sparse_rle(
        &mut self,
        root: NodeId,
        size: Coord,
        count: usize,
        stream: &mut impl LiveSpan,
    ) -> Result<bool, String> {
        if count > SPARSE_CELLS_MAX || size < 4_096 {
            return Ok(false);
        }
        // A single sparse walk avoids following every deep branch again for
        // each occupied row. Scratch is optional and capped at 128 KiB.
        let bytes = (count * std::mem::size_of::<(Coord, Coord)>()) as u128;
        self.memory_budget.sync_retained(self.allocated_bytes());
        if self.memory_budget.reserve_candidate(bytes).is_err() {
            return Ok(false);
        }
        let result = {
            let mut cells = Vec::new();
            if cells.try_reserve_exact(count).is_err() {
                Ok(false)
            } else {
                let rows = RleRows {
                    engine: &self.engine,
                    origin: (self.current_origin_x, self.current_origin_y),
                };
                rows.collect_sparse_cells((root, 0, 0, size), &mut cells);
                cells.sort_unstable_by_key(|&(x, y)| (y, x));
                cells
                    .into_iter()
                    .try_for_each(|(x, y)| {
                        let start = i128::from(rows.origin.0) + i128::from(x);
                        stream.live_span(start, start + 1, rows.origin.1 + y)
                    })
                    .map(|()| true)
            }
        };
        self.memory_budget.release_candidate(bytes);
        result
    }
}

struct LegacyStream<'a> {
    writer: &'a mut dyn Write,
    plaintext: bool,
    x: i128,
    y: i64,
    bytes: usize,
}
impl<'a> LegacyStream<'a> {
    fn new(writer: &'a mut dyn Write, plaintext: bool) -> Result<Self, String> {
        let header = if plaintext {
            "!Name: ASimpleLife\n"
        } else {
            "#Life 1.06\n"
        };
        writer
            .write_all(header.as_bytes())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            writer,
            plaintext,
            x: 0,
            y: 0,
            bytes: header.len(),
        })
    }
    fn emit(&mut self, text: &str) -> Result<(), String> {
        self.bytes = self
            .bytes
            .checked_add(text.len())
            .ok_or("legacy output overflow")?;
        if self.bytes > crate::rle::MAX_RLE_BYTES {
            return Err("legacy output exceeds limit; use XRLE or .hldb".into());
        }
        self.writer
            .write_all(text.as_bytes())
            .map_err(|e| e.to_string())
    }
    fn finish(&mut self) -> Result<(), String> {
        if self.plaintext {
            self.emit("\n")?;
        }
        Ok(())
    }
}
impl LiveSpan for LegacyStream<'_> {
    fn live_span(&mut self, start: i128, end: i128, y: Coord) -> Result<(), String> {
        if self.plaintext {
            while self.y < y {
                if self.x == 0 {
                    self.emit(".")?;
                }
                self.emit("\n")?;
                self.y += 1;
                self.x = 0;
            }
            const DEAD: &str = "................................................................";
            const LIVE: &str = "OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO";
            while self.x < start {
                let count = usize::try_from((start - self.x).min(64))
                    .map_err(|_| "plaintext span overflow")?;
                self.emit(&DEAD[..count])?;
                self.x += i128::try_from(count).map_err(|_| "plaintext span overflow")?;
            }
            while self.x < end {
                let count = usize::try_from((end - self.x).min(64))
                    .map_err(|_| "plaintext span overflow")?;
                self.emit(&LIVE[..count])?;
                self.x += i128::try_from(count).map_err(|_| "plaintext span overflow")?;
            }
        } else {
            for x in start..end {
                self.emit(&format!("{x} {y}\n"))?;
            }
        }
        Ok(())
    }
}

type Region = (NodeId, Coord, Coord, Coord);

// A depth-first walk can keep three unvisited siblings at each level.
const FRONTIER_CAPACITY: usize = 1 + 3 * MAX_COORD_ROOT_LEVEL as usize;

struct RleRows<'a> {
    engine: &'a HashLifeEngine,
    origin: (Coord, Coord),
}

impl RleRows<'_> {
    fn quadrants(&self, (node, x, y, size): Region) -> [Region; 4] {
        let half = size / 2;
        let [nw, ne, sw, se] = self.engine.node_columns.quadrants(node);
        [
            (nw, x, y, half),
            (ne, x + half, y, half),
            (sw, x, y + half, half),
            (se, x + half, y + half, half),
        ]
    }

    fn collect_sparse_cells(&self, root: Region, cells: &mut Vec<(Coord, Coord)>) {
        let mut stack = [root; FRONTIER_CAPACITY];
        let mut len = 1;
        while len != 0 {
            len -= 1;
            let (node, x, y, size) = stack[len];
            if self.engine.node_columns.population(node) == 0 {
                continue;
            }
            if size == 1 {
                cells.push((x, y));
            } else {
                for child in self.quadrants((node, x, y, size)).into_iter().rev() {
                    stack[len] = child;
                    len += 1;
                }
            }
        }
    }

    fn write_rows(
        &self,
        root: Region,
        mut row: Coord,
        last_row: Coord,
        stream: &mut impl LiveSpan,
    ) -> Result<(), String> {
        let mut stack = [root; FRONTIER_CAPACITY];
        while row <= last_row {
            stack[0] = root;
            let mut len = 1;
            let mut next = Coord::MAX;
            while len != 0 {
                len -= 1;
                let (node, x, y, size) = stack[len];
                let population = self.engine.node_columns.population(node);
                if population == 0 {
                    continue;
                }
                let span = u128::from(size.unsigned_abs());
                if population == span * span {
                    let start = i128::from(self.origin.0) + i128::from(x);
                    stream.live_span(start, start + i128::from(size), self.origin.1 + row)?;
                    if row + 1 < y + size {
                        next = next.min(row + 1);
                    }
                    continue;
                }
                let [nw, ne, sw, se] = self.quadrants((node, x, y, size));
                let middle = sw.2;
                let children = if row < middle {
                    // Track the first unvisited live vertical band so the outer
                    // walk jumps over empty rows.
                    if next > middle
                        && (self.engine.node_columns.population(sw.0) != 0
                            || self.engine.node_columns.population(se.0) != 0)
                    {
                        next = middle;
                    }
                    [ne, nw]
                } else {
                    [se, sw]
                };
                // The west child is on top so spans are emitted in order.
                stack[len..len + 2].copy_from_slice(&children);
                len += 2;
            }
            row = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{BitGrid, HashLifeLimits, HashLifeSession, RequiredExt, Write};

    #[test]
    fn legacy_export_preserves_coordinates_and_rejects_metadata_loss() {
        let grid = BitGrid::from_cells(&[(1, 3), (2, 3), (0, 5)]);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .or_invariant("load legacy fixture");
        for plaintext in [false, true] {
            let mut bytes = Vec::new();
            assert!(
                session
                    .write_legacy(&mut bytes, plaintext)
                    .or_invariant("export legacy")
            );
            let restored =
                crate::legacy_life::read(&bytes[..], !plaintext).or_invariant("read legacy");
            assert_eq!(restored, grid);
            assert_eq!(session.sample_materializations(), 0);
        }
        session
            .try_load_grid_at_generation(&grid, 1)
            .or_invariant("load generation");
        assert!(session.write_legacy(&mut Vec::new(), false).is_err());
        let negative = BitGrid::from_cells(&[(-1, 0)]);
        session
            .try_load_grid(&negative)
            .or_invariant("load negative");
        assert!(session.write_legacy(&mut Vec::new(), true).is_err());
        session
            .try_load_grid(&BitGrid::empty())
            .or_invariant("load empty");
        for plaintext in [false, true] {
            let mut bytes = Vec::new();
            assert!(
                session
                    .write_legacy(&mut bytes, plaintext)
                    .or_invariant("export empty legacy")
            );
            assert!(
                crate::legacy_life::read(&bytes[..], !plaintext)
                    .or_invariant("read empty legacy")
                    .is_empty()
            );
        }
    }

    #[test]
    fn streaming_rle_preserves_seams_gaps_and_world_metadata() {
        let sparse = BitGrid::from_cells(&[
            (-90, -1_000_000_000_000),
            (-89, -1_000_000_000_000),
            (30, -1_000_000_000_000),
            (1, 0),
            (1, 1_000_000_000_000),
        ]);
        let filled = BitGrid::from_cells(
            &(0..32)
                .flat_map(|y| (0..32).map(move |x| (x - 35, y + 47)))
                .collect::<Vec<_>>(),
        );
        for grid in [BitGrid::empty(), sparse, filled]
            .into_iter()
            .chain((0..8).map(|seed| crate::generators::random_soup(103, 83, 31, seed)))
        {
            let mut session = HashLifeSession::new();
            session
                .try_load_grid_at_generation(&grid, 23)
                .or_invariant("load grid");
            let mut bytes = Vec::new();
            assert!(session.write_rle(&mut bytes).or_invariant("stream XRLE"));
            assert_eq!(session.sample_materializations(), 0);
            let encoded = String::from_utf8(bytes).or_invariant("ASCII");
            let reference = crate::rle::encode(&grid, 23).or_invariant("grid XRLE");
            assert_eq!(encoded, reference);
            let parsed = crate::rle::parse_rle(&encoded).or_invariant("XRLE round trip");
            assert_eq!(parsed.generation, 23);
            assert_eq!(BitGrid::from_cells(&parsed.cells), grid);
        }
    }

    #[test]
    fn streaming_rle_retries_without_optional_sparse_scratch() {
        let grid = BitGrid::from_cells(&[
            (-10, -1_000_000_000_000),
            (30, 100),
            (31, 100),
            (-1, 1_000_000_000_000),
        ]);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid_at_generation(&grid, 29)
            .or_invariant("load grid");
        let owned = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            hard_memory_bytes: owned,
            soft_memory_bytes: owned,
        });
        let mut bytes = Vec::new();
        assert!(
            session
                .write_rle(&mut bytes)
                .or_invariant("scratch-free export")
        );
        assert_eq!(session.allocated_bytes(), owned);
        let reference = crate::rle::encode(&grid, 29).or_invariant("grid XRLE");
        assert_eq!(bytes, reference.as_bytes());
        assert_eq!(session.sample_materializations(), 0);
    }

    #[test]
    fn streaming_rle_write_failure_preserves_session() {
        struct RefuseSecondWrite(bool);
        impl Write for RefuseSecondWrite {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if std::mem::replace(&mut self.0, true) {
                    return Err(std::io::Error::other("output stopped"));
                }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let grid = BitGrid::from_cells(&[(-1, -1), (0, -1), (0, 3)]);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid_at_generation(&grid, 51)
            .or_invariant("load grid");
        assert_eq!(
            session.write_rle(&mut RefuseSecondWrite(false)),
            Err("output stopped".into())
        );
        let mut bytes = Vec::new();
        assert!(session.write_rle(&mut bytes).or_invariant("retry"));
        assert_eq!(
            bytes,
            crate::rle::encode(&grid, 51)
                .or_invariant("grid XRLE")
                .into_bytes()
        );
        assert_eq!(session.sample_materializations(), 0);
    }
}
