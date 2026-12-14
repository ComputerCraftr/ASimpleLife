use crate::bitgrid::BitGrid;
use crate::hashlife;
#[cfg(test)]
use crate::{RequiredErrorExt, RequiredExt};
use std::io::{BufRead, BufReader, Cursor, Read, Write};

pub const LIFE_GRID_MAGIC: &str = "# life-grid v1";
pub const HASHLIFE_BINARY_MAGIC: &str = "# hashlife-binary v1";
pub const HASHLIFE_SNAPSHOT_MAGIC: &str = "# hashlife-snapshot v1";
const MAX_PERSISTENCE_HEADER_BYTES: usize = 256;
const MAX_LIFE_GRID_RECORD_BYTES: usize = 4096;
// Match the bounded Life 1.06/plaintext reader. These limits apply only to
// the legacy coordinate text format, not compressed native snapshots.
const MAX_LIFE_GRID_BYTES: usize = crate::rle::MAX_RLE_BYTES;
const MAX_LIFE_GRID_RECORDS: u64 = crate::rle::MAX_PATTERN_CELLS;

#[derive(Clone, Copy)]
struct LifeGridLimits {
    bytes: usize,
    records: u64,
    chunks: usize,
}

const LIFE_GRID_LIMITS: LifeGridLimits = LifeGridLimits {
    bytes: MAX_LIFE_GRID_BYTES,
    records: MAX_LIFE_GRID_RECORDS,
    chunks: crate::legacy_life::MAX_CHUNKS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistenceFormat {
    LifeGrid,
    HashLifeSnapshot,
    HashLifeBinary,
    Macrocell,
    Rle,
    LegacyLife106,
    Plaintext,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceError {
    message: String,
}

impl PersistenceError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl From<std::io::Error> for PersistenceError {
    fn from(error: std::io::Error) -> Self {
        Self::new(format!("persistence I/O failed: {error}"))
    }
}

impl std::fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PersistenceError {}

pub(crate) fn is_macrocell_header(header: &str) -> bool {
    header
        .strip_prefix("[M2]")
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
}

pub fn detect_format(s: &str) -> Result<PersistenceFormat, PersistenceError> {
    let Some(header) = s.lines().next() else {
        return Err(PersistenceError::new("empty persistence payload"));
    };
    match header {
        LIFE_GRID_MAGIC => Ok(PersistenceFormat::LifeGrid),
        HASHLIFE_SNAPSHOT_MAGIC => Ok(PersistenceFormat::HashLifeSnapshot),
        HASHLIFE_BINARY_MAGIC => Ok(PersistenceFormat::HashLifeBinary),
        "#Life 1.06" => Ok(PersistenceFormat::LegacyLife106),
        _ if header.starts_with(['!', '.', 'O']) => Ok(PersistenceFormat::Plaintext),
        _ if is_macrocell_header(header) => Ok(PersistenceFormat::Macrocell),
        _ if header.starts_with("# hashlife-binary") => {
            Err(PersistenceError::new("unsupported binary snapshot version"))
        }
        _ if header.trim().is_empty()
            || header.trim_start().starts_with('#')
            || header.trim_start().starts_with(['x', 'X']) =>
        {
            Ok(PersistenceFormat::Rle)
        }
        _ => Err(PersistenceError::new(format!(
            "unrecognized persistence header: {header:?}"
        ))),
    }
}

pub fn serialize_life_grid(grid: &BitGrid) -> String {
    let mut cells = grid.live_cells();
    cells.sort_unstable();
    let mut out = String::from(LIFE_GRID_MAGIC);
    out.push('\n');
    for (x, y) in cells {
        out.push_str(&format!("{x} {y}\n"));
    }
    out
}

pub fn serialize_life_grid_to_writer(
    grid: &BitGrid,
    writer: &mut impl Write,
) -> Result<(), PersistenceError> {
    writeln!(writer, "{LIFE_GRID_MAGIC}")?;
    let mut cells = grid.live_cells();
    cells.sort_unstable();
    for (x, y) in cells {
        writeln!(writer, "{x} {y}")?;
    }
    Ok(())
}

pub fn deserialize_life_grid(s: &str) -> Result<BitGrid, PersistenceError> {
    deserialize_life_grid_from_reader(Cursor::new(s.as_bytes()))
}

pub fn deserialize_life_grid_from_reader(reader: impl Read) -> Result<BitGrid, PersistenceError> {
    read_life_grid_bounded(reader, LIFE_GRID_LIMITS)
}

fn read_life_grid_bounded(
    reader: impl Read,
    limits: LifeGridLimits,
) -> Result<BitGrid, PersistenceError> {
    let mut reader = BufReader::new(reader);
    let mut bytes = Vec::new();
    // `read_until` never needs to grow this buffer: reads are capped to this
    // exact maximum including the extra byte that detects an oversized line.
    bytes
        .try_reserve_exact(MAX_LIFE_GRID_RECORD_BYTES + 1)
        .map_err(|_| PersistenceError::new("cannot allocate life grid input buffer"))?;
    let mut consumed = 0_usize;
    if !read_life_grid_line(&mut reader, &mut bytes, &mut consumed, limits.bytes)? {
        return Err(PersistenceError::new("empty life grid file"));
    }
    let header = std::str::from_utf8(&bytes).map_err(|error| {
        PersistenceError::from(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    })?;
    if header != LIFE_GRID_MAGIC {
        return Err(PersistenceError::new(format!(
            "unrecognized life grid header: {header:?}"
        )));
    }
    let mut grid = BitGrid::try_with_chunk_capacity(16)
        .map_err(|_| PersistenceError::new("cannot allocate life grid"))?;
    let mut records = 0_u64;
    let mut lineno = 1_usize;
    while read_life_grid_line(&mut reader, &mut bytes, &mut consumed, limits.bytes)? {
        lineno = lineno
            .checked_add(1)
            .ok_or_else(|| PersistenceError::new("life grid line count overflow"))?;
        let line = std::str::from_utf8(&bytes)
            .map_err(|error| {
                PersistenceError::from(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
            })?
            .trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Charge every record, including repeated coordinates, before any
        // table work. Duplicate input must not bypass the work bound.
        records = records
            .checked_add(1)
            .ok_or_else(|| PersistenceError::new("life grid record count overflow"))?;
        if records > limits.records {
            return Err(PersistenceError::new("life grid record limit exceeded"));
        }
        let (x_str, y_str) = line.split_once(' ').ok_or_else(|| {
            PersistenceError::new(format!("line {lineno}: expected \"x y\", got {line:?}"))
        })?;
        let x = x_str.parse::<i64>().map_err(|_| {
            PersistenceError::new(format!("line {lineno}: invalid x coordinate {x_str:?}"))
        })?;
        let y = y_str.parse::<i64>().map_err(|_| {
            PersistenceError::new(format!("line {lineno}: invalid y coordinate {y_str:?}"))
        })?;
        grid.try_add_live_cell(x, y, limits.chunks)
            .map_err(PersistenceError::new)?;
    }
    Ok(grid)
}

fn read_life_grid_line(
    reader: &mut impl BufRead,
    bytes: &mut Vec<u8>,
    consumed: &mut usize,
    max_bytes: usize,
) -> Result<bool, PersistenceError> {
    bytes.clear();
    let remaining = max_bytes.saturating_sub(*consumed);
    let limit = (MAX_LIFE_GRID_RECORD_BYTES + 1).min(remaining.saturating_add(1));
    let read_limit =
        u64::try_from(limit).map_err(|error| PersistenceError::new(error.to_string()))?;
    reader.take(read_limit).read_until(b'\n', bytes)?;
    if bytes.len() > remaining {
        return Err(PersistenceError::new("life grid byte limit exceeded"));
    }
    if bytes.len() > MAX_LIFE_GRID_RECORD_BYTES {
        return Err(PersistenceError::new(format!(
            "life grid record exceeds {MAX_LIFE_GRID_RECORD_BYTES} bytes"
        )));
    }
    *consumed = consumed
        .checked_add(bytes.len())
        .ok_or_else(|| PersistenceError::new("life grid byte count overflow"))?;
    if bytes.is_empty() {
        return Ok(false);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    Ok(true)
}

pub fn serialize_grid(
    grid: &BitGrid,
    format: PersistenceFormat,
) -> Result<String, PersistenceError> {
    match format {
        PersistenceFormat::LifeGrid => Ok(serialize_life_grid(grid)),
        PersistenceFormat::Macrocell => {
            Err(PersistenceError::new("Macrocell export is unsupported"))
        }
        PersistenceFormat::LegacyLife106
        | PersistenceFormat::Plaintext
        | PersistenceFormat::Rle
        | PersistenceFormat::HashLifeBinary => Err(PersistenceError::new(
            "binary and RLE export require a session",
        )),
        PersistenceFormat::HashLifeSnapshot => Err(PersistenceError::new(
            "text snapshot export was removed; use binary snapshot bytes",
        )),
    }
}

pub fn serialize_grid_to_writer(
    grid: &BitGrid,
    format: PersistenceFormat,
    writer: &mut impl Write,
) -> Result<(), PersistenceError> {
    match format {
        PersistenceFormat::LifeGrid => serialize_life_grid_to_writer(grid, writer),
        PersistenceFormat::Macrocell => {
            Err(PersistenceError::new("Macrocell export is unsupported"))
        }
        PersistenceFormat::LegacyLife106
        | PersistenceFormat::Plaintext
        | PersistenceFormat::Rle => Err(PersistenceError::new("pattern export requires a session")),
        PersistenceFormat::HashLifeBinary => {
            hashlife::serialize_grid_snapshot_to_writer(grid, writer)
                .map_err(|error| PersistenceError::new(error.to_string()))
        }
        PersistenceFormat::HashLifeSnapshot => Err(PersistenceError::new(
            "text snapshot export was removed; use binary snapshot bytes",
        )),
    }
}

pub fn deserialize_grid(s: &str) -> Result<BitGrid, PersistenceError> {
    deserialize_grid_from_reader(Cursor::new(s.as_bytes()))
}

pub fn deserialize_grid_from_reader(reader: impl Read) -> Result<BitGrid, PersistenceError> {
    let mut reader = BufReader::new(reader);
    let (format, header) = read_format_header(&mut reader)?;
    let replay = Cursor::new(header).chain(reader);
    match format {
        PersistenceFormat::LifeGrid => deserialize_life_grid_from_reader(replay),
        PersistenceFormat::HashLifeBinary | PersistenceFormat::Macrocell => {
            let mut session = crate::hashlife::HashLifeSession::new();
            let imported = if format == PersistenceFormat::Macrocell {
                session.load_macrocell_reader(replay)
            } else {
                session.load_binary_snapshot_reader(replay)
            };
            imported
                .map_err(|error| PersistenceError::new(format!("DAG load failed: {error:?}")))?;
            session
                .sample_grid()
                .map_err(|error| PersistenceError::new(format!("DAG extraction failed: {error:?}")))
        }
        PersistenceFormat::LegacyLife106 | PersistenceFormat::Plaintext => {
            crate::legacy_life::read(replay, format == PersistenceFormat::LegacyLife106)
                .map_err(PersistenceError::new)
        }
        PersistenceFormat::Rle => {
            let pattern = read_rle(replay)?;
            Ok(BitGrid::from_cells(&pattern.cells))
        }
        PersistenceFormat::HashLifeSnapshot => hashlife::deserialize_snapshot_from_reader(replay)
            .map_err(|error| PersistenceError::new(error.to_string())),
    }
}

pub fn read_rle(reader: impl Read) -> Result<crate::rle::RlePattern, PersistenceError> {
    let mut bytes = Vec::new();
    let read_limit = u64::try_from(crate::rle::MAX_RLE_BYTES + 1)
        .map_err(|error| PersistenceError::new(error.to_string()))?;
    reader.take(read_limit).read_to_end(&mut bytes)?;
    if bytes.len() > crate::rle::MAX_RLE_BYTES {
        return Err(PersistenceError::new("RLE input exceeds byte limit"));
    }
    let text =
        std::str::from_utf8(&bytes).map_err(|_| PersistenceError::new("RLE is not UTF-8"))?;
    crate::rle::parse_rle(text).map_err(PersistenceError::new)
}

pub(crate) fn read_format_header(
    reader: &mut impl BufRead,
) -> Result<(PersistenceFormat, Vec<u8>), PersistenceError> {
    let mut header = Vec::with_capacity(32);
    let read_limit = u64::try_from(MAX_PERSISTENCE_HEADER_BYTES + 1)
        .map_err(|error| PersistenceError::new(error.to_string()))?;
    reader.take(read_limit).read_until(b'\n', &mut header)?;
    if header.len() > MAX_PERSISTENCE_HEADER_BYTES {
        return Err(PersistenceError::new(format!(
            "persistence header exceeds {MAX_PERSISTENCE_HEADER_BYTES} bytes"
        )));
    }
    if !header.is_empty() && header.iter().all(u8::is_ascii_whitespace) {
        while header.len() <= MAX_PERSISTENCE_HEADER_BYTES {
            let mut next = Vec::new();
            let remaining = MAX_PERSISTENCE_HEADER_BYTES + 1 - header.len();
            (&mut *reader)
                .take(
                    u64::try_from(remaining)
                        .map_err(|error| PersistenceError::new(error.to_string()))?,
                )
                .read_until(b'\n', &mut next)?;
            if next.is_empty() {
                break;
            }
            let nonblank = !next.iter().all(u8::is_ascii_whitespace);
            header.extend_from_slice(&next);
            if nonblank {
                if matches!(next.first(), Some(b'!' | b'.' | b'O')) {
                    return Ok((PersistenceFormat::Plaintext, header));
                }
                if next.starts_with(b"#Life 1.06") {
                    return Ok((PersistenceFormat::LegacyLife106, header));
                }
                break;
            }
            if header.len() > MAX_PERSISTENCE_HEADER_BYTES {
                break;
            }
        }
        return Ok((PersistenceFormat::Rle, header));
    }
    Ok((detect_format_bytes(&header)?, header))
}

fn detect_format_bytes(bytes: &[u8]) -> Result<PersistenceFormat, PersistenceError> {
    let header = std::str::from_utf8(bytes)
        .map_err(|_| PersistenceError::new("persistence header is not valid UTF-8"))?
        .trim_end_matches('\n')
        .trim_end_matches('\r');
    if bytes.is_empty() {
        return Err(PersistenceError::new("empty persistence payload"));
    }
    if header.trim().is_empty() {
        return Ok(PersistenceFormat::Rle);
    }
    detect_format(header)
}

#[cfg(test)]
mod tests {
    use super::{
        Cursor, HASHLIFE_BINARY_MAGIC, LIFE_GRID_MAGIC, LifeGridLimits, MAX_LIFE_GRID_RECORD_BYTES,
        PersistenceFormat, RequiredErrorExt, RequiredExt, deserialize_grid,
        deserialize_grid_from_reader, deserialize_life_grid, detect_format, read_life_grid_bounded,
        serialize_grid, serialize_grid_to_writer, serialize_life_grid,
    };
    use crate::bitgrid::BitGrid;
    use crate::generators::pattern_by_name;

    #[test]
    fn rle_preamble_lookahead_preserves_split_utf8_comment() {
        let input = format!("\n#C{}\nx = 1, y = 1, rule = B3/S23\no!\n", "é".repeat(200));
        let grid = deserialize_grid(&input).or_invariant("RLE with long Unicode comment");
        assert!(grid.get(0, 0));
    }

    #[test]
    fn life_grid_roundtrip_empty_grid() {
        let grid = BitGrid::empty();
        let serialized = serialize_life_grid(&grid);
        assert_eq!(
            deserialize_life_grid(&serialized).or_invariant("required value"),
            grid
        );
    }

    #[test]
    fn life_grid_roundtrip_multiple_cells() {
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (-5, 10), (100, -200)]);
        let serialized = serialize_life_grid(&grid);
        assert_eq!(
            deserialize_life_grid(&serialized).or_invariant("required value"),
            grid
        );
    }

    #[test]
    fn life_grid_bounds_each_record_and_accepts_crlf() {
        let allowed = format!(
            "{LIFE_GRID_MAGIC}\r\n#{}\n0 0\n",
            "x".repeat(MAX_LIFE_GRID_RECORD_BYTES - 2)
        );
        let grid = deserialize_life_grid(&allowed).or_invariant("bounded record and CRLF");
        assert_eq!(grid, BitGrid::from_cells(&[(0, 0)]));
        let oversized = format!(
            "{LIFE_GRID_MAGIC}\n#{}\n",
            "x".repeat(MAX_LIFE_GRID_RECORD_BYTES)
        );
        let error = deserialize_life_grid(&oversized).error_or_invariant("oversized record");
        assert!(
            error
                .to_string()
                .contains("life grid record exceeds 4096 bytes")
        );
    }

    #[test]
    fn life_grid_charges_duplicate_records_bytes_and_sparse_chunks() {
        let source = "# life-grid v1\r\n# comment\n-1 -2\n-1 -2\n7 7";
        let limits = LifeGridLimits {
            bytes: source.len(),
            records: 3,
            chunks: 2,
        };
        let grid = read_life_grid_bounded(source.as_bytes(), limits).or_invariant("exact limits");
        assert_eq!(grid, BitGrid::from_cells(&[(-1, -2), (7, 7)]));
        let error = read_life_grid_bounded(
            source.as_bytes(),
            LifeGridLimits {
                records: 2,
                ..limits
            },
        )
        .error_or_invariant("duplicate records count");
        assert!(error.to_string().contains("record limit"));
        let error = read_life_grid_bounded(
            source.as_bytes(),
            LifeGridLimits {
                chunks: 1,
                ..limits
            },
        )
        .error_or_invariant("distinct chunks count");
        assert!(error.to_string().contains("chunk limit"));
        let error = read_life_grid_bounded(
            source.as_bytes(),
            LifeGridLimits {
                bytes: source.len() - 1,
                ..limits
            },
        )
        .error_or_invariant("all input bytes count");
        assert!(error.to_string().contains("byte limit"));
        let comments = "# life-grid v1\n#0123456789\n";
        let error = read_life_grid_bounded(
            comments.as_bytes(),
            LifeGridLimits {
                bytes: comments.len() - 1,
                ..limits
            },
        )
        .error_or_invariant("comments count toward byte budget");
        assert!(error.to_string().contains("byte limit"));
    }

    #[test]
    fn life_grid_rejects_wrong_magic() {
        let err =
            deserialize_life_grid("# not-a-circuit\n0 0\n").error_or_invariant("expected error");
        assert!(err.to_string().contains("unrecognized life grid header"));
    }

    const LEGACY_TEXT: &str = "# hashlife-snapshot v1\ngeneration 17\norigin -4 4\nroot N0@0\nnodes 1\nnode 1 L@0 L@0 L@0 L@0\n";

    #[test]
    fn detects_legacy_and_reads_legacy_grid() {
        assert_eq!(
            detect_format(LEGACY_TEXT).or_invariant("legacy format"),
            PersistenceFormat::HashLifeSnapshot
        );
        assert_eq!(
            deserialize_grid(LEGACY_TEXT).or_invariant("legacy grid"),
            BitGrid::from_cells(&[(-4, 4), (-3, 4), (-4, 5), (-3, 5)])
        );
    }

    #[test]
    fn binary_writer_roundtrips_and_text_writers_fail_explicitly() {
        let grid = pattern_by_name("glider").or_invariant("glider fixture");
        let mut encoded = Vec::new();
        serialize_grid_to_writer(&grid, PersistenceFormat::HashLifeBinary, &mut encoded)
            .or_invariant("binary persistence should write");
        assert!(encoded.starts_with(HASHLIFE_BINARY_MAGIC.as_bytes()));
        assert_eq!(
            deserialize_grid_from_reader(Cursor::new(encoded))
                .or_invariant("binary persistence should read"),
            grid
        );
        assert!(serialize_grid(&grid, PersistenceFormat::HashLifeSnapshot).is_err());
        assert!(
            serialize_grid_to_writer(&grid, PersistenceFormat::HashLifeSnapshot, &mut Vec::new())
                .is_err()
        );
    }
}
