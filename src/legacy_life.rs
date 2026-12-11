//! Bounded readers for Golly's legacy two-state formats.
use std::io::{BufRead, BufReader, Read};

use crate::bitgrid::BitGrid;

const MAX_CHUNKS: usize = 131_072;

pub(crate) fn read(reader: impl Read, coordinate_format: bool) -> Result<BitGrid, String> {
    let mut reader = BufReader::new(reader);
    let mut grid =
        BitGrid::try_with_chunk_capacity(16).map_err(|_| "cannot allocate legacy pattern")?;
    let mut bytes = Vec::new();
    let mut consumed = 0_usize;
    let mut row = 0_i64;
    let mut started = false;
    let mut header = false;
    let mut rule = false;
    let mut records = 0_u64;
    loop {
        bytes.clear();
        let remaining = crate::rle::MAX_RLE_BYTES.saturating_sub(consumed);
        (&mut reader)
            .take(u64::try_from(remaining + 1).map_err(|e| e.to_string())?)
            .read_until(b'\n', &mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.is_empty() {
            break;
        }
        consumed = consumed
            .checked_add(bytes.len())
            .ok_or("legacy input overflow")?;
        if consumed > crate::rle::MAX_RLE_BYTES {
            return Err("legacy pattern exceeds byte limit".into());
        }
        let line = std::str::from_utf8(&bytes)
            .map_err(|_| "legacy pattern is not UTF-8")?
            .trim_end_matches(['\n', '\r']);
        if coordinate_format {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if !header {
                if line != "#Life 1.06" {
                    return Err("expected #Life 1.06 header".into());
                }
                header = true;
                continue;
            }
            if line.starts_with('#') {
                let mut parts = line.split_whitespace();
                match parts.next().ok_or("missing directive")? {
                    "#R" | "#r" => {
                        if rule {
                            return Err("duplicate legacy rule".into());
                        }
                        rule = true;
                        let value = parts.next().ok_or("missing legacy rule")?;
                        if parts.next().is_some()
                            || (!value.eq_ignore_ascii_case("B3/S23") && value != "23/3")
                        {
                            return Err("only Conway B3/S23 patterns are accepted".into());
                        }
                    }
                    "#C" | "#D" | "#N" | "#O" | "#" => {}
                    _ => return Err("unsupported Life directive; convert to XRLE or .hldb".into()),
                }
                continue;
            }
            let mut parts = line.split_whitespace();
            let x = parts
                .next()
                .ok_or("missing x coordinate")?
                .parse()
                .map_err(|_| "invalid x coordinate")?;
            let y = parts
                .next()
                .ok_or("missing y coordinate")?
                .parse()
                .map_err(|_| "invalid y coordinate")?;
            if parts.next().is_some() {
                return Err("extra coordinate data".into());
            }
            add(&mut grid, x, y, &mut records)?;
        } else {
            if !started && line.is_empty() {
                continue;
            }
            if line.starts_with('!') {
                if started {
                    return Err("plaintext comments must precede rows".into());
                }
                continue;
            }
            started = true;
            for (x, value) in line.bytes().enumerate() {
                match value {
                    b'.' => {}
                    b'O' => add(
                        &mut grid,
                        i64::try_from(x).map_err(|_| "plaintext row is too wide")?,
                        row,
                        &mut records,
                    )?,
                    _ => return Err("invalid plaintext cell".into()),
                }
            }
            row = row.checked_add(1).ok_or("plaintext has too many rows")?;
        }
    }
    if coordinate_format && !header {
        return Err("expected #Life 1.06 header".into());
    }
    Ok(grid)
}

fn add(grid: &mut BitGrid, x: i64, y: i64, records: &mut u64) -> Result<(), String> {
    *records = records.checked_add(1).ok_or("legacy population overflow")?;
    if *records > crate::rle::MAX_PATTERN_CELLS {
        return Err("legacy population exceeds limit".into());
    }
    let (cx, cy) = (x.div_euclid(8), y.div_euclid(8));
    let bit =
        u32::try_from(y.rem_euclid(8) * 8 + x.rem_euclid(8)).map_err(|_| "invalid cell offset")?;
    let previous = grid.chunk_bits(cx, cy);
    if previous == 0 && grid.chunk_count() >= MAX_CHUNKS {
        return Err("legacy sparse chunk limit exceeded; use .hldb".into());
    }
    grid.try_set_chunk_bits(cx, cy, previous | (1_u64 << bit))
        .map_err(|_| "cannot allocate legacy pattern".into())
}

#[cfg(test)]
mod tests {
    use super::read;
    use crate::RequiredExt;

    #[test]
    fn rejects_oversized_stream_and_sparse_chunk_excess() {
        use std::io::Read as _;
        assert!(
            read(
                std::io::repeat(b'.')
                    .take(u64::try_from(crate::rle::MAX_RLE_BYTES + 1).or_invariant("limit")),
                false
            )
            .is_err()
        );
        use std::fmt::Write as _;
        let mut input = String::from("#Life 1.06\n");
        for x in 0..=super::MAX_CHUNKS {
            writeln!(input, "{} 0", x * 8).or_invariant("fixture record");
        }
        assert!(read(input.as_bytes(), true).is_err());
    }

    #[test]
    fn reads_coordinate_and_plaintext_patterns() {
        let coordinates =
            read(&b"\n#Life 1.06\n-3 4\n9 -5\n"[..], true).or_invariant("legacy import");
        assert!(coordinates.get(-3, 4));
        assert!(coordinates.get(9, -5));
        let plaintext =
            read(&b"\n!Name: offset\n.O\n\nO.\n"[..], false).or_invariant("plaintext import");
        assert!(plaintext.get(1, 0));
        assert!(plaintext.get(0, 2));
        assert!(read(&b"#Life 1.06\n#R\tB36/S23\n0 0\n"[..], true).is_err());
        assert!(read(&b"#Life 1.06\n#P 1 2\n0 0\n"[..], true).is_err());
        assert!(read(&b"!Name: bad\n.X\n"[..], false).is_err());
        assert!(read(&b"#Life 1.06\n99999999999999999999999 1\n"[..], true).is_err());
    }
}
