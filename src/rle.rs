use std::io::Write;

pub const MAX_RLE_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const MAX_PATTERN_CELLS: u64 = 8 * 1024 * 1024;

#[derive(Debug)]
pub struct RlePattern {
    pub cells: Vec<(i64, i64)>,
    pub generation: u64,
}

pub fn parse_rle(text: &str) -> Result<RlePattern, String> {
    parse_rle_with_cell_limit(text, MAX_PATTERN_CELLS)
}

pub(crate) fn parse_rle_with_cell_limit(text: &str, max_cells: u64) -> Result<RlePattern, String> {
    let max_cells = max_cells.min(MAX_PATTERN_CELLS);
    if text.len() > MAX_RLE_BYTES {
        return Err("RLE input exceeds byte limit".into());
    }
    let (mut origin, mut generation) = ((0_i64, 0_i64), 0_u64);
    let mut seen_metadata = false;
    let (mut seen_pos, mut seen_gen) = (false, false);
    let mut comment_rule: Option<&str> = None;
    for line in text.lines().map(str::trim) {
        if let Some(rule) = line.strip_prefix("#r ")
            && comment_rule.replace(rule.trim()).is_some()
        {
            return Err("duplicate RLE comment rule".into());
        }
        if let Some(meta) = line.strip_prefix("#CXRLE") {
            if seen_metadata {
                return Err("duplicate XRLE metadata".into());
            }
            seen_metadata = true;
            for item in meta.split_whitespace() {
                if let Some(pos) = item.strip_prefix("Pos=") {
                    if seen_pos {
                        return Err("duplicate XRLE Pos".into());
                    }
                    seen_pos = true;
                    let (x, y) = pos.split_once(',').ok_or("invalid XRLE Pos")?;
                    origin = (
                        x.parse().map_err(|_| "invalid XRLE x")?,
                        y.parse().map_err(|_| "invalid XRLE y")?,
                    );
                } else if let Some(gen_text) = item.strip_prefix("Gen=") {
                    if seen_gen {
                        return Err("duplicate XRLE Gen".into());
                    }
                    seen_gen = true;
                    generation = gen_text.parse().map_err(|_| "invalid XRLE Gen")?;
                } else {
                    return Err("unsupported XRLE metadata".into());
                }
            }
        }
    }
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let header = lines
        .next()
        .ok_or_else(|| "missing RLE header".to_owned())?;
    let mut width = None;
    let mut height = None;
    let mut seen_rule = false;
    for field in header.split(',') {
        let (key, value) = field
            .split_once('=')
            .ok_or_else(|| "malformed RLE header".to_owned())?;
        match key.trim().to_ascii_lowercase().as_str() {
            "x" => {
                if width.is_some() {
                    return Err("duplicate RLE width".into());
                }
                width = Some(
                    value
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| "invalid RLE width".to_owned())?,
                )
            }
            "y" => {
                if height.is_some() {
                    return Err("duplicate RLE height".into());
                }
                height = Some(
                    value
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| "invalid RLE height".to_owned())?,
                )
            }
            "rule" if value.trim().eq_ignore_ascii_case("B3/S23") || value.trim() == "23/3" => {
                if seen_rule {
                    return Err("duplicate RLE rule".into());
                }
                seen_rule = true;
            }
            "rule" => return Err("only Conway B3/S23 patterns are accepted".into()),
            _ => return Err(format!("unknown RLE header field {:?}", key.trim())),
        }
    }
    if !seen_rule
        && comment_rule.is_some_and(|rule| !rule.eq_ignore_ascii_case("B3/S23") && rule != "23/3")
    {
        return Err("only Conway B3/S23 patterns are accepted".into());
    }
    let (width, height) = (
        width.ok_or_else(|| "missing RLE width".to_owned())?,
        height.ok_or_else(|| "missing RLE height".to_owned())?,
    );
    if width > i64::MAX.unsigned_abs() || height > i64::MAX.unsigned_abs() {
        return Err("RLE dimensions are out of range".into());
    }
    let body = lines.flat_map(|line| line.bytes().chain(std::iter::once(b'\n')));
    let mut cells = Vec::new();
    let (mut x, mut y, mut run) = (0_u64, 0_u64, 0_u64);
    let mut digits = false;
    let mut terminated = false;
    for byte in body {
        if byte.is_ascii_whitespace() {
            if digits {
                return Err("whitespace within RLE run".into());
            }
            continue;
        }
        if terminated {
            return Err("RLE pattern has data after ! terminator".into());
        }
        if byte.is_ascii_digit() {
            if !digits && byte == b'0' {
                return Err("leading zero RLE run".into());
            }
            digits = true;
            run = run
                .checked_mul(10)
                .and_then(|n| n.checked_add(u64::from(byte - b'0')))
                .ok_or_else(|| "RLE run length overflow".to_owned())?;
            continue;
        }
        if digits && run == 0 {
            return Err("zero RLE run".into());
        }
        if digits && byte == b'!' {
            return Err("RLE terminator cannot have a run length".into());
        }
        let count = if digits { run } else { 1 };
        run = 0;
        digits = false;
        match byte.to_ascii_lowercase() {
            b'b' | b'o' | b'.' | b'a' => {
                let end = x
                    .checked_add(count)
                    .ok_or_else(|| "RLE row overflow".to_owned())?;
                if y >= height || end > width {
                    return Err("RLE data exceeds declared dimensions".into());
                }
                if byte.eq_ignore_ascii_case(&b'o') || byte.eq_ignore_ascii_case(&b'a') {
                    let expanded = u64::try_from(cells.len())
                        .map_err(|_| "RLE live-cell count exceeds u64".to_owned())?
                        .checked_add(count)
                        .ok_or_else(|| "RLE live-cell count overflow".to_owned())?;
                    if expanded > max_cells {
                        return Err(format!("RLE live-cell count exceeds {max_cells}"));
                    }
                    let live_y =
                        i64::try_from(y).map_err(|_| "RLE y coordinate exceeds i64".to_owned())?;
                    for live_x in x..end {
                        let live_x = i64::try_from(live_x)
                            .map_err(|_| "RLE x coordinate exceeds i64".to_owned())?;
                        cells.push((
                            origin
                                .0
                                .checked_add(live_x)
                                .ok_or("RLE x coordinate overflow")?,
                            origin
                                .1
                                .checked_add(live_y)
                                .ok_or("RLE y coordinate overflow")?,
                        ));
                    }
                }
                x = end;
            }
            b'$' => {
                y = y
                    .checked_add(count)
                    .ok_or_else(|| "RLE row overflow".to_owned())?;
                x = 0;
                if y > height {
                    return Err("RLE data exceeds declared dimensions".into());
                }
            }
            b'!' if count == 1 => {
                terminated = true;
            }
            b'!' => return Err("RLE terminator cannot have a run length".into()),
            other => return Err(format!("invalid RLE token {:?}", char::from(other))),
        }
    }
    if digits {
        return Err("RLE ends with a run length".into());
    }
    cells.sort_unstable();
    cells.dedup();
    Ok(RlePattern { cells, generation })
}

/// Encode the complete bounded grid as XRLE, preserving its world origin and generation.
pub fn encode(grid: &crate::bitgrid::BitGrid, generation: u64) -> Result<String, String> {
    let mut bytes = Vec::new();
    write_grid(grid, generation, &mut bytes)?;
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

pub(crate) fn write_grid(
    grid: &crate::bitgrid::BitGrid,
    generation: u64,
    writer: &mut dyn Write,
) -> Result<(), String> {
    if u64::try_from(grid.population()).map_or(true, |count| count > MAX_PATTERN_CELLS) {
        return Err("RLE population exceeds limit".into());
    }
    let mut cells = grid.live_cells();
    cells.sort_unstable_by_key(|&(x, y)| (y, x));
    let bounds = if let (Some(first), Some(last)) = (cells.first(), cells.last()) {
        let min_x = cells.iter().map(|&(x, _)| x).min().ok_or("missing x")?;
        let max_x = cells.iter().map(|&(x, _)| x).max().ok_or("missing x")?;
        (min_x, first.1, max_x, last.1)
    } else {
        (0, 0, 0, 0)
    };
    let mut stream = Stream::new(writer, generation, bounds)?;
    for (x, y) in cells {
        stream.live_span(i128::from(x), i128::from(x) + 1, y)?;
    }
    stream.finish()
}

/// A row-major encoder with one pending live run and no occurrence buffer.
pub(crate) struct Stream<'a> {
    writer: &'a mut dyn Write,
    origin_x: i128,
    x: i128,
    y: i64,
    pending: Option<(i128, i128, i64)>,
    bytes: usize,
    column: usize,
}

impl<'a> Stream<'a> {
    pub(crate) fn new(
        writer: &'a mut dyn Write,
        generation: u64,
        (min_x, min_y, max_x, max_y): (i64, i64, i64, i64),
    ) -> Result<Self, String> {
        let width = i128::from(max_x) - i128::from(min_x) + 1;
        let height = i128::from(max_y) - i128::from(min_y) + 1;
        if width > i128::from(i64::MAX) || height > i128::from(i64::MAX) {
            return Err("RLE dimensions exceed limit".into());
        }
        let header = format!(
            "#CXRLE Pos={min_x},{min_y} Gen={generation}\nx = {width}, y = {height}, rule = B3/S23\n"
        );
        writer
            .write_all(header.as_bytes())
            .map_err(|error| error.to_string())?;
        Ok(Self {
            writer,
            origin_x: i128::from(min_x),
            x: i128::from(min_x),
            y: min_y,
            pending: None,
            bytes: header.len(),
            column: 0,
        })
    }

    pub(crate) fn live_span(&mut self, start: i128, end: i128, y: i64) -> Result<(), String> {
        debug_assert!(start < end);
        if let Some((_, pending_end, pending_y)) = &mut self.pending
            && *pending_y == y
            && *pending_end == start
        {
            *pending_end = end;
            return Ok(());
        }
        self.flush_span()?;
        self.pending = Some((start, end, y));
        Ok(())
    }

    fn flush_span(&mut self) -> Result<(), String> {
        let Some((start, end, y)) = self.pending.take() else {
            return Ok(());
        };
        debug_assert!(y >= self.y && (y > self.y || start >= self.x));
        if y > self.y {
            self.token(i128::from(y) - i128::from(self.y), b'$')?;
            self.y = y;
            self.x = self.origin_x;
        }
        if start > self.x {
            self.token(start - self.x, b'b')?;
        }
        self.token(end - start, b'o')?;
        self.x = end;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        self.flush_span()?;
        self.token(1, b'!')?;
        self.writer
            .write_all(b"\n")
            .map_err(|error| error.to_string())
    }

    fn token(&mut self, count: i128, symbol: u8) -> Result<(), String> {
        if !(1..=i128::from(i64::MAX)).contains(&count) {
            return Err("RLE count out of range".into());
        }
        let mut number = count;
        let mut buf = [0_u8; 22];
        let mut start = buf.len() - 1;
        buf[start] = symbol;
        if number != 1 {
            while number != 0 {
                start -= 1;
                let digit = u8::try_from(number % 10).map_err(|_| "RLE digit out of range")?;
                buf[start] = b'0' + digit;
                number /= 10;
            }
        }
        let len = buf.len() - start;
        if self.column + len > 70 {
            start -= 1;
            buf[start] = b'\n';
            self.column = 0;
        }
        let token = &buf[start..];
        if self.bytes + token.len() >= MAX_RLE_BYTES {
            return Err("RLE output exceeds byte limit".into());
        }
        self.writer
            .write_all(token)
            .map_err(|error| error.to_string())?;
        self.bytes += token.len();
        self.column += len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{encode, parse_rle};
    use crate::RequiredExt;
    #[test]
    fn xrle_position_generation_and_aliases() {
        let p = parse_rle("#CXRLE Pos=-3,7 Gen=42\nx = 3, y = 2, rule = 23/3\n.A.$2A")
            .or_invariant("XRLE");
        assert_eq!(p.cells, vec![(-3, 8), (-2, 7), (-2, 8)]);
        assert_eq!(p.generation, 42);
    }
    #[test]
    fn empty_zero_dimensions() {
        let p = parse_rle("x=0,y=0\n!").or_invariant("empty RLE");
        assert!(p.cells.is_empty());
    }
    #[test]
    fn malformed_and_foreign_rejected() {
        for input in [
            "x = 1, y = 1, rule = B36/S23\no!",
            "x = 1, y = 1\n2o!",
            "x = 1, y = 1\n0o!",
            "#CXRLE Pos=9223372036854775807,0\nx=2,y=1\n2o!",
            "x=1,y=1\no!x",
            "x=1,x=1,y=1\no!",
            "#r B36/S23\nx=1,y=1\no!",
            "x=1,y=1,rule=B3/S23,rule=B3/S23\no!",
            "#CXRLE Pos=0,0 Pos=1,1\nx=1,y=1\no!",
            "x=1,y=1\n01o!",
            "x=1,y=1\n1 o!",
        ] {
            assert!(parse_rle(input).is_err(), "{input}");
        }
    }
    #[test]
    fn export_roundtrip() {
        let grid = crate::bitgrid::BitGrid::from_cells(&[(-5, 9), (-3, 9), (7, 11)]);
        let text = encode(&grid, 99).or_invariant("encode");
        let parsed = parse_rle(&text).or_invariant("parse");
        assert_eq!(crate::bitgrid::BitGrid::from_cells(&parsed.cells), grid);
        assert_eq!(parsed.generation, 99);
    }
}
