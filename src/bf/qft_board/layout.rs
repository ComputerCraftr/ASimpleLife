//! Native layout of the pinned QFT-devkit's VarLife ROM and RAM.
//!
//! The supplied devkit remains external. Its pattern strings are treated as
//! data only, after a digest check; no Python code is executed. The layout is
//! derived from QFT-devkit revision 8a2789c89e526a593fb56edab508ed56a6321c20
//! (MIT, copyright Hikaru Ikuta); see the supplied devkit LICENSE.
#[path = "layout/macrocell.rs"]
mod macrocell;
#[path = "layout/rom.rs"]
mod rom;

use macrocell::Cells;
use std::path::Path;

const SOURCE_SHA: &str = "53803eabdf12b71f4cd1b13cf9d7767472c3504e4c364501d0b8c8666124d1ba";
const BOARD_SHA: &str = "80fdbb2d5fa974f2eed3261aa68d6e5083df39d25e06a85e093fb86fa07809b4";
use super::pinned;

type Pattern = Vec<(i32, i32, u8)>;

fn patterns(source: &[u8]) -> Result<Vec<Pattern>, String> {
    let text = std::str::from_utf8(source).map_err(|_| "invalid QFT source encoding")?;
    let mut remaining = text;
    let mut out = Vec::new();
    while let Some(pos) = remaining.find("pattern(\"") {
        remaining = &remaining[pos + "pattern(".len()..];
        let (quotes, start) = if remaining.starts_with("\"\"\"") {
            ("\"\"\"", 3)
        } else {
            ("\"", 1)
        };
        let body = &remaining[start..];
        let end = body.find(quotes).ok_or("unterminated pinned pattern")?;
        out.push(parse_pattern(&body[..end])?);
        remaining = &body[end + quotes.len()..];
    }
    if out.len() != 18 {
        return Err("unexpected pinned QFT pattern count".into());
    }
    Ok(out)
}

fn parse_pattern(text: &str) -> Result<Pattern, String> {
    let mut x = 0_i32;
    let mut y = 0_i32;
    let mut count = 0_i32;
    let mut out = Vec::new();
    for b in text.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b.is_ascii_digit() {
            count = count
                .checked_mul(10)
                .and_then(|n| n.checked_add(i32::from(b - b'0')))
                .ok_or("pattern count overflow")?;
            continue;
        }
        let n = if count == 0 { 1 } else { count };
        count = 0;
        if n > 4096 || x > 4096 || y > 4096 || out.len() > 65536 {
            return Err("QFT component exceeds the pinned pattern bounds".into());
        }
        match b {
            b'$' => {
                y += n;
                x = 0;
            }
            b'!' => return Ok(out),
            b'.' | b'b' => x += n,
            b'o' | b'A'..=b'G' => {
                let value = if b == b'o' { 1 } else { b - b'A' + 1 };
                for _ in 0..n {
                    out.push((x, y, value));
                    x += 1;
                }
            }
            _ => return Err("unsupported pinned QFT pattern".into()),
        }
    }
    Err("unterminated QFT pattern".into())
}

fn draw(cells: &mut Cells, pattern: &Pattern, x: i32, y: i32, and: bool) {
    for &(dx, dy, v) in pattern {
        let p = (x + dx, y + dy);
        if and {
            let new = cells.get(&p).copied().unwrap_or(0) & v;
            if new == 0 {
                cells.remove(&p);
            } else {
                cells.insert(p, new);
            }
        } else {
            cells.insert(p, v);
        }
    }
}
fn offset(n: usize) -> i32 {
    use crate::RequiredExt;
    i32::try_from(n).or_invariant("QFT offset within bounded ROM or RAM")
}
fn tile(
    cells: &mut Cells,
    p: &Pattern,
    (x, y): (i32, i32),
    (dx, dy): (i32, i32),
    (nx, ny): (usize, usize),
    and: bool,
) {
    for row in 0..ny {
        for col in 0..nx {
            draw(cells, p, x + dx * offset(col), y + dy * offset(row), and);
        }
    }
}

/// Build a bounded VarLife board and its unadjusted physical live rectangle.
pub(super) fn build(devkit: &Path, program: &str, input: u8) -> Result<(Cells, [i32; 4]), String> {
    let tables = rom::encode(program)?;
    let src = pinned(&devkit.join("QFT_prep_rom_ram_hashedrom.py"), SOURCE_SHA)?;
    let base = pinned(&devkit.join("QFT_hashedrom_v11.mc"), BOARD_SHA)?;
    let p = patterns(&src)?;
    let mut cells = macrocell::decode(&base)?;
    // Two ROM bodies: stable hash-code order, followed by address-to-hash.
    for (x, rows) in [(-313, &tables.words), (191, &tables.addresses)] {
        for (row, bits) in rows.iter().enumerate() {
            for (bit, b) in bits.bytes().enumerate() {
                if b == b'0' || b == b'1' {
                    draw(
                        &mut cells,
                        &p[usize::from(b - b'0')],
                        x + 8 * offset(bit),
                        40 - 8 * offset(row),
                        false,
                    );
                }
            }
        }
    }
    let n = tables.words.len();
    let m = tables.addresses.len();
    tile(&mut cells, &p[7], (103, 32), (8, -8), (1, n - 1), false);
    tile(&mut cells, &p[8], (15, 40), (8, -8), (1, n), false);
    rom_multiplexer(&mut cells, &p, 23, n, 10);
    rom_multiplexer(&mut cells, &p, 279, m, 12);
    tile(&mut cells, &p[7], (375, 32), (8, -8), (1, m - 1), false);
    tile(&mut cells, &p[8], (271, 40), (8, -8), (1, m), false);
    // The fixed 96-address positive RAM plus one negative row.
    tile(&mut cells, &p[14], (328, 232), (16, 16), (16, 97), false);
    tile(&mut cells, &p[15], (320, 232), (8, 16), (1, 97), false);
    tile(&mut cells, &p[16], (232, 232), (8, 16), (1, 97), false);
    tile(&mut cells, &p[17], (144, 248), (8, 16), (1, 96), false);
    ram_multiplexer(&mut cells, &p, 152, true);
    ram_multiplexer(&mut cells, &p, 240, false);
    for slot in [3, 4, 5] {
        for bit in 0..16 {
            for dx in 0..2 {
                let point = (337 + 16 * bit + dx, 239 + 16 * slot);
                if cells.get(&point) != Some(&6) {
                    return Err("unexpected QFT initial register layout".into());
                }
            }
        }
    }
    for bit in 0..16 {
        let value = if (u16::from(input) >> (15 - bit)) & 1 == 1 {
            7
        } else {
            6
        };
        for dx in 0..2 {
            cells.insert((337 + 16 * bit + dx, 239 + 3 * 16), value);
        }
    }
    let min_x = cells.keys().map(|p| p.0).min().ok_or("empty QFT board")?;
    let max_x = cells.keys().map(|p| p.0).max().ok_or("empty QFT board")?;
    let min_y = cells.keys().map(|p| p.1).min().ok_or("empty QFT board")?;
    let max_y = cells.keys().map(|p| p.1).max().ok_or("empty QFT board")?;
    let rect = [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1];
    if rect != [-376, -529, 968, 2314] {
        return Err(format!("unsupported QFT board layout: {rect:?}"));
    }
    Ok((cells, rect))
}

fn rom_multiplexer(cells: &mut Cells, p: &[Pattern], x: i32, rows: usize, bits: usize) {
    for row in 0..rows {
        for bit in 0..bits {
            let value = (row >> bit) & 1;
            draw(
                cells,
                &p[2 + value],
                x + 8 * offset(bit),
                40 - 8 * offset(row),
                false,
            );
        }
    }
    tile(
        cells,
        &p[6],
        (x, 40 - 8 * offset(rows - 1) - 1),
        (8, -1),
        (bits, 1),
        false,
    );
}
fn ram_multiplexer(cells: &mut Cells, p: &[Pattern], x: i32, left: bool) {
    for row in 0..97 {
        let address = if row < 11 {
            row
        } else if row == 11 {
            1023
        } else {
            row - 1
        };
        for bit in 0..10 {
            let value = (address >> (9 - bit)) & 1;
            let idx = if left { 11 + value } else { 9 + value };
            draw(cells, &p[idx], x + 8 * bit, 233 + 16 * offset(row), false);
        }
    }
    if left {
        tile(
            cells,
            &p[13],
            (x + 3, 233 + 16 * 97 + 15),
            (8, -1),
            (10, 1),
            true,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::parse_pattern;

    #[test]
    fn multistate_pattern_decoding_is_bounded_and_exact() -> Result<(), String> {
        let pattern = parse_pattern("2bB$2.D!ignored")?;
        assert_eq!(pattern, vec![(2, 0, 2), (2, 1, 4)]);
        assert!(parse_pattern("2bB").is_err());
        assert!(parse_pattern("3Z!").is_err());
        assert!(parse_pattern("2147483647B!").is_err());
        assert!(parse_pattern("999999999999999999999999B!").is_err());
        Ok(())
    }
}
