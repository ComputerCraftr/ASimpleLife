//! Independent cell-by-cell oracle for the H1 importer.

pub(super) fn reference_h1(bits: u64) -> Result<[u64; 5], String> {
    let mut result = [0_u64; 5];
    for y in 0_i32..8 {
        for x in 0_i32..8 {
            let index = u32::try_from(y * 8 + x).map_err(|e| e.to_string())?;
            let mask = 1_u64.checked_shl(index).ok_or("cell index")?;
            let alive = bits & mask != 0;
            let mut count = 0_u8;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    let nx = x + dx;
                    let ny = y + dy;
                    if (dx != 0 || dy != 0) && (0..8).contains(&nx) && (0..8).contains(&ny) {
                        let shift = u32::try_from(ny * 8 + nx).map_err(|e| e.to_string())?;
                        if bits & 1_u64.checked_shl(shift).ok_or("neighbor index")? != 0 {
                            count += 1;
                        }
                    }
                }
            }
            if x == 0 || x == 7 || y == 0 || y == 7 {
                if alive {
                    result[0] |= mask;
                }
                let capped = count.min(4);
                for bit in 0_u8..3 {
                    if capped & (1_u8 << bit) != 0 {
                        result[usize::from(bit) + 1] |= mask;
                    }
                }
            } else if count == 3 || (alive && count == 2) {
                result[4] |= mask;
            }
        }
    }
    Ok(result)
}
