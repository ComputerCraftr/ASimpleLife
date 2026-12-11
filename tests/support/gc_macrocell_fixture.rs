use a_simple_life::bitgrid::BitGrid;
use std::fs::File;
use std::io::{BufWriter, Write};

pub(super) fn write_macrocell(
    g: &BitGrid,
    side: usize,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    if side < 8 || !side.is_power_of_two() {
        return Err("side must be a power of two at least 8".into());
    }
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "[M2] (two-state)\n#R B3/S23\n#G 0")?;
    let mut index = 0usize;
    let mut leaves = HashMap::<u64, usize>::new();
    let mut width = side / 8;
    let mut nodes = Vec::with_capacity(width * width);
    for ty in 0..width {
        for tx in 0..width {
            let mut bits = 0_u64;
            for y in 0..8 {
                for x in 0..8 {
                    if g.get(i64::try_from(tx * 8 + x)?, i64::try_from(ty * 8 + y)?) {
                        bits |= 1 << (y * 8 + x);
                    }
                }
            }
            if bits == 0 {
                nodes.push(0);
                continue;
            }
            let id = if let Some(id) = leaves.get(&bits) {
                *id
            } else {
                index += 1;
                leaves.insert(bits, index);
                for y in 0..8 {
                    for x in 0..8 {
                        write!(
                            out,
                            "{}",
                            if bits & (1 << (y * 8 + x)) != 0 {
                                '*'
                            } else {
                                '.'
                            }
                        )?;
                    }
                    if y != 7 {
                        write!(out, "$")?;
                    }
                }
                writeln!(out)?;
                index
            };
            nodes.push(id);
        }
    }
    let mut level = 4_u32;
    while width > 1 {
        let mut parents = HashMap::<[usize; 4], usize>::new();
        let mut next = Vec::with_capacity(width * width / 4);
        for y in 0..width / 2 {
            for x in 0..width / 2 {
                let at = y * 2 * width + x * 2;
                let children = [
                    nodes[at],
                    nodes[at + 1],
                    nodes[at + width],
                    nodes[at + width + 1],
                ];
                if children == [0; 4] {
                    next.push(0);
                    continue;
                }
                let id = if let Some(id) = parents.get(&children) {
                    *id
                } else {
                    index += 1;
                    parents.insert(children, index);
                    writeln!(
                        out,
                        "{level} {} {} {} {}",
                        children[0], children[1], children[2], children[3]
                    )?;
                    index
                };
                next.push(id);
            }
        }
        nodes = next;
        width /= 2;
        level += 1;
    }
    out.flush()?;
    Ok(())
}
