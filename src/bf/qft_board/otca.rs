//! Build a compressed Conway Macrocell from the bounded QFT VarLife chart.
use std::collections::{BTreeMap, HashMap};
use std::io::Write;

pub(super) const TEMPLATE_SHA256: &str =
    "3acbe63004c7e4114c16278edca9303154732b879d56ca98f3d487b8611eda64";
const TEMPLATE_NODES: u32 = 5725;
const MAX_SOURCE_CELLS: usize = 1_000_000;
const MAX_OUTPUT_BYTES: usize = 32 * 1024 * 1024;
const VERIFIED_SELECTION: [i32; 4] = [-376, -529, 968, 2314];

/// Produce a source-pinned, shared M2 DAG; coordinates are the original chart.
pub(super) fn emit(
    cells: &BTreeMap<(i32, i32), u8>,
    selection: [i32; 4],
    template: &[u8],
) -> Result<Vec<u8>, String> {
    if selection != VERIFIED_SELECTION {
        return Err("QFT chart bounds do not match the verified OTCA layout".into());
    }
    if cells.is_empty() || cells.len() > MAX_SOURCE_CELLS {
        return Err("QFT chart cell count is outside the supported bound".into());
    }
    let [left, top, width, height] = selection;
    let adjusted_top = top - 7;
    let adjusted_height = height + 14;
    let mut layer = BTreeMap::<(u32, u32), u32>::new();
    for (&(x, y), &state) in cells {
        if state == 0 || state > 7 || x < left || x >= left + width || y < top || y >= top + height
        {
            return Err("QFT chart has an invalid cell or coordinate".into());
        }
        if state < 2 {
            continue;
        }
        // Each diagonal neighbour contributes a distinct bit to the pinned
        // template's 16-entry block for this multi-state cell.
        let mut diagonal = 0_u32;
        for (dx, dy, bit) in [(-1, -1, 1), (1, -1, 2), (-1, 1, 4), (1, 1, 8)] {
            if cells.contains_key(&(x + dx, y + dy)) {
                diagonal += bit;
            }
        }
        let node = 5598 + u32::from(state) * 16 + diagonal;
        if !(5630..=TEMPLATE_NODES).contains(&node) {
            return Err("QFT chart selects an invalid template node".into());
        }
        let px = u32::try_from(x - left).map_err(|_| "invalid chart x")?;
        let py = u32::try_from(y - adjusted_top).map_err(|_| "invalid chart y")?;
        if px >= 1024 || py >= u32::try_from(adjusted_height).map_err(|_| "invalid chart height")? {
            return Err("QFT chart exceeds the verified selection".into());
        }
        layer.insert((px, py), node);
    }
    let mut output = template.to_vec();
    let mut next = TEMPLATE_NODES + 1;
    let mut intern = HashMap::<(u32, [u32; 4]), u32>::new();
    // A chart cell is one level-11 template tile. The verified chart occupies
    // the upper-left 1024 by 4096 tiles of a centered level-23 M2 root.
    for level in 12..=23 {
        let mut parents = BTreeMap::<(u32, u32), [u32; 4]>::new();
        for ((x, y), child) in layer {
            let quadrant = usize::try_from((y % 2) * 2 + x % 2).map_err(|_| "invalid quadrant")?;
            parents.entry((x / 2, y / 2)).or_default()[quadrant] = child;
        }
        let mut next_layer = BTreeMap::new();
        for (position, children) in parents {
            let key = (level, children);
            let id = if let Some(&id) = intern.get(&key) {
                id
            } else {
                let line = format!(
                    "{level} {} {} {} {}\n",
                    children[0], children[1], children[2], children[3]
                );
                if output
                    .len()
                    .checked_add(line.len())
                    .is_none_or(|len| len > MAX_OUTPUT_BYTES)
                {
                    return Err("OTCA Macrocell output exceeds its bound".into());
                }
                output
                    .write_all(line.as_bytes())
                    .map_err(|e| e.to_string())?;
                let id = next;
                next = next.checked_add(1).ok_or("OTCA node count overflow")?;
                intern.insert(key, id);
                id
            };
            next_layer.insert(position, id);
        }
        layer = next_layer;
    }
    if layer.len() != 1 || !layer.contains_key(&(0, 0)) {
        return Err("QFT chart did not produce a single OTCA root".into());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{BTreeMap, TEMPLATE_SHA256, VERIFIED_SELECTION, emit};
    use crate::{RequiredExt, hashlife::HashLifeSession};

    #[test]
    #[ignore = "non-release exhaustive sweep: both RAM states and every diagonal mask with the pinned external devkit"]
    fn physical_ram_template_all_diagonals() {
        let devkit = std::env::var_os("ASL_QFT_DEVKIT").or_invariant("set ASL_QFT_DEVKIT");
        let template = super::super::pinned(
            &std::path::PathBuf::from(devkit).join("metatemplate11.mc"),
            TEMPLATE_SHA256,
        )
        .or_invariant("pinned two-state template");
        // State one participates in diagonal selection but emits no tile.
        // Space the markers far enough apart that collars cannot interfere.
        let mut cells = BTreeMap::new();
        for state in [6u8, 7] {
            for mask in 0..16 {
                let x = 337 + 16 * mask;
                let y = 239 + 16 * (i32::from(state) - 3);
                cells.insert((x, y), state);
                for bit in 0..4 {
                    if mask & (1 << bit) != 0 {
                        cells.insert((x + 2 * (bit % 2) - 1, y + 2 * (bit / 2) - 1), 1);
                    }
                }
            }
        }
        let board = emit(&cells, VERIFIED_SELECTION, &template).or_invariant("OTCA emission");
        let mut session = HashLifeSession::new();
        session
            .load_macrocell_reader(board.as_slice())
            .or_invariant("native M2 import");
        assert_eq!(session.generation(), 0);
        // Independent world coordinates from the QFT RAM calibration.
        for i in 0..16 {
            let x = -4_194_304 + 713 * 2048 + 530 + i * 32768;
            for (slot, expected) in [(3, true), (4, false)] {
                let y = -4_194_304 + 775 * 2048 + 105 + slot * 32768;
                assert_eq!(
                    session.sample_cell(x, y),
                    Some(expected),
                    "mask {i}, slot {slot}"
                );
            }
        }
    }
}
