//! Bounded expansion of the pinned eight-state QFT source Macrocell.
use std::collections::BTreeMap;

pub(super) type Cells = BTreeMap<(i32, i32), u8>;
const MAX_CELLS: usize = 2_000_000;

pub(super) fn decode(bytes: &[u8]) -> Result<Cells, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "QFT Macrocell is not UTF-8")?;
    let mut nodes: Vec<(u8, [usize; 4])> = vec![(0, [0; 4])];
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        if fields.len() != 5 || nodes.len() > 200_000 {
            return Err("invalid QFT Macrocell node".into());
        }
        let level: u8 = fields[0].parse().map_err(|_| "invalid QFT node level")?;
        if !(1..=30).contains(&level) {
            return Err("QFT node level out of bounds".into());
        }
        let mut refs = [0; 4];
        for (i, field) in fields[1..].iter().enumerate() {
            let value: usize = field.parse().map_err(|_| "invalid QFT node reference")?;
            if level == 1 {
                if value > 7 {
                    return Err("invalid Varlife state".into());
                }
            } else if value >= nodes.len() || (value != 0 && nodes[value].0 + 1 != level) {
                return Err("invalid QFT back-reference".into());
            }
            refs[i] = value;
        }
        nodes.push((level, refs));
    }
    let &(level, _) = nodes
        .last()
        .filter(|_| nodes.len() > 1)
        .ok_or("empty QFT Macrocell")?;
    let half = 1_i64 << (level - 1);
    // Golly M2 uses the southeast child origin (0, 1).
    let mut todo = vec![(nodes.len() - 1, -half, 1 - half)];
    let mut cells = Cells::new();
    while let Some((id, x, y)) = todo.pop() {
        if id == 0 {
            continue;
        }
        let (level, child) = nodes[id];
        let step = 1_i64 << (level - 1);
        for (q, entry) in child.into_iter().enumerate() {
            if entry == 0 {
                continue;
            }
            let px = x + if q % 2 == 1 { step } else { 0 };
            let py = y + if q >= 2 { step } else { 0 };
            if level == 1 {
                let x = i32::try_from(px).map_err(|_| "QFT coordinate overflow")?;
                let y = i32::try_from(py).map_err(|_| "QFT coordinate overflow")?;
                cells.insert(
                    (x, y),
                    u8::try_from(entry).map_err(|_| "invalid VarLife state")?,
                );
                if cells.len() > MAX_CELLS {
                    return Err("QFT source exceeds cell budget".into());
                }
            } else {
                todo.push((entry, px, py));
            }
        }
    }
    Ok(cells)
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn golly_origin_and_backreferences_are_checked() -> Result<(), String> {
        let cells = decode(b"[M2]\n#R Varlife\n1 1 2 3 4\n")?;
        assert_eq!(cells.get(&(-1, 0)), Some(&1));
        assert_eq!(cells.get(&(0, 0)), Some(&2));
        assert_eq!(cells.get(&(-1, 1)), Some(&3));
        assert_eq!(cells.get(&(0, 1)), Some(&4));
        assert!(decode(b"[M2]\n2 1 0 0 0\n").is_err());
        assert!(decode(b"[M2]\n1 0 0 0 8\n").is_err());
        Ok(())
    }
}
