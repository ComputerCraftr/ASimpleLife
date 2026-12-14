//! Encode checked QFTASM as the pinned devkit's two ROM tables.

pub(super) struct Tables {
    pub words: Vec<String>,
    pub addresses: Vec<String>,
}

fn operand(text: &str, bound: u32) -> Result<(u32, u32), String> {
    let (mode, digits) = match text.as_bytes().first() {
        Some(b'A') => (1, &text[1..]),
        Some(b'B') => (2, &text[1..]),
        Some(b'C') => (3, &text[1..]),
        _ => (0, text),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid QFT operand".into());
    }
    let value: u32 = digits.parse().map_err(|_| "QFT operand overflow")?;
    if value > bound {
        return Err("QFT operand exceeds encoding width".into());
    }
    Ok((mode, value))
}
fn rev(value: u32, width: usize) -> String {
    format!("{value:0width$b}").chars().rev().collect()
}

pub(super) fn encode(rom: &str) -> Result<Tables, String> {
    if rom.len() > 512 * 1024 || !rom.is_ascii() {
        return Err("invalid QFTASM size or encoding".into());
    }
    let mut lines: Vec<String> = rom.lines().map(str::to_owned).collect();
    if lines.is_empty() {
        return Err("QFTASM instruction count out of bounds".into());
    }
    // A taller ROM moves the calibrated OTCA readout relative to the root.
    if lines.len() > 72 {
        return Err(
            "QFT board layout supports at most 72 instructions including delay slots".into(),
        );
    }
    if lines.len() < 72 {
        let n = lines.len();
        if n < 2
            || lines[n - 2] != format!("{}. MNZ 128 65534 0", n - 2)
            || lines[n - 1] != format!("{}. MNZ 0 0 0", n - 1)
        {
            return Err("short QFTASM needs HALT and delay slot".into());
        }
        lines.extend((n..72).map(|i| format!("{i}. MNZ 0 0 0")));
    }
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let code = line.split(';').next().unwrap_or("");
        let parts: Vec<_> = code.split_ascii_whitespace().collect();
        if parts.len() != 5 || parts[0] != format!("{index}.") {
            return Err("invalid or noncontiguous QFTASM".into());
        }
        let op = match parts[1] {
            "MNZ" => 0,
            "MLZ" => 1,
            "ADD" => 2,
            "SUB" => 3,
            "SRU" => 4,
            "SRE" => 5,
            "XOR" => 6,
            "ANT" => 7,
            _ => return Err("invalid QFT opcode".into()),
        };
        let (m1, v1) = operand(parts[2], 255)?;
        let (m2, v2) = operand(parts[3], 65535)?;
        let (m3, v3) = operand(parts[4], 255)?;
        let bits = format!(
            "{}{}{}{}{}{}{}",
            rev(op, 3),
            rev(v1, 8),
            rev(m1, 2),
            rev(v2, 16),
            rev(m2, 2),
            rev(v3, 8),
            rev(m3, 2)
        );
        let digits = bits.trim_start_matches('0');
        // Only omit leading zeros; a completely zero word retains its final bit.
        let digits = if digits.is_empty() { "0" } else { digits };
        let word = format!("{digits:>width$}", width = bits.len());
        if let Some((_, indices)) = groups.iter_mut().find(|(key, _)| key == &word) {
            indices.push(index);
        } else {
            groups.push((word, vec![index]));
        }
    }
    if groups.len() > 1024 {
        return Err("too many QFT hashed instructions".into());
    }
    groups.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
    if groups.len() > 10 {
        groups[10..].sort_by(|a, b| b.0.cmp(&a.0));
    }
    let mut addresses = vec![String::new(); lines.len()];
    let mut words = Vec::with_capacity(groups.len());
    for (hash, (mut word, indices)) in groups.into_iter().enumerate() {
        let hashbits = rev(u32::try_from(hash).map_err(|_| "QFT hash overflow")?, 10);
        for index in indices {
            addresses[index] = hashbits.clone();
        }
        if hash < 10 {
            word = word.replace(' ', "0");
        }
        words.push(word);
    }
    // Preserve a strict cap before the expensive board construction.
    if addresses.iter().any(String::is_empty) {
        return Err("invalid QFT ROM tables".into());
    }
    Ok(Tables { words, addresses })
}

#[cfg(test)]
mod tests {
    use super::encode;
    #[test]
    fn rom_has_41_physical_columns_and_noop_padding() -> Result<(), String> {
        let rom = encode("0. MNZ 128 65534 0\n1. MNZ 0 0 0\n")?;
        assert_eq!(rom.words[0], "0".repeat(41));
        assert_eq!(rom.addresses.len(), 72);
        assert_eq!(rom.addresses[0], "1000000000");
        assert!(rom.addresses[1..].iter().all(|x| x == "0000000000"));
        assert!(encode(&"0. MNZ 0 0 0\n".repeat(73)).is_err());
        Ok(())
    }
}
