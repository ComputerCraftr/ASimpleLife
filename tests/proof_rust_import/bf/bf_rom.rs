//! Source-pinned structural import of the bounded QFT ROM table builder.
use syn::{Item, ItemFn};

// The accepted AST is deliberately closed: unrecognized source changes require
// a fresh lowering review rather than silently retaining the old HOL model.
const EXPECTED: &str = r###"fn operand(text: &str, bound: u32) -> Result<(u32, u32), String> {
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
"###;

fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let found = matches.next().ok_or_else(|| format!("missing {name}"))?;
    if matches.next().is_some() || found.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(found)
}

pub fn translate(source: &str) -> Result<String, String> {
    let actual = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected = syn::parse_file(EXPECTED).map_err(|e| e.to_string())?;
    for name in ["operand", "rev", "encode"] {
        let a = function(&actual, name)?;
        let b = function(&expected, name)?;
        if a.sig != b.sig || a.vis != b.vis || a.block != b.block {
            return Err(format!("unsupported QFT ROM {name} AST"));
        }
    }
    // Project the checked builder at a single program counter. A later
    // address write overwrites an earlier one. Abstract both in-place sorts
    // by a permutation of whole groups, never of the two columns separately.
    Ok(r#"
definition rust_bf_rom_row :: "bool list \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> bool list" where
  "rust_bf_rom_row op v1 m1 v2 m2 v3 m3 =
    rev op @ rev v1 @ rev m1 @ rev v2 @ rev m2 @ rev v3 @ rev m3"

fun rust_bf_blank :: "bool list \<Rightarrow> bool option list" where
  "rust_bf_blank [] = []"
| "rust_bf_blank (b # bs) =
    (if b \<or> bs = [] then map Some (b # bs) else None # rust_bf_blank bs)"

fun rust_bf_group :: "nat \<times> 'a \<Rightarrow> ('a \<times> nat list) list \<Rightarrow> ('a \<times> nat list) list" where
  "rust_bf_group p [] = [(snd p, [fst p])]"
| "rust_bf_group p (g # gs) =
    (if fst g = snd p then (fst g, snd g @ [fst p]) # gs
     else g # rust_bf_group p gs)"

definition rust_bf_groups :: "bool list list \<Rightarrow> (bool option list \<times> nat list) list" where
  "rust_bf_groups rows = foldl (\<lambda>gs p. rust_bf_group p gs) []
    (zip [0..<length rows] (map rust_bf_blank rows))"

fun rust_bf_address :: "('a \<times> nat list) list \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_bf_address [] pc = None"
| "rust_bf_address (g # gs) pc =
    (case rust_bf_address gs pc of Some h \<Rightarrow> Some (Suc h)
     | None \<Rightarrow> if pc \<in> set (snd g) then Some 0 else None)"

fun rust_bf_lsb :: "nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_bf_lsb 0 n = []"
| "rust_bf_lsb (Suc k) n = n mod 2 # rust_bf_lsb k (n div 2)"

fun rust_bf_scatter :: "('a \<times> nat list) list \<Rightarrow> nat \<Rightarrow> nat list option list \<Rightarrow> nat list option list" where
  "rust_bf_scatter [] h a = a"
| "rust_bf_scatter (g # gs) h a =
    rust_bf_scatter gs (Suc h)
      (foldl (\<lambda>v i. v[i := Some (rust_bf_lsb 10 h)]) a (snd g))"

definition rust_bf_addresses where
  "rust_bf_addresses n gs = rust_bf_scatter gs 0 (replicate n None)"

definition rust_bf_addr_bits :: "('a \<times> nat list) list \<Rightarrow> nat \<Rightarrow> nat list option" where
  "rust_bf_addr_bits gs pc = map_option (rust_bf_lsb 10) (rust_bf_address gs pc)"

definition rust_bf_word_at :: "(bool option list \<times> nat list) list \<Rightarrow> nat \<Rightarrow> bool option list" where
  "rust_bf_word_at gs h =
    (let w = fst (gs ! h) in if h < 10 then map (\<lambda>b. Some (b = Some True)) w else w)"
"#.into())
}
