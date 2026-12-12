//! Closed typed syntax lowering for the eight-tick packed row kernel.
use syn::{Item, parse_quote};

const TRIPLE: &str = r###"fn triple(a: u32, b: u32, c: u32) -> (u32, u32) {
    let pair = a ^ b;
    (pair ^ c, (a & b) | (pair & c))
}"###;

const NEXT_ROW: &str = r###"fn next_row(north: u32, center: u32, south: u32) -> u32 {
    let (n, n2) = triple(north << 1, north, north >> 1);
    let (s, s2) = triple(south << 1, south, south >> 1);
    let west = center << 1;
    let east = center >> 1;
    let (ones, carry) = triple(n, s, west ^ east);
    let horizontal = west & east;
    // Exactly one of the four carries means a total of two or three.
    let twos = (n2 ^ s2 ^ horizontal ^ carry) & !(n2 & s2) & !(horizontal & carry);
    twos & (ones | center)
}"###;

const CROP: &str = r###"fn crop(words: [u64; 16]) -> [u64; 4] {
    let mut rows = [0u32; 34];
    for (ty, tiles) in words.as_chunks::<4>().0.iter().enumerate() {
        let [a, b, c, d] = std::array::from_fn(|i| tiles[i].to_le_bytes());
        for y in 0..8 {
            rows[1 + 8 * ty + y] = u32::from_le_bytes([a[y], b[y], c[y], d[y]]);
        }
    }
    // Both buffers have a dead guard row above and below the live rows.
    let mut scratch = [0u32; 34];
    for _ in 0..4 {
        for i in 1..33 {
            scratch[i] = next_row(rows[i - 1], rows[i], rows[i + 1]);
        }
        for i in 1..33 {
            rows[i] = next_row(scratch[i - 1], scratch[i], scratch[i + 1]);
        }
    }
    std::array::from_fn(|q| {
        u64::from_le_bytes(std::array::from_fn(|y| {
            rows[9 + 8 * (q / 2) + y].to_le_bytes()[1 + q % 2]
        }))
    })
}"###;

fn verify(file: &syn::File, name: &str, expected: &str, inline: bool) -> Result<(), String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    let expected: syn::ItemFn = syn::parse_str(expected).map_err(|e| format!("{name}: {e}"))?;
    let attrs: Vec<syn::Attribute> = if inline {
        vec![parse_quote!(#[inline])]
    } else {
        vec![]
    };
    if found.next().is_some()
        || f.attrs != attrs
        || f.sig != expected.sig
        || f.block != expected.block
    {
        return Err(format!("unsupported {name}"));
    }
    Ok(())
}
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    verify(&file, "triple", TRIPLE, true)?;
    verify(&file, "next_row", NEXT_ROW, true)?;
    verify(&file, "crop", CROP, false)?;
    Ok(r#"definition rust_eight_triple :: "32 word \<Rightarrow> 32 word \<Rightarrow> 32 word \<Rightarrow> (32 word \<times> 32 word)" where
  "rust_eight_triple a b c = ((a XOR b) XOR c, (a AND b) OR ((a XOR b) AND c))"
definition rust_eight_row :: "32 word \<Rightarrow> 32 word \<Rightarrow> 32 word \<Rightarrow> 32 word" where
  "rust_eight_row north center south =
    (let n = rust_eight_triple (push_bit 1 north) north (drop_bit 1 north);
         s = rust_eight_triple (push_bit 1 south) south (drop_bit 1 south);
         west = push_bit 1 center; east = drop_bit 1 center;
         pair = rust_eight_triple (fst n) (fst s) (west XOR east);
         horizontal = west AND east;
         twos = (((snd n XOR snd s) XOR horizontal) XOR snd pair) AND NOT (snd n AND snd s) AND NOT (horizontal AND snd pair)
     in twos AND (fst pair OR center))"
definition rust_eight_row_input :: "64 word list \<Rightarrow> nat \<Rightarrow> 32 word" where
  "rust_eight_row_input words y =
    (let byte = \<lambda>column. (ucast (drop_bit (8*(y mod 8)) (words ! (4*(y div 8)+column))) :: 8 word)
     in (ucast (byte 0) :: 32 word) OR push_bit 8 (ucast (byte 1)) OR push_bit 16 (ucast (byte 2)) OR push_bit 24 (ucast (byte 3)))"
definition rust_eight_rows_init :: "64 word list \<Rightarrow> 32 word list" where
  "rust_eight_rows_init words = map (\<lambda>i. if i = 0 \<or> i = 33 then 0 else rust_eight_row_input words (i - 1)) [0..<34]"
definition rust_eight_rows_step :: "32 word list \<Rightarrow> 32 word list" where
  "rust_eight_rows_step rows = map (\<lambda>i. if i = 0 \<or> i = 33 then 0 else rust_eight_row (rows ! (i-1)) (rows ! i) (rows ! (i+1))) [0..<34]"
fun rust_eight_rows_ticks :: "nat \<Rightarrow> 32 word list \<Rightarrow> 32 word list" where
  "rust_eight_rows_ticks 0 rows = rows"
| "rust_eight_rows_ticks (Suc n) rows = rust_eight_rows_ticks n (rust_eight_rows_step rows)"
definition rust_eight_pack :: "32 word list \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_eight_pack rows q = foldl (\<lambda>acc y. acc OR push_bit (8*y) (ucast (ucast (drop_bit (8*(1+q mod 2)) (rows ! (9+8*(q div 2)+y))) :: 8 word) :: 64 word)) 0 [0..<8]"
definition rust_eight_crop :: "64 word list \<Rightarrow> 64 word list" where
  "rust_eight_crop words = map (rust_eight_pack (rust_eight_rows_ticks 8 (rust_eight_rows_init words))) [0..<4]"
"#.into())
}
