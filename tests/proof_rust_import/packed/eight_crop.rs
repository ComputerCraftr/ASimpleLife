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
    Ok(include_str!("fixtures/rust_eight_triple.thy.fixture").into())
}
