//! Source-pinned typed projections of the selected shortcut receipt and fallback.
use syn::{Item, parse_quote};

const EXPECTED_FIRST: &str = include_str!("fixtures/first_hit.rs.fixture");

const EXPECTED_FALLBACK: &str = r###"pub(super) fn first_hit_or_fallback(
    words: [u64; 16],
    demand: through_glider::Demand,
) -> Option<(through_glider::FirstHit, bool)> {
    first_hit(words, demand)
        .map(|hit| (hit, true))
        .or_else(|| through_glider::first_hit(words, demand).map(|hit| (hit, false)))
}"###;

pub fn render(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected_truth: syn::ItemConst = parse_quote!(
        const CHANNEL_TRUTH: [u16; 4] = [0xaaaa, 0xcccc, 0xf0f0, 0xff00];
    );
    let truths: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "CHANNEL_TRUTH" => Some(c),
            _ => None,
        })
        .collect();
    if !matches!(truths.as_slice(), [truth] if **truth == expected_truth) {
        return Err("encoded shortcut truth changed".into());
    }
    for (name, text) in [
        ("first_hit", EXPECTED_FIRST),
        ("first_hit_or_fallback", EXPECTED_FALLBACK),
    ] {
        let expected: syn::ItemFn =
            syn::parse_str(text).map_err(|e| format!("invalid pinned {name}: {e}"))?;
        let found: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .collect();
        let [actual] = found.as_slice() else {
            return Err(format!("ambiguous {name}"));
        };
        if actual.attrs.iter().any(|a| !a.path().is_ident("doc"))
            || actual.sig != expected.sig
            || actual.vis != expected.vis
            || actual.block != expected.block
        {
            return Err(format!("encoded shortcut changed: {name}"));
        }
    }
    Ok(include_str!("fixtures/rust_shortcut_selected.thy.fixture").to_string())
}
