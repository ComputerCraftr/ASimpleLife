//! Source-pinned typed projections of the selected shortcut receipt and fallback.
use syn::{Item, parse_quote};

const EXPECTED_FIRST: &str = r###"pub(super) fn first_hit(
    words: [u64; 16],
    demand: through_glider::Demand,
) -> Option<through_glider::FirstHit> {
    if demand.modulus != 8 || demand.covector != [1, -1, 0, 0] {
        return None;
    }
    let source_mask = through_glider::authenticate_demand(words, demand)?;
    let encoded = demand.frames.map(port_transport::encoded_chart);
    let first = encoded[0].map_or(demand.frames[0], |(_, chart)| chart);
    let second = encoded[1].map_or(demand.frames[1], |(_, chart)| chart);
    let pos = usize::from(*first.first()?);
    let neg = usize::from(*first.get(1)?);
    let pos2 = usize::from(*first.get(usize::from(*second.first()?))?);
    let neg2 = usize::from(*first.get(usize::from(*second.get(1)?))?);
    let p = *CHANNEL_TRUTH.get(pos)?;
    let n = *CHANNEL_TRUTH.get(neg)?;
    let p2 = *CHANNEL_TRUTH.get(pos2)?;
    let n2 = *CHANNEL_TRUTH.get(neg2)?;
    let first_no_hit = match demand.prior {
        1 => !p & n,
        7 => p & !n,
        _ => 0,
    };
    let second_no_hit = first_no_hit & !(p2 ^ n2);
    let selected = 1_u16 << source_mask;
    let delta = i16::from(u8::from(p & selected != 0)) - i16::from(u8::from(n & selected != 0));
    let delta2 = i16::from(u8::from(p2 & selected != 0)) - i16::from(u8::from(n2 & selected != 0));
    let first_value = (i16::try_from(demand.prior).ok()? + delta).rem_euclid(8);
    let second_value = (first_value + delta2).rem_euclid(8);
    let values = [
        u16::try_from(first_value).ok()?,
        u16::try_from(second_value).ok()?,
    ];
    let first_hit = if values[0] != 0 {
        Some(0)
    } else if values[1] != 0 {
        Some(1)
    } else {
        None
    };
    let encoded_powers = match encoded {
        [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
        _ => None,
    };
    #[cfg(test)]
    FAST_HITS.with(|hits| hits.set(hits.get().saturating_add(1)));
    Some(through_glider::FirstHit {
        source_mask,
        values,
        no_hit_masks: [first_no_hit, second_no_hit],
        first_hit,
        encoded_powers,
    })
}"###;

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
