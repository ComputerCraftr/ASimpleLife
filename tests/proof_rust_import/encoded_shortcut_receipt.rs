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
    Ok(r#"
definition rust_shortcut_selected :: "nat \<Rightarrow> nat \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word)" where
  "rust_shortcut_selected prior inlet p n p2 n2 =
    (let d = (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0);
         e = (if bit p2 inlet then 1 else 0) - (if bit n2 inlet then 1 else 0);
         first = (int prior + d) mod 8; second = (first + e) mod 8
     in (of_int first, of_int second))"
definition rust_shortcut_selected_frames :: "nat \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> (16 word \<times> 16 word)" where
  "rust_shortcut_selected_frames prior inlet f g =
    rust_shortcut_selected prior inlet (rust_shortcut_truth ! unat (f ! 0))
      (rust_shortcut_truth ! unat (f ! 1))
      (rust_shortcut_truth ! unat (f ! unat (g ! 0)))
      (rust_shortcut_truth ! unat (f ! unat (g ! 1)))"
definition rust_shortcut_masks_frames :: "nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> (16 word \<times> 16 word)" where
  "rust_shortcut_masks_frames prior f g =
    rust_shortcut_masks prior (rust_shortcut_truth ! unat (f ! 0))
      (rust_shortcut_truth ! unat (f ! 1))
      (rust_shortcut_truth ! unat (f ! unat (g ! 0)))
      (rust_shortcut_truth ! unat (f ! unat (g ! 1)))"
definition rust_shortcut_powers :: "8 word option \<Rightarrow> 8 word option \<Rightarrow> 8 word list option" where
  "rust_shortcut_powers a b = (case (a,b) of (Some x, Some y) \<Rightarrow> Some [x,y,(x+y) mod 12] | _ \<Rightarrow> None)"
definition rust_shortcut_fallback :: "'a option \<Rightarrow> 'a option \<Rightarrow> ('a \<times> bool) option" where
  "rust_shortcut_fallback shortcut fallback = (case shortcut of Some hit \<Rightarrow> Some (hit,True) | None \<Rightarrow> map_option (\<lambda>hit. (hit,False)) fallback)"
definition rust_shortcut_source_receipt :: "bool \<Rightarrow> 64 word list \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> (8 word \<times> (16 word \<times> 16 word) \<times> (16 word \<times> 16 word) \<times> 8 word option \<times> 8 word list option) option" where
  "rust_shortcut_source_receipt admitted words prior first second =
    (if \<not> admitted then None else case rust_source_authenticate words of None \<Rightarrow> None
     | Some inlet \<Rightarrow>
       (let f = (case rust_encoded_chart first of None \<Rightarrow> first | Some (_,chart) \<Rightarrow> chart);
            g = (case rust_encoded_chart second of None \<Rightarrow> second | Some (_,chart) \<Rightarrow> chart);
            values = rust_shortcut_selected_frames prior (unat inlet) f g;
            masks = rust_shortcut_masks_frames prior f g;
            hit = (if fst values \<noteq> 0 then Some 0 else if snd values \<noteq> 0 then Some 1 else None);
            powers = rust_shortcut_powers (map_option fst (rust_encoded_chart first)) (map_option fst (rust_encoded_chart second))
        in Some (inlet,values,masks,hit,powers)))"
"#.to_string())
}
