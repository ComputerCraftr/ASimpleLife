//! Exact source link for the bounded four-tick candidate wrapper.
use syn::{Item, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "four_tick_center" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("four-tick wrapper missing")?;
    let expected: syn::ItemFn = parse_quote! {
        #[cfg(feature = "spatial-jump")]
        pub(super) fn four_tick_center(words: [u64; 4]) -> Option<u64> {
            separator_center_16_candidate(joined_step(joined_step(words)), 2)
        }
    };
    if functions.next().is_some() || *f != expected {
        return Err("unsupported four-tick wrapper".into());
    }
    Ok(r#"definition rust_candidate_four_tick :: "64 word list \<Rightarrow> 64 word option" where
  "rust_candidate_four_tick children = rust_candidate_center (rust_candidate_joined_step (rust_candidate_joined_step children)) 2"
"#.into())
}
