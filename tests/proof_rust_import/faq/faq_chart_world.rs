//! Compose the already source-checked FAQ chart, input layout, and session guard.
use syn::{Item, parse_quote};

pub fn translate(session: &str, point: &str, faq: &str, bitgrid: &str) -> Result<String, String> {
    // These frontends validate the physical node reader closure, checked
    // origin+15 guard, chart transform, marked seam, and six-port input layout.
    let guard = super::faq_session::translate(session)?;
    let chart = super::chart_frame::render(point, faq)?;
    let input = super::faq_initialization::translate(faq)?;
    let file = syn::parse_file(bitgrid).map_err(|e| e.to_string())?;
    let mut types = file.items.iter().filter_map(|item| match item {
        Item::Type(t) if t.ident == "Coord" => Some(t),
        _ => None,
    });
    let coord = types.next().ok_or("coordinate type missing")?;
    let expected: syn::ItemType = parse_quote!(
        pub type Coord = i64;
    );
    if types.next().is_some() || *coord != expected {
        return Err("coordinate type changed".into());
    }
    Ok(format!(
        r#"{chart}
{input}
{guard}
definition rust_faq_origin_valid :: "int \<Rightarrow> bool" where
  "rust_faq_origin_valid origin = (-(2^63) \<le> origin \<and> origin + 15 < 2^63)"
"#
    ))
}
