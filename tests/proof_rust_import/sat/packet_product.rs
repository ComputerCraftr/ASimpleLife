//! Bind bounded packet jet multiplication and bottom-up factor grouping.
use syn::{Item, parse_quote};

fn require_function(file: &syn::File, expected: syn::ItemFn) -> Result<(), String> {
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == expected.sig.ident => Some(function),
        _ => None,
    });
    let actual = functions.next().ok_or("missing packet product function")?;
    if functions.next().is_some() || *actual != expected {
        return Err(format!(
            "changed packet product function {}",
            expected.sig.ident
        ));
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    // The common recovery importer checks Q, modulus, arithmetic and the wire.
    super::packet_recovery::translate(source)?;
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    super::check_rust_namespace_allow(
        &file,
        &[
            "product", "combine", "group", "is_zero", "Jet", "Factor", "Budget",
        ],
        &[
            ("product", "fn"),
            ("combine", "fn"),
            ("group", "fn"),
            ("is_zero", "fn"),
            ("Jet", "type"),
            ("Factor", "type"),
            ("Budget", "struct"),
        ],
    )?;
    let expected_types: [syn::ItemType; 2] = [
        parse_quote!(
            type Jet = [i128; Q];
        ),
        parse_quote!(
            type Factor = [Jet; 4];
        ),
    ];
    for expected in expected_types {
        let mut found = file.items.iter().filter_map(|item| match item {
            Item::Type(item) if item.ident == expected.ident => Some(item),
            _ => None,
        });
        if found.next() != Some(&expected) || found.next().is_some() {
            return Err(format!("changed packet type {}", expected.ident));
        }
    }
    require_function(
        &file,
        parse_quote! {
            fn product<F: FnMut() -> bool>(a: &Jet, b: &Jet, budget: &mut Budget<'_, F>) -> Option<Jet> {
                let mut c = [0; Q];
                for i in 0..Q {
                    for j in 0..Q - i {
                        budget.charge()?;
                        if a[i].trailing_zeros() + b[j].trailing_zeros() < 39 {
                            c[i + j] = add(c[i + j], mul(a[i], b[j]));
                        }
                    }
                }
                Some(c)
            }
        },
    )?;
    require_function(
        &file,
        parse_quote! {
            fn is_zero<F: FnMut() -> bool>(jet: &Jet, budget: &mut Budget<'_, F>) -> Option<bool> {
                for value in jet {
                    budget.charge()?;
                    if *value != 0 { return Some(false); }
                }
                Some(true)
            }
        },
    )?;
    require_function(
        &file,
        parse_quote! {
            fn combine<F: FnMut() -> bool>(a: &Factor, b: &Factor, budget: &mut Budget<'_, F>,) -> Option<Factor> {
                let mut out = [[0; Q]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        budget.charge()?;
                        if is_zero(&a[i], budget)? || is_zero(&b[j], budget)? { continue; }
                        let term = product(&a[i], &b[j], budget)?;
                        for (dst, value) in out[i | j].iter_mut().zip(term) {
                            budget.charge()?;
                            *dst = add(*dst, value);
                        }
                    }
                }
                Some(out)
            }
        },
    )?;
    require_function(
        &file,
        parse_quote! {
            fn group<F: FnMut() -> bool>(rows: &[Factor], budget: &mut Budget<'_, F>) -> Option<Factor> {
                budget.charge()?;
                match rows {
                    [] => { let mut identity = [[0; Q]; 4]; identity[0][0] = 1; Some(identity) }
                    [one] => Some(*one),
                    [left, right] => combine(left, right, budget),
                    _ => None,
                }
            }
        },
    )?;
    Ok(r#"definition rust_packet_jet_convolution :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_packet_jet_convolution a b n = ((\<Sum>i\<le>n. a i * b (n-i)) mod rust_packet_modulus)"

definition rust_packet_pruned_convolution :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_packet_pruned_convolution a b keep n = ((\<Sum>i\<le>n. if keep i then a i * b (n-i) else 0) mod rust_packet_modulus)"
"#.into())
}
