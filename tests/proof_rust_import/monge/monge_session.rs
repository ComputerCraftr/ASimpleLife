//! Closed typed source check for the public Monge session boundary.
use syn::{ImplItem, Item};

const EXPECTED: &str = include_str!("fixtures/try_monge.rs.fixture");

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut methods=file.items.iter().filter_map(|item|match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(i), _=>None,
    }).flat_map(|i| i.items.iter().filter_map(move |item|match item {ImplItem::Fn(f) if f.sig.ident=="try_monge_four_tick" =>Some((i,f)), _=>None}));
    let (owner, actual) = methods.next().ok_or("Monge session missing")?;
    if methods.next().is_some()
        || !owner.attrs.is_empty()
        || actual.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("configured or ambiguous Monge session".into());
    }
    let expected: syn::ImplItemFn =
        syn::parse_str(EXPECTED).map_err(|e| format!("Monge session expected syntax: {e}"))?;
    if actual.vis != expected.vis || actual.sig != expected.sig || actual.block != expected.block {
        return Err("Monge session source boundary changed".into());
    }
    Ok(include_str!("fixtures/rust_monge_session_reads.thy.fixture").into())
}

/// Bind the candidate values and both ends of the retained selector. The
/// arithmetic theorem assumes a hit for fixed factors and inlet order.
fn check_selectors(file: &syn::File) -> Result<(), String> {
    let expected = syn::parse_file(include_str!("fixtures/cost_selector.rs.fixture"))
        .map_err(|e| e.to_string())?;
    let actual = file.items.iter().filter(|item| match item {
        Item::Fn(f) => f.sig.ident == "values",
        Item::Impl(i) => *i.self_ty == syn::parse_quote!(Orders),
        _ => false,
    });
    if !actual.eq(expected.items.iter()) {
        return Err("unsupported retained cost selector".into());
    }
    Ok(())
}

/// Import both sets of physical labels. The search uses the same point
/// action as the source reader; arbitrary user permutations are not admitted.
pub fn physical_frame(source: &str) -> Result<String, String> {
    use syn::parse_quote;
    let mut file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let imports: [Item; 2] = [
        parse_quote!(
            use crate::bitgrid::Coord;
        ),
        parse_quote!(
            use crate::hashlife::scheduler::packed_parent::{
                deep_constraint::{faq_ai::point, monge_four_tick::CostDemand},
                faq_four_tick::Demand,
            };
        ),
    ];
    for expected in imports {
        let index = file
            .items
            .iter()
            .position(|item| *item == expected)
            .ok_or("missing physical frame import")?;
        file.items.remove(index);
    }
    super::check_rust_namespace_allow(
        &file,
        &[
            "CostChart",
            "u8",
            "u16",
            "usize",
            "point",
            "Coord",
            "Some",
            "Option",
            "weight_class",
            "values",
            "Orders",
            "None",
            "Winners",
            "FourTickCost",
        ],
        &[
            ("CostChart", "struct"),
            ("weight_class", "fn"),
            ("values", "fn"),
            ("Orders", "struct"),
            ("Winners", "struct"),
            ("FourTickCost", "struct"),
        ],
    )?;
    check_selectors(&file)?;
    let expected_class: Item = parse_quote! {
        fn weight_class([x, y]: [u8; 2]) -> usize {
            let a = u16::from(x);
            let b = u16::from(y);
            if a == 0 && b == 0 { 0 }
            else if a == 0 { 1 }
            else if b == 0 { 2 }
            else if 2*a < b { 3 }
            else if 2*a == b { 4 }
            else if a < b { 5 }
            else if a == b { 6 }
            else if a < 2*b { 7 }
            else if a == 2*b { 8 }
            else { 9 }
        }
    };
    let mut classifiers = file
        .items
        .iter()
        .filter(|item| matches!(item, Item::Fn(f) if f.sig.ident == "weight_class"));
    if classifiers.next() != Some(&expected_class) || classifiers.next().is_some() {
        return Err("unsupported binary mark weight classifier".into());
    }
    let mut methods = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(i) if *i.self_ty == parse_quote!(CostChart) => Some(i),
            _ => None,
        })
        .flat_map(|i| {
            i.items.iter().filter_map(move |item| match item {
                ImplItem::Fn(f) if f.sig.ident == "physical_frame" => Some((i, f)),
                _ => None,
            })
        });
    let (owner, f) = methods.next().ok_or("missing physical seam lookup")?;
    if methods.next().is_some()
        || owner.trait_.is_some()
        || !owner.attrs.is_empty()
        || !f.attrs.is_empty()
        || f.sig != parse_quote!(fn physical_frame(self)->Option<u8>)
    {
        return Err("ambiguous or unsupported physical seam lookup".into());
    }
    let [ports, marks, rest @ ..] = f.block.stmts.as_slice() else {
        return Err("missing physical seam labels".into());
    };
    let expected: syn::Block = parse_quote!({
        let (x, y) = self.origin;
        x.checked_add(15)?;
        y.checked_add(15)?;
        (0..8).find(|&f| {
            let physical = |p| point(f, p).map(|(a, b)| (x + Coord::from(a), y + Coord::from(b)));
            PORTS.map(physical) == self.ports.map(Some)
                && MARKS.map(physical) == self.marks.map(Some)
        })
    });
    if rest != expected.stmts {
        return Err("unsupported labelled frame search".into());
    }
    let coords = |stmt, name, n| {
        super::monge_receiver::points(stmt, name, n).map(|v| {
            v.into_iter()
                .map(|(x, y)| format!("({x},{y})"))
                .collect::<Vec<_>>()
                .join(",")
        })
    };
    let ports = coords(ports, "PORTS", 6)?;
    let marks = coords(marks, "MARKS", 2)?;
    Ok(format!(
        r#"definition rust_cost_class :: "int \<Rightarrow> int \<Rightarrow> nat" where
  "rust_cost_class a b =
    (if a = 0 \<and> b = 0 then 0 else if a = 0 then 1 else if b = 0 then 2
     else if 2*a < b then 3 else if 2*a = b then 4 else if a < b then 5
     else if a = b then 6 else if a < 2*b then 7 else if a = 2*b then 8 else 9)"
definition rust_cost_values :: "8 word \<Rightarrow> 8 word \<Rightarrow> nat list" where
  "rust_cost_values a b = [0, unat a, unat b, unat a + unat b]"
definition rust_cost_matches :: "int \<Rightarrow> int \<Rightarrow> (int \<times> int) list \<Rightarrow> (int \<times> int) list \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_cost_matches x y ports marks f =
    (let physical = (\<lambda>p. map_option (\<lambda>(a,b). (x+int a, y+int b)) (rust_chart_point f p))
     in map physical [{ports}] = map Some ports \<and> map physical [{marks}] = map Some marks)"
definition rust_cost_frame where
  "rust_cost_frame x y ports marks =
    (if x + 15 > (9223372036854775807::int) \<or> y + 15 > 9223372036854775807 then None
     else List.find (rust_cost_matches x y ports marks) [0..<8])"
"#
    ))
}

/// Lower the common retained-response key from the checked Rust predicate.
/// This checks only the key; source-factor content and liveness are separate.
pub fn retained_key(source: &str) -> Result<String, String> {
    use syn::{BinOp, Expr, Stmt, parse_quote};
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut methods = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(i) if i.trait_.is_none() && *i.self_ty == parse_quote!(BoundResponse) => {
                Some(i)
            }
            _ => None,
        })
        .flat_map(|i| {
            i.items.iter().filter_map(|item| match item {
                ImplItem::Fn(f) if f.sig.ident == "matches" => Some(f),
                _ => None,
            })
        });
    let f = methods.next().ok_or("missing retained key")?;
    if methods.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig
            != parse_quote!(fn matches(&self, root: super::NodeId, epoch: u64, origin: (Coord, Coord), frame: u8, carry: bool,) -> bool)
    {
        return Err("unsupported retained key signature".into());
    }
    let [Stmt::Expr(expr, None)] = f.block.stmts.as_slice() else {
        return Err("unsupported retained key body".into());
    };
    let mut pending = vec![expr];
    let mut checks = [false; 5];
    while let Some(expr) = pending.pop() {
        match expr {
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::And(_)) => {
                pending.push(&b.left);
                pending.push(&b.right);
            }
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Eq(_)) => {
                let pairs: [(Expr, Expr); 5] = [
                    (parse_quote!(self.root), parse_quote!(root)),
                    (parse_quote!(self.epoch), parse_quote!(epoch)),
                    (parse_quote!(self.origin), parse_quote!(origin)),
                    (parse_quote!(self.frame), parse_quote!(frame)),
                    (parse_quote!(self.carry), parse_quote!(carry)),
                ];
                let index = pairs
                    .iter()
                    .position(|(a, c)| *b.left == *a && *b.right == *c)
                    .ok_or("unsupported retained key equality")?;
                if std::mem::replace(&mut checks[index], true) {
                    return Err("duplicate retained key equality".into());
                }
            }
            _ => return Err("unsupported retained key expression".into()),
        }
    }
    if !checks.into_iter().all(|value| value) {
        return Err("incomplete retained key".into());
    }
    Ok(include_str!("fixtures/rust_monge_retained_key.thy.fixture").into())
}
