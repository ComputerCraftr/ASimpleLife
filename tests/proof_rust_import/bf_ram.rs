//! Import the guarded input-register writer and its OTCA placement projection.
use syn::{Expr, Item, Stmt, parse_quote};

fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ItemFn, String> {
    let mut found = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some() || f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
pub fn translate(layout: &str, otca: &str, read: &str) -> Result<String, String> {
    super::bf_read::translate(read)?;
    let layout = syn::parse_file(layout).map_err(|e| e.to_string())?;
    let otca = syn::parse_file(otca).map_err(|e| e.to_string())?;
    let build = function(&layout, "build")?;
    let guard: Stmt = parse_quote!(for slot in [3, 4, 5] {
        for bit in 0..16 {
            for dx in 0..2 {
                let point = (337 + 16 * bit + dx, 239 + 16 * slot);
                if cells.get(&point) != Some(&6) {
                    return Err("unexpected QFT initial register layout".into());
                }
            }
        }
    });
    let writer: Stmt = parse_quote!(for bit in 0..16 {
        let value = if (u16::from(input) >> (15 - bit)) & 1 == 1 {
            7
        } else {
            6
        };
        for dx in 0..2 {
            cells.insert((337 + 16 * bit + dx, 239 + 3 * 16), value);
        }
    });
    let g = build
        .block
        .stmts
        .iter()
        .position(|s| *s == guard)
        .ok_or("missing RAM initialization guard")?;
    if build.block.stmts.get(g + 1) != Some(&writer) {
        return Err("RAM input writer or ordering".into());
    }
    let rect_guard: Stmt = parse_quote!(if rect != [-376, -529, 968, 2314] {
        return Err(format!("unsupported QFT board layout: {rect:?}"));
    });
    if !build.block.stmts[g + 2..].contains(&rect_guard) {
        return Err("layout rectangle guard".into());
    }
    let expected_selection: syn::ItemConst = parse_quote!(
        const VERIFIED_SELECTION: [i32; 4] = [-376, -529, 968, 2314];
    );
    if !otca
        .items
        .iter()
        .any(|i| matches!(i,Item::Const(c) if *c==expected_selection))
    {
        return Err("OTCA selection".into());
    }
    let emit = function(&otca, "emit")?;
    for expected in [
        parse_quote!(if selection != VERIFIED_SELECTION {
            return Err("QFT chart bounds do not match the verified OTCA layout".into());
        }),
        parse_quote!(let [left, top, width, height] = selection;),
        parse_quote!(let adjusted_top = top - 7;),
        parse_quote!(let adjusted_height = height + 14;),
    ] {
        if !emit.block.stmts.contains(&expected) {
            return Err("OTCA coordinate guard".into());
        }
    }
    if !emit
        .block
        .stmts
        .iter()
        .any(|s| matches!(s, Stmt::Expr(Expr::ForLoop(f),None) if *f.expr == parse_quote!(12..=23)))
    {
        return Err("OTCA root level".into());
    }
    let layer: Vec<_> = emit
        .block
        .stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Expr(Expr::ForLoop(f), None) if *f.expr == parse_quote!(cells) => Some(f),
            _ => None,
        })
        .collect();
    if layer.len() != 1 {
        return Err("OTCA input traversal".into());
    }
    for expected in [
        parse_quote!(let px = u32::try_from(x - left).map_err(|_| "invalid chart x")?;),
        parse_quote!(let py = u32::try_from(y - adjusted_top).map_err(|_| "invalid chart y")?;),
        parse_quote!(layer.insert((px, py), node);),
    ] {
        if !layer[0].body.stmts.contains(&expected) {
            return Err("OTCA chart placement".into());
        }
    }
    Ok(
        r#"definition rust_bf_writer_state :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_bf_writer_state input i = (if (input div 2^(15-i)) mod 2 = 1 then 7 else 6)"
definition rust_bf_writer_chart_x :: "int \<Rightarrow> int \<Rightarrow> int" where
  "rust_bf_writer_chart_x column_index dx = 337 + 16 * column_index + dx"
definition rust_bf_writer_chart_y :: "int \<Rightarrow> int" where
  "rust_bf_writer_chart_y slot = 239 + 16 * slot"
definition rust_bf_chart_world_x :: "int \<Rightarrow> int" where
  "rust_bf_chart_world_x x = -(2^22) + (x + 376) * 2048 + 530"
definition rust_bf_chart_world_y :: "int \<Rightarrow> int" where
  "rust_bf_chart_world_y y = 1 - (2^22) + (y + 536) * 2048 + 104"
"#
        .into(),
    )
}
