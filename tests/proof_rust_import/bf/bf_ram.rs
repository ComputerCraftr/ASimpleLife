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
    for constant in [
        parse_quote!(
            const TEMPLATE_NODES: u32 = 5725;
        ),
        parse_quote!(
            pub(super) const TEMPLATE_SHA256: &str =
                "3acbe63004c7e4114c16278edca9303154732b879d56ca98f3d487b8611eda64";
        ),
    ] {
        if !otca
            .items
            .iter()
            .any(|item| matches!(item, Item::Const(c) if *c == constant))
        {
            return Err("changed OTCA template".into());
        }
    }
    let emit = function(&otca, "emit")?;
    use quote::ToTokens;
    use sha2::{Digest, Sha256};
    // Include the entire traversals so a write after a checked statement,
    // a changed serializer order or a shadowing binding cannot go unnoticed.
    let mut digest = Sha256::new();
    for f in [build, emit] {
        digest.update(f.to_token_stream().to_string());
        digest.update([0]);
    }
    let pin = digest.finalize();
    let expected = [
        62, 90, 220, 180, 71, 157, 186, 175, 20, 182, 13, 123, 238, 113, 88, 94, 120, 164, 115, 7,
        180, 7, 74, 150, 108, 1, 85, 22, 161, 42, 130, 51,
    ];
    if pin.as_slice() != expected {
        return Err(format!("unreviewed QFT chart or emitter syntax {pin:?}"));
    }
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
    let parent: Stmt = parse_quote!(for ((x, y), child) in layer {
        let quadrant = usize::try_from((y % 2) * 2 + x % 2).map_err(|_| "invalid quadrant")?;
        parents.entry((x / 2, y / 2)).or_default()[quadrant] = child;
    });
    let (depth, order) = parent_serialization(emit, &parent)?;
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
    let diagonal_init: Stmt = parse_quote!(let mut diagonal = 0_u32;);
    let loop_index = layer[0]
        .body
        .stmts
        .iter()
        .position(|stmt| stmt == &diagonal_init)
        .ok_or("OTCA missing diagonal accumulator")?
        + 1;
    let Some(Stmt::Expr(Expr::ForLoop(scan), None)) = layer[0].body.stmts.get(loop_index) else {
        return Err("OTCA missing diagonal traversal".into());
    };
    let Expr::Array(offsets) = scan.expr.as_ref() else {
        return Err("OTCA nonliteral diagonal offsets".into());
    };
    let traversal: Stmt = parse_quote!(for (dx, dy, bit) in #offsets {
        if cells.contains_key(&(x + dx, y + dy)) {
            diagonal += bit;
        }
    });
    if layer[0].body.stmts[loop_index] != traversal || offsets.elems.len() != 4 {
        return Err("OTCA diagonal traversal".into());
    }
    let mut terms = Vec::new();
    for offset in &offsets.elems {
        let Expr::Tuple(triple) = offset else {
            return Err("OTCA diagonal triple".into());
        };
        let sign = |e: &Expr| -> Result<i32, String> {
            if *e == parse_quote!(-1) {
                Ok(-1)
            } else if *e == parse_quote!(1) {
                Ok(1)
            } else {
                Err("OTCA diagonal displacement".into())
            }
        };
        if triple.elems.len() != 3 || !triple.attrs.is_empty() {
            return Err("OTCA diagonal arity".into());
        }
        let dx = sign(&triple.elems[0])?;
        let dy = sign(&triple.elems[1])?;
        let Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Int(bit),
            attrs,
        }) = &triple.elems[2]
        else {
            return Err("OTCA diagonal weight".into());
        };
        if !attrs.is_empty() || !bit.suffix().is_empty() {
            return Err("OTCA diagonal weight annotation".into());
        }
        let weight = bit.base10_parse::<u32>().map_err(|e| e.to_string())?;
        terms.push(format!(
            r"(if cells (x + ({dx}), y + ({dy})) = None then 0 else {weight})"
        ));
    }
    for expected in [
        parse_quote!(let node = 5598 + u32::from(state) * 16 + diagonal;),
        parse_quote!(let px = u32::try_from(x - left).map_err(|_| "invalid chart x")?;),
        parse_quote!(let py = u32::try_from(y - adjusted_top).map_err(|_| "invalid chart y")?;),
        parse_quote!(layer.insert((px, py), node);),
    ] {
        if !layer[0].body.stmts.contains(&expected) {
            return Err("OTCA chart placement".into());
        }
    }
    Ok(
        r#"definition rust_otca_diagonal :: "(int \<times> int \<Rightarrow> nat option) \<Rightarrow> int \<Rightarrow> int \<Rightarrow> nat" where
  "rust_otca_diagonal cells x y = @DIAGONAL@"
definition rust_otca_slot :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_otca_slot x y = (y mod 2)*2 + (x mod 2)"
fun rust_otca_path :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_otca_path 0 x y = []"
| "rust_otca_path (Suc n) x y = rust_otca_path n (x div 2) (y div 2) @ [rust_otca_slot x y]"
definition rust_otca_node :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_otca_node s d = 5598 + s * 16 + d"
type_synonym rust_otca_layer = "nat \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat option"
definition rust_otca_leaf_layer :: "((int \<times> int) \<Rightarrow> nat option) \<Rightarrow> rust_otca_layer" where
  "rust_otca_leaf_layer chart u v path =
    (let x = int u - 376; y = int v - 536 in
      if path \<noteq> [] then None else case chart (x,y) of None \<Rightarrow> None
        | Some s \<Rightarrow> if s < 2 then None else Some (rust_otca_node s (rust_otca_diagonal chart x y)))"
definition rust_otca_fields :: "nat list" where "rust_otca_fields = [@FIELDS@]"
definition rust_otca_parent :: "rust_otca_layer \<Rightarrow> rust_otca_layer" where
  "rust_otca_parent layer x y path = (case path of [] \<Rightarrow> None | q # tail \<Rightarrow>
    if q < 4 then let k = rust_otca_fields ! q in
      layer (2*x + k mod 2) (2*y + k div 2) tail
    else None)"
fun rust_otca_assemble :: "nat \<Rightarrow> rust_otca_layer \<Rightarrow> rust_otca_layer" where
  "rust_otca_assemble 0 layer = layer"
| "rust_otca_assemble (Suc n) layer = rust_otca_assemble n (rust_otca_parent layer)"
definition rust_otca_levels :: nat where "rust_otca_levels = @DEPTH@"
definition rust_bf_writer_state :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_bf_writer_state input i = (if (input div 2^(15-i)) mod 2 = 1 then 7 else 6)"
definition rust_bf_writer_chart_x :: "int \<Rightarrow> int \<Rightarrow> int" where
  "rust_bf_writer_chart_x column_index dx = 337 + 16 * column_index + dx"
definition rust_bf_writer_chart_y :: "int \<Rightarrow> int" where
  "rust_bf_writer_chart_y slot = 239 + 16 * slot"
definition rust_bf_initial_ram_guard :: "(int \<times> int \<Rightarrow> nat option) \<Rightarrow> bool" where
  "rust_bf_initial_ram_guard cells \<longleftrightarrow>
    (\<forall>slot \<in> {3,4,5}. \<forall>i<16. \<forall>dx \<in> {0,1}.
      cells (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6)"
definition rust_bf_write_input_pair :: "(int \<times> int \<Rightarrow> nat option) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (int \<times> int \<Rightarrow> nat option)" where
  "rust_bf_write_input_pair cells input i =
    (cells((rust_bf_writer_chart_x (int i) 0, rust_bf_writer_chart_y 3) := Some (rust_bf_writer_state input i)))
      ((rust_bf_writer_chart_x (int i) 1, rust_bf_writer_chart_y 3) := Some (rust_bf_writer_state input i))"
definition rust_bf_write_input :: "(int \<times> int \<Rightarrow> nat option) \<Rightarrow> nat \<Rightarrow> (int \<times> int \<Rightarrow> nat option)" where
  "rust_bf_write_input cells input = foldl (\<lambda>state i. rust_bf_write_input_pair state input i) cells [0..<16]"
definition rust_bf_chart_world_x :: "int \<Rightarrow> int" where
  "rust_bf_chart_world_x x = -(2^22) + (x + 376) * 2048 + 530"
definition rust_bf_chart_world_y :: "int \<Rightarrow> int" where
  "rust_bf_chart_world_y y = 1 - (2^22) + (y + 536) * 2048 + 104"
"#
        .replace("@DIAGONAL@", &terms.join(" + "))
        .replace("@FIELDS@", &order)
        .replace("@DEPTH@", &depth.to_string()),
    )
}

// Read the child indices as Rust expressions in the actual M2 record.
// Keep the complete traversal pin above for allocation and I/O control flow.
fn parent_serialization(emit: &syn::ItemFn, parent: &Stmt) -> Result<(u32, String), String> {
    let mut loops = emit.block.stmts.iter().filter_map(|s| match s {
        Stmt::Expr(Expr::ForLoop(f), None) if *f.pat == parse_quote!(level) => Some(f),
        _ => None,
    });
    let (Some(levels), None) = (loops.next(), loops.next()) else {
        return Err("ambiguous OTCA level traversal".into());
    };
    let Expr::Range(range) = levels.expr.as_ref() else {
        return Err("OTCA level range".into());
    };
    let Some(Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Int(last),
        ..
    })) = range.end.as_deref()
    else {
        return Err("OTCA root level".into());
    };
    if *levels.expr != parse_quote!(12..=#last) || !last.suffix().is_empty() {
        return Err("OTCA first parent level".into());
    }
    let depth = last
        .base10_parse::<u32>()
        .map_err(|e| e.to_string())?
        .checked_sub(11)
        .filter(|&n| n == 12)
        .ok_or("OTCA depth")?;
    let [
        _,
        scatter,
        _,
        Stmt::Expr(Expr::ForLoop(records), None),
        publish,
    ] = levels.body.stmts.as_slice()
    else {
        return Err("OTCA parent traversal".into());
    };
    if scatter != parent
        || *publish != parse_quote!(layer = next_layer;)
        || *records.pat != parse_quote!((position, children))
        || *records.expr != parse_quote!(parents)
    {
        return Err("OTCA parent routing".into());
    }
    let [key, Stmt::Local(id), insert] = records.body.stmts.as_slice() else {
        return Err("OTCA record flow".into());
    };
    if *key != parse_quote!(let key = (level, children);)
        || *insert != parse_quote!(next_layer.insert(position, id);)
    {
        return Err("OTCA record identity".into());
    }
    let Some(Expr::If(intern)) = id.init.as_ref().map(|i| i.expr.as_ref()) else {
        return Err("OTCA intern lookup".into());
    };
    let Some((_, miss)) = &intern.else_branch else {
        return Err("OTCA intern miss".into());
    };
    let Expr::Block(body) = miss.as_ref() else {
        return Err("OTCA record block".into());
    };
    let Some(Stmt::Local(line)) = body.block.stmts.first() else {
        return Err("OTCA record line".into());
    };
    let Some(Expr::Macro(fmt)) = line.init.as_ref().map(|i| i.expr.as_ref()) else {
        return Err("OTCA record format".into());
    };
    let args = fmt
        .mac
        .parse_body_with(syn::punctuated::Punctuated::<Expr, syn::Token![,]>::parse_terminated)
        .map_err(|e| e.to_string())?;
    if !fmt.mac.path.is_ident("format")
        || args.len() != 5
        || args[0] != parse_quote!("{level} {} {} {} {}\n")
    {
        return Err("OTCA M2 record fields".into());
    }
    let mut fields = Vec::new();
    for arg in args.iter().skip(1) {
        let index = (0..4)
            .find(|i| {
                let n = syn::Index::from(*i);
                *arg == parse_quote!(children[#n])
            })
            .ok_or("OTCA M2 child reference")?;
        fields.push(index.to_string());
    }
    Ok((depth, fields.join(", ")))
}
