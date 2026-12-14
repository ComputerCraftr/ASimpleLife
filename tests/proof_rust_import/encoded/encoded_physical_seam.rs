//! Syntax-directed, fail-closed extraction of the physical seam and receipt.
use syn::{Expr, Item, ItemFn, ItemMod, ItemStruct, ItemUse, Pat, Stmt, parse_quote};

fn same(actual: &Stmt, expected: Stmt, what: &str) -> Result<(), String> {
    if actual != &expected {
        return Err(format!("unsupported physical seam {what}"));
    }
    Ok(())
}
fn path(expr: &Expr, expected: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(expected))
}
fn local<'a>(stmt: &'a Stmt, expected: &str) -> Result<&'a Expr, String> {
    let Stmt::Local(local) = stmt else {
        return Err(format!("missing {expected} binding"));
    };
    if !local.attrs.is_empty()
        || !matches!(&local.pat, Pat::Ident(p) if p.attrs.is_empty() && p.ident == expected && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
    {
        return Err(format!("unsupported {expected} binding"));
    }
    let init = local
        .init
        .as_ref()
        .ok_or_else(|| format!("missing {expected} initializer"))?;
    if init.diverge.is_some() {
        return Err(format!("unsupported {expected} initializer"));
    }
    Ok(&init.expr)
}
fn number(expr: &Expr) -> Result<usize, String> {
    match expr {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(n) if n.suffix().is_empty() => {
                n.base10_parse::<usize>().map_err(|e| e.to_string())
            }
            _ => Err("expected unsuffixed integer".into()),
        },
        _ => Err("expected integer".into()),
    }
}
fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let funcs: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        })
        .collect();
    let [f] = funcs.as_slice() else {
        return Err(format!("missing or duplicate {name}"));
    };
    if f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("configured {name}"));
    }
    Ok(f)
}
fn expect_call<'a>(expr: &'a Expr, callee: &str) -> Result<&'a syn::ExprCall, String> {
    let Expr::Call(call) = expr else {
        return Err(format!("missing {callee} call"));
    };
    let Expr::Path(func) = call.func.as_ref() else {
        return Err(format!("unsupported {callee} call"));
    };
    let expected: syn::Path =
        syn::parse_str(callee).map_err(|e| format!("invalid checked path: {e}"))?;
    if !call.attrs.is_empty()
        || func.qself.is_some()
        || !func.attrs.is_empty()
        || func.path != expected
    {
        return Err(format!("unsupported {callee} call"));
    }
    Ok(call)
}
fn index(expr: &Expr) -> Result<(&Expr, &Expr), String> {
    match expr {
        Expr::Index(i) if i.attrs.is_empty() => Ok((&i.expr, &i.index)),
        _ => Err("physical frame index required".into()),
    }
}
fn as_usize(expr: &Expr) -> Result<&Expr, String> {
    let c = expect_call(expr, "usize::from")?;
    if c.args.len() != 1 {
        return Err("unsupported frame index conversion".into());
    }
    c.args.first().ok_or_else(|| "missing frame index".into())
}
fn component(expr: &Expr, name: &str) -> Result<usize, String> {
    let Expr::Binary(b) = expr else {
        return Err("source center addition required".into());
    };
    if !b.attrs.is_empty() || !matches!(b.op, syn::BinOp::Add(_)) || !path(&b.left, name) {
        return Err("unsupported center component".into());
    }
    number(&b.right)
}
fn find_function<'a>(
    file: &'a syn::File,
    name: &str,
    signature: syn::Signature,
) -> Result<&'a ItemFn, String> {
    let f = function(file, name)?;
    let vis: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    if f.vis != vis || f.sig != signature {
        return Err(format!("unsupported {name} signature"));
    }
    Ok(f)
}

pub fn render(source: &str, parent: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.items.len() != 5 {
        return Err("unsupported physical seam module contents".into());
    }
    let expected_use: ItemUse = parse_quote!(
        use super::{
            Continuation, Demand, FirstHit, PORTS, apply_interval, authenticate_demand, chart_frame,
        };
    );
    let expected_d4_use: ItemUse = parse_quote!(
        use crate::symmetry::D4Symmetry;
    );
    let expected_struct: ItemStruct = parse_quote!(
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in crate::hashlife) struct PhysicalSeam {
            pub(in crate::hashlife) action: D4Symmetry,
            pub(in crate::hashlife) inverse: [u8; 4],
        }
    );
    if !matches!(&file.items[0], Item::Use(item) if *item == expected_use)
        || !matches!(&file.items[1], Item::Use(item) if *item == expected_d4_use)
        || !matches!(&file.items[2], Item::Struct(item) if *item == expected_struct)
    {
        return Err("physical seam imports or result type changed".into());
    }
    let parent = syn::parse_file(parent).map_err(|e| e.to_string())?;
    let modules: Vec<&ItemMod> = parent
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Mod(module) if module.ident == "physical" => Some(module),
            _ => None,
        })
        .collect();
    let expected_module: ItemMod = parse_quote!(
        pub(in crate::hashlife) mod physical;
    );
    if modules.as_slice() != [&expected_module] {
        return Err("physical seam module registration changed".into());
    }

    let admit = find_function(
        &file,
        "admit_seam",
        parse_quote!(fn admit_seam(seam: [u8; 4]) -> Option<PhysicalSeam>),
    )?;
    let [centres, Stmt::Expr(Expr::ForLoop(actions), _), tail] = admit.block.stmts.as_slice()
    else {
        return Err("unsupported physical admission sequence".into());
    };
    let Expr::MethodCall(map) = local(centres, "centers")? else {
        return Err("physical center map required".into());
    };
    if !map.attrs.is_empty()
        || map.method != "map"
        || map.turbofish.is_some()
        || !path(&map.receiver, "PORTS")
        || map.args.len() != 1
    {
        return Err("unsupported physical center source".into());
    }
    let Some(Expr::Closure(closure)) = map.args.first() else {
        return Err("physical center closure required".into());
    };
    let expected_params: syn::Pat = parse_quote!((x, y));
    if !closure.attrs.is_empty()
        || closure.inputs.len() != 1
        || closure.inputs.first() != Some(&expected_params)
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || closure.constness.is_some()
        || closure.lifetimes.is_some()
        || closure.modifiers.require_empty().is_err()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err("unsupported center closure".into());
    }
    let Expr::Tuple(coords) = closure.body.as_ref() else {
        return Err("center tuple required".into());
    };
    if coords.elems.len() != 2 {
        return Err("unsupported center tuple".into());
    }
    let offset_x = component(&coords.elems[0], "x")?;
    let offset_y = component(&coords.elems[1], "y")?;
    if !actions.attrs.is_empty()
        || actions.label.is_some()
        || !matches!(actions.pat.as_ref(), Pat::Ident(p) if p.ident == "action" && p.mutability.is_none())
        || *actions.expr != parse_quote!(D4Symmetry::ALL)
    {
        return Err("unsupported physical action enumeration".into());
    }
    let [
        map_init,
        inverse_init,
        Stmt::Expr(Expr::ForLoop(ports), _),
        found,
    ] = actions.body.stmts.as_slice()
    else {
        return Err("unsupported physical action body".into());
    };
    same(
        map_init,
        parse_quote!(let mut map = [0_u8; 4];),
        "forward map initializer",
    )?;
    same(
        inverse_init,
        parse_quote!(let mut inverse = [0_u8; 4];),
        "inverse initializer",
    )?;
    if !ports.attrs.is_empty()
        || ports.label.is_some()
        || *ports.pat != parse_quote!((source, center))
        || *ports.expr != parse_quote!(centers.into_iter().enumerate())
    {
        return Err("unsupported physical port iteration".into());
    }
    let [transformed, destination, forward, backward] = ports.body.stmts.as_slice() else {
        return Err("unsupported physical port body".into());
    };
    let Expr::MethodCall(transform) = local(transformed, "transformed")? else {
        return Err("physical coordinate action required".into());
    };
    if !transform.attrs.is_empty()
        || transform.method != "transform_coords"
        || transform.turbofish.is_some()
        || !path(&transform.receiver, "action")
        || transform.args.len() != 3
        || transform.args[0] != parse_quote!(center.0)
        || transform.args[1] != parse_quote!(center.1)
    {
        return Err("unsupported physical coordinate action".into());
    }
    let extent = number(&transform.args[2])?;
    same(
        destination,
        parse_quote!(let destination = centers.iter().position(|&point| point == transformed)?;),
        "destination lookup",
    )?;
    same(
        forward,
        parse_quote!(map[source] = u8::try_from(destination).ok()?;),
        "forward mapping",
    )?;
    same(
        backward,
        parse_quote!(inverse[destination] = u8::try_from(source).ok()?;),
        "inverse mapping",
    )?;
    same(
        found,
        parse_quote!(if map == seam {
            return Some(PhysicalSeam { action, inverse });
        }),
        "admission return",
    )?;
    if !matches!(tail, Stmt::Expr(expr, None) if path(expr, "None")) {
        return Err("unsupported admission fallback".into());
    }
    if offset_x != 2 || offset_y != 2 || extent != 31 {
        return Err("physical source geometry changed".into());
    }

    let hit = find_function(
        &file,
        "first_hit",
        parse_quote!(fn first_hit(words: [u64; 16], demand: Demand) -> Option<FirstHit>),
    )?;
    let [
        physical,
        source_demand,
        identity,
        source_mask,
        frames,
        composed,
        masks,
        selected,
        Stmt::Expr(Expr::ForLoop(masks_loop), _),
        values,
        result,
    ] = hit.block.stmts.as_slice()
    else {
        return Err("unsupported physical hit sequence".into());
    };
    same(
        physical,
        parse_quote!(let physical = admit_seam(demand.physical_seam)?;),
        "seam admission",
    )?;
    same(
        source_demand,
        parse_quote!(let mut source_demand = demand;),
        "source demand",
    )?;
    same(
        identity,
        parse_quote!(source_demand.physical_seam = [0, 1, 2, 3];),
        "identity authentication seam",
    )?;
    same(
        source_mask,
        parse_quote!(let source_mask = authenticate_demand(words, source_demand)?;),
        "source authentication",
    )?;
    let Expr::Array(frame_array) = local(frames, "frames")? else {
        return Err("physical chart array required".into());
    };
    if !frame_array.attrs.is_empty()
        || frame_array.elems.len() != 2
        || frame_array.elems[0] != parse_quote!(chart_frame(demand.frames[0])?)
        || frame_array.elems[1] != parse_quote!(chart_frame(demand.frames[1])?)
    {
        return Err("unsupported physical seam chart decoding".into());
    }
    let call = expect_call(local(composed, "composed")?, "std::array::from_fn")?;
    let Some(Expr::Closure(body)) = call.args.first() else {
        return Err("composed-frame closure required".into());
    };
    let expected_param: Pat = parse_quote!(i);
    if call.args.len() != 1
        || body.inputs.len() != 1
        || body.inputs.first() != Some(&expected_param)
        || !body.attrs.is_empty()
        || body.asyncness.is_some()
        || body.capture.is_some()
        || body.constness.is_some()
        || body.lifetimes.is_some()
        || body.modifiers.require_empty().is_err()
        || !matches!(body.output, syn::ReturnType::Default)
    {
        return Err("unsupported frame closure".into());
    }
    let Expr::Block(frame_block) = body.body.as_ref() else {
        return Err("composed frame block required".into());
    };
    let [Stmt::Expr(frame_expr, None)] = frame_block.block.stmts.as_slice() else {
        return Err("unsupported composed frame block".into());
    };
    if !frame_block.attrs.is_empty() || frame_block.label.is_some() {
        return Err("configured composed frame block".into());
    }
    let (inverse, outer_arg) = index(frame_expr)?;
    let expected_inverse: Expr = parse_quote!(physical.inverse);
    if *inverse != expected_inverse {
        return Err("inverse seam required".into());
    }
    let (outer_base, nested) = index(as_usize(outer_arg)?)?;
    let (frame0, first) = index(outer_base)?;
    let (inner_base, lane) = index(as_usize(nested)?)?;
    let (frame1, second) = index(inner_base)?;
    let first_index = number(first)?;
    let second_index = number(second)?;
    if !path(frame0, "frames") || !path(frame1, "frames") || !path(lane, "i") {
        return Err("unsupported relative frame routing".into());
    }
    // The first and second observations below use frames 0 and 1. Reject a
    // different routing until the corresponding chronological model is revised.
    if first_index != 0 || second_index != 1 {
        return Err("physical frame order changed".into());
    }
    same(
        masks,
        parse_quote!(let mut no_hit_masks = [0_u16; 2];),
        "mask initializer",
    )?;
    same(
        selected,
        parse_quote!(let mut source_values = None;),
        "selected initializer",
    )?;
    if !masks_loop.attrs.is_empty()
        || masks_loop.label.is_some()
        || *masks_loop.pat != parse_quote!(mask)
        || *masks_loop.expr != parse_quote!(0_u8..16)
    {
        return Err("unsupported mask range".into());
    }
    let [first, Stmt::Expr(Expr::If(guard), _)] = masks_loop.body.stmts.as_slice() else {
        return Err("unsupported mask loop".into());
    };
    same(
        first,
        parse_quote!(let first = apply_interval(Continuation { channels: mask, prior: demand.prior, }, frames[0], demand,);),
        "first observation",
    )?;
    if !guard.attrs.is_empty()
        || *guard.cond != parse_quote!(first.prior == 0 || mask == source_mask)
        || guard.else_branch.is_some()
    {
        return Err("unsupported second-observation guard".into());
    }
    let [second, nohit, save] = guard.then_branch.stmts.as_slice() else {
        return Err("unsupported guarded observation".into());
    };
    same(
        second,
        parse_quote!(let second = apply_interval(Continuation { channels: mask, prior: first.prior, }, composed, demand,);),
        "carried-prior observation",
    )?;
    same(
        nohit,
        parse_quote!(if first.prior == 0 {
            no_hit_masks[0] |= 1_u16 << mask;
            if second.prior == 0 {
                no_hit_masks[1] |= 1_u16 << mask;
            }
        }),
        "ordered no-hit masks",
    )?;
    same(
        save,
        parse_quote!(if mask == source_mask {
            source_values = Some([first.prior, second.prior]);
        }),
        "selected values",
    )?;
    same(
        values,
        parse_quote!(let values = source_values?;),
        "selected values extraction",
    )?;
    let Stmt::Expr(actual_result, None) = result else {
        return Err("unsupported physical first-hit result".into());
    };
    let expected_result: Expr = parse_quote!(Some(FirstHit {
        source_mask,
        values,
        no_hit_masks,
        first_hit: values
            .iter()
            .position(|&v| v != 0)
            .and_then(|v| u8::try_from(v).ok()),
        encoded_powers: match demand
            .frames
            .map(super::super::port_transport::encoded_chart)
        {
            [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
            _ => None,
        },
    }));
    if actual_result != &expected_result {
        return Err("unsupported physical first-hit result".into());
    }
    let definitions = r#"
definition rust_physical_centres :: "(int \<times> int) list" where
  "rust_physical_centres = map (\<lambda>p. (fst p + rust_physical_source_offset_x, snd p + rust_physical_source_offset_y)) rust_glider_ports"
definition rust_physical_destination :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_physical_destination action source =
    List.find (\<lambda>destination. rust_physical_centres ! destination =
      rust_d4_coordinate action (int rust_physical_source_extent) (fst (rust_physical_centres ! source))
        (snd (rust_physical_centres ! source))) [0..<4]"
definition rust_physical_map :: "nat \<Rightarrow> nat list option" where
  "rust_physical_map action =
    (if list_all (\<lambda>i. rust_physical_destination action i \<noteq> None) [0..<4]
      then Some (map (\<lambda>i. the (rust_physical_destination action i)) [0..<4]) else None)"
definition rust_physical_inverse :: "nat list \<Rightarrow> nat list" where
  "rust_physical_inverse seam = map (\<lambda>j. case List.find (\<lambda>i. seam ! i = j) [0..<4] of Some i \<Rightarrow> i | None \<Rightarrow> 0) [0..<4]"
definition rust_physical_admit :: "nat list \<Rightarrow> (nat \<times> nat list) option" where
  "rust_physical_admit seam =
    (case List.find (\<lambda>action. rust_physical_map action = Some seam) rust_d4_all of
       None \<Rightarrow> None | Some action \<Rightarrow> Some (action, rust_physical_inverse seam))"
definition rust_physical_preflight_refuses :: "nat list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_physical_preflight_refuses seam prior modulus \<longleftrightarrow>
    rust_physical_admit seam = None \<or> prior = 0 \<or> prior \<ge> modulus"
definition rust_physical_select :: "nat list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 'a option \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_physical_select seam prior modulus identity_result physical_result =
    (if rust_physical_preflight_refuses seam prior modulus then None
     else if seam = [0,1,2,3] then identity_result else physical_result)"
definition rust_physical_composed :: "nat list \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 8 word list" where
  "rust_physical_composed seam_inv first second =
    (let frames = [first,second] in map (\<lambda>i. of_nat (seam_inv ! unat ((frames ! rust_physical_first_frame_index) ! unat ((frames ! rust_physical_second_frame_index) ! i)))) [0..<4])"
definition rust_physical_first_hit :: "(16 word \<times> 16 word) \<Rightarrow> nat option" where
  "rust_physical_first_hit values =
    (if fst values \<noteq> 0 then Some 0 else if snd values \<noteq> 0 then Some 1 else None)"
definition rust_physical_values :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> nat list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word) option" where
  "rust_physical_values source prior first second seam_inv covector modulus =
    (case rust_apply_interval source prior first covector modulus of None \<Rightarrow> None
     | Some (ignored, value) \<Rightarrow>
       (case rust_apply_interval source value (rust_physical_composed seam_inv first second) covector modulus of
        None \<Rightarrow> None | Some (ignored2, final) \<Rightarrow> Some (value, final)))"

definition rust_physical_first_nohit :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 8 word \<Rightarrow> bool" where
  "rust_physical_first_nohit prior first covector modulus inlet =
    (case rust_apply_interval inlet prior first covector modulus of None \<Rightarrow> False | Some (channels, value) \<Rightarrow> value = 0)"
definition rust_physical_second_nohit :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> nat list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 8 word \<Rightarrow> bool" where
  "rust_physical_second_nohit prior first second seam_inv covector modulus inlet =
    (case rust_physical_values inlet prior first second seam_inv covector modulus of None \<Rightarrow> False | Some (value, final) \<Rightarrow> value = 0 \<and> final = 0)"
definition rust_physical_nohit_mask :: "(nat \<Rightarrow> bool) \<Rightarrow> 16 word" where
  "rust_physical_nohit_mask flag = foldl (\<lambda>acc i. if flag i then acc OR push_bit i (1 :: 16 word) else acc) 0 [0..<16]"
"#;
    Ok(format!(
        "definition rust_physical_source_extent :: nat where \"rust_physical_source_extent = {extent}\"\ndefinition rust_physical_source_offset_x :: int where \"rust_physical_source_offset_x = {offset_x}\"\ndefinition rust_physical_source_offset_y :: int where \"rust_physical_source_offset_y = {offset_y}\"\ndefinition rust_physical_first_frame_index :: nat where \"rust_physical_first_frame_index = {first_index}\"\ndefinition rust_physical_second_frame_index :: nat where \"rust_physical_second_frame_index = {second_index}\"\n{definitions}"
    ))
}
