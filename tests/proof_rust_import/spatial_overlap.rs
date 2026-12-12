//! Source checks for the spatial 3x3 overlap and four child assemblies.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote, visit::Visit};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut fs = file.items.iter().filter_map(|i| match i { Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&x.items), _ => None }).flatten().filter_map(|i| match i { ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None });
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
#[derive(Default)]
struct Nodes<'a> {
    structs: Vec<&'a syn::ExprStruct>,
    assignments: Vec<&'a syn::ExprAssign>,
}
impl<'ast> Visit<'ast> for Nodes<'ast> {
    fn visit_expr_struct(&mut self, x: &'ast syn::ExprStruct) {
        self.structs.push(x);
        syn::visit::visit_expr_struct(self, x);
    }
    fn visit_expr_assign(&mut self, x: &'ast syn::ExprAssign) {
        self.assignments.push(x);
        syn::visit::visit_expr_assign(self, x);
    }
}
fn find_field<'a>(nodes: &'a Nodes<'a>, structure: &str, field: &str) -> Result<&'a Expr, String> {
    let values: Vec<_> = nodes
        .structs
        .iter()
        .filter(|s| s.path.is_ident(structure))
        .flat_map(|s| s.fields.iter())
        .filter(|f| matches!(&f.member,syn::Member::Named(n) if n==field))
        .map(|f| &f.expr)
        .collect();
    if values.len() != 1 {
        return Err(format!("ambiguous {structure}.{field}"));
    }
    Ok(values[0])
}
pub fn translate(simd: &str, builders: &str, flush: &str) -> Result<String, String> {
    let simd = syn::parse_file(simd).map_err(|e| e.to_string())?;
    let builders = syn::parse_file(builders).map_err(|e| e.to_string())?;
    let flush = syn::parse_file(flush).map_err(|e| e.to_string())?;
    let mut quads = flush.items.iter().filter_map(|i| match i { Item::Impl(x) if matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.path.is_ident("HashLifeEngine")) => Some(&x.items), _=>None }).flatten().filter_map(|i| match i { ImplItem::Const(c) if c.ident=="PHASE1_JOIN_QUADS" => Some(c), _=>None });
    let quad_item = quads.next().ok_or("missing phase quadrants")?;
    if quads.next().is_some() {
        return Err("ambiguous phase quadrants".into());
    }
    let quads = quad_item;
    let Expr::Array(rows) = &quads.expr else {
        return Err("phase quadrant array".into());
    };
    if !quads.attrs.is_empty() || quads.ty != parse_quote!([[usize; 4]; 4]) || rows.elems.len() != 4
    {
        return Err("phase quadrant declaration".into());
    }
    let mut table = Vec::new();
    for row in &rows.elems {
        let Expr::Array(entries) = row else {
            return Err("quadrant row".into());
        };
        if entries.elems.len() != 4 {
            return Err("quadrant row length".into());
        }
        let mut values = Vec::new();
        for entry in &entries.elems {
            let Expr::Lit(lit) = entry else {
                return Err("quadrant index".into());
            };
            let syn::Lit::Int(n) = &lit.lit else {
                return Err("quadrant literal".into());
            };
            if !n.suffix().is_empty() {
                return Err("quadrant suffix".into());
            }
            let n: usize = n.base10_parse().map_err(|e: syn::Error| e.to_string())?;
            if n >= 9 {
                return Err("quadrant bound".into());
            }
            values.push(n.to_string());
        }
        table.push(format!("[{}]", values.join(",")));
    }
    let overlaps = method(&simd, "probe_and_build_canonical_overlaps_staged")?;
    let mut nodes = Nodes::default();
    nodes.visit_block(&overlaps.block);
    #[derive(Default)]
    struct Statements<'a> {
        all: Vec<&'a Stmt>,
    }
    impl<'ast> Visit<'ast> for Statements<'ast> {
        fn visit_stmt(&mut self, s: &'ast Stmt) {
            self.all.push(s);
            syn::visit::visit_stmt(self, s);
        }
    }
    let mut overlap_stmts = Statements::default();
    overlap_stmts.visit_block(&overlaps.block);
    for expected in [
        parse_quote!(let [nw, ne, sw, se] = canonical_key.children;),
        parse_quote!(let [_, nw_ne, nw_sw, nw_se] = self.node_columns.quadrants(nw);),
        parse_quote!(let [ne_nw, _, ne_sw, ne_se] = self.node_columns.quadrants(ne);),
        parse_quote!(let [sw_nw, sw_ne, _, sw_se] = self.node_columns.quadrants(sw);),
        parse_quote!(let [se_nw, se_ne, se_sw, _] = self.node_columns.quadrants(se);),
    ] {
        if !overlap_stmts.all.contains(&&expected) {
            return Err("overlap source quadrants".into());
        }
    }
    let expected: Expr = parse_quote!([
        [nw_ne, ne_nw, nw_se, ne_sw],
        [nw_sw, nw_se, sw_nw, sw_ne],
        [nw_se, ne_sw, sw_ne, se_nw],
        [ne_sw, ne_se, se_nw, se_ne],
        [sw_ne, se_nw, sw_se, se_sw],
    ]);
    let overlap_fields: Vec<_> = nodes
        .structs
        .iter()
        .filter(|s| s.path.is_ident("OverlapMissRecord"))
        .flat_map(|s| s.fields.iter())
        .filter(|f| matches!(&f.member,syn::Member::Named(n) if n=="join_children"))
        .collect();
    if overlap_fields.len() != 2 || !overlap_fields.iter().any(|f| f.expr == expected) {
        return Err("overlap joining geometry".into());
    }
    let expected_outputs: Expr = parse_quote!([
        nw,
        resolved_join_0[unique].or_invariant("overlap join should resolve"),
        ne,
        resolved_join_1[unique].or_invariant("overlap join should resolve"),
        resolved_join_2[unique].or_invariant("overlap join should resolve"),
        resolved_join_3[unique].or_invariant("overlap join should resolve"),
        sw,
        resolved_join_4[unique].or_invariant("overlap join should resolve"),
        se,
    ]);
    if !nodes
        .assignments
        .iter()
        .any(|a| *a.left == parse_quote!(miss_record.overlaps) && *a.right == expected_outputs)
    {
        return Err("overlap output ordering".into());
    }
    let center = method(&simd, "centered_subnode_batch")?;
    let mut cn = Nodes::default();
    cn.visit_block(&center.block);
    let children: Expr = parse_quote!([
        self.node_columns.quadrants(nw)[3],
        self.node_columns.quadrants(ne)[2],
        self.node_columns.quadrants(sw)[1],
        self.node_columns.quadrants(se)[0],
    ]);
    if *find_field(&cn, "JoinIntent", "children")? != children {
        return Err("center quadrant extraction".into());
    }
    let centered = method(&builders, "build_centered_population_lanes_9xn")?;
    #[derive(Default)]
    struct Calls {
        found: usize,
    }
    impl<'ast> Visit<'ast> for Calls {
        fn visit_expr_method_call(&mut self, c: &'ast syn::ExprMethodCall) {
            if *c == parse_quote!(self.centered_subnode_batch(overlap_word, active_lanes)) {
                self.found += 1;
            }
            syn::visit::visit_expr_method_call(self, c);
        }
    }
    let mut calls = Calls::default();
    calls.visit_block(&centered.block);
    if calls.found != 1 {
        return Err("centered overlap dispatch".into());
    }
    let expected_centered: syn::Block = parse_quote!({
        debug_assert!(active_lanes <= SIMD_BATCH_LANES);
        let mut centered_lanes = [[NodeId::ZERO; 9]; SIMD_BATCH_LANES];
        let mut population_lanes = AlignedU64LaneWords9::default();
        for index in 0..9 {
            let mut overlap_word = [NodeId::ZERO; SIMD_BATCH_LANES];
            for lane in 0..active_lanes {
                overlap_word[lane] = overlap_lanes[lane][index];
            }
            let centered = self.centered_subnode_batch(overlap_word, active_lanes);
            for (lane, &node) in centered.iter().take(active_lanes).enumerate() {
                centered_lanes[lane][index] = node;
                population_lanes.0[lane][index] =
                    u64::from(self.node_columns.population(node) != 0);
            }
        }
        (centered_lanes, population_lanes.0)
    });
    if *centered.block != expected_centered {
        return Err("centered overlap order".into());
    }
    let phase = method(&flush, "commit_phase1_provisional_batch")?;
    let mut pn = Nodes::default();
    pn.visit_block(&phase.block);
    #[derive(Default)]
    struct PhaseLoops<'a> {
        loops: Vec<&'a syn::ExprForLoop>,
    }
    impl<'ast> Visit<'ast> for PhaseLoops<'ast> {
        fn visit_expr_for_loop(&mut self, f: &'ast syn::ExprForLoop) {
            if *f.expr == parse_quote!(Self::PHASE1_JOIN_QUADS.into_iter().enumerate()) {
                self.loops.push(f);
            }
            syn::visit::visit_expr_for_loop(self, f);
        }
    }
    let mut phase_loops = PhaseLoops::default();
    phase_loops.visit_block(&phase.block);
    if phase_loops.loops.len() != 1 || *phase_loops.loops[0].pat != parse_quote!((join_index, quad))
    {
        return Err("phase quadrant dispatch".into());
    }
    let expected_next: Expr = parse_quote!([
        resolved_3[lane].unwrap_or_else(|| {
            shortcut_misses += 1;
            empty_child
        }),
        resolved_2[lane].unwrap_or_else(|| {
            shortcut_misses += 1;
            empty_child
        }),
        resolved_1[lane].unwrap_or_else(|| {
            shortcut_misses += 1;
            empty_child
        }),
        resolved_0[lane].unwrap_or_else(|| {
            shortcut_misses += 1;
            empty_child
        }),
    ]);
    if !pn
        .assignments
        .iter()
        .any(|a| *a.left == parse_quote!(lanes[lane].next_children) && *a.right == expected_next)
    {
        return Err("phase scheduling order".into());
    }
    let expected_task: Expr = parse_quote!(Some(TaskRecord {
        remaining: 0,
        task: PendingTask::PhaseTwo {
            next_exp,
            nw: next_children[3],
            ne: next_children[2],
            sw: next_children[1],
            se: next_children[0], // Preserve source punctuation.
        },
    }));
    if !pn
        .assignments
        .iter()
        .any(|a| *a.left == parse_quote!(state.tasks[task_id]) && *a.right == expected_task)
    {
        return Err("phase task reassembly order".into());
    }
    let mut phase_stmts = Statements::default();
    phase_stmts.visit_block(&phase.block);
    let key_call: Stmt = parse_quote!(let next_child_keys = self.discovered_jump_tasks_from_nodes(next_children, next_exp););
    if !phase_stmts.all.contains(&&key_call) {
        return Err("same exponent child scheduling".into());
    }
    let phase_children: Expr = parse_quote!([
        centered[quad[0]],
        centered[quad[1]],
        centered[quad[2]],
        centered[quad[3]],
    ]);
    if *find_field(&pn, "JoinIntent", "children")? != phase_children {
        return Err("phase join children".into());
    }
    Ok(format!(
        "definition rust_spatial_phase_quads :: \"nat list list\" where \"rust_spatial_phase_quads = [{}]\"\n\
definition rust_spatial_overlap_quads :: \"nat list list\" where \"rust_spatial_overlap_quads = [[0,1,4,5],[1,2,5,6],[2,3,6,7],[4,5,8,9],[5,6,9,10],[6,7,10,11],[8,9,12,13],[9,10,13,14],[10,11,14,15]]\"\n\
definition rust_spatial_center_quads :: \"nat list\" where \"rust_spatial_center_quads = [3,2,1,0]\"\n\
definition rust_spatial_phase_schedule_order :: \"nat list\" where \"rust_spatial_phase_schedule_order = [3,2,1,0]\"\n",
        table.join(",")
    ))
}
