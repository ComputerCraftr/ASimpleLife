//! Source-linked projection of bounded public-session sampling and work refusal.
use syn::{Expr, Item, ItemFn, Stmt};

fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = found.next().ok_or("missing through-session helper")?;
    if found.next().is_some() || !f.attrs.is_empty() || !matches!(f.vis, syn::Visibility::Inherited)
    {
        return Err("ambiguous through-session helper".into());
    }
    Ok(f)
}

fn sample_contract(file: &syn::File) -> Result<(), String> {
    let sample = function(file, "sample_words")?;
    let sample_signature: syn::Signature = syn::parse_quote!(fn sample_words(mut read: impl FnMut(usize, usize) -> Option<bool>) -> Option<[u64; 16]>);
    if sample.sig != sample_signature {
        return Err("unsupported sample signature".into());
    }
    let [initial, Stmt::Expr(Expr::ForLoop(rows), None), result] = sample.block.stmts.as_slice()
    else {
        return Err("sample body".into());
    };
    let expected_initial: Stmt = syn::parse_quote!(let mut words = [0_u64; 16];);
    let expected_result: Expr = syn::parse_quote!(Some(words));
    let expected_y: Expr = syn::parse_quote!(0_usize..32);
    let expected_x: Expr = syn::parse_quote!(0_usize..32);
    if *initial != expected_initial
        || !matches!(result, Stmt::Expr(expr, None) if *expr == expected_result)
        || !rows.attrs.is_empty()
        || rows.label.is_some()
        || *rows.pat != syn::parse_quote!(y)
        || *rows.expr != expected_y
    {
        return Err("sample rows".into());
    }
    let [Stmt::Expr(Expr::ForLoop(columns), None)] = rows.body.stmts.as_slice() else {
        return Err("sample columns".into());
    };
    if !columns.attrs.is_empty()
        || columns.label.is_some()
        || *columns.pat != syn::parse_quote!(x)
        || *columns.expr != expected_x
    {
        return Err("sample column range".into());
    }
    let [sample_cell] = columns.body.stmts.as_slice() else {
        return Err("sample cell statement".into());
    };
    let expected_cell: Stmt = syn::parse_quote!(if read(x, y)? {
        words[crate::hashlife::tile_layout::slot(4, x, y)] |=
            1_u64 << crate::hashlife::tile_layout::bit(x, y);
    });
    if *sample_cell != expected_cell {
        return Err("sample cell packing".into());
    }
    Ok(())
}

/// Check a standalone sampler fixture without requiring a session impl.
pub fn verify_sample(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    sample_contract(&file)
}

fn verify_caller(file: &syn::File) -> Result<(), String> {
    let mut implementations = file.items.iter().filter_map(|item| match item {
        Item::Impl(i) if matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(i),
        _ => None,
    });
    let owner = implementations
        .next()
        .ok_or("missing through-session impl")?;
    if implementations.next().is_some() || owner.trait_.is_some() || !owner.attrs.is_empty() {
        return Err("ambiguous through-session impl".into());
    }
    let mut methods = owner.items.iter().filter_map(|item| match item {
        syn::ImplItem::Fn(f) if f.sig.ident == "through_seam_query_cancellable" => Some(f),
        _ => None,
    });
    let method = methods.next().ok_or("missing through-session caller")?;
    if methods.next().is_some() || method.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("ambiguous through-session caller".into());
    }
    let mut wrappers = owner.items.iter().filter_map(|item| match item {
        syn::ImplItem::Fn(f) if f.sig.ident == "through_seam_query" => Some(f),
        _ => None,
    });
    let wrapper = wrappers.next().ok_or("missing through-session wrapper")?;
    let wrapper_signature: syn::Signature = syn::parse_quote!(fn through_seam_query(&mut self, origin: (Coord, Coord), demand: ThroughSeamDemand, budget: usize) -> Option<ThroughSeamResponse>);
    let mut actual_wrapper = wrapper.sig.clone();
    actual_wrapper.inputs = actual_wrapper.inputs.into_iter().collect();
    let wrapper_body: syn::Block = syn::parse_quote!({
        self.through_seam_query_cancellable(origin, demand, budget, || false)
    });
    if wrappers.next().is_some()
        || wrapper.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(wrapper.vis, syn::Visibility::Public(_))
        || actual_wrapper != wrapper_signature
        || wrapper.block != wrapper_body
    {
        return Err("through-session wrapper changed".into());
    }
    let expected: syn::Signature = syn::parse_quote!(fn through_seam_query_cancellable(&mut self, origin: (Coord, Coord), demand: ThroughSeamDemand, budget: usize, mut cancelled: impl FnMut() -> bool) -> Option<ThroughSeamResponse>);
    let mut signature = method.sig.clone();
    signature.inputs = signature.inputs.into_iter().collect();
    if signature != expected || !matches!(method.vis, syn::Visibility::Public(_)) {
        return Err("through-session caller signature".into());
    }
    let [
        root,
        epoch,
        pre,
        physical,
        depth,
        work,
        Stmt::Local(sample),
        hit,
        sector_crop,
        consistency,
        crop,
        Stmt::Expr(Expr::ForLoop(rows), None),
        post,
        result,
    ] = method.block.stmts.as_slice()
    else {
        return Err("through-session caller body".into());
    };
    let expected: [Stmt; 11] = [
        syn::parse_quote!(let root = self.current_root?;),
        syn::parse_quote!(let epoch = self.engine.arena_epoch;),
        syn::parse_quote!(if cancelled() || self.engine.poll_advance_cancellation() {
            return None;
        }),
        syn::parse_quote!(let physical = physical::admit_seam(demand.physical_seam)?;),
        syn::parse_quote!(let depth = usize::try_from(self.engine.node_columns.level(root)).ok()?;),
        syn::parse_quote!(let work = checked_work(origin, depth, budget)?;),
        syn::parse_quote!(let hit = physical::first_hit(words, through_glider::Demand { frames: demand.frames, covector: demand.covector, modulus: demand.modulus, prior: demand.prior, physical_seam: demand.physical_seam, },)?;),
        syn::parse_quote!(let (unframed_crop, source_mask) = through_glider::solve(words, 8)?;),
        syn::parse_quote!(if source_mask != hit.source_mask {
            return None;
        }),
        syn::parse_quote!(let mut crop = [0_u64; 4];),
        syn::parse_quote!(if self.engine.arena_epoch != epoch
            || self.current_root != Some(root)
            || cancelled()
            || self.engine.poll_advance_cancellation()
        {
            return None;
        }),
    ];
    let actual = [
        root,
        epoch,
        pre,
        physical,
        depth,
        work,
        hit,
        sector_crop,
        consistency,
        crop,
        post,
    ];
    if actual.iter().zip(&expected).any(|(a, b)| **a != *b) {
        return Err("through-session guard or solver wiring".into());
    }
    let expected_sample_pattern: syn::Pat = syn::parse_quote!(words);
    let Some(sample_init) = &sample.init else {
        return Err("uninitialized session sample".into());
    };
    let Expr::Try(sample_try) = sample_init.expr.as_ref() else {
        return Err("session sample propagation".into());
    };
    let Expr::Call(sample_call) = sample_try.expr.as_ref() else {
        return Err("session sample call".into());
    };
    let Expr::Closure(reader) = sample_call.args.first().ok_or("missing session reader")? else {
        return Err("session reader closure".into());
    };
    let Expr::Block(reader_body) = reader.body.as_ref() else {
        return Err("session reader body".into());
    };
    let expected_reader: syn::Block = syn::parse_quote!({
        if x == 0 && y % 2 == 0 && (cancelled() || self.engine.poll_advance_cancellation()) {
            return None;
        }
        let px = origin.0.checked_add(Coord::try_from(x).ok()?)?;
        let py = origin.1.checked_add(Coord::try_from(y).ok()?)?;
        Some(self.engine.node_cell_alive(
            root,
            self.current_origin_x,
            self.current_origin_y,
            px,
            py,
        ))
    });
    let reader_x: syn::Pat = syn::parse_quote!(x);
    let reader_y: syn::Pat = syn::parse_quote!(y);
    if !sample.attrs.is_empty()
        || sample.pat != expected_sample_pattern
        || sample_init.diverge.is_some()
        || !sample_try.attrs.is_empty()
        || !sample_call.attrs.is_empty()
        || sample_call.args.len() != 1
        || !matches!(sample_call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("sample_words"))
        || !reader.attrs.is_empty()
        || reader.capture.is_some()
        || reader.asyncness.is_some()
        || reader.constness.is_some()
        || reader.lifetimes.is_some()
        || !matches!(reader.output, syn::ReturnType::Default)
        || reader.inputs.len() != 2
        || reader.inputs[0] != reader_x
        || reader.inputs[1] != reader_y
        || !reader_body.attrs.is_empty()
        || reader_body.label.is_some()
        || reader_body.block != expected_reader
    {
        return Err("unsupported through-session reader".into());
    }
    let crop_stmt: Stmt = syn::parse_quote!(for y in 0_usize..16 {
        for x in 0_usize..16 {
            let tile = crate::hashlife::tile_layout::slot(2, x, y);
            let bit = crate::hashlife::tile_layout::bit(x, y);
            if unframed_crop[tile] & (1_u64 << bit) != 0 {
                let (tx, ty) = physical.action.transform_coords(x, y, 15);
                crop[crate::hashlife::tile_layout::slot(2, tx, ty)] |=
                    1_u64 << crate::hashlife::tile_layout::bit(tx, ty);
            }
        }
    });
    if Stmt::Expr(Expr::ForLoop(rows.clone()), None) != crop_stmt {
        return Err("through-session crop transport".into());
    }
    let expected_result: Expr = syn::parse_quote!(Some(ThroughSeamResponse {
        source_mask: hit.source_mask,
        values: hit.values,
        no_hit_masks: hit.no_hit_masks,
        first_hit: hit.first_hit,
        encoded_powers: hit.encoded_powers,
        crop,
        source_reads: 1024,
        work_bound: work,
    }));
    if !matches!(result, Stmt::Expr(expr, None) if *expr == expected_result) {
        return Err("through-session publication".into());
    }
    Ok(())
}

/// The reader and its cancellation behavior remain abstract; this checks the
/// actual bounded Rust traversal and checked arithmetic around that reader.
pub fn render(source: &str, bitgrid: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured through-session source".into());
    }
    super::check_rust_namespace(
        &file,
        &["usize", "u64", "bool", "Option", "Some", "None", "FnMut"],
    )?;
    verify_caller(&file)?;
    let mut imports = file.items.iter().filter_map(|item| match item {
        Item::Use(u) => Some(u),
        _ => None,
    });
    let expected_session: syn::ItemUse = syn::parse_quote!(
        use super::HashLifeSession;
    );
    let expected_coord: syn::ItemUse = syn::parse_quote!(
        use crate::bitgrid::Coord;
    );
    let expected_solver: syn::ItemUse = syn::parse_quote!(
        use crate::hashlife::scheduler::packed_parent::through_glider::{self, physical};
    );
    if imports.next() != Some(&expected_session)
        || imports.next() != Some(&expected_coord)
        || imports.next() != Some(&expected_solver)
        || imports.next().is_some()
    {
        return Err("through-session imports".into());
    }
    let grid = syn::parse_file(bitgrid).map_err(|e| e.to_string())?;
    let mut coord = grid.items.iter().filter_map(|item| match item {
        Item::Type(t) if t.ident == "Coord" => Some(t),
        _ => None,
    });
    let expected_coord_type: syn::ItemType = syn::parse_quote!(
        pub type Coord = i64;
    );
    if coord.next() != Some(&expected_coord_type) || coord.next().is_some() {
        return Err("through-session coordinate type".into());
    }
    sample_contract(&file)?;
    let work = function(&file, "checked_work")?;
    let work_signature: syn::Signature = syn::parse_quote!(fn checked_work(origin: (Coord, Coord), depth: usize, budget: usize) -> Option<usize>);
    if work.sig != work_signature {
        return Err("unsupported work signature".into());
    }
    let expected_work: syn::Block = syn::parse_quote!({
        origin.0.checked_add(31)?;
        origin.1.checked_add(31)?;
        let work = 1024_usize
            .checked_mul(depth.checked_add(1)?)?
            .checked_add(4096)?;
        (budget >= work).then_some(work)
    });
    if *work.block != expected_work {
        return Err("unsupported checked work".into());
    }
    Ok(r#"definition rust_through_sample_step :: "(nat \<Rightarrow> nat \<Rightarrow> bool option) \<Rightarrow> 64 word list option \<Rightarrow> nat \<times> nat \<Rightarrow> 64 word list option" where
  "rust_through_sample_step reader state yx = (case state of None \<Rightarrow> None | Some words \<Rightarrow> (let y = fst yx; x = snd yx; tile = rust_tile_slot 4 x y; bit_index = rust_tile_bit x y in case reader x y of None \<Rightarrow> None | Some alive \<Rightarrow> Some (if alive then words[tile := words ! tile OR push_bit bit_index 1] else words)))"
definition rust_through_sample_words :: "(nat \<Rightarrow> nat \<Rightarrow> bool option) \<Rightarrow> 64 word list option" where
  "rust_through_sample_words reader = foldl (rust_through_sample_step reader) (Some (replicate 16 0)) (concat (map (\<lambda>y. map (\<lambda>x. (y,x)) [0..<32]) [0..<32]))"
definition rust_through_sample_location :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "rust_through_sample_location x y = (rust_tile_slot 4 x y, rust_tile_bit x y)"
definition rust_through_session_publish :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> 'a option" where
  "rust_through_session_publish root_ok pre_ok seam_ok work_ok sample_ok hit_ok crop_ok mask_ok stable_ok post_ok payload = (if root_ok \<and> pre_ok \<and> seam_ok \<and> work_ok \<and> sample_ok \<and> hit_ok \<and> crop_ok \<and> mask_ok \<and> stable_ok \<and> post_ok then Some payload else None)"
definition rust_through_checked_work :: "int \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_through_checked_work ox oy depth budget = (let w = 1024 * (depth + 1) + 4096 in if ox + 31 < 9223372036854775808 \<and> oy + 31 < 9223372036854775808 \<and> depth + 1 < 18446744073709551616 \<and> 1024 * (depth + 1) < 18446744073709551616 \<and> w < 18446744073709551616 \<and> w \<le> budget then Some w else None)"
"#.into())
}
