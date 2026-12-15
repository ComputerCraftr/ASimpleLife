//! Source-checked projection of unused shape-segment tail release.
//! Allocator behavior and the preceding compaction refinement are assumptions.
use super::gc_reserved::method;
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

pub fn translate(rows: &str, trim: &str, gc: &str) -> Result<String, String> {
    let rows = syn::parse_file(rows).map_err(|e| e.to_string())?;
    let trim = syn::parse_file(trim).map_err(|e| e.to_string())?;
    let gc = syn::parse_file(gc).map_err(|e| e.to_string())?;
    for (file, name, value) in [
        (&rows, "ROWS_PER_SEGMENT", 4096usize),
        (&rows, "COMPACT_ROWS_PER_SEGMENT", 4096usize),
        (&rows, "COMPACT_FIRST_ROWS", 32usize),
        (&gc, "GC_SLICE_UNITS", 4096),
    ] {
        let constants: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Const(c) if c.ident == name => Some(c),
                _ => None,
            })
            .collect();
        if constants.len() != 1
            || !constants[0].attrs.is_empty()
            || *constants[0].ty != parse_quote!(usize)
            || *constants[0].expr
                != syn::parse_str::<Expr>(&value.to_string()).map_err(|e| e.to_string())?
        {
            return Err(format!("changed {name}"));
        }
    }
    let aliases: Vec<_> = rows
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Type(alias) if alias.ident == "ShapeRows" => Some(alias),
            _ => None,
        })
        .collect();
    let expected_alias: syn::ItemType = parse_quote!(
        pub(super) type ShapeRows =
            SegmentedRows<CanonicalShapeMeta, COMPACT_ROWS_PER_SEGMENT, COMPACT_FIRST_ROWS>;
    );
    if !matches!(aliases.as_slice(), [alias] if **alias == expected_alias) {
        return Err("changed compact shape page size".into());
    }
    let methods: Vec<_> = rows
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(i)
                if i.trait_.is_none()
                    && i.attrs.is_empty()
                    && i.generics
                        == parse_quote!(<T: Copy, const PAGE: usize, const FIRST: usize>)
                    && *i.self_ty == parse_quote!(SegmentedRows<T, PAGE, FIRST>) =>
            {
                Some(i)
            }
            _ => None,
        })
        .flat_map(|i| &i.items)
        .filter_map(|item| match item {
            ImplItem::Fn(f)
                if f.sig.ident == "release_unused_tail_slice" || f.sig.ident == "clear" =>
            {
                Some(f)
            }
            _ => None,
        })
        .collect();
    let clear: syn::Block = parse_quote!({
        self.len = 0;
    });
    if methods.len() != 2
        || methods[0].sig != parse_quote!(fn clear(&mut self))
        || !methods[0].attrs.is_empty()
        || methods[0].block != clear
    {
        return Err("changed segmented row invalidation".into());
    }
    let methods = &methods[1..];
    let cfg: syn::Attribute = parse_quote!(#[cfg(any(feature = "pressure-shape-trim",all(feature = "resumable-gc",any(feature = "segmented-transform-storage", feature = "pressure-dense-active"))))]);
    let expected: syn::Block = parse_quote!({
        let required = self.len.div_ceil(PAGE);
        while *budget != 0 && self.segments.len() > required {
            *budget -= 1;
            let segment = self.segments.pop().or_invariant("unused shape segment");
            self.segment_bytes -= segment.capacity() * std::mem::size_of::<T>();
        }
        self.segments.len() == required
    });
    let signature: syn::Signature =
        parse_quote!(fn release_unused_tail_slice(&mut self, budget: &mut usize) -> bool);
    if methods.len() != 1
        || methods[0].sig != signature
        || methods[0]
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .ne([&cfg])
        || methods[0].block != expected
    {
        return Err("changed tail slice".into());
    }
    let wrapper: syn::Block = parse_quote!({
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .canonical_caches
                .shapes
                .release_unused_tail_slice(&mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
    });
    if method(&trim, "HashLifeEngine", "trim_rebuilt_shape_tail")? != wrapper.stmts {
        return Err("changed trim driver".into());
    }
    let compact = method(&gc, "HashLifeEngine", "compact_marked_nodes")?;
    let tail: Vec<Stmt> = vec![
        parse_quote!(self.discard_epoch_bound_state();),
        parse_quote!(#[cfg(feature = "pressure-shape-trim")] self.trim_rebuilt_shape_tail();),
        parse_quote!(self.record_reclamation_work(work);),
    ];
    if !compact.ends_with(&tail) {
        return Err("changed trim publication position".into());
    }
    Ok(r#"definition rust_shape_tail_required :: "nat \<Rightarrow> nat" where
  "rust_shape_tail_required live = (live + 4095) div 4096"
definition rust_shape_tail_slice :: "nat \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat \<times> nat list \<times> nat" where
  "rust_shape_tail_slice live budget capacities =
    (let count = min budget (length capacities - rust_shape_tail_required live) in
      (budget - count, take (length capacities - count) capacities,
       sum_list (drop (length capacities - count) capacities)))"
"#
    .into())
}

/// Pin the non-reserved compact backing path and mandatory preflight.
/// Reserved staged branches are checked for dispatch, but their publication and
/// rollback are not covered by this projection. Allocator outcomes and exact
/// capacities remain assumptions.
pub fn translate_backing(
    rows: &str,
    memory: &str,
    mandatory_nodes: &str,
) -> Result<String, String> {
    let rows = syn::parse_file(rows).map_err(|e| e.to_string())?;
    let memory = syn::parse_file(memory).map_err(|e| e.to_string())?;
    let mandatory_nodes = syn::parse_file(mandatory_nodes).map_err(|e| e.to_string())?;
    let module: syn::ItemMod = parse_quote!(
        mod mandatory_nodes;
    );
    if memory
        .items
        .iter()
        .filter(|item| matches!(item, Item::Mod(m) if *m == module))
        .count()
        != 1
    {
        return Err("mandatory-node module registration".into());
    }
    fn find<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
        let matches: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Impl(owner)
                    if owner.trait_.is_none()
                        && owner.attrs.is_empty()
                        && owner.generics
                            == parse_quote!(<T: Copy, const PAGE: usize, const FIRST: usize>)
                        && *owner.self_ty == parse_quote!(SegmentedRows<T, PAGE, FIRST>) =>
                {
                    Some(owner)
                }
                _ => None,
            })
            .flat_map(|owner| &owner.items)
            .filter_map(|item| match item {
                ImplItem::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .collect();
        match matches.as_slice() {
            [method] => Ok(*method),
            _ => Err(format!("missing or ambiguous backing method {name}")),
        }
    }
    use sha2::{Digest, Sha256};
    let mut reviewed = Sha256::new();
    // Pin normalized method signatures and statements, including all fallible
    // paths. Method separators prevent moving code between ownership stages.
    for name in [
        "capacity",
        "allocated_bytes",
        "growth_plan",
        "growth_reservation_bytes",
        "try_reserve_exact",
        "try_reserve_with",
    ] {
        let actual = find(&rows, name)?;
        if actual.attrs.iter().any(|attr| !attr.path().is_ident("doc")) {
            return Err(format!("configured compact backing method {name}"));
        }
        let signature = &actual.sig;
        let visibility = &actual.vis;
        let statements = &actual.block.stmts;
        let legacy: Vec<_> = if name == "try_reserve_exact" {
            let staged: Stmt = parse_quote!(
                #[cfg(feature = "reserved-gc-step")]
                if let Some(mut preparation) = preparation::PreparedRows::begin(self, additional)? {
                    loop {
                        let mut budget = 4096;
                        if preparation.poll(self, &mut budget)? {
                            break;
                        }
                    }
                    let mut budget = 4096;
                    return preparation
                        .commit(self, &mut budget)?
                        .then_some(())
                        .ok_or(());
                }
            );
            if statements.iter().filter(|stmt| **stmt == staged).count() != 1 {
                return Err("staged row preparation changed".into());
            }
            statements
                .iter()
                .filter(|stmt| **stmt != staged)
                .cloned()
                .collect()
        } else {
            statements.to_vec()
        };
        reviewed.update(quote::quote!(#visibility #signature #(#legacy)*).to_string());
        reviewed.update([0]);
    }
    // The staged path is a distinct transaction. Check its branch exactly,
    // then pin only the legacy fallthrough that backs the existing row model.
    let reservation = method(
        &memory,
        "HashLifeEngine",
        "mandatory_shape_batch_reservation",
    )?;
    reviewed.update(quote::quote!(#(#reservation)*).to_string());
    reviewed.update([0]);
    let growth = method(
        &mandatory_nodes,
        "HashLifeEngine",
        "prepare_mandatory_node_growth_inner",
    )?;
    let staged: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if let Some(prepared) =
            self.try_atomic_node_batch(additional, arena_additional, shape.metadata_extra)
        {
            if prepared {
                return true;
            }
            if self.poll_advance_cancellation() {
                return false;
            }
            return self.reject_allocation(candidate);
        }
    );
    if growth.iter().filter(|stmt| **stmt == staged).count() != 1 {
        return Err("atomic batch admission changed".into());
    }
    let index_staged: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        let shape_intern_result = self.reserve_compact_index_pair_bounded(additional);
    );
    let index_fallback: Stmt = parse_quote!(
        #[cfg(not(feature = "reserved-gc-step"))]
        let shape_intern_result = self.reserve_shape_index(additional);
    );
    if !growth
        .windows(2)
        .any(|pair| pair == [index_staged.clone(), index_fallback.clone()])
    {
        return Err("staged index and fallback ordering".into());
    }
    let old_index: Stmt =
        parse_quote!(let shape_intern_result = self.reserve_shape_index(additional););
    let legacy: Vec<_> = growth
        .iter()
        .filter(|stmt| **stmt != staged && **stmt != index_staged)
        .map(|stmt| {
            if *stmt == index_fallback {
                old_index.clone()
            } else {
                stmt.clone()
            }
        })
        .collect();
    reviewed.update(quote::quote!(#(#legacy)*).to_string());
    reviewed.update([0]);
    let pin = reviewed.finalize();
    if pin.as_slice()
        != [
            146, 164, 43, 188, 188, 193, 165, 212, 48, 7, 155, 223, 178, 205, 107, 19, 67, 105,
            242, 113, 120, 131, 71, 56, 103, 73, 195, 218, 219, 61, 231, 136,
        ]
    {
        return Err(format!("unreviewed compact backing syntax {pin:?}"));
    }
    // Bind the checked arithmetic separately from the whole-body integrity
    // pin: the projection below is the actual reservation formula, not an
    // unconstrained estimate of directory and newly allocated page bytes.
    let charge = find(&rows, "growth_reservation_bytes")?;
    let expected_charge: syn::Block = parse_quote!({
        let (target, missing, first_new, directory) = self.growth_plan(additional)?;
        let first_old = self
            .segments
            .first()
            .map_or(0, |page| page.capacity().min(PAGE));
        let first_alloc = if first_new > first_old { first_new } else { 0 };
        let full_new = missing.checked_sub(usize::from(self.segments.is_empty() && missing > 0))?;
        let rows = first_alloc.checked_add(full_new.checked_mul(PAGE)?)?;
        let directory_bytes = if directory {
            target.checked_mul(std::mem::size_of::<Vec<T>>())?
        } else {
            0
        };
        (directory_bytes as u128)
            .checked_add((rows as u128).checked_mul(std::mem::size_of::<T>() as u128)?)
    });
    if charge.sig
        != parse_quote!(fn growth_reservation_bytes(&self, additional: usize) -> Option<u128>)
        || charge.block != expected_charge
    {
        return Err("changed checked compact backing charge".into());
    }
    let reservation = method(
        &memory,
        "HashLifeEngine",
        "mandatory_shape_batch_reservation",
    )?;
    let compact: Stmt = parse_quote!(
        #[cfg(feature = "compact-shape-index")]
        let (metadata_extra, metadata_bytes) = match self.canonical_caches.shapes.growth_reservation_bytes(appended) {
            Some(bytes) => (appended, bytes),
            None => { self.reject_allocation(u128::MAX); return None; }
        };
    );
    let candidate: Stmt = parse_quote!(let Some(candidate) = table_bytes.checked_add(metadata_bytes) else {
        self.reject_allocation(u128::MAX);
        return None;
    };);
    let position = |stmts: &[Stmt], needle: &Stmt| stmts.iter().position(|s| s == needle);
    if !matches!((position(reservation, &compact), position(reservation, &candidate)), (Some(a), Some(b)) if a < b)
    {
        return Err("compact backing reservation charge".into());
    }
    let published: Stmt = Stmt::Expr(
        parse_quote!(Some(MandatoryShapeBatchReservation {
            metadata_extra,
            bytes: candidate,
        })),
        None,
    );
    if reservation.last() != Some(&published) {
        return Err("compact backing reservation result".into());
    }
    let growth = method(
        &mandatory_nodes,
        "HashLifeEngine",
        "prepare_mandatory_node_growth_inner",
    )?;
    let shape: Stmt = parse_quote!(let shape = match self.mandatory_shape_batch_reservation(additional) {
        Some(reservation) => reservation,
        None => return false,
    };);
    let combined: Stmt = parse_quote!(let candidate = match shape.bytes.checked_add(arena_bytes).and_then(|bytes| bytes.checked_add(intern_bytes)) {
        Some(bytes) => bytes,
        None => return self.reject_allocation(u128::MAX),
    };);
    let admission: Stmt = parse_quote!(if !self.ensure_mandatory_reservation(candidate) {
        self.note_budget_denial();
        return false;
    });
    let reserve: Stmt = parse_quote!(let metadata_result = if shape.metadata_extra == 0 {
        Ok(())
    } else {
        self.canonical_caches.shapes.try_reserve_exact(shape.metadata_extra)
    };);
    let failure: Stmt = parse_quote!(if metadata_result.is_err() {
        return self.reject_allocation(candidate);
    });
    if !matches!((position(growth, &shape), position(growth, &combined), position(growth, &admission), position(growth, &reserve), position(growth, &failure)),
        (Some(a), Some(b), Some(c), Some(d), Some(e)) if a < b && b < c && c < d && d < e)
    {
        return Err("compact backing reserve publication order".into());
    }
    Ok(r#"definition rust_shape_backing_charge :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_shape_backing_charge old first_new full_pages page_size row_bytes directory_bytes =
    (if first_new > old then first_new else 0) * row_bytes + full_pages * page_size * row_bytes + directory_bytes"
definition rust_shape_backing_checked :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_shape_backing_checked old first_new missing gc_empty gc_target gc_page row_bytes directory_entry gc_directory usize_limit wide_limit =
    (let omitted = (if gc_empty \<and> missing > 0 then 1 else 0);
         gc_full = missing - omitted;
         gc_first = (if first_new > old then first_new else 0);
         page_rows = gc_full * gc_page;
         gc_rows = gc_first + page_rows;
         gc_dir = (if gc_directory then gc_target * directory_entry else 0);
         gc_total = gc_dir + gc_rows * row_bytes
     in if missing < omitted \<or> page_rows > usize_limit \<or> gc_rows > usize_limit \<or>
           gc_dir > usize_limit \<or> gc_rows * row_bytes > wide_limit \<or> gc_total > wide_limit
        then None else Some gc_total)"
definition rust_shape_backing_commit :: "bool \<Rightarrow> (nat \<times> 'a list) list \<Rightarrow> nat option \<Rightarrow> (nat \<times> 'a list) list \<Rightarrow> (nat \<times> 'a list) list" where
  "rust_shape_backing_commit success old first_owner new_pages =
    (if \<not> success then old else
       (case old of [] \<Rightarrow> new_pages | (owner, contents) # tail \<Rightarrow>
          (case first_owner of None \<Rightarrow> (owner, contents) | Some fresh \<Rightarrow> (fresh, contents)) # tail @ new_pages))"
"#.into())
}
