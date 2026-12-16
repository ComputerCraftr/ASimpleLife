//! Source projections for retry admission and retained-root identity.
use super::gc_reserved::method;
use syn::visit::Visit;

#[derive(Default, PartialEq)]
struct PressureNames {
    fields: usize,
    markers: usize,
}

impl<'ast> Visit<'ast> for PressureNames {
    fn visit_ident(&mut self, name: &'ast syn::Ident) {
        self.fields += usize::from(name == "pressure_denied");
        self.markers += usize::from(name == "note_budget_denial");
    }
}

fn pressure_names(file: &syn::File) -> PressureNames {
    let mut names = PressureNames::default();
    names.visit_file(file);
    names
}

use syn::{Expr, Item, Stmt, parse_quote};

pub fn translate(
    memory: &str,
    mandatory_nodes: &str,
    lifetime: &str,
    growth: &str,
    session: &str,
    gc: &str,
    arena: &str,
) -> Result<String, String> {
    translate_for(
        memory,
        mandatory_nodes,
        lifetime,
        growth,
        session,
        gc,
        (arena, None),
    )
}

pub fn translate_block(
    memory: &str,
    mandatory_nodes: &str,
    lifetime: &str,
    growth: &str,
    session: &str,
    gc: &str,
    arena_block_segment: (&str, &str, &str),
) -> Result<String, String> {
    // Require the actual initializer and publication routes to match before
    // accepting the split donor's dense-method pin. Completion, live handles,
    // exclusive ownership, and region contents remain theorem premises.
    super::gc_pool_init::translate(arena_block_segment.2)?;
    super::gc_pool_routes::translate(arena_block_segment.2, arena_block_segment.0)?;
    translate_for(
        memory,
        mandatory_nodes,
        lifetime,
        growth,
        session,
        gc,
        (arena_block_segment.0, Some(arena_block_segment.1)),
    )
}

fn translate_for(
    memory: &str,
    mandatory_nodes: &str,
    lifetime: &str,
    growth: &str,
    session: &str,
    gc: &str,
    arena_and_block: (&str, Option<&str>),
) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let memory = parse(memory)?;
    let mandatory_nodes = parse(mandatory_nodes)?;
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
    let lifetime = parse(lifetime)?;
    let growth = parse(growth)?;
    let session = parse(session)?;
    let gc = parse(gc)?;
    let (arena_source, block) = arena_and_block;
    let arena = parse(arena_source)?;
    if let Some(block_source) = block {
        super::gc_directory::verify_block_fingerprint(arena_source, block_source)?;
    } else {
        super::gc_directory::verify_fingerprint(&arena)?;
    }
    super::gc_pool_packed::verify_identity(&arena)?;
    if block.is_some() {
        super::gc_pool_repack::verify_split_repack(
            arena_source,
            block.ok_or("missing split pool source")?,
        )?;
    } else {
        super::gc_pool_repack::verify(&arena)?;
    }
    use sha2::{Digest, Sha256};
    let mut reviewed = Sha256::new();
    // Pin the reviewed statements after syn has removed spans and comments.
    // This guard detects drift outside the semantic projection below. Review
    // the column and loop semantics before accepting a different digest.
    for (owner, name) in [
        ("NodeColumns", "quadrants"),
        ("NodeColumns", "set_quadrants"),
        ("NodeColumns", "copy_node"),
        ("NodeColumns", "set_remap"),
        ("NodeColumns", "remap"),
        ("NodeColumns", "location_mut"),
        ("NodeColumns", "write_node"),
        ("NodeSegment", "set_identity_ref"),
        ("NodeColumns", "clear_node_remap"),
    ] {
        let all_stmts = if block.is_some() && owner == "NodeSegment" && name == "set_identity_ref" {
            super::gc_reserved::method_with_attrs(
                &arena,
                owner,
                name,
                &[parse_quote!(#[cfg(not(feature = "pooled-loader-scratch"))])],
            )?
        } else {
            method(&arena, owner, name)?
        };
        let stmts = if name == "quadrants" {
            let audit: Stmt = parse_quote!(
                #[cfg(feature = "future-memory-audit")]
                self.note_quadrant_read();
            );
            if all_stmts.first() != Some(&audit) {
                return Err("child read audit placement".into());
            }
            &all_stmts[1..]
        } else {
            all_stmts
        };
        reviewed.update(quote::quote!(#(#stmts)*).to_string());
        // Token display escapes embedded NULs. Separate method boundaries
        // so moving a statement between methods cannot preserve the pin.
        reviewed.update([0]);
    }
    let begin = method(&memory, "HashLifeEngine", "begin_allocation_transaction")?;
    let reset: Stmt = parse_quote!(
        #[cfg(feature = "pressure-jump-backoff")]
        {
            self.allocation_lifetime.pressure_denied = false;
        }
    );
    if !begin.contains(&reset) {
        return Err("pressure reset".into());
    }
    let flag: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-jump-backoff")]
        {
            self.allocation_lifetime.pressure_denied = true;
        }
    });
    if method(&lifetime, "HashLifeEngine", "note_budget_denial")? != flag.stmts {
        return Err("pressure flag".into());
    }
    let transient: syn::Block = parse_quote!({
        if self.allocation_failed() {
            return false;
        }
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let Some(projected) = retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(bytes))
        else {
            return self.reject_allocation(u128::MAX);
        };
        if projected > self.allocation_hard_limit {
            if !self.scheduler_active {
                self.note_budget_denial();
                return self.reject_allocation(bytes);
            }
            if !self.ensure_mandatory_reservation(bytes) {
                self.note_budget_denial();
                return false;
            }
        }
        self.record_reservation_bound(bytes);
        self.allocation_transient_reserved += bytes;
        true
    });
    if super::gc_reserved::method_with_attrs(
        &memory,
        "HashLifeEngine",
        "reserve_transient_bytes",
        &[parse_quote!(#[cfg_attr(feature = "future-memory-audit", track_caller)])],
    )? != transient.stmts
    {
        return Err("transient budget provenance".into());
    }
    let mandatory_guards: [(&str, Expr); 2] = [
        (
            "prepare_mandatory_node_growth_inner",
            parse_quote!(candidate),
        ),
        (
            "prepare_mandatory_shape_batch_growth",
            parse_quote!(reservation.bytes),
        ),
    ];
    for (name, bytes) in mandatory_guards {
        let guard: Stmt = parse_quote!(if !self.ensure_mandatory_reservation(#bytes) {
            self.note_budget_denial();
            return false;
        });
        let source = if name == "prepare_mandatory_node_growth_inner" {
            &mandatory_nodes
        } else {
            &memory
        };
        if !method(source, "HashLifeEngine", name)?.contains(&guard) {
            return Err(format!("{name} budget provenance"));
        }
    }
    let active_guard: Stmt = parse_quote!(if !permitted
        && !self.ensure_mandatory_reservation(required_bytes)
    {
        self.note_budget_denial();
        return false;
    });
    let active = method(&memory, "HashLifeEngine", "record_active_jump_result")?;
    let Some(Stmt::Expr(Expr::If(nonzero), None)) = active.iter().find(|stmt| matches!(stmt, Stmt::Expr(Expr::If(i), None) if *i.cond == parse_quote!(required_bytes != 0))) else {
        return Err("active budget provenance".into());
    };
    if !nonzero.then_branch.stmts.contains(&active_guard) {
        return Err("active budget guard".into());
    }
    let transform_guard: Stmt = parse_quote!(
        #[cfg(feature = "resumable-gc")]
        if !self.ensure_mandatory_reservation(growth.bytes) {
            #[cfg(feature = "pressure-jump-backoff")]
            {
                self.allocation_lifetime.pressure_denied = true;
            }
            return false;
        }
    );
    let ordinary_guard: Stmt = parse_quote!(
        #[cfg(not(feature = "resumable-gc"))]
        if !fits(growth.bytes) && !self.ensure_mandatory_reservation(growth.bytes) {
            self.note_budget_denial();
            return false;
        }
    );
    let transform = method(
        &growth,
        "HashLifeEngine",
        "prepare_mandatory_transform_growth",
    )?;
    if !transform.contains(&transform_guard) || !transform.contains(&ordinary_guard) {
        return Err("transform budget provenance".into());
    }
    let mut rejects = memory.items.iter().filter_map(|item| match item {
        Item::Impl(owner) if owner.trait_.is_none()
          && matches!(owner.self_ty.as_ref(), syn::Type::Path(p) if p.path.is_ident("HashLifeEngine")) => Some(owner),
        _ => None,
    }).flat_map(|owner| &owner.items).filter_map(|item| match item {
        syn::ImplItem::Fn(f) if f.sig.ident == "reject_allocation" => Some(f),
        _ => None,
    });
    let reject = rejects.next().ok_or("missing reject_allocation")?;
    let mut names = PressureNames::default();
    names.visit_block(&reject.block);
    if rejects.next().is_some()
        || reject.block.stmts.last() != Some(&Stmt::Expr(parse_quote!(false), None))
        || names != PressureNames::default()
    {
        return Err("ordinary allocator rejection".into());
    }
    let root: syn::Block = parse_quote!({
        if let Some(retained) = self.retained_roots.first_mut() {
            *retained = root;
        } else {
            self.retained_roots.push(root);
        }
    });
    if method(&gc, "HashLifeEngine", "record_retained_root")? != root.stmts {
        return Err("retained root publication".into());
    }
    let remaps: Vec<_> = gc
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "remap_root_list" => Some(f),
            _ => None,
        })
        .collect();
    let expected: syn::Block = parse_quote!({
        let mut read = 0_usize;
        let mut written = 0_usize;
        while read < roots.len() {
            let started = std::time::Instant::now();
            let end = read.saturating_add(GC_SLICE_UNITS).min(roots.len());
            let units = end - read;
            while read < end {
                if let Some(root) = columns.remap(roots[read]) {
                    roots[written] = root;
                    written += 1;
                }
                read += 1;
            }
            stats.gc_engine_slice_count += 1;
            stats.gc_engine_slice_max_units = stats.gc_engine_slice_max_units.max(units);
            stats.record_slice_elapsed(started);
            if read < roots.len() {
                std::thread::yield_now();
            }
        }
        roots.truncate(written);
    });
    if remaps.len() != 1 || *remaps[0].block != expected {
        return Err("root remap loop".into());
    }
    // Pin the dense scan's control flow and the operations that assign each
    // marked old row a consecutive destination before translating children.
    let repack = method(&gc, "HashLifeEngine", "repack_nodes_slice")?;
    reviewed.update(quote::quote!(#(#repack)*).to_string());
    let compact = method(&gc, "HashLifeEngine", "compact_marked_nodes")?;
    reviewed.update([0]);
    reviewed.update(quote::quote!(#(#compact)*).to_string());
    let legacy_expected: [u8; 32] = [
        109, 8, 26, 255, 155, 229, 68, 71, 47, 131, 115, 9, 143, 145, 202, 252, 214, 93, 132, 208,
        144, 20, 236, 182, 7, 200, 69, 152, 37, 182, 55, 198,
    ];
    let later_legacy_expected: [u8; 32] = [
        193, 101, 59, 98, 160, 234, 0, 57, 239, 8, 151, 60, 248, 38, 53, 127, 119, 199, 83, 81,
        109, 135, 23, 18, 147, 212, 252, 101, 150, 141, 58, 236,
    ];
    // Reviewed split donor: the scan and compaction methods match the
    // previously checked 34a5b0ae donor; its changed column methods are
    // checked above against both packed and owned source paths. The accepted
    // mathematical theorem still assumes initialized, independent storage.
    let split_expected: [u8; 32] = [
        52, 240, 39, 166, 77, 231, 151, 250, 109, 95, 203, 42, 152, 192, 174, 200, 191, 227, 14,
        226, 231, 45, 148, 66, 101, 31, 199, 235, 163, 71, 11, 235,
    ];
    let actual = reviewed.finalize();
    let expected = if block.is_some() {
        split_expected
    } else {
        legacy_expected
    };
    if actual.as_slice() != expected
        && !(block.is_none() && actual.as_slice() == later_legacy_expected)
    {
        return Err(format!(
            "dense repack or column source differs from checked projection: {actual:?}"
        ));
    }

    let Some(Stmt::Expr(Expr::While(scan), None)) = repack
        .iter()
        .find(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
    else {
        return Err("missing dense repack scan".into());
    };
    if *scan.cond != parse_quote!(cursor.next_node < cursor.old_len && budget >= 32) {
        return Err("dense repack bounds".into());
    }
    let required: Vec<Stmt> = vec![
        parse_quote!(let current_idx = cursor.next_node;),
        parse_quote!(cursor.next_node += 1;),
        parse_quote!(if !self.node_columns.is_marked(current_idx) {
            cursor.work.logical_compare += 1;
            continue;
        }),
        parse_quote!(let remapped_node = NodeId::try_from(cursor.live)
            .or_invariant("HashLife compacted arena exceeded u32 capacity");),
        parse_quote!(self.node_columns.set_remap(current_idx, remapped_node);),
        parse_quote!(self.node_columns.copy_node(current_idx, cursor.live);),
        parse_quote!(cursor.live += 1;),
    ];
    let mut previous = None;
    for statement in required {
        let Some(index) = scan.body.stmts.iter().position(|s| *s == statement) else {
            return Err("dense repack operation".into());
        };
        if previous.is_some_and(|p| p >= index) {
            return Err("dense repack order".into());
        }
        previous = Some(index);
    }
    let child_map: Expr = parse_quote!(self.node_columns.quadrants(remapped_node).map(|child| {
        self.node_columns
            .remap(child)
            .or_invariant("live child must have a compaction remap")
    }));
    let Some(Stmt::Expr(Expr::If(branch), None)) = scan.body.stmts.iter().find(
        |s| matches!(s, Stmt::Expr(Expr::If(i), None) if *i.cond == parse_quote!(self.node_columns.level(remapped_node) == 0)),
    ) else { return Err("dense repack level branch".into()); };
    let Some((_, otherwise)) = &branch.else_branch else {
        return Err("dense repack children".into());
    };
    let Expr::Block(otherwise) = otherwise.as_ref() else {
        return Err("dense repack children block".into());
    };
    let child_stmt: Stmt = parse_quote!(let remapped_children = #child_map;);
    let set_children: Stmt =
        parse_quote!(self.node_columns.set_quadrants(remapped_node, remapped_children););
    let position = |s: &Stmt| otherwise.block.stmts.iter().position(|x| x == s);
    if !matches!((position(&child_stmt), position(&set_children)), (Some(a), Some(b)) if a < b) {
        return Err("dense repack child translation".into());
    }
    let remap_retained: Stmt = parse_quote!(remap_root_list(
        &self.node_columns,
        &mut self.retained_roots,
        &mut self.stats.gc,
    ););
    // The projection covers a completed scan. Check the cursor starts at
    // zero, the length comes from the completed cursor and remapping occurs
    // after the epoch change but before releasing any old remap segments.
    let ordered: [Stmt; 7] = [
        parse_quote!(let old_len = self.node_columns.len();),
        parse_quote!(let mut cursor = RepackCursor {
            next_node: 0,
            live: 0,
            old_len,
            work: PrimitiveWorkV1::default(),
        };),
        parse_quote!(loop {
            let started = std::time::Instant::now();
            let done = self.repack_nodes_slice(&mut cursor, GC_SLICE_UNITS);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }),
        parse_quote!(self.node_columns.set_len_after_compaction(live);),
        parse_quote!(self.arena_epoch = self.arena_epoch.checked_add(1)
            .or_invariant("HashLife arena epoch overflow");),
        remap_retained,
        parse_quote!(self.discard_epoch_bound_state();),
    ];
    let mut remaining = compact.iter();
    for statement in ordered {
        if !remaining.any(|s| *s == statement) {
            return Err("dense scan initialization, epoch or publication order".into());
        }
    }
    let clear: syn::Block = parse_quote!({
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
    });
    if method(&session, "HashLifeSession", "clear_cached_samples")? != clear.stmts {
        return Err("retry sample invalidation".into());
    }
    let inner = method(&session, "HashLifeSession", "advance_root_impl")?;
    let Some(Stmt::Expr(Expr::While(body), None)) = inner
        .iter()
        .find(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
    else {
        return Err("advance loop".into());
    };
    let gate: Stmt = parse_quote!(if self
        .allocation_gate
        .check(HashLifeAllocationClass::ArenaGrowth, 1)
        .is_err()
    {
        return Err(HashLifeAdvanceError::AllocationFailed {
            starting_generation,
            requested_delta: generations,
            completed_generations: self.current_generation - starting_generation,
            reached_generation: self.current_generation,
            requested_bytes: 1,
        });
    });
    let transaction: Stmt =
        parse_quote!(self.engine.begin_allocation_transaction(self.limits.hard_memory_bytes););
    let position = |needle: &Stmt| body.body.stmts.iter().position(|s| s == needle);
    if !matches!((position(&gate),position(&transaction)), (Some(a),Some(b)) if a < b) {
        return Err("injected gate ordering".into());
    }
    // The checked statements above account for all explicit uses in these
    // source modules. A new use must be classified before the proof is rebuilt.
    if pressure_names(&memory)
        != (PressureNames {
            fields: 1,
            markers: 4,
        })
        || pressure_names(&mandatory_nodes)
            != (PressureNames {
                fields: 0,
                markers: 1,
            })
        || pressure_names(&growth)
            != (PressureNames {
                fields: 1,
                markers: 1,
            })
        || pressure_names(&lifetime)
            != (PressureNames {
                fields: 2,
                markers: 1,
            })
    {
        return Err("pressure writer inventory".into());
    }
    // commit_reusable_node's generation check and row argument are bound
    // in gc_walk. Observe the children and payload of each physical row.
    Ok(r#"definition rust_gc_claim_write :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow>
    nat \<Rightarrow> 'a \<Rightarrow> ((nat \<Rightarrow> nat) \<times> (nat \<Rightarrow> 'a)) option" where
  "rust_gc_claim_write gens rows i row = (case rust_claim_slot (gens i) of
    None \<Rightarrow> None | Some g \<Rightarrow> Some (gens(i := g), rows(i := row)))"
definition rust_retry_publish_root :: "'a \<Rightarrow> 'a list" where
  "rust_retry_publish_root root = [root]"
definition rust_retry_remap_root :: "('a \<Rightarrow> 'b option) \<Rightarrow> 'a \<Rightarrow> 'b list" where
  "rust_retry_remap_root remap root = (case remap root of None \<Rightarrow> [] | Some newroot \<Rightarrow> [newroot])"
definition rust_retry_gate :: "bool \<Rightarrow> bool" where "rust_retry_gate injected = (\<not> injected)"
definition rust_retry_flag :: "bool \<Rightarrow> bool" where "rust_retry_flag budget_denial = budget_denial"
definition rust_retry_budget_recorded :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_retry_budget_recorded over_limit preflight_refused = (over_limit \<or> preflight_refused)"
definition rust_dense_epoch :: "64 word \<Rightarrow> 64 word option" where
  "rust_dense_epoch epoch = (if epoch = -1 then None else Some (epoch + 1))"
fun gc_dense_scan :: "nat set \<Rightarrow> nat \<Rightarrow> nat \<times> (nat \<Rightarrow> nat option)" where
  "gc_dense_scan M 0 = (0, \<lambda>_. None)"
| "gc_dense_scan M (Suc n) =
    (let (live, table) = gc_dense_scan M n in
      if n \<in> M then (Suc live, table(n := Some live)) else (live, table))"


fun rust_dense_rows :: "nat set \<Rightarrow> ((nat \<Rightarrow> nat option) \<Rightarrow> 'a \<Rightarrow> 'a) \<Rightarrow>
    (nat \<Rightarrow> 'a) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 'a" where
  "rust_dense_rows M f rows 0 = rows"
| "rust_dense_rows M f rows (Suc n) =
    (let before_rows = rust_dense_rows M f rows n in
      if n \<in> M then before_rows(fst (gc_dense_scan M n) :=
          f (snd (gc_dense_scan M (Suc n))) (before_rows n))
      else before_rows)"
"#.to_owned())
}
