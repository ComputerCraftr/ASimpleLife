//! Check the exact short-circuit page-release chain and both scheduler entry arms.
use super::gc_reserved::{method, method_with_attrs, method_with_cfg};
use syn::{Stmt, parse_quote};

fn page_constant(source: &syn::File, name: &str) -> Result<u32, String> {
    let mut counts = source.items.iter().filter_map(|item| match item {
        syn::Item::Const(c) if c.ident == name => Some(c),
        _ => None,
    });
    let (Some(count), None) = (counts.next(), counts.next()) else {
        return Err("missing or ambiguous page constant".into());
    };
    let syn::Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Int(n),
        ..
    }) = &*count.expr
    else {
        return Err("expected literal page constant".into());
    };
    let value = n.base10_parse::<u32>().map_err(|e| e.to_string())?;
    let id = &count.ident;
    let visibility: syn::Visibility = if name == "OPTIONAL_PAGE_RELEASE_UNITS" {
        parse_quote!(pub(super))
    } else {
        syn::Visibility::Inherited
    };
    if *count != parse_quote!(#visibility const #id: usize = #n;)
        || value == 0
        || !n.suffix().is_empty()
    {
        return Err("configured, suffixed or empty page constant".into());
    }
    Ok(value)
}

pub fn translate(
    driver: &str,
    transform: &str,
    dense: &str,
    tail: &str,
    shape: &str,
) -> Result<String, String> {
    let parse = |text: &str| syn::parse_file(text).map_err(|e| e.to_string());
    let driver = parse(driver)?;
    let transform = parse(transform)?;
    let dense = parse(dense)?;
    let tail = parse(tail)?;
    let quota = page_constant(&tail, "OPTIONAL_PAGE_RELEASE_UNITS")?;
    let shape = parse(shape)?;
    // A resumed cursor must never skip a shard, including the borrowed tail
    // and owned/borrowed shape entry paths.
    let free_body = |file: &syn::File, name: &str| -> Result<Vec<Stmt>, String> {
        let mut found = file.items.iter().filter_map(|item| match item {
            syn::Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        });
        let (Some(f), None) = (found.next(), found.next()) else {
            return Err(format!("missing or ambiguous {name}"));
        };
        if f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
            return Err(format!("configured {name}"));
        }
        Ok(f.block.stmts.clone())
    };
    let tail_start: syn::Block = parse_quote!({
        if session.engine.retained_roots.first().copied() != session.current_root
            || session.engine.arena_epoch.checked_add(1).is_none()
        {
            return None;
        }
        let cutoff = session.engine.completed_dead_tail_cutoff()?;
        Some(HashLifeTailReclamation {
            session,
            state: TailCursor {
                cutoff: Some(cutoff),
                cursor: ProbeRetainCursor::default(),
                slot_cursor: 0,
                shard_cursor: 0,
                result_cursor: 0,
                phase: 0,
                released_bytes: 0,
            },
        })
    });
    let shape_start: syn::Block = parse_quote!({
        if !session.engine.at_gc_safepoint()
            || session.engine.retained_roots.len() > 1
            || session.engine.retained_roots.first().copied() != session.current_root
            || !session.engine.completed_shape_mark()
        {
            return None;
        }
        let next_epoch = session.engine.canonical_caches.shape_epoch.checked_add(1)?;
        Some(ShapeReclaimCursor {
            cursor: ProbeRetainCursor::default(),
            row: 0,
            shard_cursor: 0,
            result_cursor: 0,
            head: None,
            count: 0,
            next_epoch,
            phase: 0,
            invalid: false,
        })
    });
    if free_body(&tail, "begin")? != tail_start.stmts
        || free_body(&shape, "begin_state")? != shape_start.stmts
    {
        return Err("changed owned shard cursor initialization".into());
    }
    let expected: syn::Block = parse_quote!({
        self.result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        self.begin_owned_optional_release();
        #[cfg(feature = "pressure-dense-active")]
        self.active_jump_results.begin_bounded_release();
    });
    let eager = [
        parse_quote!(#[cfg(any(feature = "reserved-gc-step", all(test, feature = "segmented-transform-storage")))]),
    ];
    if method_with_attrs(
        &driver,
        "HashLifeEngine",
        "begin_bounded_optional_release",
        &eager,
    )? != expected.stmts
    {
        return Err("changed begin_bounded_optional_release".into());
    }
    let expected_owned: syn::Block = parse_quote!({
        self.canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        self.embed_layout_cache = std::collections::HashMap::new();
        self.begin_bounded_transform_release();
        self.release_future_state();
        #[cfg(not(feature = "pressure-dense-active"))]
        self.active_jump_results.release_storage();
    });
    if method_with_cfg(
        &driver,
        "HashLifeEngine",
        "begin_owned_optional_release",
        false,
    )? != expected_owned.stmts
    {
        return Err("changed owned optional release".into());
    }
    let expected: syn::Block = parse_quote!({
        if !self
            .result_caches
            .release_owned_result_slice(result_cursor, budget)
        {
            return false;
        }
        #[cfg(feature = "pressure-dense-active")]
        {
            self.active_jump_results
                .release_owned_shard(shard_cursor, budget)
                && self.release_transform_pages_slice(budget)
                && self.active_jump_results.release_pages_slice(budget)
        }
        #[cfg(not(feature = "pressure-dense-active"))]
        {
            let _ = shard_cursor;
            self.release_transform_pages_slice(budget)
        }
    });
    if method_with_cfg(
        &driver,
        "HashLifeEngine",
        "release_optional_pages_slice",
        false,
    )? != expected.stmts
    {
        return Err("changed release_optional_pages_slice".into());
    }
    let expected: syn::Block = parse_quote!({
        self.transform_state.canonical_cache.release_storage();
        self.transform_state.intern.release_storage();
        #[cfg(test)]
        self.transform_state.cache.release_storage();
        #[cfg(feature = "segmented-transform-storage")]
        {
            self.transform_state.nodes.clear();
            self.transform_state.packed_roots.clear();
        }
        #[cfg(not(feature = "segmented-transform-storage"))]
        {
            self.transform_state.nodes = Vec::new();
            self.transform_state.packed_roots = Vec::new();
        }
    });
    if method_with_cfg(
        &transform,
        "HashLifeEngine",
        "begin_bounded_transform_release",
        true,
    )? != expected.stmts
    {
        return Err("changed begin_bounded_transform_release".into());
    }
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "segmented-transform-storage")]
        {
            self.transform_state.nodes.release_unused_tail_slice(budget)
                && self
                    .transform_state
                    .packed_roots
                    .release_unused_tail_slice(budget)
        }
        #[cfg(not(feature = "segmented-transform-storage"))]
        {
            let _ = budget;
            true
        }
    });
    if method_with_cfg(
        &transform,
        "HashLifeEngine",
        "release_transform_pages_slice",
        true,
    )? != expected.stmts
    {
        return Err("changed release_transform_pages_slice".into());
    }
    let expected: syn::Block = parse_quote!({
        for table in &mut self.tables {
            table.release_storage();
        }
        self.table_bytes = 0;
        self.rows.clear();
    });
    if method_with_attrs(&dense, "DenseActive", "begin_bounded_release", &eager)? != expected.stmts
    {
        return Err("changed begin_bounded_release".into());
    }
    let expected_shard: syn::Block = parse_quote!({
        if *cursor < SHARDS && *budget != 0 && self.table_bytes == 0 {
            *budget -= 1;
            *cursor = SHARDS;
        }
        while *cursor < SHARDS && *budget > 0 {
            let table = &mut self.tables[*cursor];
            let bytes = table.allocated_bytes();
            *cursor += 1;
            *budget -= 1;
            if bytes != 0 {
                self.table_bytes -= bytes;
                table.release_storage();
                if *cursor == SHARDS {
                    self.rows.clear();
                }
                return false;
            }
        }
        if *cursor >= SHARDS {
            self.rows.clear();
            true
        } else {
            false
        }
    });
    if method_with_cfg(&dense, "DenseActive", "release_owned_shard", true)? != expected_shard.stmts
    {
        return Err("changed owned shard release".into());
    }
    let expected: syn::Block = parse_quote!({ self.rows.release_unused_tail_slice(budget) });
    if method_with_cfg(&dense, "DenseActive", "release_pages_slice", true)? != expected.stmts {
        return Err("changed release_pages_slice".into());
    }
    let prefix: syn::Block = parse_quote!({
        let started = std::time::Instant::now();
        let changes_allocation = matches!(self.phase, 0 | 3 | 6);
    });
    let expected: syn::ExprMatch = parse_quote!(match self.phase {
        0 => {
            session.engine.begin_owned_optional_release();
            session.engine.record_gc_engine_slice(GC_SLICE_UNITS, 0);
            self.phase = 6;
        }
        6 => {
            let mut budget = OPTIONAL_PAGE_RELEASE_UNITS;
            let done = session.engine.release_optional_pages_slice(
                &mut budget,
                &mut self.result_cursor,
                &mut self.shard_cursor,
            );
            session
                .engine
                .record_gc_engine_slice(OPTIONAL_PAGE_RELEASE_UNITS, budget);
            if done {
                self.phase = 1;
            }
        }
    });
    let body = method(&tail, "TailCursor", "poll")?;
    let Some(Stmt::Expr(syn::Expr::Match(actual), _)) = body.get(prefix.stmts.len()) else {
        return Err("missing TailCursor poll".into());
    };
    if !body.starts_with(&prefix.stmts)
        || actual.expr != expected.expr
        || !actual.arms.starts_with(&expected.arms)
    {
        return Err("changed TailCursor page polling".into());
    }
    let prefix: syn::Block = parse_quote!({
        let engine = &mut session.engine;
        let started = std::time::Instant::now();
        let changes_allocation = matches!(self.phase, 0 | 4 | 7);
        let mut budget = GC_SLICE_UNITS;
    });
    let expected: syn::ExprMatch = parse_quote!(match self.phase {
        0 => {
            engine.begin_owned_optional_release();
            budget = 0;
            self.phase = 7;
        }
        7 => {
            let page_limit = budget.min(super::tail::OPTIONAL_PAGE_RELEASE_UNITS);
            let mut page_budget = page_limit;
            if engine.release_optional_pages_slice(
                &mut page_budget,
                &mut self.result_cursor,
                &mut self.shard_cursor,
            ) {
                self.phase = 1;
            }
            budget -= page_limit - page_budget;
        }
    });
    let body = method(&shape, "ShapeReclaimCursor", "poll")?;
    let Some(Stmt::Expr(syn::Expr::Match(actual), _)) = body.get(prefix.stmts.len()) else {
        return Err("missing ShapeReclaimCursor poll".into());
    };
    if !body.starts_with(&prefix.stmts)
        || actual.expr != expected.expr
        || !actual.arms.starts_with(&expected.arms)
    {
        return Err("changed ShapeReclaimCursor page polling".into());
    }
    Ok(format!(
        r#"definition rust_tail_page_quota :: nat where
  "rust_tail_page_quota = {quota}"
definition rust_owned_shard_release :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat \<times> bool" where
  "rust_owned_shard_release vacant shards cursor budget empty_prefix =
     (if cursor < shards \<and> budget > 0 \<and> vacant then (shards,budget - 1,True) else
      let skipped = min empty_prefix (min (shards - cursor) budget);
          next = cursor + skipped; left = budget - skipped
      in if next \<ge> shards then (next,left,True)
         else if left = 0 then (next,left,False)
         else (next + 1,left - 1,False))"
definition rust_optional_pages :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat \<times> bool" where
  "rust_optional_pages nodes roots active budget =
     (if nodes > budget then (nodes - budget + roots + active, 0, False)
      else if roots > budget - nodes then (roots - (budget - nodes) + active, 0, False)
      else (active - (budget - nodes - roots), budget - nodes - roots - active,
            active \<le> budget - nodes - roots))"
"#
    ))
}

/// Pin the owned scattered-publication boundary and the phases after the
/// intern filter. The returned model deliberately assumes the mark and the
/// filter primitives satisfy their separately checked contracts.
pub fn translate_owned(tail: &str, walk: &str) -> Result<String, String> {
    let tail = syn::parse_file(tail).map_err(|e| e.to_string())?;
    let walk = syn::parse_file(walk).map_err(|e| e.to_string())?;
    let mut starts = tail.items.iter().filter_map(|item| match item {
        syn::Item::Fn(f) if f.sig.ident == "begin_scattered_owned" => Some(f),
        _ => None,
    });
    let (Some(start), None) = (starts.next(), starts.next()) else {
        return Err("missing or ambiguous scattered owner".into());
    };
    let expected: syn::Block = parse_quote!({
        let admitted = session.engine.retained_roots.first().copied() == session.current_root
            && session.engine.arena_epoch.checked_add(1).is_some()
            && session.engine.completed_scattered_dead_slots().is_some();
        let state = admitted.then(|| TailCursor {
            cutoff: None,
            cursor: ProbeRetainCursor::default(),
            slot_cursor: 0,
            shard_cursor: 0,
            result_cursor: 0,
            phase: 0,
            released_bytes: 0,
        });
        HashLifeOwnedTailReclamation { session, state }
    });
    if start.attrs.iter().any(|a| !a.path().is_ident("doc")) || start.block.stmts != expected.stmts
    {
        return Err("changed scattered owner admission".into());
    }
    let complete: syn::Block = parse_quote!({
        if !self.at_gc_safepoint()
            || self.retained_roots.len() > 1
            || self.node_columns.has_free_slots()
        {
            return None;
        }
        let pending = self.last_collection.pending_mark.as_ref()?;
        if !pending.complete || pending.snapshot != self.mark_snapshot() {
            return None;
        }
        let dead = self.node_count().saturating_sub(pending.cursor.live);
        (dead != 0).then_some(dead)
    });
    if method_with_cfg(
        &walk,
        "HashLifeEngine",
        "completed_scattered_dead_slots",
        true,
    )? != complete.stmts
    {
        return Err("changed current-mark admission".into());
    }
    let owner_poll: syn::Block = parse_quote!({
        let Some(state) = self.state.as_mut() else {
            return HashLifeTailPoll::Unavailable;
        };
        let done = state.poll(&mut self.session);
        if done {
            HashLifeTailPoll::Complete
        } else {
            HashLifeTailPoll::Pending
        }
    });
    let owner_cancel: syn::Block = parse_quote!({ self.session });
    if method(&tail, "HashLifeOwnedTailReclamation", "poll")? != owner_poll.stmts
        || method(&tail, "HashLifeOwnedTailReclamation", "into_session")? != owner_cancel.stmts
    {
        return Err("changed owned poll or cancellation".into());
    }
    let body = method(&tail, "TailCursor", "poll")?;
    let Some(Stmt::Expr(syn::Expr::Match(actual), _)) = body.get(2) else {
        return Err("missing owned phases".into());
    };
    let expected: syn::ExprMatch = parse_quote!(match self.phase {
        1 => {
            let engine = &mut session.engine;
            let columns = &engine.node_columns;
            let mut budget = GC_SLICE_UNITS;
            let mut receipt = ProbeWorkReceipt::default();
            #[cfg(not(feature = "compact-node-index"))]
            let done = engine.intern.retain_for_gc_bounded(
                &mut self.cursor,
                &mut budget,
                &mut receipt,
                |key, node| {
                    columns.is_marked(node.index()) && packed_node_is_live_for_cache(key, columns)
                },
            );
            #[cfg(feature = "compact-node-index")]
            let done = engine.intern.retain_for_gc_bounded(
                &mut self.cursor,
                &mut budget,
                &mut receipt,
                |raw| {
                    let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                    if node.index() >= columns.len() || !columns.is_marked(node.index()) {
                        return false;
                    }
                    let key = if columns.level(node) == 0 {
                        HashLifeEngine::packed_leaf_key(columns.population(node) == 1)
                    } else {
                        columns.packed_key(node)
                    };
                    packed_node_is_live_for_cache(key, columns)
                },
            );
            engine
                .future_state
                .admission
                .record_probe_receipt(WorkPhase::Reclamation, receipt);
            engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            if done {
                self.phase = 2;
            }
        }
        2 => {
            let engine = &mut session.engine;
            if let Some(cutoff) = self.cutoff {
                engine.node_columns.set_len_after_compaction(cutoff);
            }
            engine.arena_epoch += 1;
            engine.last_collection.pending_mark = None;
            session.previous_root = session.current_root;
            session.checkpoint_epoch = session.checkpoint_epoch.wrapping_add(1);
            session.clear_cached_samples();
            session
                .engine
                .record_gc_engine_slice(GC_SLICE_UNITS, GC_SLICE_UNITS - 1);
            self.phase = if self.cutoff.is_some() { 3 } else { 5 };
        }
        5 => {
            let engine = &mut session.engine;
            let mut budget = GC_SLICE_UNITS;
            let done = engine
                .node_columns
                .publish_free_slots_slice(&mut self.slot_cursor, &mut budget);
            engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            if done {
                engine.last_collection.nodes = engine.node_count();
                engine.last_collection.needs_repack = false;
                engine.stats.gc.gc_reason = "scattered_slots";
                self.phase = 4;
            }
        }
    });
    if actual.arms.len() != 7
        || actual.arms[2] != expected.arms[0]
        || actual.arms[3] != expected.arms[1]
        || actual.arms[5] != expected.arms[2]
    {
        return Err("changed publication or scattered phase".into());
    }
    let suffix: syn::Block = parse_quote!({
        session.engine.stats.gc.record_slice_elapsed(started);
        if changes_allocation {
            session.engine.sample_allocation_lifetime();
            session
                .memory_budget
                .sync_retained(session.allocated_bytes());
        }
        self.phase == 4
    });
    if body.get(3..) != Some(suffix.stmts.as_slice()) {
        return Err("changed owned poll completion".into());
    }
    Ok(r#"definition rust_owned_publish :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat \<times> nat" where
  "rust_owned_publish root epoch phase = (root, epoch + 1, if phase = 2 then 5 else phase)"
definition rust_owned_cancel :: "nat \<times> nat \<times> nat \<Rightarrow> nat \<times> nat" where
  "rust_owned_cancel s = (fst s, fst (snd s))"
definition rust_owned_scatter_step :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_owned_scatter_step done phase = (if phase = 5 \<and> done then 4 else phase)"
definition rust_owned_scatter_poll :: "bool \<Rightarrow> nat \<times> nat \<times> nat \<Rightarrow> nat \<times> nat \<times> nat" where
  "rust_owned_scatter_poll done s = (fst s, fst (snd s), rust_owned_scatter_step done (snd (snd s)))"
"#.into())
}

/// Pin each owned result-table release and its budget/cursor control.
pub fn verify_result_owners(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected: syn::Block = syn::parse_str(
        r#"{
        macro_rules! release {
            ($field:ident) => {{
                if self.$field.allocated_bytes() != 0 {
                    self.$field.release_storage();
                    true
                } else {
                    false
                }
            }};
        }
        while *cursor < 9 && *budget > 0 {
            let released = match *cursor {
                0 => release!(jump),
                1 => release!(root),
                2 => release!(overlap),
                3 => release!(oriented),
                4 => release!(materialized_packed),
                5 => release!(structural_fast_path),
                6 => release!(packed_structural_fast_path),
                7 => release!(shells),
                8 => release!(bounds),
                _ => false,
            };
            *cursor += 1;
            *budget -= 1;
            if released {
                return false;
            }
        }
        *cursor >= 9
    }"#,
    )
    .map_err(|e| e.to_string())?;
    if method_with_cfg(&file, "ResultCaches", "release_owned_result_slice", true)? != expected.stmts
    {
        return Err("changed owned result release".into());
    }
    Ok(r#"definition rust_result_owner_order :: "nat list" where
  "rust_result_owner_order = [0,1,2,3,4,5,6,7,8]"
definition rust_result_owner_names :: "string list" where
  "rust_result_owner_names = [''jump'', ''root'', ''overlap'', ''oriented'', ''materialized_packed'',
    ''structural_fast_path'', ''packed_structural_fast_path'', ''shells'', ''bounds'']"
fun rust_result_owner_poll :: "'a option list \<Rightarrow> nat \<Rightarrow> ('a option list \<times> nat \<times> nat \<times> bool)" where
  "rust_result_owner_poll [] budget = ([],budget,0,True)" |
  "rust_result_owner_poll (x # xs) 0 = (x # xs,0,0,False)" |
  "rust_result_owner_poll (None # xs) (Suc budget) =
     (case rust_result_owner_poll xs budget of (ys,left,visited,done) \<Rightarrow>
       (None # ys,left,Suc visited,done))" |
  "rust_result_owner_poll (Some x # xs) (Suc budget) = (None # xs,budget,1,False)"
fun rust_result_owner_changes :: "'a option list \<Rightarrow> 'a option list \<Rightarrow> nat" where
  "rust_result_owner_changes [] ys = 0" |
  "rust_result_owner_changes (x # xs) [] = 0" |
  "rust_result_owner_changes (x # xs) (y # ys) =
    (if x = y then 0 else 1) + rust_result_owner_changes xs ys"
"#.into())
}

/// Verify the live-row early exit and the shared budget for page and
/// directory release. Derive the final owner count from the shard constant.
pub fn translate_idle(active: &str, dense: &str) -> Result<String, String> {
    let active = syn::parse_file(active).map_err(|e| e.to_string())?;
    let dense = syn::parse_file(dense).map_err(|e| e.to_string())?;
    let shards = page_constant(&active, "SHARDS")?;
    let idle = super::gc_reserved::method_with_attrs(
        &dense,
        "DenseActive",
        "trim_idle_storage",
        &[parse_quote!(#[cfg(feature = "pressure-shape-trim")])],
    )?;
    let expected: syn::Block = parse_quote!({
        let mut report = SliceReport::default();
        if !self.rows.is_empty() {
            return report;
        }
        let start = std::time::Instant::now();
        let mut budget = GC_SLICE_UNITS;
        const FINAL_RELEASE: usize = 1 + 2 * SHARDS;
        if self.rows.release_unused_tail_slice(&mut budget)
            && budget >= FINAL_RELEASE
            && (self.table_bytes != 0 || self.rows.allocated_bytes() != 0)
        {
            self.release_storage();
            budget -= FINAL_RELEASE;
        }
        report.observe(GC_SLICE_UNITS - budget, start.elapsed().as_nanos());
        report
    });
    if idle != expected.stmts {
        return Err("changed active idle-release guard or charge".into());
    }
    let reset = super::gc_reserved::method_with_attrs(
        &dense,
        "DenseActive",
        "release_storage",
        &[parse_quote!(#[cfg(any(test, feature = "pressure-jump-backoff"))])],
    )?;
    if reset != [parse_quote!(*self = Self::new(ProbeMode::Mutable);)] {
        return Err("changed active directory release".into());
    }
    Ok(format!(
        r#"definition rust_idle_final_units :: nat where
  "rust_idle_final_units = 1 + 2 * {shards}"
definition rust_idle_trim :: "nat \<Rightarrow> nat list \<Rightarrow> bool \<Rightarrow> nat \<times> nat list \<times> bool" where
  "rust_idle_trim live pages storage =
    (if live \<noteq> 0 then (0,pages,False)
     else let (left,kept,freed) = rust_shape_tail_slice 0 rust_gc_slice_units pages;
              finish = (kept = [] \<and> rust_idle_final_units \<le> left \<and> storage)
          in (rust_gc_slice_units - left + (if finish then rust_idle_final_units else 0),kept,finish))"
"#
    ))
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn owned_scatter_import_rejects_root_epoch_phase_and_cancellation_mutations()
    -> Result<(), String> {
        let tail = include_str!("../../../src/hashlife/session/collection/tail.rs");
        let walk = include_str!("../../../src/hashlife/gc/root_walk.rs");
        super::translate_owned(tail, walk)?;
        for (from, to) in [
            ("engine.arena_epoch += 1;", "engine.arena_epoch += 2;"),
            (
                "session.previous_root = session.current_root;",
                "session.previous_root = None;",
            ),
            (
                "self.phase = if self.cutoff.is_some() { 3 } else { 5 };",
                "self.phase = 4;",
            ),
            ("self.slot_cursor, &mut budget", "0, &mut budget"),
        ] {
            let changed = tail.replacen(from, to, 1);
            assert_ne!(changed, tail);
            assert!(super::translate_owned(&changed, walk).is_err());
        }
        let lf = tail.replace("\r\n", "\n");
        for newline in ["\n", "\r\n"] {
            let source = lf.replace('\n', newline);
            super::translate_owned(&source, walk)?;
            let signature =
                format!("pub fn into_session(self) -> HashLifeSession {{{newline}        ");
            let changed = source.replacen(
                &format!("{signature}self.session"),
                &format!("{signature}todo!()"),
                1,
            );
            assert_ne!(changed, source);
            assert!(super::translate_owned(&changed, walk).is_err());
        }
        let changed = walk.replace("pending.snapshot != self.mark_snapshot()", "false");
        assert_ne!(changed, walk);
        assert!(super::translate_owned(tail, &changed).is_err());
        Ok(())
    }

    #[test]
    fn idle_trim_rejects_live_release_and_unmetered_directory() -> Result<(), String> {
        let active = include_str!("../../../src/hashlife/active_index.rs");
        let dense = include_str!("../../../src/hashlife/active_index/dense.rs");
        super::translate_idle(active, dense)?;
        for (from, to) in [
            ("if !self.rows.is_empty()", "if self.rows.is_empty()"),
            ("budget >= FINAL_RELEASE", "budget > 0"),
            ("budget -= FINAL_RELEASE", "budget -= 1"),
            ("1 + 2 * SHARDS", "1 + SHARDS"),
        ] {
            let changed = dense.replace(from, to);
            assert_ne!(changed, dense);
            assert!(super::translate_idle(active, &changed).is_err());
        }
        Ok(())
    }

    #[test]
    fn owned_result_release_rejects_order_budget_and_cursor_mutations() -> Result<(), String> {
        let source = include_str!("../../../src/hashlife/cache_lifecycle.rs");
        for line_endings in [
            source.replace("\r\n", "\n"),
            source.replace("\r\n", "\n").replace('\n', "\r\n"),
        ] {
            let imported = super::verify_result_owners(&line_endings)?;
            assert!(imported.contains("rust_result_owner_order"));
            assert!(imported.contains("rust_result_owner_poll"));
            for (before, after) in [
                ("0 => release!(jump)", "0 => release!(root)"),
                ("*cursor += 1;", "*cursor += 2;"),
                ("*budget -= 1;", "*budget -= 0;"),
                ("if released {", "if !released {"),
            ] {
                let changed = line_endings.replacen(before, after, 1);
                assert_ne!(changed, line_endings);
                assert!(super::verify_result_owners(&changed).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_page_order_budget_and_invalidation_changes() -> Result<(), String> {
        let driver = include_str!("../../../src/hashlife/gc/bounded_release.rs");
        let transform = include_str!("../../../src/hashlife/canonical/transform.rs");
        let dense = include_str!("../../../src/hashlife/active_index/dense.rs");
        let tail = include_str!("../../../src/hashlife/session/collection/tail.rs");
        let shape = include_str!("../../../src/hashlife/session/collection/shape_reclaim.rs");
        translate(driver, transform, dense, tail, shape)?;
        let bad_result_tail = tail.replacen("result_cursor: 0", "result_cursor: 1", 1);
        assert_ne!(bad_result_tail, tail);
        assert!(translate(driver, transform, dense, &bad_result_tail, shape).is_err());
        let bad_result_shape = shape.replacen("result_cursor: 0", "result_cursor: 1", 1);
        assert_ne!(bad_result_shape, shape);
        assert!(translate(driver, transform, dense, tail, &bad_result_shape).is_err());
        let bad_tail = tail.replacen("shard_cursor: 0", "shard_cursor: 1", 1);
        assert_ne!(bad_tail, tail);
        assert!(translate(driver, transform, dense, &bad_tail, shape).is_err());
        let bad_shape = shape.replacen("shard_cursor: 0", "shard_cursor: 1", 1);
        assert_ne!(bad_shape, shape);
        assert!(translate(driver, transform, dense, tail, &bad_shape).is_err());
        for (before, after) in [
            ("if bytes != 0", "if bytes == 0"),
            ("*budget -= 1;", "*budget -= 0;"),
        ] {
            let changed = dense.replacen(before, after, 1);
            assert_ne!(changed, dense);
            assert!(translate(driver, transform, &changed, tail, shape).is_err());
        }
        for (before, after) in [
            (
                "budget.min(super::tail::OPTIONAL_PAGE_RELEASE_UNITS)",
                "budget",
            ),
            ("budget -= page_limit - page_budget;", "budget -= 1;"),
        ] {
            let changed = shape.replacen(before, after, 1);
            assert_ne!(changed, shape);
            let actual = translate(driver, transform, dense, tail, &changed);
            assert!(actual.is_err());
        }
        for changed in [
            tail.replace(
                "let mut budget = OPTIONAL_PAGE_RELEASE_UNITS;",
                "let mut budget = GC_SLICE_UNITS;",
            ),
            tail.replace(
                "OPTIONAL_PAGE_RELEASE_UNITS, budget",
                "GC_SLICE_UNITS, budget",
            ),
            tail.replace(
                "pub(super) const OPTIONAL_PAGE_RELEASE_UNITS",
                "#[cfg(test)] pub(super) const OPTIONAL_PAGE_RELEASE_UNITS",
            ),
            format!("{tail}\nconst OPTIONAL_PAGE_RELEASE_UNITS: usize = 1;"),
        ] {
            assert!(translate(driver, transform, dense, &changed, shape).is_err());
        }
        assert!(
            translate(
                &driver.replace(
                    "&& self.active_jump_results.release_pages_slice(budget)",
                    "|| self.active_jump_results.release_pages_slice(budget)"
                ),
                transform,
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                &transform.replace("nodes.clear()", "packed_roots.clear()"),
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                &transform.replace("&& self", "|| self"),
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                &dense.replace(
                    "self.rows.release_unused_tail_slice(budget)",
                    "self.rows.release_unused_tail_slice(&mut 4096)"
                ),
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                dense,
                &tail.replace("self.phase = 6;", "self.phase = 1;"),
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                dense,
                tail,
                &shape.replace("self.phase = 7;", "self.phase = 1;")
            )
            .is_err()
        );
        Ok(())
    }
}
