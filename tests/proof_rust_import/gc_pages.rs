//! Check the exact short-circuit page-release chain and both scheduler entry arms.
use super::gc_reserved::{method, method_with_cfg};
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
    if *count != parse_quote!(const #id: usize = #n;) || value == 0 || !n.suffix().is_empty() {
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
    let expected: syn::Block = parse_quote!({
        self.result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        self.canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        self.embed_layout_cache = std::collections::HashMap::new();
        self.begin_bounded_transform_release();
        self.release_future_state();
        #[cfg(feature = "pressure-dense-active")]
        self.active_jump_results.begin_bounded_release();
        #[cfg(not(feature = "pressure-dense-active"))]
        self.active_jump_results.release_storage();
    });
    if method_with_cfg(
        &driver,
        "HashLifeEngine",
        "begin_bounded_optional_release",
        false,
    )? != expected.stmts
    {
        return Err("changed begin_bounded_optional_release".into());
    }
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-dense-active")]
        {
            self.release_transform_pages_slice(budget)
                && self.active_jump_results.release_pages_slice(budget)
        }
        #[cfg(not(feature = "pressure-dense-active"))]
        {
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
    if method_with_cfg(&dense, "DenseActive", "begin_bounded_release", true)? != expected.stmts {
        return Err("changed begin_bounded_release".into());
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
            session.engine.begin_bounded_optional_release();
            session.engine.record_gc_engine_slice(GC_SLICE_UNITS, 0);
            self.phase = 6;
        }
        6 => {
            let mut budget = OPTIONAL_PAGE_RELEASE_UNITS;
            let done = session.engine.release_optional_pages_slice(&mut budget);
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
            engine.begin_bounded_optional_release();
            budget = 0;
            self.phase = 7;
        }
        7 => {
            if engine.release_optional_pages_slice(&mut budget) {
                self.phase = 1;
            }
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
definition rust_optional_pages :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat \<times> bool" where
  "rust_optional_pages nodes roots active budget =
     (if nodes > budget then (nodes - budget + roots + active, 0, False)
      else if roots > budget - nodes then (roots - (budget - nodes) + active, 0, False)
      else (active - (budget - nodes - roots), budget - nodes - roots - active,
            active \<le> budget - nodes - roots))"
"#
    ))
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
    fn idle_trim_rejects_live_release_and_unmetered_directory() -> Result<(), String> {
        let active = include_str!("../../src/hashlife/active_index.rs");
        let dense = include_str!("../../src/hashlife/active_index/dense.rs");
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
    fn rejects_page_order_budget_and_invalidation_changes() -> Result<(), String> {
        let driver = include_str!("../../src/hashlife/gc/bounded_release.rs");
        let transform = include_str!("../../src/hashlife/canonical/transform.rs");
        let dense = include_str!("../../src/hashlife/active_index/dense.rs");
        let tail = include_str!("../../src/hashlife/session/collection/tail.rs");
        let shape = include_str!("../../src/hashlife/session/collection/shape_reclaim.rs");
        translate(driver, transform, dense, tail, shape)?;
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
                "const OPTIONAL_PAGE_RELEASE_UNITS",
                "#[cfg(test)] const OPTIONAL_PAGE_RELEASE_UNITS",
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
