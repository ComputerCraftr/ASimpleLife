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

#[cfg(test)]
mod tests {
    use super::translate;
    const ROWS: &str = include_str!("../../src/hashlife/shape_rows.rs");
    const TRIM: &str = include_str!("../../src/hashlife/gc/shape_trim.rs");
    const GC: &str = include_str!("../../src/hashlife/gc.rs");
    #[test]
    fn rejects_tail_and_publication_mutations() {
        assert!(translate(ROWS, TRIM, GC).is_ok());
        assert!(
            translate(
                &ROWS.replace(
                    "COMPACT_FIRST_ROWS: usize = 32",
                    "COMPACT_FIRST_ROWS: usize = 64"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                &ROWS.replace(
                    "COMPACT_ROWS_PER_SEGMENT: usize = 4096",
                    "COMPACT_ROWS_PER_SEGMENT: usize = 2048"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(translate(&ROWS.replace("*budget -= 1;", "*budget -= 2;"), TRIM, GC).is_err());
        assert!(
            translate(
                &ROWS.replace(
                    "segment.capacity() * std::mem::size_of::<T>()",
                    "segment.len() * std::mem::size_of::<T>()"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                ROWS,
                &TRIM.replace("GC_SLICE_UNITS, budget", "0, budget"),
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                ROWS,
                TRIM,
                &GC.replace(
                    "self.trim_rebuilt_shape_tail();",
                    "self.discard_epoch_bound_state();"
                )
            )
            .is_err()
        );
    }
}
