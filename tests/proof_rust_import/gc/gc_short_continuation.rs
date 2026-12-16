//! Source-bound admission projection; tick implementation and ownership remain opaque.
use syn::{Item, Stmt, parse_quote};

pub fn translate(stream: &str, owner: &str) -> Result<String, String> {
    let stream = syn::parse_file(stream).map_err(|e| e.to_string())?;
    let owner = syn::parse_file(owner).map_err(|e| e.to_string())?;
    let level: Item = parse_quote!(
        const MAX_LEVEL: u32 = 12;
    );
    if stream.items.iter().filter(|item| **item == level).count() != 1 {
        return Err("changed stream level bound".into());
    }
    let methods: Vec<_> = stream
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(i)
                if matches!(&*i.self_ty, syn::Type::Path(p) if p.path.is_ident("Stream"))
                    && i.attrs.is_empty() =>
            {
                Some(i)
            }
            _ => None,
        })
        .flat_map(|i| &i.items)
        .filter_map(|item| match item {
            syn::ImplItem::Fn(f) if f.sig.ident == "supports_requested_horizon" => Some(f),
            _ => None,
        })
        .collect();
    let enabled: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "bounded-stream-continuation")]
        pub(super) fn supports_requested_horizon(s: &HashLifeSession, generations: u64) -> bool {
            const WORST_TICK_POSITIONS: u64 = 1 << (2 * (MAX_LEVEL - 1));
            const MAX_REQUEST_POSITIONS: u64 = 1 << 24;
            s.current_generation.checked_add(generations).is_some()
                && (Self::supports_horizon(s, generations)
                || (generations > 1 && generations.checked_mul(WORST_TICK_POSITIONS)
                    .is_some_and(|positions| positions <= MAX_REQUEST_POSITIONS)
                    && Self::supports_horizon(s, 1)))
        }
    };
    let disabled: syn::ImplItemFn = parse_quote! {
        #[cfg(not(feature = "bounded-stream-continuation"))]
        pub(super) fn supports_requested_horizon(s: &HashLifeSession, generations: u64) -> bool {
            Self::supports_horizon(s, generations)
        }
    };
    let same = |got: &&syn::ImplItemFn, want: &syn::ImplItemFn| {
        got.sig == want.sig
            && got.vis == want.vis
            && got.block == want.block
            && got
                .attrs
                .iter()
                .filter(|a| !a.path().is_ident("doc"))
                .eq(want.attrs.iter())
    };
    if methods.len() != 2
        || methods.iter().filter(|f| same(f, &enabled)).count() != 1
        || methods.iter().filter(|f| same(f, &disabled)).count() != 1
    {
        return Err("changed short continuation admission".into());
    }
    let horizon: syn::Block = parse_quote!({
        let Some(root) = s.current_root else {
            return false;
        };
        if s.current_generation.checked_add(generations).is_none() {
            return false;
        }
        let Some(extra) = generations
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
        else {
            return false;
        };
        let initial_level = s.engine.node_columns.level(root);
        if !(2..=MAX_LEVEL).contains(&initial_level)
            || initial_level
                .checked_add(extra)
                .is_none_or(|level| level > MAX_LEVEL)
        {
            return false;
        }
        let mut origin = (s.current_origin_x, s.current_origin_y);
        for offset in 0..=extra {
            let Some(x) = origin.0.checked_sub(2) else {
                return false;
            };
            let Some(y) = origin.1.checked_sub(2) else {
                return false;
            };
            origin = (x, y);
            let Some(level) = initial_level
                .checked_add(offset)
                .and_then(|n| n.checked_add(1))
            else {
                return false;
            };
            if RootGeometry::new(level, x, y).is_err() {
                return false;
            }
        }
        true
    });
    if super::gc_reserved::method(&stream, "Stream", "supports_horizon")? != horizon.stmts {
        return Err("changed checked horizon".into());
    }
    let from = super::gc_reserved::method(&stream, "Stream", "from_prepared")?;
    let expected_from: syn::Block = parse_quote!({
        let prepared = s.reserved_step?;
        let root = s.current_root?;
        if generations == 0
            || s.current_generation.checked_add(generations).is_none()
            || prepared.root != root
            || prepared.generation != s.current_generation
            || prepared.arena_epoch != s.engine.arena_epoch
            || prepared.slot_revision != s.engine.node_columns.slot_revision()
            || prepared.shape_epoch != s.engine.canonical_caches.shape_epoch
            || prepared.shape_revision != s.engine.canonical_caches.shape_reuse_revision
            || prepared.node_count != s.engine.node_count()
            || prepared.shape_count != s.engine.canonical_caches.shapes.len()
            || prepared.node_index_len != s.engine.intern.len()
            || prepared.shape_index_len != s.engine.canonical_caches.shape_intern.len()
            || prepared.row_limit < s.engine.node_count()
            || !s
                .engine
                .reserved_shape_mark_covers(prepared.row_limit.max(prepared.shape_count))
        {
            return None;
        }
        if !Self::supports_requested_horizon(s, generations) {
            return None;
        }
        Self::new(s)
    });
    if from != expected_from.stmts {
        return Err("changed prepared stream admission".into());
    }
    let new = super::gc_reserved::method(&stream, "Stream", "new")?;
    let admission: syn::Block = parse_quote!({
        let root = s.current_root?;
        let level = s.engine.node_columns.level(root);
        if !s.engine.node_columns.join_ready()
            || !(2..=MAX_LEVEL).contains(&level)
            || !s.engine.at_gc_safepoint()
            || s.engine.retained_roots.as_slice() != [root]
            || s.current_generation == u64::MAX
            || s.allocated_bytes()
                .checked_add(size_of::<HashLifeOwnedAdvance>() as u128)?
                > s.limits.hard_memory_bytes
        {
            return None;
        }
        let origin = (
            s.current_origin_x.checked_sub(2)?,
            s.current_origin_y.checked_sub(2)?,
        );
        RootGeometry::new(level + 1, origin.0, origin.1).ok()?;
    });
    if new.len() != admission.stmts.len() + 1 || new[..admission.stmts.len()] != admission.stmts {
        return Err("changed per-tick stream revalidation".into());
    }
    let begin: Vec<_> = owner
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "begin" => Some(f),
            _ => None,
        })
        .collect();
    let pooled: Stmt = parse_quote! {
        #[cfg(all(feature = "reserved-gc-step", feature = "pooled-loader-scratch"))]
        let pooled_pressure_horizon = generations > 1
            && allocated > limits.hard_memory_bytes / 2
            && (session.engine.node_columns.pool_join_available() || session.engine.node_columns.pool_join_is_published())
            && super::reserved_step::Stream::supports_requested_horizon(&session, generations);
    };
    if begin.len() != 1
        || begin[0]
            .block
            .stmts
            .iter()
            .filter(|stmt| **stmt == pooled)
            .count()
            != 1
    {
        return Err("changed pooled stream admission".into());
    }
    Ok(r#"definition rust_short_continuation :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_short_continuation whole old n multiply_ok one = (whole \<and> (old \<or> (n > 1 \<and> multiply_ok \<and> n * 4194304 \<le> 16777216 \<and> one)))""#.into())
}
