//! Source-pinned projection of optional arena-directory reservation and publication.
//! The model assumes the Rust allocator honors successful `try_reserve_exact` and
//! checked arithmetic; it does not prove allocator behavior or engine liveness.
use super::gc_reserved::method;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use syn::{Stmt, parse_quote};

fn check_source(source: &str, expected: &str) -> Result<syn::File, String> {
    let normalized = source.replace("\r\n", "\n");
    let mut digest = String::new();
    for byte in Sha256::digest(normalized.as_bytes()) {
        write!(&mut digest, "{byte:02x}").map_err(|error| error.to_string())?;
    }
    if digest != expected {
        return Err("changed directory donor digest".into());
    }
    syn::parse_file(&normalized).map_err(|error| error.to_string())
}

fn contains_once(stmts: &[Stmt], target: &Stmt) -> bool {
    stmts.iter().filter(|stmt| *stmt == target).count() == 1
}

fn check_558_audit_cfg(arena: &syn::File) -> Result<(), String> {
    let attrs: Vec<syn::Attribute> = vec![parse_quote!(
        #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    )];
    let expected: syn::Block = parse_quote!({
        let covers_tail = minimum.checked_add(1).is_none_or(|start| {
            start >= self.len
                || self.segments.len().saturating_sub(start / NODE_SEGMENT_LEN)
                    <= slot_search::MAX_SEGMENTS
        });
        (
            self.free_slots,
            self.free_index_enabled && covers_tail,
            self.len < self.capacity(),
        )
    });
    if super::gc_reserved::method_with_attrs(
        arena,
        "NodeColumns",
        "audit_failed_slot_search",
        &attrs,
    )? != expected.stmts
    {
        return Err("changed audit-only slot search".into());
    }
    Ok(())
}

pub(super) fn verify_fingerprint(arena: &syn::File) -> Result<(), String> {
    verify_fingerprint_for(arena, None)
}

/// Source projection for the split BlockPool. Arena ownership and initialized
/// slot invariants remain premises; this does not authorize publication.
pub fn verify_block_fingerprint(arena: &str, block: &str) -> Result<(), String> {
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    verify_fingerprint_for(&arena, Some(block))
}

fn verify_fingerprint_for(arena: &syn::File, block: Option<&str>) -> Result<(), String> {
    // The abstract fingerprint law below assumes a live, initialized node;
    // check both default and pooled accessor paths before preserving that law.
    if let Some(block) = block {
        super::gc_pool_address::verify_block_pool_access(arena, block)?;
    } else {
        super::gc_pool_address::verify_pool_access(arena)?;
    }
    super::gc_pool_address::verify_population(arena)?;
    super::gc_pool_packed::verify_arena(arena)?;
    let location: syn::Block = parse_quote!({
        debug_assert!(index < self.len);
        (
            &self.segments[index >> NODE_SEGMENT_SHIFT],
            index & NODE_SEGMENT_MASK,
        )
    });
    if method(arena, "NodeColumns", "location")? != location.stmts {
        return Err("changed arena location".into());
    }
    let level: syn::Block = parse_quote!({
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            u32::from(segment.levels[row])
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let _ = (segment, row);
            u32::from(self.byte_word(node.index(), false))
        }
    });
    let population: syn::Block = parse_quote!({
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location(node.index());
        PopulationStat {
            #[cfg(not(feature = "pooled-loader-scratch"))]
            lo: segment.population_los[row],
            #[cfg(feature = "pooled-loader-scratch")]
            lo: self.population_word(node.index(), false),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            hi: segment.population_his[row],
            #[cfg(feature = "pooled-loader-scratch")]
            hi: self.population_word(node.index(), true),
            #[cfg(not(feature = "pooled-loader-scratch"))]
            saturated: segment.flags[row] & POPULATION_SATURATED != 0,
            #[cfg(feature = "pooled-loader-scratch")]
            saturated: self.byte_word(node.index(), true) & POPULATION_SATURATED != 0,
        }
    });
    let child: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.child_word(node.index(), which)
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location(node.index());
            match which {
                0 => segment.nws[row],
                1 => segment.nes[row],
                2 => segment.sws[row],
                _ => segment.ses[row],
            }
        }
    });
    if method(arena, "NodeColumns", "level")? != level.stmts
        || method(arena, "NodeColumns", "population_stat")? != population.stmts
        || method(arena, "NodeColumns", "child_for_quadrant")? != child.stmts
    {
        return Err("changed arena fingerprint accessors".into());
    }
    let fingerprint_read: syn::Block = parse_quote!({
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row]
        }
        #[cfg(feature = "compact-arena-fingerprint")]
        {
            let level = self.level(node);
            if level == 0 {
                hash_leaf_population(self.population_stat(node).lo)
            } else {
                hash_u64_words_with_level(
                    level,
                    [
                        self.child_for_quadrant(node, 0),
                        self.child_for_quadrant(node, 1),
                        self.child_for_quadrant(node, 2),
                        self.child_for_quadrant(node, 3),
                    ]
                    .map(u64::from),
                )
            }
        }
    });
    if method(arena, "NodeColumns", "fingerprint")? != fingerprint_read.stmts {
        return Err("changed arena fingerprint read".into());
    }
    let fingerprint_write: Stmt = parse_quote! {
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row] = if level == 0 {
                hash_leaf_population(population.lo)
            } else {
                hash_u64_words_with_level(level, [_nw, _ne, _sw, _se].map(u64::from))
            };
        }
    };
    let destructure: Stmt = parse_quote!(let [_nw, _ne, _sw, _se] = children;);
    if !contains_once(method(arena, "NodeColumns", "write_node")?, &destructure)
        || !contains_once(
            method(arena, "NodeColumns", "write_node")?,
            &fingerprint_write,
        )
    {
        return Err("changed arena fingerprint write".into());
    }
    let fingerprint_set: syn::Block = parse_quote!({
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.fingerprints[row] = fingerprint;
        }
        #[cfg(feature = "compact-arena-fingerprint")]
        debug_assert_eq!(self.fingerprint(node), fingerprint);
    });
    if method(arena, "NodeColumns", "set_fingerprint")? != fingerprint_set.stmts {
        return Err("changed arena fingerprint rewrite".into());
    }
    let copy_read: Stmt = parse_quote! {
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        let fingerprint = self.fingerprint(source_id);
    };
    let copy_write: Stmt = parse_quote! {
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        { segment.fingerprints[row] = fingerprint; }
    };
    let copy = method(arena, "NodeColumns", "copy_node")?;
    if !contains_once(copy, &copy_read) || !contains_once(copy, &copy_write) {
        return Err("changed arena fingerprint copy".into());
    }
    Ok(())
}

pub fn translate(
    arena: &str,
    columns: &str,
    batch: &str,
    manifest: &str,
) -> Result<String, String> {
    translate_for(arena, columns, batch, manifest, None, false, false)
}

/// Separate split-block donor; legacy input remains checked by `translate`.
pub fn translate_block(
    arena: &str,
    columns: &str,
    batch: &str,
    manifest: &str,
    block: &str,
) -> Result<String, String> {
    translate_for(arena, columns, batch, manifest, Some(block), false, false)
}

pub fn translate_block_multi(
    arena: &str,
    columns: &str,
    batch: &str,
    manifest: &str,
    block: &str,
) -> Result<String, String> {
    translate_for(arena, columns, batch, manifest, Some(block), true, false)
}

pub fn translate_split(
    arena_parts: (&str, &str, &str, &str),
    columns: &str,
    batch: &str,
    manifest: &str,
    block: &str,
) -> Result<String, String> {
    let assembled = super::gc_arena_split::assemble(
        arena_parts.0,
        arena_parts.1,
        arena_parts.2,
        arena_parts.3,
    )?;
    translate_for(
        &assembled,
        columns,
        batch,
        manifest,
        Some(block),
        true,
        true,
    )
}

fn translate_for(
    arena: &str,
    columns: &str,
    batch: &str,
    manifest: &str,
    block: Option<&str>,
    multi: bool,
    assembled: bool,
) -> Result<String, String> {
    let cargo: toml::Value =
        toml::from_str(manifest).map_err(|error: toml::de::Error| error.to_string())?;
    let dependencies = cargo
        .get("features")
        .and_then(|features| features.get("pooled-loader-scratch"))
        .and_then(toml::Value::as_array)
        .ok_or("missing pooled feature dependencies")?;
    for dependency in ["compact-arena-fingerprint", "reserved-gc-step"] {
        if !dependencies
            .iter()
            .any(|entry| entry.as_str() == Some(dependency))
        {
            return Err(format!("missing pooled feature dependency {dependency}"));
        }
    }
    let block_projection = block
        .map(|source| super::gc_pool_address::translate_block(arena, columns, source))
        .transpose()?;
    let arena = if assembled {
        let parsed = syn::parse_file(arena).map_err(|e| e.to_string())?;
        check_558_audit_cfg(&parsed)?;
        parsed
    } else if multi
        && check_source(
            arena,
            "f3786b89ace6eb623e795c101977eac933bd0a5b14e7e43c6a38de08311a502c",
        )
        .is_ok()
    {
        let parsed = check_source(
            arena,
            "f3786b89ace6eb623e795c101977eac933bd0a5b14e7e43c6a38de08311a502c",
        )?;
        check_558_audit_cfg(&parsed)?;
        parsed
    } else {
        check_source(
            arena,
            if multi {
                "b957de6bf3cf093972216925d071e87dd3f5c6d769b1b1d8083db391c2152812"
            } else if block.is_some() {
                "2b217eb106619f8877f374ef0b03384dfa796c026642844e5bc2a82f77c34637"
            } else {
                "4819585312adb846a7e1e82e0710e75f013a39dfcc0da2f08c01a8a64728c00b"
            },
        )?
    };
    // The 23a donor differs from the prior reviewed multi-segment donor
    // only in formatting inside its test module. The production methods
    // remain checked by the projections below.
    let columns = if assembled {
        check_source(
            columns,
            "e324b88e329a16379b9692db3984f3e9e6d171667b89f61c047a4a3e57f3e323",
        )?
    } else if multi
        && check_source(
            columns,
            "fb39f7033a24bd7c758a1e7d6ec6be6a1c19481ef2b6b5115b50455213ca4430",
        )
        .is_ok()
    {
        check_source(
            columns,
            "fb39f7033a24bd7c758a1e7d6ec6be6a1c19481ef2b6b5115b50455213ca4430",
        )?
    } else {
        check_source(
            columns,
            if multi {
                "668186c235def5b6fd26da74e85b56fba21ab122ffa087b3b900ec52421fb945"
            } else if block.is_some() {
                "8c6dc627d695e889fdfcf68a27a14104d1f567450c62103aa570ca71e1f4e897"
            } else {
                "9c1385f7e3231656ae7071560e6ce9b3c69e1a00aaee165bca225f47b3163332"
            },
        )?
    };
    let batch = check_source(
        batch,
        if block.is_some() {
            "187089aa3f7cfb508a1363c076072e74669ef8400c9c5d347bdbbfd13a652bdf"
        } else {
            "796e7f792eb0cd80c63311ecab3a06eaf36afdae5814cab257dfd52d7d4ae72f"
        },
    )?;
    let pool_projection = match block_projection {
        Some(projection) => projection,
        None => super::gc_pool_address::translate_files(&arena, &columns)?,
    };
    let choose: Stmt = parse_quote! {
        let allow_slack = extra != 0
            && (self.allocated_bytes() as u128)
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(extra))
                .is_some_and(|used| used <= self.allocation_hard_limit);
    };
    let reserve: Stmt = parse_quote! {
        if allow_slack {
            if !self.reserve_transient_bytes(extra) {
                self.abort_compact_index_pair(indexes);
                self.release_compact_index_preparation(bytes);
                return Err(ProbeReserveError::Allocation);
            }
            bytes = bytes.checked_add(extra).ok_or(ProbeReserveError::CapacityOverflow)?;
            arena_bytes = arena_bytes.checked_add(extra).ok_or(ProbeReserveError::CapacityOverflow)?;
        }
    };
    let batch_stmts = method(&batch, "HashLifeEngine", "begin_atomic_node_batch")?;
    if !contains_once(batch_stmts, &choose) || !contains_once(batch_stmts, &reserve) {
        return Err("changed optional directory charge".into());
    }
    let direct: Stmt =
        parse_quote! { let direct_append = missing == 1 && total <= columns.segments.capacity(); };
    let capacity: Stmt = if multi {
        parse_quote! {
            let directory_capacity = if allow_slack && total < COMMIT_SEGMENT_LIMIT {
                directory_slack_capacity(total).ok_or(())?
            } else { total };
        }
    } else {
        parse_quote! {
            let directory_capacity = if allow_slack && missing == 1 && total < COMMIT_SEGMENT_LIMIT {
                directory_slack_capacity(total).ok_or(())?
            } else { total };
        }
    };
    let mut sizing = columns.items.iter().filter_map(|item| match item {
        syn::Item::Fn(function) if function.sig.ident == "directory_slack_capacity" => {
            Some(function)
        }
        _ => None,
    });
    let sizing_fn = sizing.next().ok_or("missing directory sizing")?;
    let expected_sizing: syn::Block = parse_quote!({
        Some(
            total
                .checked_add(1)?
                .checked_next_power_of_two()?
                .min(COMMIT_SEGMENT_LIMIT),
        )
    });
    if sizing.next().is_some() || *sizing_fn.block != expected_sizing {
        return Err("changed checked directory sizing".into());
    }
    let mut helpers = columns.items.iter().filter_map(|item| match item {
        syn::Item::Fn(function) if function.sig.ident == "reserve_directory" => Some(function),
        _ => None,
    });
    let fallback = helpers.next().ok_or("missing directory allocator")?;
    if helpers.next().is_some() {
        return Err("ambiguous directory allocator".into());
    }
    let fallback_block: syn::Block = parse_quote!({
        let mut segments = Vec::new();
        receipt.record_vec_attempt::<NodeSegment>(preferred);
        let chosen = if reserve(&mut segments, preferred).is_ok() {
            preferred
        } else if preferred != exact {
            receipt.record_vec_attempt::<NodeSegment>(exact);
            reserve(&mut segments, exact)?;
            exact
        } else {
            return Err(());
        };
        let bytes = (segments.capacity() as u128).saturating_mul(size_of::<NodeSegment>() as u128);
        receipt.current_extra_bytes = receipt.current_extra_bytes.saturating_add(bytes);
        receipt.peak_extra_bytes = receipt.peak_extra_bytes.max(receipt.current_extra_bytes);
        if segments.capacity() != chosen {
            return Err(());
        }
        Ok(segments)
    });
    if *fallback.block != fallback_block {
        return Err("changed directory allocator fallback".into());
    }
    let begin = method(&columns, "PreparedNodeColumns", "begin_with_slack")?;
    if !contains_once(begin, &direct) || !contains_once(begin, &capacity) {
        return Err("changed directory selection".into());
    }
    let publication: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pool_offset.is_some() {
            columns.pool_used_words += 23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64;
            columns.pooled_segments += 1;
        }
        if self.direct_append {
            columns
                .segments
                .push(self.pending.take().or_invariant("prepared segment"));
        } else {
            self.segments.append(&mut columns.segments);
            self.segments.rotate_left(self.missing);
            columns.segments = std::mem::take(&mut self.segments);
        }
    });
    if method(&columns, "PreparedNodeColumns", "publish_ready")? != publication.stmts {
        return Err("changed directory publication".into());
    }
    verify_fingerprint_for(&arena, block)?;
    // Resolve the helper uniquely, including its feature gate.
    let optional = super::gc_reserved::method_with_attrs(
        &arena,
        "NodeColumns",
        "optional_directory_slack_bytes",
        &[parse_quote!(#[cfg(feature = "reserved-gc-step")])],
    )?;
    let expected_optional: syn::Block = if multi {
        parse_quote!({
            let required = self.len.checked_add(additional)?;
            let missing = required
                .saturating_sub(self.capacity())
                .div_ceil(NODE_SEGMENT_LEN);
            let target = self.segments.len().checked_add(missing)?;
            Some(
                if missing != 0
                    && target > self.segments.capacity()
                    && target < prepared_columns::COMMIT_SEGMENT_LIMIT
                {
                    (prepared_columns::directory_slack_capacity(target)?.checked_sub(target)?
                        as u128)
                        .checked_mul(size_of::<NodeSegment>() as u128)?
                } else {
                    0
                },
            )
        })
    } else {
        parse_quote!({
            let required = self.len.checked_add(additional)?;
            let missing = required
                .saturating_sub(self.capacity())
                .div_ceil(NODE_SEGMENT_LEN);
            let target = self.segments.len().checked_add(missing)?;
            Some(
                if missing == 1
                    && target > self.segments.capacity()
                    && target < prepared_columns::COMMIT_SEGMENT_LIMIT
                {
                    (prepared_columns::directory_slack_capacity(target)?.checked_sub(target)?
                        as u128)
                        .checked_mul(size_of::<NodeSegment>() as u128)?
                } else {
                    0
                },
            )
        })
    };
    if optional != expected_optional.stmts {
        return Err("changed optional directory byte charge".into());
    }
    Ok(String::from(
        r#"definition rust_directory_extra :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_directory_extra used extra cap = (if extra \<noteq> 0 \<and> used + extra \<le> cap then extra else 0)"
definition rust_directory_charge :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_directory_charge used extra cap = used + rust_directory_extra used extra cap"
definition rust_directory_publish :: "bool \<Rightarrow> 'a list \<Rightarrow> 'a \<Rightarrow> 'a list" where
  "rust_directory_publish ready old pending = (if ready then old @ [pending] else old)"
definition rust_directory_allocator_choice where
  "rust_directory_allocator_choice preferred_ok different exact_ok =
    (if preferred_ok then Some True else if different \<and> exact_ok then Some False else None)"
definition rust_arena_node_hash where
  "rust_arena_node_hash leaf parent level population children =
    (if level = 0 then leaf population else parent level children)"
definition rust_arena_fingerprint_read where
  "rust_arena_fingerprint_read compact leaf parent level population children cached =
    (if compact then rust_arena_node_hash leaf parent level population children else cached)"
"#,
    ) + &pool_projection)
}
