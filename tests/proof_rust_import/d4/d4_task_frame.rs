//! Typed source checks for task-frame result publication; scheduler semantics
//! and correctness of the producer result remain independent assumptions.
use quote::ToTokens;
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a [Stmt], String> {
    let mut methods = file.items.iter().filter_map(|i| match i { Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&x.items), _ => None }).flatten().filter_map(|i| match i { ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None });
    let f = methods.next().ok_or_else(|| format!("missing {name}"))?;
    if methods.next().is_some() || f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("ambiguous {name}"));
    }
    Ok(&f.block.stmts)
}
pub fn translate(results: &str, flush: &str) -> Result<String, String> {
    let results = syn::parse_file(results).map_err(|e| e.to_string())?;
    let flush = syn::parse_file(flush).map_err(|e| e.to_string())?;
    let single = method(&results, "insert_canonical_jump_result")?;
    let expected: syn::Block = parse_quote!({
        if self.allocation_failed() {
            return;
        }
        let packed = self.node_columns.packed_key(result);
        #[cfg(feature = "authoritative-d4")]
        let entry = PackedSymmetryKey {
            packed,
            symmetry: Symmetry::Identity,
        };
        #[cfg(not(feature = "authoritative-d4"))]
        let entry = if key.symmetry_admitted {
            self.canonical_packed_result_entry(PackedSymmetryKey {
                packed,
                symmetry: Symmetry::Identity,
            })
        } else {
            PackedSymmetryKey {
                packed,
                symmetry: Symmetry::Identity,
            }
        };
        let fingerprint = key.fingerprint();
        self.record_and_publish_jump_entry(key, fingerprint, entry);
    });
    if single != expected.stmts {
        return Err("single result publication".into());
    }
    let phase = method(&results, "canonicalize_phase2_commit_lanes")?;
    let mut loops = phase.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::ForLoop(f), None) if *f.expr == parse_quote!(lanes.iter_mut()) => Some(f),
        _ => None,
    });
    let first = loops.next().ok_or("phase lane loop")?;
    let second = loops.next().ok_or("phase final loop")?;
    if loops.next().is_some()
        || *first.pat != parse_quote!(lane)
        || *second.pat != parse_quote!(lane)
    {
        return Err("ambiguous phase lane loops".into());
    }
    let [input, fast, fallback, ..] = first.body.stmts.as_slice() else {
        return Err("phase lane prefix".into());
    };
    let expected_fast: Stmt = parse_quote!(
        #[cfg(feature = "authoritative-d4")]
        if packed_input.symmetry == Symmetry::Identity || lane.key.symmetry_admitted {
            lane.unique_input_index = usize::MAX;
            lane.canonical_entry = packed_input;
            continue;
        }
    );
    let expected_fallback: Stmt = parse_quote!(if !lane.key.symmetry_admitted {
        lane.unique_input_index = usize::MAX;
        lane.canonical_entry = packed_input;
        continue;
    });
    let expected_canonical: Stmt = parse_quote!(if let Some(index) = unique_inputs[..unique_count]
        .iter()
        .position(|record| record.input == packed_input)
    {
        lane.unique_input_index = index;
        self.stats
            .canonical_fallback
            .canonical_result_batch_local_reuses += 1;
    } else {
        lane.unique_input_index = unique_count;
        unique_inputs[unique_count] = PackedCanonicalInputRecord {
            input: packed_input,
            input_children: if packed_input.packed.level == 0 {
                [CanonicalShapeId::DEAD; 4]
            } else {
                self.direct_parent_input_children(
                    packed_input.packed, // Preserve the source call punctuation.
                    packed_input.symmetry,
                )
            },
            canonical_entry: empty_entry,
        };
        unique_count += 1;
    });
    if first.body.stmts.len() != 4 {
        return Err("phase lane body".into());
    }
    if first.body.stmts[3] != expected_canonical {
        return Err(format!(
            "phase canonical fallback: actual={} expected={}",
            first.body.stmts[3].to_token_stream(),
            expected_canonical.to_token_stream()
        ));
    }
    if *input != parse_quote!(let packed_input = lane.packed_input;) {
        return Err("phase input".into());
    }
    if *fast != expected_fast {
        return Err("phase fast bypass".into());
    }
    if *fallback != expected_fallback {
        return Err("phase unadmitted bypass".into());
    }
    if second.body.stmts
        != [parse_quote!(if lane.unique_input_index != usize::MAX {
            lane.canonical_entry = unique_inputs[lane.unique_input_index].canonical_entry;
        })]
    {
        return Err("phase final resolution".into());
    }
    let commit = method(&flush, "commit_phase2_provisional_batch")?;
    let set_input: Stmt = parse_quote!(lane_state.packed_input = PackedSymmetryKey {
        packed: owner, // Preserve source punctuation.
        symmetry: owner_symmetry,
    };);
    let set_owner_d4: Stmt = parse_quote!(#[cfg(feature = "authoritative-d4")]
    let (owner, owner_symmetry) = {
        #[cfg(any(test, feature = "future-memory-audit"))]
        if provisional.physical_to_owner != Symmetry::Identity {
            self.stats.scheduler.frames.framed_publications += 1;
        }
        (physical, provisional.physical_to_owner.inverse())
    };);
    let set_owner: Stmt = parse_quote!(#[cfg(not(feature = "authoritative-d4"))]
    let owner = if provisional.physical_to_owner == Symmetry::Identity {
        physical
    } else {
        self.oriented_packed_result(
            physical, // Preserve source punctuation.
            Symmetry::Identity,
            provisional.physical_to_owner,
        )
    };);
    let mut producers = commit.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::ForLoop(f), None) if f.body.stmts.contains(&set_input) => Some(f),
        _ => None,
    });
    let producer = producers.next().ok_or("phase packing loop")?;
    if producers.next().is_some()
        || producer.body.stmts.len() != 9
        || producer.body.stmts[1]
            != parse_quote!(lane_state.result = if let Some(resolved) = resolved[lane] { resolved } else { self.stats.scheduler.join_shortcut_avoided += 1; lane_state.fallback };)
        || producer.body.stmts[2]
            != parse_quote!(let physical = self.node_columns.packed_key(lane_state.result);)
        || producer.body.stmts[3] != set_owner_d4
        || producer.body.stmts[4] != set_owner
        || producer.body.stmts[5]
            != parse_quote!(#[cfg(not(feature = "authoritative-d4"))] let owner_symmetry = Symmetry::Identity;)
        || producer.body.stmts[6]
            != parse_quote!(if self.allocation_failed() {
                return;
            })
        || producer.body.stmts[7] != set_input
        || !commit
            .contains(&parse_quote!(self.canonicalize_phase2_commit_lanes(&mut lanes[..active]);))
    {
        return Err("phase producer packing and owner adaptation".into());
    }
    Ok(r#"definition rust_task_frame_single :: "bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> ('a \<times> nat) \<Rightarrow> ('a \<times> nat)" where
  "rust_task_frame_single enabled admitted packed fallback = (if enabled then (packed,0) else if admitted then fallback else (packed,0))"
definition rust_task_frame_phase :: "bool \<Rightarrow> bool \<Rightarrow> ('a \<times> nat) \<Rightarrow> ('a \<times> nat) \<Rightarrow> ('a \<times> nat)" where
  "rust_task_frame_phase enabled admitted input fallback = (if enabled \<and> (snd input = 0 \<or> admitted) then input else if \<not> admitted then input else fallback)"
definition rust_task_frame_adapter :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_task_frame_adapter cached requested = rust_d4_composition_table ! (rust_d4_inverse_code cached) ! requested"
"#.into())
}
