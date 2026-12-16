//! Project a successful, non-overflowing root walk onto its pending requests.
//! A frame contributes its unvisited suffix of children, followed by the
//! suffix of unissued roots. Popping an exhausted frame is a stutter.
use super::gc_reserved::method;
use syn::{Expr, Stmt, parse_quote};

fn block(stmts: &[Stmt], expected: syn::Block, context: &str) -> Result<(), String> {
    if stmts != expected.stmts {
        return Err(format!("unsupported GC {context}"));
    }
    Ok(())
}

fn walk_cost(walk: &syn::File) -> Result<u32, String> {
    let add = method(walk, "HashLifeEngine", "root_walk_add")?;
    block(
        add,
        parse_quote!({
            cursor.work.logical_compare += 3;
            cursor.work.word_load_64 += 1;
            if node == NodeId::MAX
                || node.index() >= self.node_count()
                || self.node_columns.is_marked(node.index())
            {
                return;
            }
            self.node_columns.mark(node);
            cursor.live += 1;
            cursor.highest_live = cursor.highest_live.max(node.index());
            cursor.work.logical_compare += 1;
            cursor.work.logical_compare += 1;
            cursor.work.logical_boolean += 1;
            cursor.work.word_load_64 += 1;
            cursor.work.word_store_64 += 1;
            self.stats.gc.gc_mark_batches += 1;
            if self.node_columns.level(node) == 0 {
                return;
            }
            if cursor.walk.depth == cursor.walk.stack.len() {
                cursor.walk.fallback = true;
                cursor.live = 0;
                return;
            }
            cursor.walk.stack[cursor.walk.depth] = Frame {
                node,
                next_child: 0,
            };
            cursor.walk.depth += 1;
        }),
        "first visit",
    )?;
    let body = method(walk, "HashLifeEngine", "root_walk_slice")?;
    let wrapper: syn::Block = parse_quote!({
        self.root_walk_slice_with_pending(cursor, &[], budget)
            .unwrap_or(false)
    });
    if body == wrapper.stmts {
        let pending: syn::Block = parse_quote!({
            let limit = budget;
            if !self
                .node_columns
                .clear_marks_slice(&mut cursor.clear_word, &mut budget)
            {
                self.record_gc_engine_slice(limit, budget);
                return Ok(false);
            }
            let empty_count = self.empty_by_level.len();
            let retained_end = empty_count + self.retained_roots.len();
            let ordinary_roots = retained_end + 2;
            let Some(root_count) = ordinary_roots.checked_add(pending.len()) else {
                self.record_gc_engine_slice(limit, budget);
                return Err(());
            };
            let step_units = if pending.is_empty() { 6 } else { 12 };
            while budget >= step_units && !cursor.walk.fallback {
                budget -= step_units;
                cursor.work.logical_compare += 2;
                if cursor.walk.depth != 0 {
                    let index = cursor.walk.depth - 1;
                    let frame = cursor.walk.stack[index];
                    if frame.next_child == 4 {
                        cursor.walk.depth -= 1;
                        continue;
                    }
                    cursor.walk.stack[index].next_child += 1;
                    let child =
                        self.node_columns.quadrants(frame.node)[usize::from(frame.next_child)];
                    cursor.work.word_load_64 += 4;
                    if !pending.is_empty()
                        && (child == NodeId::MAX
                            || child.index() >= self.node_count()
                            || self.node_columns.is_free_slot(child)
                            || !child.precedes(frame.node))
                    {
                        self.record_gc_engine_slice(limit, budget);
                        return Err(());
                    }
                    debug_assert!(child.precedes(frame.node));
                    self.root_walk_add(cursor, child);
                } else if cursor.root < root_count {
                    let root = if cursor.root < empty_count {
                        self.empty_by_level[cursor.root]
                    } else if cursor.root < retained_end {
                        self.retained_roots[cursor.root - empty_count]
                    } else if cursor.root == retained_end {
                        self.dead_leaf
                    } else if cursor.root == retained_end + 1 {
                        self.live_leaf
                    } else {
                        let root = pending[cursor.root - ordinary_roots];
                        if root == NodeId::MAX
                            || root.index() >= self.node_count()
                            || self.node_columns.is_free_slot(root)
                        {
                            self.record_gc_engine_slice(limit, budget);
                            return Err(());
                        }
                        root
                    };
                    cursor.root += 1;
                    self.root_walk_add(cursor, root);
                } else {
                    break;
                }
            }
            self.record_gc_engine_slice(limit, budget);
            if cursor.walk.fallback && !pending.is_empty() {
                return Err(());
            }
            Ok(!cursor.walk.fallback && cursor.root == root_count && cursor.walk.depth == 0)
        });
        block(
            method(walk, "HashLifeEngine", "root_walk_slice_with_pending")?,
            pending,
            "pending root walk",
        )?;
        return Ok(6);
    }
    let [
        entry @ ..,
        Stmt::Expr(Expr::While(w), None),
        account,
        Stmt::Expr(done, None),
    ] = body
    else {
        return Err("missing walk loop".into());
    };
    block(
        entry,
        parse_quote!({
            let limit = budget;
            if !self
                .node_columns
                .clear_marks_slice(&mut cursor.clear_word, &mut budget)
            {
                self.record_gc_engine_slice(limit, budget);
                return false;
            }
            let empty_count = self.empty_by_level.len();
            let retained_end = empty_count + self.retained_roots.len();
            let root_count = retained_end + 2;
        }),
        "root set",
    )?;
    let Some(Stmt::Expr(Expr::Binary(debit), Some(_))) = w.body.stmts.first() else {
        return Err("missing root walk debit".into());
    };
    let Expr::Lit(amount) = &*debit.right else {
        return Err("walk charge".into());
    };
    let syn::Lit::Int(n) = &amount.lit else {
        return Err("noninteger walk charge".into());
    };
    let cost = n.base10_parse::<u32>().map_err(|e| e.to_string())?;
    if cost == 0
        || !n.suffix().is_empty()
        || !w.attrs.is_empty()
        || w.label.is_some()
        || *w.cond != parse_quote!(budget >= #n && !cursor.walk.fallback)
        || *account != parse_quote!(self.record_gc_engine_slice(limit, budget);)
        || *done
            != parse_quote!(
                !cursor.walk.fallback && cursor.root == root_count && cursor.walk.depth == 0
            )
    {
        return Err("walk budget or termination".into());
    }
    block(
        &w.body.stmts,
        parse_quote!({
            budget -= #n;
            cursor.work.logical_compare += 2;
            if cursor.walk.depth != 0 {
                let index = cursor.walk.depth - 1;
                let frame = cursor.walk.stack[index];
                if frame.next_child == 4 {cursor.walk.depth -= 1;continue;}
                cursor.walk.stack[index].next_child += 1;
                let child = self.node_columns.quadrants(frame.node)[usize::from(frame.next_child)];
                cursor.work.word_load_64 += 4;
                debug_assert!(child.precedes(frame.node));
                self.root_walk_add(cursor,child);
            } else if cursor.root < root_count {
                let root = if cursor.root < empty_count {self.empty_by_level[cursor.root]}
                    else if cursor.root < retained_end {self.retained_roots[cursor.root - empty_count]}
                    else if cursor.root == retained_end {self.dead_leaf} else {self.live_leaf};
                cursor.root += 1;
                self.root_walk_add(cursor,root);
            } else {break;}
        }),
        "successor",
    )?;
    Ok(cost)
}

pub fn translate(walk: &str, gc: &str, arena: &str) -> Result<String, String> {
    translate_for(walk, gc, arena, None)
}

pub fn translate_block(walk: &str, gc: &str, arena: &str, pool: &str) -> Result<String, String> {
    translate_for(walk, gc, arena, Some(pool))
}

fn translate_for(walk: &str, gc: &str, arena: &str, pool: Option<&str>) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let walk = parse(walk)?;
    let gc = parse(gc)?;
    let arena = parse(arena)?;
    if let Some(pool_source) = pool {
        super::gc_pool_address::verify_block_pool_access(&arena, pool_source)?;
        super::gc_pool_packed::verify_u32_lanes(&arena)?;
        block(
            method_cfg(&arena, "slot_generation")?,
            parse_quote!({
                #[cfg(not(feature = "pooled-loader-scratch"))]
                {
                    let (segment, row) = self.location(node.index());
                    segment.generations[row]
                }
                #[cfg(feature = "pooled-loader-scratch")]
                {
                    debug_assert!(node.index() < self.len);
                    self.u32_word(node.index(), true)
                }
            }),
            "generation access",
        )?;
    }
    if [&walk, &gc, &arena]
        .iter()
        .any(|f| f.attrs.iter().any(|a| !a.path().is_ident("doc")))
    {
        return Err("configured GC module".into());
    }
    block(
        method(&gc, "HashLifeEngine", "mark_live_nodes_slice")?,
        parse_quote!({
            #[cfg(feature = "resumable-gc")]
            if !cursor.walk.fallback {
                return self.root_walk_slice(cursor, budget);
            }
            self.mark_live_nodes_dense_slice(cursor, budget)
        }),
        "walk dispatch",
    )?;
    bind_resume(&walk, &gc)?;
    let cost = walk_cost(&walk)?;
    let claim = method_cfg(&arena, "commit_reusable_node")?;
    if pool.is_some() {
        block(
            claim,
            parse_quote!({
                let next_revision = self
                    .slot_revision
                    .checked_add(1)
                    .or_invariant("eligible slot revision");
                let generation = self.slot_generation(node);
                assert!(
                    generation & SLOT_FREE != 0 && generation & !SLOT_FREE < SLOT_FREE - 1,
                    "reserved HashLife slot is available"
                );
                #[cfg(feature = "pooled-loader-scratch")]
                self.set_u32_word(node.index(), true, (generation & !SLOT_FREE) + 1);
                let (segment, row) = self.location_mut(node.index());
                #[cfg(not(feature = "pooled-loader-scratch"))]
                {
                    segment.generations[row] = (generation & !SLOT_FREE) + 1;
                }
                let word = row / 64;
                segment.free_words[word] &= !(1_u64 << (row % 64));
                if segment.free_words[word] == 0 {
                    segment.free_summary &= !(1_u64 << word);
                }
                self.free_slots -= 1;
                self.slot_revision = next_revision;
                self.write_node(node.index(), level, population, children, identity_ref);
                self.clear_node_remap(node);
            }),
            "split claim commit",
        )?;
    } else {
        let [revision, location, generation, guard, write, tail @ ..] = claim else {
            return Err("claim shape".into());
        };
        let expected: Stmt = parse_quote!(assert!(generation & SLOT_FREE != 0 && generation & !SLOT_FREE < SLOT_FREE - 1,"reserved HashLife slot is available"););
        if *revision
            != parse_quote!(let next_revision=self.slot_revision.checked_add(1).or_invariant("eligible slot revision");)
            || *location != parse_quote!(let (segment,row)=self.location_mut(node.index());)
            || *generation != parse_quote!(let generation=segment.generations[row];)
            || *guard != expected
            || *write != parse_quote!(segment.generations[row]=(generation & !SLOT_FREE)+1;)
        {
            return Err("slot generation guard".into());
        }
        block(
            tail,
            parse_quote!({
                let word = row / 64;
                segment.free_words[word] &= !(1_u64 << (row % 64));
                if segment.free_words[word] == 0 {
                    segment.free_summary &= !(1_u64 << word);
                }
                self.free_slots -= 1;
                self.slot_revision = next_revision;
                self.write_node(node.index(), level, population, children, identity_ref);
                self.clear_node_remap(node);
            }),
            "claim commit",
        )?;
    }
    let mut flags = arena
        .items
        .iter()
        .filter(|i| matches!(i,syn::Item::Const(c) if c.ident=="SLOT_FREE"));
    let flag: syn::Item = parse_quote!(
        #[cfg(feature = "resumable-gc")]
        const SLOT_FREE: u32 = 1 << 31;
    );
    if flags.next() != Some(&flag) || flags.next().is_some() {
        return Err("slot bit".into());
    }
    let [
        epoch,
        Stmt::Expr(Expr::While(publish), None),
        Stmt::Expr(result, None),
    ] = method_cfg(&arena, "publish_free_slots_slice")?
    else {
        return Err("slot loop".into());
    };
    if *epoch
        != parse_quote!(if *cursor == 0 && *cursor < self.len && *budget >= 4 {
            self.free_index_enabled = if let Some(next) = self.free_epoch.checked_add(1) {
                self.free_epoch = next;
                true
            } else {
                false
            };
        })
        || !publish.attrs.is_empty()
        || publish.label.is_some()
        || *publish.cond != parse_quote!(*cursor < self.len && *budget >= 4)
        || *result != parse_quote!(*cursor == self.len)
    {
        return Err("slot loop bound".into());
    }
    if pool.is_some() {
        block(
            &publish.body.stmts,
            parse_quote!({
                let index = *cursor;
                let marked = self.is_marked(index);
                let epoch = self.free_epoch;
                let index_enabled = self.free_index_enabled;
                #[cfg(feature = "pooled-loader-scratch")]
                let generation = self.u32_word(index, true);
                #[cfg(feature = "pooled-loader-scratch")]
                self.set_u32_word(
                    index,
                    true,
                    if marked {
                        generation & !SLOT_FREE
                    } else {
                        generation | SLOT_FREE
                    },
                );
                let (segment, row) = self.location_mut(index);
                if row == 0 {
                    segment.free_summary = 0;
                    segment.free_epoch = epoch;
                }
                let word = row / 64;
                let bit = row % 64;
                if bit == 0 {
                    segment.free_words[word] = 0;
                }
                #[cfg(not(feature = "pooled-loader-scratch"))]
                let generation = segment.generations[row];
                let was_free = generation & SLOT_FREE != 0;
                if marked {
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    {
                        segment.generations[row] &= !SLOT_FREE;
                    }
                } else {
                    #[cfg(not(feature = "pooled-loader-scratch"))]
                    {
                        segment.generations[row] |= SLOT_FREE;
                    }
                    if index_enabled && generation & !SLOT_FREE < SLOT_FREE - 1 {
                        segment.free_words[word] |= 1_u64 << bit;
                        segment.free_summary |= 1_u64 << word;
                    }
                }
                if was_free && marked {
                    self.free_slots -= 1;
                } else if !was_free && !marked {
                    self.free_slots += 1;
                }
                *cursor += 1;
                *budget -= 4;
            }),
            "split slot publication",
        )?;
    } else {
        block(
            &publish.body.stmts,
            parse_quote!({
                let index = *cursor;
                let marked = self.is_marked(index);
                let epoch = self.free_epoch;
                let index_enabled = self.free_index_enabled;
                let (segment, row) = self.location_mut(index);
                if row == 0 {
                    segment.free_summary = 0;
                    segment.free_epoch = epoch;
                }
                let word = row / 64;
                let bit = row % 64;
                if bit == 0 {
                    segment.free_words[word] = 0;
                }
                let generation = segment.generations[row];
                let was_free = generation & SLOT_FREE != 0;
                if marked {
                    segment.generations[row] &= !SLOT_FREE;
                } else {
                    segment.generations[row] |= SLOT_FREE;
                    if index_enabled && generation & !SLOT_FREE < SLOT_FREE - 1 {
                        segment.free_words[word] |= 1_u64 << bit;
                        segment.free_summary |= 1_u64 << word;
                    }
                }
                if was_free && marked {
                    self.free_slots -= 1;
                } else if !was_free && !marked {
                    self.free_slots += 1;
                }
                *cursor += 1;
                *budget -= 4;
            }),
            "slot publication",
        )?;
    }
    Ok(format!(
        r#"type_synonym rust_walk_identity = "64 word \<times> nat \<times> nat \<times> 64 word \<times> nat \<times> 64 word \<times> (nat \<times> 32 word) option"
definition rust_walk_reuse :: "bool \<Rightarrow> nat \<Rightarrow> rust_walk_identity option \<Rightarrow> rust_walk_identity \<Rightarrow> bool" where
  "rust_walk_reuse safe root_total saved current = (safe \<and> root_total \<le> 1 \<and> saved = Some current)"
definition rust_walk_charge :: nat where "rust_walk_charge = {cost}"
definition rust_walk_roots :: "nat list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_walk_roots empty_nodes retained dead live = empty_nodes @ retained @ [dead,live]"
definition rust_walk_visit :: "(nat \<Rightarrow> nat list) \<Rightarrow> nat set \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat set \<times> nat list" where
  "rust_walk_visit children marks n todo =
    (if n \<in> marks then (marks,todo) else (insert n marks,children n @ todo))"
definition rust_publish_epoch :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<times> bool" where
  "rust_publish_epoch cursor len budget epoch enabled =
    (if cursor = 0 \<and> cursor < len \<and> 4 \<le> budget then
       (if epoch < 18446744073709551615 then (epoch + 1, True) else (epoch, False))
     else (epoch, enabled))"
definition rust_publish_slot :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_publish_slot marked g = g mod 2147483648 + (if marked then 0 else 2147483648)"
definition rust_publish_prefix :: "nat set \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_publish_prefix marked cursor gen i = (if i < cursor then rust_publish_slot (i \<in> marked) (gen i) else gen i)"
definition rust_claim_slot :: "nat \<Rightarrow> nat option" where
  "rust_claim_slot g = (if 2147483648 \<le> g \<and> g mod 2147483648 < 2147483647
     then Some (g mod 2147483648 + 1) else None)"
"#
    ))
}

// A continuation can be consumed only under the saved snapshot. Reject
// additions to the snapshot unless the HOL identity is extended as well.
fn bind_resume(walk: &syn::File, gc: &syn::File) -> Result<(), String> {
    let [Stmt::Expr(snapshot, None)] =
        super::gc_reserved::method_with_cfg(gc, "HashLifeEngine", "mark_snapshot", true)?
    else {
        return Err("GC snapshot".into());
    };
    if *snapshot
        != parse_quote!(MarkSnapshot {
            epoch: self.arena_epoch,
            nodes: self.node_count(),
            empty_levels: self.empty_by_level.len(),
            shape_epoch: self.canonical_caches.shape_epoch,
            shape_count: self.canonical_caches.shapes.len(),
            slot_revision: self.node_columns.slot_revision(),
            retained_root: self
                .retained_roots
                .first()
                .copied()
                .map(|root| (root, self.node_columns.slot_generation(root))),
        })
    {
        return Err("GC identity fields".into());
    }
    let poll =
        super::gc_reserved::method_with_cfg(walk, "HashLifeEngine", "poll_incremental_mark", true)?;
    block(
        poll,
        parse_quote!({
            if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
                if let Some(pending) = self.last_collection.pending_mark.take() {
                    #[cfg(feature = "future-memory-audit")]
                    if !pending.complete {
                        self.stats.gc.continuation_events[6] =
                            self.stats.gc.continuation_events[6].saturating_add(1);
                    }
                    self.record_reclamation_work(pending.cursor.work);
                }
                return None;
            }
            let snapshot = self.mark_snapshot();
            let mut pending = match self.last_collection.pending_mark.take() {
                Some(pending) if pending.snapshot == snapshot => pending,
                stale => {
                    if let Some(stale) = stale {
                        #[cfg(feature = "future-memory-audit")]
                        if !stale.complete {
                            self.stats.gc.continuation_events[6] =
                                self.stats.gc.continuation_events[6].saturating_add(1);
                        }
                        self.record_reclamation_work(stale.cursor.work);
                    }
                    PendingMark {
                        snapshot,
                        cursor: self.new_mark_cursor(),
                        complete: false,
                    }
                }
            };
            if !pending.complete {
                let started = std::time::Instant::now();
                pending.complete = self.mark_live_nodes_slice(&mut pending.cursor, GC_SLICE_UNITS);
                self.stats.gc.record_slice_elapsed(started);
                self.record_reclamation_work(std::mem::take(&mut pending.cursor.work));
            }
            let result = pending.complete.then_some(pending.cursor.live);
            self.last_collection.pending_mark = Some(pending);
            result
        }),
        "mark resumption",
    )
}

fn method_cfg<'a>(file: &'a syn::File, name: &str) -> Result<&'a [Stmt], String> {
    super::gc_reserved::method_with_cfg(file, "NodeColumns", name, true)
}
