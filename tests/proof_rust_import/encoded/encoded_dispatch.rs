//! Source-pinned bounded extraction of the encoded observation caller.
use super::spatial_method::method;
use syn::{Item, parse_quote};

pub fn render(source: &str, deep_source: &str, leaf_source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let leaf = syn::parse_file(leaf_source).map_err(|e| e.to_string())?;
    let unpack: syn::ImplItemFn = parse_quote! {
    pub(in crate::hashlife) fn packed_level_three_word(&self, node: NodeId) -> u64 {
        #[cfg(test)]
        record_packed_acquisition();
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(node));
        debug_assert!(prefix.complete && prefix.bit_len == 64);
        let morton = prefix.words[0].reverse_bits();
        // Move address bits [x0,y0,x1,y1,x2,y2] to [x0,x1,x2,y0,y1,y2].
        let swap = |word: u64, shift: u32, mask: u64| {
            let moved = (word ^ (word >> shift)) & mask;
            word ^ moved ^ (moved << shift)
        };
        let columns = swap(morton, 2, 0x0c0c_0c0c_0c0c_0c0c);
        let columns = swap(columns, 8, 0x0000_ff00_0000_ff00);
        swap(columns, 4, 0x00f0_00f0_00f0_00f0)
    }

    };
    let parent: syn::ImplItemFn = parse_quote! {
    fn packed_parent_words(&self, node: NodeId) -> [u64; 4] {
        #[cfg(test)]
        assert!(
            !faq_four_tick::POISON_FAQ_PACKED.with(|poison| poison.get()),
            "marked seam opened a packed source"
        );
        self.node_columns.quadrants(node).map(|child| {
            #[cfg(feature = "packed-leaf")]
            let word = self.packed_level_three_word(child);
            #[cfg(not(feature = "packed-leaf"))]
            let word = packed_parent_tile(
                self.node_columns
                    .quadrants(child)
                    .map(|grandchild| self.level2_to_4x4_mask(grandchild)),
            );
            word
        })
    }

    };
    if method(&leaf, "packed_level_three_word")? != &unpack
        || method(&file, "packed_parent_words")? != &parent
    {
        return Err("encoded packed source reader changed".into());
    }
    let deep = syn::parse_file(deep_source).map_err(|e| e.to_string())?;
    let expected_bound: syn::ItemConst = parse_quote!(
        pub(super) const VALUE_READ_BOUND: usize = 20_000;
    );
    let bounds: Vec<_> = deep
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "VALUE_READ_BOUND" => Some(c),
            _ => None,
        })
        .collect();
    if !matches!(bounds.as_slice(), [bound] if **bound == expected_bound) {
        return Err("encoded read bound changed".into());
    }
    let words: syn::ImplItemFn = parse_quote! {
        fn packed_level_five_words(&self, node: NodeId) -> [u64; 16] {
            let mut words = [0_u64; 16];
            for (quadrant, child) in self.node_columns.quadrants(node).into_iter().enumerate() {
                for (local, word) in self.packed_parent_words(child).into_iter().enumerate() {
                    let x = (quadrant % 2) * 2 + local % 2;
                    let y = (quadrant / 2) * 2 + local / 2;
                    words[y * 4 + x] = word;
                }
            }
            words
        }
    };
    let dispatch: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn try_through_first_hit(
            &mut self, node: NodeId, demand: through_glider::Demand,
        ) -> Option<(through_glider::FirstHit, bool)> {
            let options = &self.future_state.experimental.constraint_separator;
            if !options.enabled || !options.through_sector
                || options.read_limit < deep_constraint::VALUE_READ_BOUND
                || self.node_columns.level(node) != 5 { return None; }
            if self.poll_advance_cancellation() { return None; }
            if through_glider::physical::admit_seam(demand.physical_seam).is_none()
                || demand.prior == 0
                || demand.prior >= demand.modulus { return None; }
            let epoch = self.arena_epoch;
            let words = self.packed_level_five_words(node);
            let result = if demand.physical_seam == [0, 1, 2, 3] {
                #[cfg(feature = "through-first-hit-masks")]
                { through_mask::first_hit_or_fallback(words, demand)? }
                #[cfg(not(feature = "through-first-hit-masks"))]
                { (through_glider::first_hit(words, demand)?, false) }
            } else {
                (through_glider::physical::first_hit(words, demand)?, false)
            };
            if self.arena_epoch != epoch || self.poll_advance_cancellation() { return None; }
            Some(result)
        }
    };
    let producer: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn try_through_eight_parent(&mut self, node: NodeId) -> Option<NodeId> {
            let options = &self.future_state.experimental.constraint_separator;
            if !options.enabled || !options.through_sector
                || options.read_limit < deep_constraint::VALUE_READ_BOUND
                || self.node_columns.level(node) != 5 { return None; }
            if self.poll_advance_cancellation() { return Some(self.dead_leaf); }
            let epoch = self.arena_epoch;
            let (crop, _) = through_glider::solve(self.packed_level_five_words(node), 8)?;
            if self.arena_epoch != epoch || self.poll_advance_cancellation() { return Some(self.dead_leaf); }
            let mut children = [self.dead_leaf; 4];
            for (out, bits) in children.iter_mut().zip(crop) {
                *out = tile_node(self, bits, 8);
                if self.allocation_failed() { return Some(self.dead_leaf); }
            }
            let result = self.join(children[0], children[1], children[2], children[3]);
            if self.allocation_failed() || self.poll_advance_cancellation() { return Some(self.dead_leaf); }
            #[cfg(test)]
            if let Some(target) = crate::hashlife::future::POISON_DEEP_KEY.with(|slot| slot.get())
                && self.canonical_jump_probe((node, 3)).key == target
            {
                crate::hashlife::future::DEEP_TARGET_SOLVED.with(|slot| slot.set(true));
                crate::hashlife::future::DEEP_TARGET_THROUGH.with(|slot| slot.set(true));
            }
            self.stats.scheduler.constraint_separator.through_sector_hits += 1;
            Some(result)
        }
    };
    for (name, expected) in [
        ("packed_level_five_words", words),
        ("try_through_first_hit", dispatch),
        ("try_through_eight_parent", producer),
    ] {
        let actual = method(&file, name)?;
        let expected_cfg: syn::Attribute = if name == "packed_level_five_words" {
            parse_quote!(#[cfg(any(test, feature = "experimental-future", feature = "packed-eight-crop"))])
        } else {
            parse_quote!(#[cfg(any(test, feature = "experimental-future"))])
        };
        let non_doc: Vec<_> = actual
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .collect();
        if actual.sig != expected.sig
            || actual.vis != expected.vis
            || actual.block != expected.block
            || !matches!(non_doc.as_slice(), [attr] if **attr == expected_cfg)
        {
            return Err(format!("encoded caller changed: {name}"));
        }
    }
    Ok(r#"
definition rust_encoded_swap :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_encoded_swap w n m = (let moved = (w XOR drop_bit n w) AND m in w XOR moved XOR push_bit n moved)"
definition rust_encoded_unpack :: "64 word \<Rightarrow> 64 word" where
  "rust_encoded_unpack reversed_prefix =
    rust_encoded_swap (rust_encoded_swap (rust_encoded_swap reversed_prefix 2 0x0c0c0c0c0c0c0c0c)
      8 0x0000ff000000ff00) 4 0x00f000f000f000f0"
definition rust_encoded_tile_slot :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_encoded_tile_slot quadrant local = ((quadrant div 2) * 2 + local div 2) * 4 + (quadrant mod 2) * 2 + local mod 2"
definition rust_encoded_assembled_words :: "64 word list \<Rightarrow> 64 word list" where
  "rust_encoded_assembled_words prefixes = map (\<lambda>slot. rust_encoded_unpack
    (prefixes ! rust_encoded_tile_slot (slot div 4) (slot mod 4))) [0..<16]"
text \<open>This legacy projection is the preflight of the identity-only branch, not the physical-seam dispatcher.\<close>
definition rust_encoded_preflight_refuses :: "8 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_encoded_preflight_refuses seam prior modulus \<longleftrightarrow>
    seam \<noteq> [0,1,2,3] \<or> prior = 0 \<or> prior \<ge> modulus"
definition rust_encoded_dispatch :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_encoded_dispatch enabled sector limit level cancelled_before epoch_before epoch_after cancelled_after selected =
    (if \<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5 \<or> cancelled_before then None
     else case selected of None \<Rightarrow> None | Some value \<Rightarrow>
       if epoch_after \<noteq> epoch_before \<or> cancelled_after then None else Some value)"
text \<open>The failure flag represents the actual sticky allocation or cancellation failure. Interning and joining are abstract callbacks; the model does not establish their lifetime or frame invariants.\<close>
definition rust_encoded_parent_produce :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> bool \<Rightarrow> 'b \<Rightarrow> 'b \<Rightarrow> ('b option \<times> bool)" where
  "rust_encoded_parent_produce enabled sector limit level cancel_before epoch_before epoch_after cancel_solved crop failed dead result =
    (if \<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5 then (None, False)
     else if cancel_before then (Some dead, True)
     else case crop of None \<Rightarrow> (None, False) | Some _ \<Rightarrow>
       if epoch_after \<noteq> epoch_before then (Some dead, False)
       else if cancel_solved \<or> failed then (Some dead, True)
       else (Some result, False))"
"#.to_string())
}

/// Bind the synchronous scheduler exclusion and the level-five wave's
/// failure barrier. Callees remain separate source-linked obligations.
pub fn render_scheduler(advance: &str, wave: &str, gc: &str) -> Result<String, String> {
    let advance = syn::parse_file(advance).map_err(|e| e.to_string())?;
    let expected: syn::ImplItemFn = parse_quote! {
        pub(super) fn advance_pow2(&mut self, node: NodeId, step_exp: u32) -> NodeId {
            #[cfg(feature = "resumable-gc")]
            self.invalidate_incremental_mark_authority();
            debug_assert!(self.node_columns.level(node) >= 2);
            if self.node_columns.population(node) == 0 {
                return self.empty(self.node_columns.level(node) - 1);
            }
            self.clear_active_jump_workspace();
            #[cfg(feature = "pressure-root-resident")]
            {
                self.result_caches.scheduler_resident_request = (step_exp >= 3
                    && self.allocation_hard_limit != u128::MAX)
                    .then_some((node, step_exp));
            }
            self.scheduler_active = true;
            let result = if step_exp == 0 {
                self.advance_one_generation_centered(node)
            } else {
                self.advance_power_of_two_recursive(node, step_exp)
            };
            self.scheduler_active = false;
            #[cfg(feature = "pressure-root-resident")]
            {
                self.result_caches.scheduler_resident_root = None;
                self.result_caches.scheduler_resident_request = None;
            }
            self.clear_active_jump_workspace();
            result
        }
    };
    let actual = method(&advance, "advance_pow2")?;
    if actual.sig != expected.sig || actual.vis != expected.vis || actual.block != expected.block {
        return Err("encoded scheduler lifetime bracket changed".into());
    }
    let gc = syn::parse_file(gc).map_err(|e| e.to_string())?;
    let compact = method(&gc, "compact_marked_nodes")?;
    let compact_signature: syn::Signature = parse_quote!(fn compact_marked_nodes(&mut self));
    let compact_visibility: syn::Visibility = parse_quote!(pub(super));
    let guard: syn::Stmt = parse_quote!(assert!(
        self.at_gc_safepoint(),
        "HashLife arena repacking requires an explicit quiescent safepoint"
    ););
    if compact.sig != compact_signature
        || compact.vis != compact_visibility
        || !compact.attrs.is_empty()
        || compact.block.stmts.first() != Some(&guard)
    {
        return Err("encoded compaction safepoint guard changed".into());
    }
    let wave = syn::parse_file(wave).map_err(|e| e.to_string())?;
    let actual = method(&wave, "complete_constraint_wave")?;
    let signature: syn::Signature = parse_quote!(fn complete_constraint_wave(
        &mut self, batch: &[DiscoveredJumpTask], present: &mut [bool],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
        action_owners: &super::owners::ActionOwners, peer: Option<MiterPeer>,
    ) -> bool);
    let visibility: syn::Visibility = parse_quote!(pub(super));
    if actual.sig != signature || actual.vis != visibility || !actual.attrs.is_empty() {
        return Err("encoded wave signature changed".into());
    }
    let [
        syn::Stmt::Expr(syn::Expr::ForLoop(lanes), _),
        syn::Stmt::Expr(last, None),
    ] = actual.block.stmts.as_slice()
    else {
        return Err("encoded wave shape changed".into());
    };
    if !lanes.attrs.is_empty()
        || lanes.label.is_some()
        || *lanes.pat != parse_quote!(lane)
        || *lanes.expr != parse_quote!(0..batch.len())
        || *last != parse_quote!(true)
    {
        return Err("encoded wave iteration changed".into());
    }
    let tail: [syn::Stmt; 6] = [
        parse_quote!(let result = match (level, task.key.step_exp) {
            (4, 1) => self.try_constraint_separator_parent(task.source_node),
            (5, 2) => self.try_deep_constraint_parent(task.source_node),
            (5, 3) => self.try_through_eight_parent(task.source_node),
            _ => None,
        };),
        parse_quote!(let Some(result) = result else { continue; };),
        parse_quote!(
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
        ),
        parse_quote!(self.insert_jump_result((task.source_node, task.key.step_exp), result);),
        parse_quote!(
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
        ),
        parse_quote!(present[lane] = true;),
    ];
    let prefix: syn::Block = parse_quote!({
        let task = &batch[lane];
        let level = self.node_columns.level(task.source_node);
        let enabled = self
            .future_state
            .experimental
            .constraint_separator
            .miter_fullcrop
            && level == 2
            && task.key.step_exp == 0;
        if enabled {
            let stats = &mut self.stats.miter;
            stats.miter_level2_lanes += 1;
            stats.miter_ready_lanes += usize::from(present[lane]);
            stats.miter_no_peer_lanes += usize::from(peer.is_none());
        }
        if present[lane] {
            continue;
        }
        if task_index.contains_key(&task.key) {
            if enabled {
                self.stats.miter.miter_indexed_lanes += 1;
            }
            continue;
        }
        if action_owners.contains_consumer(task.key) {
            if enabled {
                self.stats.miter.miter_consumer_lanes += 1;
            }
            continue;
        }
        #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
        let shared = if self
            .future_state
            .experimental
            .constraint_separator
            .miter_fullcrop
            && (level, task.key.step_exp) == (2, 0)
        {
            peer.and_then(|peer| self.try_wave_fullcrop_miter(*task, peer, None))
        } else {
            None
        };
        if self.poll_advance_cancellation() {
            return false;
        }
        #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
        if let Some(physical) = shared {
            if !self.publish_miter_action(*task, physical, false) {
                return false;
            }
            present[lane] = true;
            continue;
        }
        if !self.future_state.experimental.constraint_separator.enabled {
            continue;
        }
    });
    if lanes.body.stmts.len() != prefix.stmts.len() + tail.len()
        || !lanes.body.stmts.starts_with(&prefix.stmts)
        || !lanes.body.stmts.ends_with(&tail)
    {
        return Err("encoded producer publication order changed".into());
    }
    Ok(r#"
definition rust_encoded_wave_publish :: "'a option \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a option" where
  "rust_encoded_wave_publish result failed cancelled =
    (if failed \<or> cancelled then None else result)"
definition rust_encoded_scheduler_window :: "bool \<Rightarrow> bool" where
  "rust_encoded_scheduler_window is_empty = (\<not> is_empty)"
"#.into())
}

/// Check the private session owners and the safepoint gate used to create a
/// tail cursor. Rust's checked exclusive borrow and move semantics are part
/// of this boundary; they are not modeled as an Isabelle heap theorem.
pub fn verify_tail_owner(tail: &str, walk: &str) -> Result<(), String> {
    let tail = syn::parse_file(tail).map_err(|e| e.to_string())?;
    let borrowed: syn::ItemStruct = parse_quote! {
        pub struct HashLifeTailReclamation<'a> {
            session: &'a mut HashLifeSession,
            state: TailCursor,
        }
    };
    let owned: syn::ItemStruct = parse_quote! {
        pub struct HashLifeOwnedTailReclamation {
            session: HashLifeSession,
            state: Option<TailCursor>,
        }
    };
    for expected in [&borrowed, &owned] {
        let found: Vec<_> = tail
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(value) if value.ident == expected.ident => Some(value),
                _ => None,
            })
            .collect();
        if !matches!(found.as_slice(), [value] if value.vis == expected.vis
            && value.generics == expected.generics && value.fields == expected.fields
            && value.attrs.iter().all(|a| a.path().is_ident("doc")))
        {
            return Err(format!("encoded tail owner changed: {}", expected.ident));
        }
    }
    let expected: syn::ItemFn = parse_quote! {
        pub(super) fn begin_owned(mut session: HashLifeSession) -> HashLifeOwnedTailReclamation {
            let state = begin(&mut session).map(|guard| guard.state);
            HashLifeOwnedTailReclamation { session, state }
        }
    };
    let found: Vec<_> = tail
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(value) if value.sig.ident == "begin_owned" => Some(value),
            _ => None,
        })
        .collect();
    if !matches!(found.as_slice(), [value] if value.sig == expected.sig
        && value.vis == expected.vis && value.block == expected.block
        && value.attrs.iter().all(|a| a.path().is_ident("doc")))
    {
        return Err("encoded owned tail creation changed".into());
    }
    for (name, signature) in [
        (
            "begin",
            parse_quote!(fn begin(session: &mut HashLifeSession) -> Option<HashLifeTailReclamation<'_>>),
        ),
        (
            "begin_scattered_owned",
            parse_quote!(fn begin_scattered_owned(session: HashLifeSession) -> HashLifeOwnedTailReclamation),
        ),
    ] {
        let found: Vec<_> = tail
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(value) if value.sig.ident == name => Some(value),
                _ => None,
            })
            .collect();
        let visibility: syn::Visibility = parse_quote!(pub(super));
        if !matches!(found.as_slice(), [value] if value.sig == signature && value.vis == visibility
            && value.attrs.iter().all(|a| a.path().is_ident("doc")))
        {
            return Err(format!("encoded tail entry signature changed: {name}"));
        }
    }
    for (name, methods) in [
        ("HashLifeTailReclamation", &["poll", "released_bytes"][..]),
        (
            "HashLifeOwnedTailReclamation",
            &[
                "committed_generation",
                "poll",
                "released_bytes",
                "into_session",
            ][..],
        ),
    ] {
        let implementations: Vec<_> = tail.items.iter().filter_map(|item| match item {
            Item::Impl(value) if value.trait_.is_none()
                && matches!(value.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.segments.last().is_some_and(|s| s.ident == name)) => Some(value),
            _ => None,
        }).collect();
        let [implementation] = implementations.as_slice() else {
            return Err(format!("encoded tail owner impl changed: {name}"));
        };
        let names: Vec<_> = implementation
            .items
            .iter()
            .filter_map(|item| match item {
                syn::ImplItem::Fn(value) => Some(value.sig.ident.to_string()),
                _ => None,
            })
            .collect();
        if names != methods || implementation.items.len() != methods.len() {
            return Err(format!("encoded tail owner surface changed: {name}"));
        }
        let expected: Vec<syn::ImplItemFn> = if name == "HashLifeTailReclamation" {
            vec![
                parse_quote!(
                    pub fn poll(&mut self) -> bool {
                        self.state.poll(self.session)
                    }
                ),
                parse_quote!(
                    pub fn released_bytes(&self) -> usize {
                        self.state.released_bytes
                    }
                ),
            ]
        } else {
            vec![
                parse_quote!(
                    #[cfg(any(
                        all(test, feature = "reserved-gc-step"),
                        feature = "future-memory-audit"
                    ))]
                    pub(super) fn committed_generation(&self) -> u64 {
                        self.session.current_generation
                    }
                ),
                parse_quote!(
                    pub fn poll(&mut self) -> HashLifeTailPoll {
                        let Some(state) = self.state.as_mut() else {
                            return HashLifeTailPoll::Unavailable;
                        };
                        let done = state.poll(&mut self.session);
                        if done {
                            HashLifeTailPoll::Complete
                        } else {
                            HashLifeTailPoll::Pending
                        }
                    }
                ),
                parse_quote!(
                    pub fn released_bytes(&self) -> usize {
                        self.state.map_or(0, |state| state.released_bytes)
                    }
                ),
                parse_quote!(
                    pub fn into_session(self) -> HashLifeSession {
                        self.session
                    }
                ),
            ]
        };
        for (item, expected) in implementation.items.iter().zip(expected) {
            let syn::ImplItem::Fn(actual) = item else {
                return Err(format!("encoded tail owner method changed: {name}"));
            };
            let actual_attrs: Vec<_> = actual
                .attrs
                .iter()
                .filter(|a| !a.path().is_ident("doc"))
                .collect();
            if actual.sig != expected.sig
                || actual.vis != expected.vis
                || actual.block != expected.block
                || actual_attrs != expected.attrs.iter().collect::<Vec<_>>()
            {
                return Err(format!(
                    "encoded tail owner method changed: {name}::{}",
                    actual.sig.ident
                ));
            }
        }
    }
    let walk = syn::parse_file(walk).map_err(|e| e.to_string())?;
    let expected: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "resumable-gc")]
        pub(in crate::hashlife) fn completed_dead_tail_cutoff(&self) -> Option<usize> {
            if !self.at_gc_safepoint()
                || self.retained_roots.len() > 1
                || self.node_columns.has_free_slots()
            { return None; }
            let pending = self.last_collection.pending_mark.as_ref()?;
            if !pending.complete || pending.snapshot != self.mark_snapshot() { return None; }
            let cutoff = (pending.cursor.highest_live / crate::hashlife::arena::NODE_SEGMENT_LEN + 1)
                .checked_mul(crate::hashlife::arena::NODE_SEGMENT_LEN)?;
            (cutoff < self.node_count()).then_some(cutoff)
        }
    };
    if method(&walk, "completed_dead_tail_cutoff")? != &expected {
        return Err("encoded tail mark/safepoint guard changed".into());
    }
    Ok(())
}

/// Bind the scalar authoritative hit and its materializer. Payload validity,
/// table lookup correctness and the physical transform remain separate facts.
pub fn render_owned_hit(results: &str) -> Result<String, String> {
    let file = syn::parse_file(results).map_err(|e| e.to_string())?;
    let expected: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        pub(in crate::hashlife) fn try_owned_exact_jump_hit(
            &mut self, request: (NodeId, u32),
        ) -> Option<Option<NodeId>> {
            if !self.should_symmetry_canonicalize_jump_node(request.0) { return None; }
            let occurrence = self.node_columns.identity_ref(request.0);
            let structural = self.canonical_caches.shapes[occurrence.index()].key;
            let key = CanonicalJumpKey { structural, step_exp: request.1, symmetry_admitted: true, };
            let fingerprint = key.fingerprint();
            let (retained, retained_work) = self.result_caches.jump.get_with_fingerprint_metered(&key, fingerprint);
            self.future_state.admission.record_probe_receipt(WorkPhase::AdmissionProbing, retained_work);
            let result = if let Some(found) = retained { Some(found) } else {
                let (active, active_work) = self.active_jump_results.get_with_fingerprint_metered(&key, fingerprint);
                self.future_state.admission.record_probe_receipt(WorkPhase::AdmissionProbing, active_work);
                active
            }?;
            let symmetry = self.owned_representative_action(occurrence);
            self.record_symmetry_gate_decision(request.0);
            self.record_fingerprint_probe(symmetry == Symmetry::Identity, 1);
            self.stats.result_cache.jump_result_cache_lookups += 1;
            if retained.is_some() { self.stats.result_cache.jump_result_cache_hits += 1; }
            if symmetry != Symmetry::Identity { self.stats.result_cache.symmetric_jump_result_cache_hits += 1; }
            let materialized = self.materialize_oriented_packed_result(result.packed, result.symmetry, symmetry.inverse(),);
            #[cfg(any(test, feature = "experimental-future"))]
            if !self.future_state.experimental.exact_warm_hit {
                self.finish_parametric_adapter(key, !self.allocation_failed());
            }
            Some((!self.allocation_failed()).then_some(materialized))
        }
    };
    let actual = method(&file, "try_owned_exact_jump_hit")?;
    let attrs: Vec<_> = actual
        .attrs
        .iter()
        .filter(|a| !a.path().is_ident("doc"))
        .collect();
    if actual.sig != expected.sig
        || actual.vis != expected.vis
        || actual.block != expected.block
        || attrs != expected.attrs.iter().collect::<Vec<_>>()
    {
        let mismatch = actual
            .block
            .stmts
            .iter()
            .zip(&expected.block.stmts)
            .position(|(a, b)| a != b);
        return Err(format!("encoded owned hit dataflow changed: {mismatch:?}"));
    }
    let lookup = method(&file, "cached_jump_result")?;
    let start: [syn::Stmt; 2] = [
        parse_quote!(if self.allocation_failed() {
            return None;
        }),
        parse_quote!(
            #[cfg(feature = "authoritative-d4")]
            if let Some(result) = self.try_owned_exact_jump_hit(key) {
                return result;
            }
        ),
    ];
    if !lookup.block.stmts.starts_with(&start) {
        return Err("encoded owned hit dispatch changed".into());
    }
    let materializer = method(&file, "materialize_oriented_packed_result")?;
    let expected: syn::ImplItemFn = parse_quote! {
        #[inline]
        pub(in crate::hashlife) fn materialize_oriented_packed_result(
            &mut self, packed: PackedNodeKey, cached_result_symmetry: Symmetry, output_symmetry: Symmetry,
        ) -> NodeId {
            #[cfg(all(feature = "experimental-future", feature = "authoritative-d4", feature = "packed-leaf", not(feature = "pressure-short-prefix")))]
            if packed.level == 4
                && self.future_state.experimental.constraint_separator.miter_parent
                && let Some([child, result]) = self.empty_by_level.get(3..5)
                && packed.children == [*child; 4] && !self.allocation_failed()
            { return *result; }
            let oriented_packed = self.oriented_packed_result(packed, cached_result_symmetry, output_symmetry);
            if self.allocation_failed() { return self.dead_leaf; }
            self.materialize_packed_node_key(oriented_packed)
        }
    };
    if materializer != &expected {
        return Err("encoded owned materializer changed".into());
    }
    Ok(r#"
text \<open>The cache callbacks return an opaque packed payload and its stored frame. Lookup validity, liveness and the materializer implementation remain separate contracts.\<close>
definition rust_encoded_owned_hit :: "bool \<Rightarrow> ('p \<times> nat) option \<Rightarrow> ('p \<times> nat) option \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> ('p \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 'a) \<Rightarrow> 'a option option" where
  "rust_encoded_owned_hit allowed retained active representative failed inv_fn materialize =
    (if \<not> allowed then None else
      case (if retained = None then active else retained) of None \<Rightarrow> None
       | Some (payload, frame) \<Rightarrow> Some (if failed then None else Some (materialize payload frame (inv_fn representative))))"
"#.into())
}

/// Bind the final child permutation and failure barrier of each completed
/// packed transform frame. Child fidelity and cache lifetime are separate.
pub fn render_transform_frame(source: &str) -> Result<String, String> {
    let source = syn::parse_file(source).map_err(|e| e.to_string())?;
    let function = method(&source, "transform_packed_node_key")?;
    let signature: syn::Signature = parse_quote!(fn transform_packed_node_key(
        &mut self, packed: PackedNodeKey, symmetry: Symmetry,
    ) -> PackedTransformId);
    let visibility: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    if function.sig != signature || function.vis != visibility || !function.attrs.is_empty() {
        return Err("encoded transform signature changed".into());
    }
    let loops: Vec<_> = function
        .block
        .stmts
        .iter()
        .filter_map(|stmt| match stmt {
            syn::Stmt::Expr(syn::Expr::While(value), _) => Some(value),
            _ => None,
        })
        .collect();
    let [loop_] = loops.as_slice() else {
        return Err("encoded transform loop changed".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || *loop_.cond != parse_quote!(stack_len != 0)
    {
        return Err("encoded transform loop guard changed".into());
    }
    let prefix: syn::Block = parse_quote!({
        if let Some(child_id) = completed.take() {
            let parent = &mut stack[stack_len - 1];
            parent.child_ids[parent.next_child - 1] = child_id;
        }
        let current = stack[stack_len - 1].packed;
        let current_key = PackedSymmetryKey {
            packed: current,
            symmetry,
        };
        let mut descended = false;
        while stack[stack_len - 1].next_child < 4 {
            let child_index = stack[stack_len - 1].next_child;
            stack[stack_len - 1].next_child += 1;
            let child = self.node_columns.packed_key(current.children[child_index]);
            let child_id = if child.level == 0 {
                Some(self.leaf_transform_id(child.children[0] != NodeId::ZERO))
            } else {
                self.transform_state
                    .canonical_cache
                    .get(&PackedSymmetryKey {
                        packed: child,
                        symmetry,
                    })
            };
            if let Some(child_id) = child_id {
                stack[stack_len - 1].child_ids[child_index] = child_id;
                continue;
            }
            if let Some(previous) = current.children[..child_index]
                .iter()
                .position(|node| *node == current.children[child_index])
            {
                stack[stack_len - 1].child_ids[child_index] =
                    stack[stack_len - 1].child_ids[previous];
                continue;
            }
            #[cfg(test)]
            {
                let visits = TEST_TRANSFORM_DESCENTS.with(|count| {
                    let next = count.get().saturating_add(1);
                    count.set(next);
                    next
                });
                if TEST_TRANSFORM_LIMIT.with(|limit| visits > limit.get()) {
                    return PackedTransformId::ZERO;
                }
            }
            if stack_len == stack.len() {
                crate::invariant_failure!("validated transform depth exceeded fixed workspace");
            }
            stack[stack_len] = TransformFrame {
                packed: child,
                next_child: 0,
                child_ids: [PackedTransformId::ZERO; 4],
            };
            stack_len += 1;
            descended = true;
            break;
        }
        if descended {
            continue;
        }
    });
    if !loop_.body.stmts.starts_with(&prefix.stmts) {
        let mismatch = loop_
            .body
            .stmts
            .iter()
            .zip(&prefix.stmts)
            .position(|(a, b)| a != b);
        return Err(format!(
            "encoded transform child traversal changed: {mismatch:?}"
        ));
    }
    let tail: [syn::Stmt; 8] = [
        parse_quote!(let child_ids = stack[stack_len - 1].child_ids;),
        parse_quote!(let perm = symmetry.quadrant_perm();),
        parse_quote!(let transformed = self.intern_packed_transform_node(current.level, [
            child_ids[perm[0]], child_ids[perm[1]], child_ids[perm[2]], child_ids[perm[3]],
        ],);),
        parse_quote!(if self.allocation_failed() {
            return PackedTransformId::ZERO;
        }),
        parse_quote!(self.publish_optional_cache(
            |engine| &engine.transform_state.canonical_cache,
            |engine| &mut engine.transform_state.canonical_cache,
            current_key, current_key.fingerprint(), transformed,
        );),
        parse_quote!(stack_len -= 1;),
        parse_quote!(if stack_len == 0 {
            return transformed;
        }),
        parse_quote!(completed = Some(transformed);),
    ];
    if loop_.body.stmts.len() != prefix.stmts.len() + tail.len()
        || !loop_.body.stmts.ends_with(&tail)
    {
        let mismatch = loop_
            .body
            .stmts
            .iter()
            .rev()
            .zip(tail.iter().rev())
            .position(|(a, b)| a != b);
        return Err(format!(
            "encoded transform frame publication changed: {mismatch:?}"
        ));
    }
    Ok(r#"
text \<open>This is the checked final frame operation only; it does not establish the preceding traversal, child identity, interning, or cache liveness.\<close>
definition rust_encoded_transform_children :: "nat list \<Rightarrow> 'a list \<Rightarrow> 'a list" where
  "rust_encoded_transform_children permutation children = map (\<lambda>q. children ! (permutation ! q)) [0..<4]"
definition rust_encoded_transform_commit :: "bool \<Rightarrow> 'a \<Rightarrow> 'a option" where
  "rust_encoded_transform_commit failed result = (if failed then None else Some result)"

definition rust_encoded_transform_child :: "bool \<Rightarrow> 'a \<Rightarrow> 'a option \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_encoded_transform_child leaf leaf_id cached previous =
    (if leaf then Some leaf_id else case cached of Some cached_id \<Rightarrow> Some cached_id | None \<Rightarrow> previous)"
definition rust_encoded_transform_complete :: "'a list \<Rightarrow> nat \<Rightarrow> 'a \<Rightarrow> 'a list" where
  "rust_encoded_transform_complete children next_child completed = children[next_child - 1 := completed]"
"#.into())
}

/// Bind the bounded direct-chart demand guard and its chart-decoding callees.
pub fn render_direct_admission(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected_dihedral: syn::ItemFn = parse_quote! {
        fn chart_is_dihedral(frame: [u8; 4]) -> bool {
            (0..4_u8).any(|rotation| {
                (0..4).all(|i| frame[i] == (u8::try_from(i).unwrap_or(u8::MAX) + rotation) % 4)
                    || (0..4).all(|i| frame[i] == (rotation + 4 - u8::try_from(i).unwrap_or(u8::MAX)) % 4)
            })
        }
    };
    let expected_frame: syn::ItemFn = parse_quote! {
        fn chart_frame(frame: [u8; 4]) -> Option<[u8; 4]> {
            if chart_is_dihedral(frame) {
                Some(frame)
            } else {
                super::port_transport::encoded_chart(frame).map(|(_, chart)| chart)
            }
        }
    };
    for expected in [expected_dihedral, expected_frame] {
        let found: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(function) if function.sig.ident == expected.sig.ident => Some(function),
                _ => None,
            })
            .collect();
        if !matches!(found.as_slice(), [actual] if **actual == expected) {
            return Err(format!(
                "encoded chart callee changed: {}",
                expected.sig.ident
            ));
        }
    }
    // Bind the scalar receipt's sector-power projection as well as its caller.
    let scalar: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(function) if function.sig.ident == "first_hit" => Some(function),
            _ => None,
        })
        .collect();
    let [scalar] = scalar.as_slice() else {
        return Err("ambiguous scalar receipt".into());
    };
    let Some(syn::Stmt::Expr(syn::Expr::Call(call), None)) = scalar.block.stmts.last() else {
        return Err("scalar receipt missing".into());
    };
    let Some(syn::Expr::Struct(record)) = call.args.first() else {
        return Err("scalar record missing".into());
    };
    let expected: syn::Expr = parse_quote! {
        match demand.frames.map(super::port_transport::encoded_chart) {
            [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
            _ => None,
        }
    };
    let fields: Vec<_> = record
        .fields
        .iter()
        .filter(
            |field| matches!(&field.member, syn::Member::Named(name) if name == "encoded_powers"),
        )
        .collect();
    if !matches!(fields.as_slice(), [field] if field.attrs.is_empty() && field.expr == expected) {
        return Err("scalar encoded powers changed".into());
    }
    Ok(r#"
definition rust_encoded_direct_chart :: "8 word list \<Rightarrow> bool" where
  "rust_encoded_direct_chart frame = (length frame = 4 \<and>
    (\<exists>rotation<4. frame = map (\<lambda>i. of_nat ((i+rotation) mod 4)) [0..<4] \<or>
      frame = map (\<lambda>i. of_nat ((rotation+4-i) mod 4)) [0..<4]))"
definition rust_encoded_bounded_admission :: "64 word list \<Rightarrow> 8 word list \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 8 word option" where
  "rust_encoded_bounded_admission words seam prior first second =
    (if seam \<noteq> [0,1,2,3] \<or> prior = 0 \<or> prior \<ge> 8 \<or>
       \<not> rust_encoded_direct_chart first \<or> \<not> rust_encoded_direct_chart second \<or>
       (rust_encoded_chart first = None) \<noteq> (rust_encoded_chart second = None)
     then None else rust_source_authenticate words)"
definition rust_encoded_sector_admission :: "64 word list \<Rightarrow> 8 word list \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 8 word option" where
  "rust_encoded_sector_admission words seam prior first second =
    (if seam \<noteq> [0,1,2,3] \<or> prior = 0 \<or> prior \<ge> 8 \<or>
       (\<not> rust_encoded_direct_chart first \<and> rust_encoded_chart first = None) \<or>
       (\<not> rust_encoded_direct_chart second \<and> rust_encoded_chart second = None) \<or>
       (rust_encoded_chart first = None) \<noteq> (rust_encoded_chart second = None)
     then None else rust_source_authenticate words)"

"#.into())
}
