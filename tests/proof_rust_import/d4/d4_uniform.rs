//! Source-pinned uniform-parent D4 orbit shortcut and generic child action.
use syn::{ImplItem, Item, Stmt, parse_quote};

fn method<'a>(file: &'a syn::File, ty: &str, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let methods: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(block)
                if matches!(block.self_ty.as_ref(), syn::Type::Path(p)
            if p.qself.is_none() && p.path.segments.last().is_some_and(|s| s.ident == ty)) =>
            {
                Some(&block.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            ImplItem::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        })
        .collect();
    match methods.as_slice() {
        [method] => Ok(method),
        _ => Err(format!("missing or ambiguous {ty}::{name}")),
    }
}

pub fn render(
    store_source: &str,
    cursor_source: &str,
    symmetry_source: &str,
    adapters_source: &str,
    canonical_source: &str,
    occurrence_source: &str,
) -> Result<String, String> {
    let store = syn::parse_file(store_source).map_err(|e| e.to_string())?;
    let cursor = syn::parse_file(cursor_source).map_err(|e| e.to_string())?;
    let symmetry = syn::parse_file(symmetry_source).map_err(|e| e.to_string())?;
    let adapters = syn::parse_file(adapters_source).map_err(|e| e.to_string())?;
    let canonical = syn::parse_file(canonical_source).map_err(|e| e.to_string())?;
    let occurrence = syn::parse_file(occurrence_source).map_err(|e| e.to_string())?;
    for name in ["d4_store", "d4_intern", "d4_adapters"] {
        let declarations: Vec<_> = canonical
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Mod(m) if m.ident == name => Some(m),
                _ => None,
            })
            .collect();
        let cfg: syn::Attribute = parse_quote!(#[cfg(feature = "authoritative-d4")]);
        let [module] = declarations.as_slice() else {
            return Err(format!("missing or ambiguous {name} module"));
        };
        let expected = match name {
            "d4_adapters" => vec![],
            _ => vec![cfg],
        };
        let expected_visibility = match name {
            "d4_store" => parse_quote!(pub(in crate::hashlife)),
            _ => syn::Visibility::Inherited,
        };
        if module.attrs != expected
            || module.content.is_some()
            || module.unsafety.is_some()
            || module.vis != expected_visibility
        {
            return Err(format!("configured {name} module changed"));
        }
    }
    let apply_frame: syn::ImplItemFn = parse_quote!(
        #[cfg(feature = "authoritative-d4")]
        #[inline(always)]
        pub(in crate::hashlife) fn apply_shape_frame(
            &self,
            shape: CanonicalNodeRef,
            engine_action: Symmetry,
        ) -> CanonicalNodeRef {
            if engine_action == Symmetry::Identity {
                return shape;
            }
            let stabilizer = self.canonical_caches.shapes[shape.index()].stabilizer;
            let composed = shape.frame().then(engine_action);
            if stabilizer == 1 {
                return shape.with_frame(composed);
            }
            if stabilizer == u8::MAX {
                return shape.with_frame(Symmetry::Identity);
            }
            let frame = super::d4_occurrence::normalized_pullback(composed, stabilizer)
                .or_invariant("representative stabilizer contains identity");
            shape.with_frame(frame)
        }
    );
    let source_frame = method(&adapters, "HashLifeEngine", "apply_shape_frame")?;
    if source_frame
        .attrs
        .iter()
        .filter(|a| !a.path().is_ident("doc"))
        .collect::<Vec<_>>()
        != apply_frame.attrs.iter().collect::<Vec<_>>()
        || source_frame.sig != apply_frame.sig
        || source_frame.vis != apply_frame.vis
        || source_frame.block != apply_frame.block
    {
        return Err("uniform child frame action changed".into());
    }
    let table_fn: syn::ItemFn = parse_quote!(
        const fn pullback_normalization_table() -> [[u8; 8]; 256] {
            let mut table = [[INVALID_FRAME; 8]; 256];
            let mut mask = 0;
            while mask < 256 {
                let mut frame = 0;
                while frame < 8 {
                    let forward = Symmetry::ALL[frame].inverse() as usize;
                    let normalized = NORMALIZED_FRAME[mask][forward];
                    if normalized != INVALID_FRAME {
                        table[mask][frame] = Symmetry::ALL[normalized as usize].inverse() as u8;
                    }
                    frame += 1;
                }
                mask += 1;
            }
            table
        }
    );
    let lookup_fn: syn::ItemFn = parse_quote!(
        pub(super) fn normalized_pullback(frame: Symmetry, stabilizer: u8) -> Option<Symmetry> {
            let code = NORMALIZED_PULLBACK[usize::from(stabilizer)][frame as usize];
            Symmetry::ALL.get(usize::from(code)).copied()
        }
    );
    for expected in [&table_fn, &lookup_fn] {
        let found: Vec<_> = occurrence
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(f) if f.sig.ident == expected.sig.ident => Some(f),
                _ => None,
            })
            .collect();
        if !matches!(found.as_slice(), [f] if f == &expected) {
            return Err(format!("pullback function changed: {}", expected.sig.ident));
        }
    }
    let expected_table: syn::ItemConst = parse_quote!(
        const NORMALIZED_PULLBACK: [[u8; 8]; 256] = pullback_normalization_table();
    );
    let tables: Vec<_> = occurrence
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "NORMALIZED_PULLBACK" => Some(c),
            _ => None,
        })
        .collect();
    if !matches!(tables.as_slice(), [c] if c == &&expected_table) {
        return Err("pullback table binding changed".into());
    }
    let quadrants: syn::ImplItemFn = parse_quote!(
        pub(crate) const fn quadrant_perm(self) -> [usize; 4] {
            match self {
                Self::Identity => [0, 1, 2, 3],
                Self::Rotate90 => [1, 3, 0, 2],
                Self::Rotate180 => [3, 2, 1, 0],
                Self::Rotate270 => [2, 0, 3, 1],
                Self::MirrorX => [1, 0, 3, 2],
                Self::MirrorXRotate90 => [3, 1, 2, 0],
                Self::MirrorXRotate180 => [2, 3, 0, 1],
                Self::MirrorXRotate270 => [0, 2, 1, 3],
            }
        }
    );
    let source_quadrants = method(&symmetry, "D4Symmetry", "quadrant_perm")?;
    if !source_quadrants.attrs.is_empty()
        || source_quadrants.sig != quadrants.sig
        || source_quadrants.vis != quadrants.vis
        || source_quadrants.block != quadrants.block
    {
        return Err("uniform quadrant permutation changed".into());
    }
    let fast: Stmt = parse_quote!(if !reclaim
        && *budget > 0
        && key.children.iter().all(|child| *child == key.children[0])
    {
        let child = key.children[0];
        let stabilizer = self.canonical_caches.shapes[child.index()].stabilizer;
        let representative = child.with_frame(Symmetry::Identity);
        let children = [to_occurrence(representative); 4];
        let mut store = EngineStore {
            engine: self,
            level: key.level,
            reclaim: false,
            lookup_only: false,
        };
        let mut probe = None;
        let result = store.intern_step(children, stabilizer, 0, &mut probe, budget);
        if let Ok(Some(orbit)) = result {
            #[cfg(any(test, feature = "future-memory-audit"))]
            {
                store.engine.stats.scheduler.frames.uniform_parent_owners += 1;
            }
            return Occurrence::new(orbit, to_occurrence(child).frame())
                .and_then(|value| value.normalized(stabilizer))
                .map(from_occurrence)
                .or_invariant("valid uniform parent orbit");
        }
        if !store.engine.allocation_failed() {
            store.engine.reject_allocation(u128::MAX);
        }
        return CanonicalNodeRef::DEAD;
    });
    let intern = method(&store, "HashLifeEngine", "intern_d4_shape")?;
    let intern_signature: syn::ImplItemFn = parse_quote!(
        pub(super) fn intern_d4_shape(
            &mut self,
            key: CanonicalStructKey,
            reclaim: bool,
            budget: &mut usize,
            started: &mut std::time::Instant,
        ) -> CanonicalNodeRef {
        }
    );
    if !intern.attrs.is_empty()
        || intern.sig != intern_signature.sig
        || intern.vis != intern_signature.vis
    {
        return Err("uniform owner signature changed".into());
    }
    let fallback: syn::Expr =
        parse_quote!(self.intern_d4_shape_general(key, reclaim, budget, started));
    if intern.block.stmts.len() != 2
        || intern.block.stmts.first() != Some(&fast)
        || intern.block.stmts.get(1) != Some(&Stmt::Expr(fallback, None))
    {
        return Err("uniform owner guard or generic fallback changed".into());
    }
    let general = method(&store, "HashLifeEngine", "intern_d4_shape_general")?;
    let general_signature: syn::ImplItemFn = parse_quote!(
        #[inline(never)]
        fn intern_d4_shape_general(
            &mut self,
            key: CanonicalStructKey,
            reclaim: bool,
            budget: &mut usize,
            started: &mut std::time::Instant,
        ) -> CanonicalNodeRef {
        }
    );
    let dispatch: syn::Expr = parse_quote!(if key.level >= 4 {
        self.intern_d4_shape_cursor::<true>(key, reclaim, budget, started)
    } else {
        self.intern_d4_shape_cursor::<false>(key, reclaim, budget, started)
    });
    if general.sig != general_signature.sig
        || general.vis != general_signature.vis
        || general.attrs != general_signature.attrs
        || general.block.stmts != vec![Stmt::Expr(dispatch, None)]
    {
        return Err("D4 general owner dispatch changed".into());
    }
    let general_cursor = method(&store, "HashLifeEngine", "intern_d4_shape_cursor")?;
    let cursor_signature: syn::ImplItemFn = parse_quote!(
        #[inline(never)]
        fn intern_d4_shape_cursor<const LABEL_ORDER: bool>(
            &mut self,
            key: CanonicalStructKey,
            reclaim: bool,
            budget: &mut usize,
            started: &mut std::time::Instant,
        ) -> CanonicalNodeRef {
        }
    );
    if general_cursor.sig != cursor_signature.sig
        || general_cursor.vis != cursor_signature.vis
        || general_cursor.attrs != cursor_signature.attrs
        || general_cursor.block.stmts.first()
            != Some(
                &parse_quote!(let mut cursor = ParentCursor::<_, LABEL_ORDER>::new(key.children.map(to_occurrence));),
            )
    {
        return Err("D4 general cursor signature changed".into());
    }
    for (name, expected) in [
        (
            "to_occurrence",
            parse_quote!(
                fn to_occurrence(shape: CanonicalNodeRef) -> Occurrence {
                    Occurrence::new(shape.raw(), shape.frame().inverse())
                        .or_invariant("valid shape")
                }
            ),
        ),
        (
            "from_occurrence",
            parse_quote!(
                fn from_occurrence(shape: Occurrence) -> CanonicalNodeRef {
                    CanonicalNodeRef::from_raw(shape.orbit()).with_frame(shape.frame().inverse())
                }
            ),
        ),
    ] {
        let expected: syn::ItemFn = expected;
        let found: Vec<_> = store
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .collect();
        if !matches!(found.as_slice(), [f] if f.attrs.is_empty() && f.sig == expected.sig && f.vis == expected.vis && f.block == expected.block)
        {
            return Err(format!("uniform occurrence conversion changed: {name}"));
        }
    }
    let generated: Stmt = parse_quote!(while *budget > 0 && self.generated < 8 {
        if self.active & (1 << self.generated) == 0 {
            self.generated += 1;
            continue;
        }
        let action = Symmetry::ALL[self.generated];
        let source = action.inverse().quadrant_perm()[self.generated_child];
        self.candidates[self.generated][self.generated_child] = store
            .transform(self.input[source], action)
            .ok_or(NormalizeError::InvalidOccurrence)?;
        self.generated_child += 1;
        *budget -= 1;
        if self.generated_child == 4 {
            self.generated += 1;
            self.generated_child = 0;
        }
    });
    let expected_cursor: syn::ItemStruct = parse_quote! {
        pub(super) struct ParentCursor<P, const LABEL_ORDER: bool = false> {
            input: Children,
            candidates: [Children; 8],
            active: u8,
            generated: usize,
            generated_child: usize,
            candidate: usize,
            best: usize,
            child: usize,
            compare: Option<MortonCompare<Occurrence>>,
            stabilizer: u8,
            checked: usize,
            probe: Option<P>,
        }
    };
    if cursor
        .items
        .iter()
        .filter(|item| matches!(item, Item::Struct(value) if *value == expected_cursor))
        .count()
        != 1
    {
        return Err("D4 cursor layout or specialization changed".into());
    }
    let cursor_impl: syn::ItemImpl = parse_quote! {
        impl<P, const LABEL_ORDER: bool> ParentCursor<P, LABEL_ORDER> {}
    };
    if cursor
        .items
        .iter()
        .filter(|item| {
            matches!(item, Item::Impl(value)
                if value.generics == cursor_impl.generics && value.self_ty == cursor_impl.self_ty
            )
        })
        .count()
        != 1
    {
        return Err("D4 cursor specialization binding changed".into());
    }
    let step = method(&cursor, "ParentCursor", "step")?;
    let step_signature: syn::ImplItemFn = parse_quote!(
        pub(super) fn step<S: OrbitStore<Probe = P>>(
            &mut self,
            store: &mut S,
            budget: &mut usize,
        ) -> Result<Option<Occurrence>, NormalizeError<S::Error>> {
        }
    );
    if !step.attrs.is_empty()
        || step.sig != step_signature.sig
        || step.vis != step_signature.vis
        || step.block.stmts.first() != Some(&generated)
    {
        return Err("generic parent child transport changed".into());
    }
    let retain = method(&cursor, "ParentCursor", "retain_minima")?;
    let retain_expected: syn::ImplItemFn = parse_quote! {
        pub(super) fn retain_minima(&mut self, active: u8) {
            debug_assert_ne!(active, 0);
            self.active = active;
            self.best = active.trailing_zeros() as usize;
            self.candidate = self.best + 1;
            self.generated = self.best;
        }
    };
    if retain.sig != retain_expected.sig
        || retain.vis != retain_expected.vis
        || !retain.attrs.is_empty()
        || retain.block != retain_expected.block
    {
        return Err("corner survivor initialization changed".into());
    }
    let compare: Stmt = parse_quote! {
        while *budget > 0 && self.generated == 8 && self.candidate < 8 {
            if self.active & (1 << self.candidate) == 0 {
                self.candidate += 1;
                continue;
            }
            let left = self.candidates[self.candidate][self.child];
            let right = self.candidates[self.best][self.child];
            if left == right {
                self.child += 1;
                *budget -= 1;
            } else if LABEL_ORDER {
                *budget -= 1;
                if left.raw() < right.raw() { self.best = self.candidate; }
                self.child = 4;
            } else {
                if self.compare.is_none() && store.supports_complete_comparison() && *budget >= 64 {
                    *budget -= 64;
                    if let Some(order) = store.compare_complete(left, right) {
                        if order == Ordering::Equal {
                            return Err(NormalizeError::Compare(CompareError::InvalidEquality));
                        }
                        if order == Ordering::Less { self.best = self.candidate; }
                        self.child = 4;
                        self.candidate += 1;
                        self.child = 0;
                        continue;
                    }
                }
                let compare = self.compare.get_or_insert_with(|| MortonCompare::new(left, right));
                match compare.step_with(budget, |a, b| store.compare_visit(a, b)).map_err(NormalizeError::Compare)? {
                    None => return Ok(None),
                    Some(order) => {
                        self.compare = None;
                        if order == Ordering::Less { self.best = self.candidate; }
                        self.child = 4;
                    }
                }
            }
            if self.child == 4 {
                self.candidate += 1;
                self.child = 0;
            }
        }
    };
    let stabilizer: Stmt = parse_quote! {
        while *budget > 0 && self.candidate == 8 && self.checked < 8 {
            if self.active & (1 << self.checked) != 0
                && self.candidates[self.checked] == self.candidates[self.best] {
                let fixed = Symmetry::ALL[self.checked].then(Symmetry::ALL[self.best].inverse());
                self.stabilizer |= 1 << fixed.fingerprint_code();
            }
            self.checked += 1;
            *budget -= 1;
        }
    };
    if step.block.stmts.get(1) != Some(&compare) || step.block.stmts.get(2) != Some(&stabilizer) {
        return Err("corner survivor comparison or stabilizer scan changed".into());
    }
    let screen = method(&store, "HashLifeEngine", "corner_minima")?;
    let expected: syn::ImplItemFn = parse_quote!(
        fn corner_minima(&self, key: CanonicalStructKey) -> u8 {
            use crate::hashlife::kernels::d4_tile::{framed_corner, transpose};
            let mut minimum = u64::MAX;
            let mut ties = 0_u8;
            for index in 0..4 {
                let pullback = Symmetry::ALL[index].inverse();
                let mut child = key.children[pullback.quadrant_perm()[0]];
                let mut frame = child.frame().then(pullback);
                for _ in 4..key.level {
                    let data = &self.canonical_caches.shapes[child.index()];
                    child = data.key.children[frame.quadrant_perm()[0]];
                    frame = child.frame().then(frame);
                }
                let meta = &self.canonical_caches.shapes[child.index()];
                debug_assert_eq!(meta.key.level, 3);
                #[cfg(feature = "pressure-short-prefix")]
                let word = meta.prefix;
                #[cfg(not(feature = "pressure-short-prefix"))]
                let word = meta.prefix.words[0];
                let a = framed_corner(word, frame);
                let b = transpose(a);
                let value = a.min(b);
                // Forward rotation indices 0,1,2,3 pair with 7,6,5,4.
                if value <= minimum {
                    if value < minimum {
                        minimum = value;
                        ties = 0;
                    }
                    ties |= (u8::from(a <= b) << index) | (u8::from(b <= a) << (7 - index));
                }
            }
            ties
        }
    );
    if screen.sig != expected.sig || screen.block != expected.block {
        return Err("D4 corner prefix or paired minimum reduction changed".into());
    }
    let selection = method(&cursor, "ParentCursor", "use_parent_label_order")?;
    let expected_selection: syn::ImplItemFn = parse_quote! {
        pub(super) fn use_parent_label_order(&mut self) {
            const fn action_masks() -> [u8; 4] {
                let mut masks = [0; 4];
                let mut i = 0;
                while i < 8 {
                    let source = Symmetry::ALL[i].inverse().quadrant_perm()[0];
                    masks[source] |= 1 << i;
                    i += 1;
                }
                masks
            }
            const MASKS: [u8; 4] = action_masks();
            let ids = self.input.map(Occurrence::orbit);
            let minimum = ids[0].min(ids[1]).min(ids[2]).min(ids[3]);
            let mut active = 0;
            for (q, mask) in MASKS.into_iter().enumerate() {
                if ids[q] == minimum { active |= mask; }
            }
            self.retain_minima(active);
        }
    };
    if selection.sig != expected_selection.sig
        || selection.vis != expected_selection.vis
        || selection.block != expected_selection.block
        || selection.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("D4 parent label selection changed".into());
    }
    let admission: Stmt = parse_quote!(if LABEL_ORDER {
        if *budget < LABEL_SELECTION_WORK {
            if reclaim {
                self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
                self.stats.gc.record_slice_elapsed(*started);
            }
            std::thread::yield_now();
            *budget = GC_SLICE_UNITS;
            *started = std::time::Instant::now();
        }
        *budget -= LABEL_SELECTION_WORK;
        cursor.use_parent_label_order();
    });
    if general_cursor.block.stmts.get(1) != Some(&admission) {
        return Err("D4 parent insertion order changed".into());
    }
    let selection_cost: syn::ItemConst = parse_quote!(
        const LABEL_SELECTION_WORK: usize = 12;
    );
    if store
        .items
        .iter()
        .filter(|item| matches!(item, Item::Const(value) if *value == selection_cost))
        .count()
        != 1
    {
        return Err("D4 parent selection charge changed".into());
    }
    let lookup = method(&store, "HashLifeEngine", "lookup_owned_shape")?;
    let lookup_dispatch: syn::Expr = parse_quote!(if key.level >= 4 {
        self.lookup_owned_shape_cursor::<true>(key)
    } else {
        self.lookup_owned_shape_cursor::<false>(key)
    });
    let lookup_hit: Stmt = parse_quote!(if let Some(found) = self.find_canonical_shape(&key) {
        return Some(found);
    });
    let leaf_refusal: Stmt = parse_quote!(if key.level == 0 {
        return None;
    });
    if lookup.block.stmts != vec![lookup_hit, leaf_refusal, Stmt::Expr(lookup_dispatch, None)] {
        return Err("D4 lookup dispatch changed".into());
    }
    let lookup_cursor = method(&store, "HashLifeEngine", "lookup_owned_shape_cursor")?;
    let lookup_signature: syn::ImplItemFn = parse_quote!(
        #[inline(never)]
        fn lookup_owned_shape_cursor<const LABEL_ORDER: bool>(
            &mut self,
            key: CanonicalStructKey,
        ) -> Option<CanonicalNodeRef> {
        }
    );
    if lookup_cursor.sig != lookup_signature.sig
        || lookup_cursor.vis != lookup_signature.vis
        || lookup_cursor.attrs != lookup_signature.attrs
        || lookup_cursor.block.stmts.first()
            != Some(
                &parse_quote!(let mut cursor = ParentCursor::<_, LABEL_ORDER>::new(key.children.map(to_occurrence));),
            )
    {
        return Err("D4 lookup cursor signature changed".into());
    }
    let lookup_admission: Stmt = parse_quote!(if LABEL_ORDER {
        budget -= LABEL_SELECTION_WORK;
        cursor.use_parent_label_order();
    });
    let budget: Stmt = parse_quote!(let mut budget = if key.level <= 4 { 512 } else { 256 };);
    if !lookup_cursor
        .block
        .stmts
        .windows(2)
        .any(|window| window == [budget.clone(), lookup_admission.clone()])
    {
        return Err("D4 parent lookup order or charge changed".into());
    }
    let insertion = method(&store, "EngineStore", "intern_step")?;
    let insertion_signature: syn::ImplItemFn = parse_quote!(
        fn intern_step(
            &mut self,
            children: Children,
            stabilizer: u8,
            _: u64,
            probe: &mut Option<Self::Probe>,
            budget: &mut usize,
        ) -> Result<Option<u32>, ()> {
        }
    );
    if !insertion.attrs.is_empty()
        || insertion.sig != insertion_signature.sig
        || insertion.vis != insertion_signature.vis
    {
        return Err("uniform interner signature changed".into());
    }
    let key_stmt: Stmt = parse_quote!(let key = self.engine.canonical_parent_key(self.level, children.map(from_occurrence)););
    if insertion.block.stmts.first() != Some(&key_stmt) {
        return Err("uniform physical child key changed".into());
    }
    let ordinary: Stmt = parse_quote!(if !self.reclaim {
        *budget -= 1;
        if let Some(existing) = self.engine.find_canonical_shape(&key) {
            return Ok(Some(existing.raw()));
        }
        #[cfg(feature = "resumable-gc")]
        let has_free = self.engine.canonical_caches.free_shape_head.is_some();
        #[cfg(not(feature = "resumable-gc"))]
        let has_free = false;
        if !has_free
            && self.engine.canonical_caches.shapes.len() >= self.engine.id_capacity.canonical_count
        {
            self.engine.reject_canonical_reference_exhaustion();
            return Err(());
        }
        if !self.engine.prepare_mandatory_shape_growth() {
            return Err(());
        }
        let meta = self.engine.d4_metadata(key, stabilizer);
        let id = self.engine.insert_owned_shape(meta).ok_or(())?;
        return Ok(Some(id.raw()));
    });
    if insertion.block.stmts.get(2) != Some(&ordinary) {
        return Err("uniform owner insertion changed".into());
    }
    let metadata: syn::Block = parse_quote!({
        let prefix = if cfg!(feature = "pressure-short-prefix") && key.level > 3 {
            SemanticPrefix::default()
        } else {
            self.canonical_key_prefix(key)
        };
        CanonicalShapeMeta {
            key,
            prefix: prefix.stored(),
            stabilizer,
            h2_empty: self.h2_shape_fact(key, prefix),
        }
    });
    if method(&store, "HashLifeEngine", "d4_metadata")?.block != metadata {
        return Err("uniform stabilizer metadata changed".into());
    }
    let transform: syn::Block = parse_quote!({
        let meta = self
            .engine
            .canonical_caches
            .shapes
            .get(occurrence.orbit() as usize)?;
        if action == Symmetry::Identity {
            return Some(occurrence);
        }
        occurrence.transform(action, meta.stabilizer)
    });
    let direct = method(&store, "EngineStore", "transform")?;
    let direct_signature: syn::Signature = parse_quote!(fn transform(&self, occurrence: Occurrence, action: Symmetry) -> Option<Occurrence>);
    if !direct.attrs.is_empty() || direct.sig != direct_signature || direct.block != transform {
        return Err("uniform generic child action changed".into());
    }
    // Bind the stabilizer mask to the actual packed-owner tie loop and its
    // normalized occurrence publication, rather than to a standalone model.
    let packed = method(&store, "HashLifeEngine", "intern_d4_packed_minimum")?;
    let selection: syn::Block = parse_quote!({
        let index = usize::try_from(minimum.ties.trailing_zeros()).or_invariant("nonempty D4 ties");
        let winner = Symmetry::ALL[index].inverse();
        let mut stabilizer = 0_u8;
        for (i, action) in Symmetry::ALL.into_iter().enumerate() {
            if minimum.ties & (1 << i) != 0 {
                let fixed = action.inverse().then(winner.inverse());
                stabilizer |= 1 << fixed.fingerprint_code();
            }
        }
    });
    let publication: syn::Stmt = parse_quote! {
        match result {
            Ok(Some(orbit)) => Occurrence::new(orbit, winner.inverse())
                .and_then(|value| value.normalized(stabilizer))
                .map(from_occurrence)
                .or_invariant("valid tile orbit"),
            _ => CanonicalNodeRef::DEAD,
        }
    };
    let owner_construction: syn::Block = parse_quote!({
        let level = key.level;
        let input = key.children.map(to_occurrence);
        let perm = winner.inverse().quadrant_perm();
        let mut store = EngineStore {
            engine: self,
            level,
            reclaim: false,
            lookup_only: false,
        };
        let mut children = input;
        for i in 0..4 {
            children[i] = store
                .transform(input[perm[i]], winner)
                .or_invariant("valid tile child");
        }
        debug_assert_eq!(
            crate::hashlife::kernels::d4_tile::expand_shallow_morton(
                store
                    .engine
                    .canonical_key_prefix(
                        store
                            .engine
                            .canonical_parent_key(level, children.map(from_occurrence)),
                    )
                    .words[0],
                level,
            ),
            minimum.word,
            "packed minimum must match the selected physical child order"
        );
        let mut probe = None;
        let mut budget = GC_SLICE_UNITS;
        let result = store.intern_step(children, stabilizer, 0, &mut probe, &mut budget);
    });
    let middle = packed
        .block
        .stmts
        .get(selection.stmts.len()..packed.block.stmts.len().saturating_sub(1));
    if !packed.block.stmts.starts_with(&selection.stmts)
        || packed.block.stmts.last() != Some(&publication)
    {
        return Err("changed packed owner tie selection or publication".into());
    }
    if middle != Some(owner_construction.stmts.as_slice()) {
        let mismatch = middle.and_then(|actual| {
            actual
                .iter()
                .zip(&owner_construction.stmts)
                .position(|(left, right)| left != right)
        });
        return Err(format!("changed packed owner construction: {mismatch:?}"));
    }
    Ok(r#"
definition rust_packed_fixed :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_packed_fixed tie selected = rust_d4_composition_table ! (rust_d4_inverse_code tie) ! selected"
definition rust_packed_stabilizer :: "8 word \<Rightarrow> nat \<Rightarrow> 8 word" where
  "rust_packed_stabilizer ties selected = foldl (OR) 0
    (map (\<lambda>i. if bit ties i then push_bit (rust_packed_fixed i selected) (1::8 word) else 0) [0..<8])"
definition rust_corner_choose :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_corner_choose key active best candidate =
    (if active candidate \<and> key candidate < key best then candidate else best)"
definition rust_parent_tuple_less :: "nat list \<Rightarrow> nat list \<Rightarrow> bool" where
  "rust_parent_tuple_less a b \<longleftrightarrow>
    a ! 0 < b ! 0 \<or> (a ! 0 = b ! 0 \<and>
      (a ! 1 < b ! 1 \<or> (a ! 1 = b ! 1 \<and>
        (a ! 2 < b ! 2 \<or> (a ! 2 = b ! 2 \<and> a ! 3 < b ! 3)))))"
fun rust_parent_label_scan :: "nat \<Rightarrow> nat list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> bool option" where
  "rust_parent_label_scan 0 a b child = None" |
  "rust_parent_label_scan (Suc fuel) a b child =
    (if child \<ge> 4 then Some False
     else if a ! child = b ! child then rust_parent_label_scan fuel a b (child + 1)
     else Some (a ! child < b ! child))"
definition rust_parent_tuple_choose :: "(nat \<Rightarrow> nat list) \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_tuple_choose key active best candidate =
    (if active candidate \<and> rust_parent_tuple_less (key candidate) (key best) then candidate else best)"
definition rust_corner_stabilizer_step :: "(nat \<Rightarrow> bool) \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat set \<Rightarrow> nat \<Rightarrow> nat set" where
  "rust_corner_stabilizer_step active equal fixed bits i =
    (if active i \<and> equal i then insert (fixed i) bits else bits)"
definition rust_corner_screen :: "(nat \<Rightarrow> nat) \<Rightarrow> nat set" where
  "rust_corner_screen prefix = {i. i < 8 \<and> (\<forall>j<8. prefix i \<le> prefix j)}"
definition rust_uniform_parent_guard :: "bool \<Rightarrow> nat \<Rightarrow> 'a list \<Rightarrow> bool" where
  "rust_uniform_parent_guard reclaim budget children \<longleftrightarrow>
    \<not> reclaim \<and> budget > 0 \<and> length children = 4 \<and> list_all (\<lambda>child. child = hd children) children"
definition rust_uniform_quad_perms :: "nat list list" where
  "rust_uniform_quad_perms = [[0,1,2,3],[1,3,0,2],[3,2,1,0],[2,0,3,1],
    [1,0,3,2],[3,1,2,0],[2,3,0,1],[0,2,1,3]]"
definition rust_parent_first_slot :: "nat \<Rightarrow> nat" where
  "rust_parent_first_slot i = rust_uniform_quad_perms ! rust_d4_inverse_code i ! 0"
definition rust_parent_orbit_screen :: "nat list \<Rightarrow> nat set" where
  "rust_parent_orbit_screen ids = {i. i < 8 \<and> ids ! rust_parent_first_slot i =
    min (min (ids ! 0) (ids ! 1)) (min (ids ! 2) (ids ! 3))}"
definition rust_uniform_parent_action :: "(nat \<Rightarrow> 'a \<Rightarrow> 'a) \<Rightarrow> nat \<Rightarrow> 'a list \<Rightarrow> 'a list" where
  "rust_uniform_parent_action transform action children = map (\<lambda>i. transform action (children ! i)) (rust_uniform_quad_perms ! rust_d4_inverse_code action)"
definition rust_uniform_parent_frame :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_uniform_parent_frame stabilizer child_frame = rust_d4_inverse_code (rust_d4_normalized_table ! stabilizer ! (rust_d4_inverse_code child_frame))"
definition rust_uniform_pullback_lookup :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_uniform_pullback_lookup stabilizer frame = (let code = rust_d4_normalized_table ! stabilizer ! (rust_d4_inverse_code frame) in
    if code < 8 then Some (rust_d4_inverse_code code) else None)"
definition rust_engine_store_direct :: "bool \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 64 word option" where
  "rust_engine_store_direct live occurrence action stabilizer =
    (if \<not> live then None else if action = 0 then Some occurrence
     else rust_occurrence_transform occurrence action stabilizer)"
definition rust_engine_store_prior_frame :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_engine_store_prior_frame frame action stabilizer =
    (if action = 0 then Some frame else
     let composed = rust_d4_composition_table ! (rust_d4_inverse_code frame) ! (rust_d4_inverse_code action)
     in if stabilizer = 1 then Some (rust_d4_inverse_code composed)
        else if stabilizer = 255 then Some 0
        else map_option rust_d4_inverse_code (rust_uniform_pullback_lookup stabilizer composed))"
definition rust_engine_store_direct_frame :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_engine_store_direct_frame frame action stabilizer =
    (if action = 0 then Some frame else
     Some (rust_d4_normalized_table ! stabilizer ! (rust_d4_composition_table ! action ! frame)))"
definition rust_uniform_return_frame :: "32 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_uniform_return_frame orbit child_frame stabilizer = (case rust_occurrence_new orbit (rust_d4_inverse_code child_frame) of
    None \<Rightarrow> None | Some raw \<Rightarrow> (case rust_occurrence_normalized raw stabilizer of
      None \<Rightarrow> None | Some result \<Rightarrow> map_option rust_d4_inverse_code (rust_occurrence_frame result)))"
"#.to_string())
}
