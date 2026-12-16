//! Source-linked projection of framed shape ordering and join sorting.
use syn::{ImplItem, Item, parse_quote, visit::Visit};

fn methods<'a>(file: &'a syn::File, name: &str) -> Vec<&'a syn::ImplItemFn> {
    file.items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(owner)
                if owner.trait_.is_none() && *owner.self_ty == parse_quote!(HashLifeEngine) =>
            {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            ImplItem::Fn(method) if method.sig.ident == name => Some(method),
            _ => None,
        })
        .collect()
}
fn unique<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    match methods(file, name).as_slice() {
        [method] => Ok(*method),
        _ => Err(format!("missing or ambiguous {name}")),
    }
}
fn signature(actual: &syn::Signature, mut expected: syn::Signature) -> bool {
    let mut actual = actual.clone();
    if actual.inputs.trailing_punct() {
        actual.inputs.pop_punct();
    }
    if expected.inputs.trailing_punct() {
        expected.inputs.pop_punct();
    }
    actual == expected
}
#[derive(Default)]
struct SortLoops<'a>(Vec<&'a syn::ExprForLoop>);
impl<'ast> Visit<'ast> for SortLoops<'ast> {
    fn visit_expr_for_loop(&mut self, node: &'ast syn::ExprForLoop) {
        if *node.expr == parse_quote!(1..unique_count) {
            self.0.push(node);
        }
        syn::visit::visit_expr_for_loop(self, node);
    }
}
pub fn translate(shapes: &str, adapters: &str, simd: &str) -> Result<String, String> {
    let shapes = syn::parse_file(shapes).map_err(|e| e.to_string())?;
    let adapters = syn::parse_file(adapters).map_err(|e| e.to_string())?;
    let simd = syn::parse_file(simd).map_err(|e| e.to_string())?;
    let configured: syn::Attribute = parse_quote!(#[cfg(feature = "authoritative-d4")]);
    let candidates: Vec<_> = methods(&shapes, "compare_canonical_shapes")
        .into_iter()
        .filter(|m| m.attrs.contains(&configured))
        .collect();
    let [compare] = candidates.as_slice() else {
        return Err("missing or ambiguous authoritative comparator".into());
    };
    let expected_sig: syn::Signature = parse_quote!(fn compare_canonical_shapes(&self, mut left: CanonicalNodeRef, mut right: CanonicalNodeRef) -> std::cmp::Ordering);
    if !signature(&compare.sig, expected_sig) || compare.attrs != [configured.clone()] {
        return Err("comparator signature or feature guard changed".into());
    }
    let expected_body: syn::Block = parse_quote!({
        while left != right {
            let a = self.canonical_caches.shapes[left.index()].key;
            let b = self.canonical_caches.shapes[right.index()].key;
            let level_order = a.level.cmp(&b.level);
            if level_order != std::cmp::Ordering::Equal {
                return level_order;
            }
            if a.level == 0 {
                return a.children[0].raw().cmp(&b.children[0].raw());
            }
            let left_frame = left.frame();
            let right_frame = right.frame();
            let left_slots = left_frame.quadrant_perm();
            let right_slots = right_frame.quadrant_perm();
            let Some((next_left, next_right)) = (0..4)
                .map(|slot| {
                    (
                        self.apply_shape_frame(a.children[left_slots[slot]], left_frame),
                        self.apply_shape_frame(b.children[right_slots[slot]], right_frame),
                    )
                })
                .find(|(x, y)| x != y)
            else {
                return std::cmp::Ordering::Equal;
            };
            left = next_left;
            right = next_right;
        }
        std::cmp::Ordering::Equal
    });
    if compare.block != expected_body {
        return Err("authoritative comparison dataflow changed".into());
    }
    let parts: syn::Block = parse_quote!({
        let level_ordering = left_level.cmp(&right_level);
        if level_ordering != std::cmp::Ordering::Equal {
            return level_ordering;
        }
        if left_level == 0 {
            return left_children[0].raw().cmp(&right_children[0].raw());
        }
        for index in 0..4 {
            let ordering =
                self.compare_canonical_shapes(left_children[index], right_children[index]);
            if ordering != std::cmp::Ordering::Equal {
                return ordering;
            }
        }
        std::cmp::Ordering::Equal
    });
    let parts_method = unique(&shapes, "compare_canonical_parent_parts")?;
    let parts_sig: syn::Signature = parse_quote!(fn compare_canonical_parent_parts(&self, left_level: u32, left_children: [CanonicalNodeRef; 4], right_level: u32, right_children: [CanonicalNodeRef; 4]) -> std::cmp::Ordering);
    if parts_method.block != parts
        || !signature(&parts_method.sig, parts_sig)
        || !parts_method.attrs.is_empty()
    {
        return Err("parent ordering changed".into());
    }
    let keys: syn::Block = parse_quote!({
        self.compare_canonical_parent_parts(left.level, left.children, right.level, right.children)
    });
    let keys_method = unique(&shapes, "compare_canonical_keys")?;
    let keys_sig: syn::Signature = parse_quote!(fn compare_canonical_keys(&self, left: CanonicalStructKey, right: CanonicalStructKey) -> std::cmp::Ordering);
    if keys_method.block != keys
        || !signature(&keys_method.sig, keys_sig)
        || !keys_method.attrs.is_empty()
    {
        return Err("key comparison changed".into());
    }
    let oriented: syn::Block = parse_quote!({
        let key = self.canonical_caches.shapes[shape.index()].key;
        let frame = shape.frame();
        if frame == Symmetry::Identity {
            return key.children;
        }
        frame
            .quadrant_perm()
            .map(|index| self.apply_shape_frame(key.children[index], frame))
    });
    let child_method = unique(&adapters, "oriented_shape_children")?;
    let child_sig: syn::Signature = parse_quote!(fn oriented_shape_children(&self, shape: CanonicalNodeRef) -> [CanonicalNodeRef; 4]);
    if child_method.block != oriented
        || child_method.attrs != [configured]
        || !signature(&child_method.sig, child_sig)
    {
        return Err("physical child transport changed".into());
    }
    let key_method = unique(&adapters, "oriented_shape_key")?;
    let key_body: syn::Block = parse_quote!({
        let key = self.canonical_caches.shapes[shape.index()].key;
        #[cfg(not(feature = "authoritative-d4"))]
        {
            key
        }
        #[cfg(feature = "authoritative-d4")]
        {
            if key.level == 0 || shape.frame() == Symmetry::Identity {
                return key;
            }
            self.canonical_parent_key(key.level, self.oriented_shape_children(shape))
        }
    });
    let key_sig: syn::Signature =
        parse_quote!(fn oriented_shape_key(&self, shape: CanonicalNodeRef) -> CanonicalStructKey);
    if key_method.block != key_body
        || !signature(&key_method.sig, key_sig)
        || key_method
            .attrs
            .iter()
            .any(|attr| !attr.path().is_ident("doc"))
    {
        return Err("oriented key child binding changed".into());
    }
    let constructor = unique(&shapes, "canonical_parent_key")?;
    let constructor_sig: syn::Signature = parse_quote!(fn canonical_parent_key(&self, level: u32, children: [CanonicalNodeRef; 4]) -> CanonicalStructKey);
    let constructor_body: syn::Block = parse_quote!({
        #[cfg(feature = "authoritative-d4")]
        let fingerprint = {
            debug_assert!(
                children
                    .iter()
                    .all(|child| child.index() < self.canonical_caches.shapes.len())
            );
            crate::hashing::labelled_node_fingerprint(level, children.map(u64::from))
        };
        #[cfg(not(feature = "authoritative-d4"))]
        let fingerprint = crate::hashlife::structural_node_fingerprint(
            level,
            children.map(|child| self.canonical_caches.shapes[child.index()].key.fingerprint),
        );
        CanonicalStructKey {
            level,
            children,
            fingerprint,
        }
    });
    if !signature(&constructor.sig, constructor_sig)
        || !constructor.attrs.is_empty()
        || constructor.block != constructor_body
    {
        return Err("canonical key field projection changed".into());
    }
    let sorted = unique(&simd, "resolve_join_intents_staged")?;
    let mut loops = SortLoops::default();
    loops.visit_block(&sorted.block);
    let [the_loop] = loops.0.as_slice() else {
        return Err("missing or ambiguous join sort".into());
    };
    let expected_sort: syn::Block = parse_quote!({
        let slot = unique_slots[index];
        let slot_key = packed_keys[slot];
        let slot_children = slot_key
            .children
            .map(|child| self.node_columns.identity_ref(child));
        let mut insertion = index;
        while insertion != 0 {
            let previous_slot = unique_slots[insertion - 1];
            let previous_key = packed_keys[previous_slot];
            let previous_children = previous_key
                .children
                .map(|child| self.node_columns.identity_ref(child));
            if self.compare_canonical_parent_parts(
                previous_key.level,
                previous_children,
                slot_key.level,
                slot_children,
            ) != std::cmp::Ordering::Greater
            {
                break;
            }
            unique_slots[insertion] = previous_slot;
            insertion -= 1;
        }
        unique_slots[insertion] = slot;
    });
    if the_loop.body != expected_sort
        || *the_loop.pat != parse_quote!(index)
        || !the_loop.attrs.is_empty()
        || the_loop.label.is_some()
    {
        return Err("join sort comparison changed".into());
    }
    Ok(r#"
definition rust_compare_eager_pair :: "(nat \<Rightarrow> 'a) \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow> ('a \<times> 'a) option" where
  "rust_compare_eager_pair left right = List.find (\<lambda>(x,y). x \<noteq> y) (zip (map left [0,1,2,3]) (map right [0,1,2,3]))"
definition rust_compare_lazy_pair :: "(nat \<Rightarrow> 'a) \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow> ('a \<times> 'a) option" where
  "rust_compare_lazy_pair left right = map_option (\<lambda>i. (left i,right i)) (List.find (\<lambda>i. left i \<noteq> right i) [0,1,2,3])"
definition rust_compare_key_fields :: "nat \<Rightarrow> 'a list \<Rightarrow> nat \<Rightarrow> (nat \<times> 'a list)" where
  "rust_compare_key_fields level children fingerprint = (level,children)"
definition rust_compare_oriented_children :: "('a \<Rightarrow> 'a) \<Rightarrow> nat list \<Rightarrow> 'a list \<Rightarrow> 'a list" where
  "rust_compare_oriented_children frame perm children = map (\<lambda>i. frame (children ! (perm ! i))) [0,1,2,3]"
"#.to_owned())
}
