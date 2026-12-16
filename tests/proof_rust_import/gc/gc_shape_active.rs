//! Exact source binding for the bounded active-frame shape marker.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

fn expected(name: &str) -> Result<syn::ImplItemFn, String> {
    match name {
        "stack_top" => Ok(parse_quote! {
        fn stack_top(&self, columns: &NodeColumns) -> Option<Option<ShapeFrame>> {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some((claim, capacity, _, len)) = self.pooled_words {
                    if len == 0 {
                        return Some(None);
                    }
                    let offset = capacity.checked_add((len - 1).checked_mul(2)?)?;
                    let shape = usize::try_from(columns.shape_pool_word(claim, offset)?).ok()?;
                    let next_child =
                        u8::try_from(columns.shape_pool_word(claim, offset.checked_add(1)?)?).ok()?;
                    return Some(Some(ShapeFrame { shape, next_child }));
                }
                let _ = columns;
                Some(self.stack.last().copied())
            }
                }),
        "stack_len" => Ok(parse_quote! {
        fn stack_len(&self) -> usize {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some((_, _, _, len)) = self.pooled_words {
                    return len;
                }
                self.stack.len()
            }
                }),
        "stack_pop" => Ok(parse_quote! {
        fn stack_pop(&mut self) -> Option<()> {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some((_, _, _, len)) = &mut self.pooled_words {
                    *len = len.checked_sub(1)?;
                    return Some(());
                }
                self.stack.pop().map(|_| ())
            }
                }),
        "stack_push" => Ok(parse_quote! {
        fn stack_push(&mut self, columns: &mut NodeColumns, frame: ShapeFrame) -> Option<()> {
                #[cfg(feature = "pooled-loader-scratch")]
                if let Some((claim, capacity, _, len)) = &mut self.pooled_words {
                    if *len >= SHAPE_STACK_LIMIT {
                        return None;
                    }
                    let shape = u64::try_from(frame.shape).ok()?;
                    let offset = capacity.checked_add(len.checked_mul(2)?)?;
                    columns.set_shape_pool_word(*claim, offset, shape)?;
                    columns.set_shape_pool_word(
                        *claim,
                        offset.checked_add(1)?,
                        u64::from(frame.next_child),
                    )?;
                    *len += 1;
                    return Some(());
                }
                let _ = columns;
                if self.stack.len() == SHAPE_STACK_LIMIT {
                    return None;
                }
                self.stack.push(frame);
                Some(())
            }
                }),
        "shape_mark_slice" => Ok(parse_quote! {
        fn shape_mark_slice(
                &mut self,
                cursor: &mut ShapeMarkCursor,
                budget: &mut usize,
            ) -> HashLifeShapeMarkPoll {
                if !cursor.pool_is_current(&self.node_columns) {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
                while cursor.words_len() < cursor.words_needed && *budget != 0 {
                    if cursor.push_zero(&mut self.node_columns).is_none() {
                        return HashLifeShapeMarkPoll::Unavailable;
                    }
                    *budget -= 1;
                }
                if cursor.words_len() != cursor.words_needed {
                    return HashLifeShapeMarkPoll::Pending;
                }
                // The active frame stays local while we visit siblings.
                // Only suspended parents and the poll boundary need pool writes.
                let mut active: Option<ShapeFrame> = None;
                while *budget >= SHAPE_STEP_UNITS {
                    *budget -= SHAPE_STEP_UNITS;
                    if active.is_none() {
                        let Some(top) = cursor.stack_top(&self.node_columns) else {
                            return HashLifeShapeMarkPoll::Unavailable;
                        };
                        if top.is_some() && cursor.stack_pop().is_none() {
                            return HashLifeShapeMarkPoll::Unavailable;
                        }
                        active = top;
                    }
                    let shape = if let Some(frame) = &mut active {
                        if frame.next_child == 4 {
                            active = None;
                            continue;
                        }
                        let Some(child) = self
                            .canonical_caches
                            .shapes
                            .get(frame.shape)
                            .and_then(|shape| shape.key.children.get(usize::from(frame.next_child)))
                        else {
                            return HashLifeShapeMarkPoll::Unavailable;
                        };
                        frame.next_child += 1;
                        child.index()
                    } else if cursor.seed < 2 {
                        let seed = cursor.seed;
                        cursor.seed += 1;
                        seed
                    } else if cursor.node_cursor < self.node_count() {
                        let index = cursor.node_cursor;
                        cursor.node_cursor += 1;
                        if !self.node_columns.is_marked(index) {
                            continue;
                        }
                        let Ok(node) = NodeId::try_from(index) else {
                            return HashLifeShapeMarkPoll::Unavailable;
                        };
                        self.node_columns.identity_ref(node).index()
                    } else {
                        return HashLifeShapeMarkPoll::Complete {
                            live: cursor.live,
                            total: cursor.snapshot.shape_count,
                        };
                    };
                    let Some(descend) = self.visit_shape_row(cursor, shape) else {
                        return HashLifeShapeMarkPoll::Unavailable;
                    };
                    if descend {
                        if let Some(parent) = active
                            && cursor.stack_push(&mut self.node_columns, parent).is_none()
                        {
                            return HashLifeShapeMarkPoll::Unavailable;
                        }
                        // The local frame also counts towards the depth limit.
                        if cursor.stack_len() >= SHAPE_STACK_LIMIT {
                            return HashLifeShapeMarkPoll::Unavailable;
                        }
                        active = Some(ShapeFrame {
                            shape,
                            next_child: 0,
                        });
                    }
                }
                if let Some(frame) = active
                    && cursor.stack_push(&mut self.node_columns, frame).is_none()
                {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
                HashLifeShapeMarkPoll::Pending
            }
                }),
        "visit_shape_row" => Ok(parse_quote! {
        fn visit_shape_row(&mut self, cursor: &mut ShapeMarkCursor, shape: usize) -> Option<bool> {
                let bit = 1_u64 << (shape % 64);
                let word = cursor.word(&self.node_columns, shape / 64)?;
                let meta = self.canonical_caches.shapes.get(shape)?;
                if word & bit != 0 {
                    return Some(false);
                }
                cursor.set_word(&mut self.node_columns, shape / 64, word | bit)?;
                cursor.live += 1;
                Some(meta.key.level != 0)
            }
                }),
        _ => Err("unknown active marker method".into()),
    }
}

fn verify_method(name: &str, method: &syn::ImplItemFn) -> Result<(), String> {
    if *method != expected(name)? {
        return Err(format!("active marker {name} changed"));
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    super::gc_shape_coverage::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    super::namespace::check_rust_namespace(&file, &["usize", "u8", "Option", "Some", "None"])?;
    verify_method(
        "stack_top",
        method_item_with_attrs(&file, "ShapeMarkCursor", "stack_top", &[])?,
    )?;
    verify_method(
        "stack_len",
        method_item_with_attrs(&file, "ShapeMarkCursor", "stack_len", &[])?,
    )?;
    verify_method(
        "stack_pop",
        method_item_with_attrs(&file, "ShapeMarkCursor", "stack_pop", &[])?,
    )?;
    verify_method(
        "stack_push",
        method_item_with_attrs(&file, "ShapeMarkCursor", "stack_push", &[])?,
    )?;
    verify_method(
        "shape_mark_slice",
        method_item_with_attrs(&file, "HashLifeEngine", "shape_mark_slice", &[])?,
    )?;
    verify_method(
        "visit_shape_row",
        method_item_with_attrs(&file, "HashLifeEngine", "visit_shape_row", &[])?,
    )?;
    let stack_limit: Vec<_> = file.items.iter().filter(|item| matches!(item, syn::Item::Const(c)
        if c.ident == "SHAPE_STACK_LIMIT" && *c.ty == parse_quote!(usize) && *c.expr == parse_quote!(256))).collect();
    let step: Vec<_> = file.items.iter().filter(|item| matches!(item, syn::Item::Const(c)
        if c.ident == "SHAPE_STEP_UNITS" && *c.ty == parse_quote!(usize) && *c.expr == parse_quote!(8))).collect();
    if stack_limit.len() != 1 || step.len() != 1 {
        return Err("active marker bounds changed".into());
    }
    Ok(r#"definition rust_gc_active_materialize :: "'a list \<Rightarrow> 'a option \<Rightarrow> 'a list" where
  "rust_gc_active_materialize stored active = stored @ (case active of None \<Rightarrow> [] | Some frame \<Rightarrow> [frame])"
definition rust_gc_active_load :: "'a list \<Rightarrow> ('a list \<times> 'a option)" where
  "rust_gc_active_load stored = (if stored = [] then ([], None) else (butlast stored, Some (last stored)))"
definition rust_gc_active_can_descend :: "nat \<Rightarrow> bool" where
  "rust_gc_active_can_descend stored = (stored < 256)"
definition rust_gc_active_descend :: "'a list \<Rightarrow> 'a option \<Rightarrow> 'a \<Rightarrow> ('a list \<times> 'a option) option" where
  "rust_gc_active_descend parents active child = (let saved = rust_gc_active_materialize parents active in if rust_gc_active_can_descend (length saved) then Some (saved, Some child) else None)"
"#.to_owned())
}
