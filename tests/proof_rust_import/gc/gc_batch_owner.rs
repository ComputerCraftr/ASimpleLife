//! Checked control projection only: helper correctness and panic freedom are assumptions.
use super::gc_reserved::method;
use syn::{Item, parse_quote};

pub fn translate(source: &str, memory: &str) -> Result<String, String> {
    let memory = syn::parse_file(memory).map_err(|e| e.to_string())?;
    let module: syn::ItemMod = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        mod batch_prepare;
    );
    if memory
        .items
        .iter()
        .filter(|item| matches!(item, Item::Mod(found) if *found == module))
        .count()
        != 1
    {
        return Err("staged batch module registration changed".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected_signatures: [syn::Signature; 2] = [
        parse_quote!(fn try_atomic_node_batch(&mut self, additional: usize, arena_additional: usize, metadata_extra: usize,) -> Option<bool>),
        parse_quote!(fn abort_atomic_node_batch(&mut self, batch: BatchPreparation)),
    ];
    for expected in expected_signatures {
        let signatures: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Impl(owner)
                    if owner.trait_.is_none() && *owner.self_ty == parse_quote!(HashLifeEngine) =>
                {
                    Some(owner)
                }
                _ => None,
            })
            .flat_map(|owner| &owner.items)
            .filter_map(|item| match item {
                syn::ImplItem::Fn(function) if function.sig.ident == expected.ident => {
                    Some(&function.sig)
                }
                _ => None,
            })
            .collect();
        if signatures.as_slice() != [&expected] {
            return Err("atomic batch method signature changed".into());
        }
    }
    let driver: syn::Block = parse_quote!({
        let mut batch =
            match self.begin_atomic_node_batch(additional, arena_additional, metadata_extra) {
                Ok(Some(batch)) => batch,
                Ok(None) => return None,
                Err(_) => return Some(false),
            };
        loop {
            let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
            match self.poll_atomic_node_batch(&mut batch, &mut budget) {
                Ok(false) => {}
                Err(_) => {
                    self.abort_atomic_node_batch(batch);
                    return Some(false);
                }
                Ok(true) => break,
            }
        }
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        if !self.validate_atomic_node_batch(&batch, &mut budget) {
            self.abort_atomic_node_batch(batch);
            return if self.poll_advance_cancellation() {
                Some(false)
            } else {
                None
            };
        }
        ReadyBatch {
            engine: self,
            batch: Some(batch),
        }
        .publish();
        Some(true)
    });
    let abort: syn::Block = parse_quote!({
        let BatchPreparation {
            indexes,
            rows,
            arena,
            receipt,
            storage_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        self.record_node_allocation_receipt(receipt);
        self.abort_compact_index_pair(indexes);
        self.release_compact_index_preparation(storage_bytes);
    });
    let staged_abort: syn::Block = parse_quote!({
        let BatchPreparation {
            indexes,
            rows,
            arena,
            receipt,
            storage_bytes,
            staged_shape,
            staged_join,
            workspace_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        if let Some(shape) = staged_shape {
            self.discard_shape_mark_cursor(shape);
        }
        drop(staged_join);
        self.release_compact_index_preparation(workspace_bytes);
        self.record_node_allocation_receipt(receipt);
        self.abort_compact_index_pair(indexes);
        self.release_compact_index_preparation(storage_bytes);
    });
    let actual_abort = method(&file, "HashLifeEngine", "abort_atomic_node_batch")?;
    if method(&file, "HashLifeEngine", "try_atomic_node_batch")? != driver.stmts
        || (actual_abort != abort.stmts && actual_abort != staged_abort.stmts)
    {
        return Err("atomic batch driver or abort changed".into());
    }
    let expected_publish: syn::ItemImpl = parse_quote! {
        impl ReadyBatch<'_> {
            fn publish(mut self) {
                let engine = &mut *self.engine;
                let mut batch = self.batch.take().or_invariant("ready batch exists");
                if let Some(rows) = &mut batch.rows { rows.publish_ready(&mut engine.canonical_caches.shapes); }
                if let Some(arena) = &mut batch.arena { arena.publish_ready(&mut engine.node_columns); }
                let BatchPreparation { indexes, rows, arena, receipt, storage_bytes, .. } = batch;
                drop(rows);
                drop(arena);
                engine.record_node_allocation_receipt(receipt);
                engine.release_compact_index_preparation(storage_bytes);
                engine.publish_compact_index_pair(indexes);
            }
        }
    };
    let expected_drop: syn::ItemImpl = parse_quote! {
        impl Drop for ReadyBatch<'_> {
            fn drop(&mut self) {
                if let Some(batch) = self.batch.take() { self.engine.abort_atomic_node_batch(batch); }
            }
        }
    };
    let staged_publish: syn::ItemImpl = parse_quote! {
        impl ReadyBatch<'_> {
            fn publish(mut self) {
                let engine = &mut *self.engine;
                let mut batch = self.batch.take().or_invariant("ready batch exists");
                if let Some(rows) = &mut batch.rows { rows.publish_ready(&mut engine.canonical_caches.shapes); }
                if let Some(arena) = &mut batch.arena { arena.publish_ready(&mut engine.node_columns); }
                let BatchPreparation { indexes, rows, arena, receipt, storage_bytes, staged_shape, staged_join, workspace_bytes, .. } = batch;
                drop(rows);
                drop(arena);
                engine.record_node_allocation_receipt(receipt);
                engine.release_compact_index_preparation(storage_bytes);
                engine.publish_compact_index_pair(indexes);
                if let Some(shape) = staged_shape { engine.publish_staged_shape_mark(shape); }
                if let Some(join) = staged_join { engine.node_columns.join_workspace = join; }
                engine.release_compact_index_preparation(workspace_bytes);
            }
        }
    };
    let staged = actual_abort == staged_abort.stmts;
    if staged {
        let validate = super::gc_reserved::method_item_with_attrs(
            &file,
            "HashLifeEngine",
            "validate_atomic_node_batch",
            &[],
        )?;
        let signature: syn::Signature = parse_quote!(fn validate_atomic_node_batch(
            &mut self, batch: &BatchPreparation, budget: &mut usize,
        ) -> bool);
        if validate.sig != signature || validate.vis != parse_quote!(pub(in crate::hashlife)) {
            return Err("staged batch validation signature changed".into());
        }
        let validation: syn::Block = parse_quote!({
            let valid = !self.poll_advance_cancellation()
                && batch.indexes_ready
                && batch.rows_ready
                && batch.arena_ready
                && self.can_publish_compact_index_pair(&batch.indexes)
                && batch
                    .staged_shape
                    .as_ref()
                    .is_none_or(|shape| self.staged_shape_mark_is_current(shape))
                && (batch.staged_join.is_none()
                    || self.node_columns.join_workspace.capacity() == 0)
                && batch
                    .rows
                    .as_ref()
                    .is_none_or(|rows| rows.can_publish(&self.canonical_caches.shapes))
                && batch
                    .arena
                    .as_ref()
                    .is_none_or(|arena| arena.can_publish(&self.node_columns));
            let cost = 16_usize
                .saturating_add(batch.rows.as_ref().map_or(0, PreparedRows::publish_cost))
                .saturating_add(
                    batch
                        .arena
                        .as_ref()
                        .map_or(0, PreparedNodeColumns::publish_cost),
                );
            if !valid || cost > *budget {
                return false;
            }
            *budget -= cost;
            true
        });
        if method(&file, "HashLifeEngine", "validate_atomic_node_batch")? != validation.stmts {
            return Err("staged batch validation changed".into());
        }
    }
    for expected in [
        if staged {
            staged_publish
        } else {
            expected_publish
        },
        expected_drop,
    ] {
        if file
            .items
            .iter()
            .filter(|item| matches!(item, Item::Impl(i) if *i == expected))
            .count()
            != 1
        {
            return Err("ready batch owner or drop changed".into());
        }
    }
    Ok(r#"definition rust_batch_disposition :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat" where
  "rust_batch_disposition present poll_failed valid =
    (if \<not> present then 0 else if poll_failed \<or> \<not> valid then 1 else 2)"
"#.into())
}
