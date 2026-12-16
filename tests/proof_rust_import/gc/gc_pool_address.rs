//! Source-checked and typed extraction of the loader pool's word address.
//! The model covers indexing of an already valid `[LoanTile]`; allocator,
//! borrowing, lifecycle and packed child lanes are separate obligations.
use super::gc_reserved::method_item_with_attrs;
use syn::{BinOp, Expr, Stmt, parse_quote};

fn lower_index(root: &Expr) -> Result<String, String> {
    super::lower_expression::<String>(
        root,
        |e| {
            Ok(match e {
                Expr::Paren(x) if x.attrs.is_empty() => vec![&x.expr],
                Expr::Unary(x) if x.attrs.is_empty() && matches!(x.op, syn::UnOp::Deref(_)) => {
                    vec![&x.expr]
                }
                Expr::Binary(x) if x.attrs.is_empty() => vec![&x.left, &x.right],
                Expr::Path(_) | Expr::Lit(_) => Vec::new(),
                _ => return Err("unsupported pooled index expression".into()),
            })
        },
        |e, children| match e {
            Expr::Paren(_) | Expr::Unary(_) => Ok(children[0].clone()),
            Expr::Path(x) if x.attrs.is_empty() && x.qself.is_none() => {
                for name in [
                    "word",
                    "words",
                    "offset",
                    "row",
                    "index",
                    "HEADER_BLOCKS",
                    "TILES_PER_BLOCK",
                    "NODE_SEGMENT_LEN",
                ] {
                    if x.path.is_ident(name) {
                        return Ok(match name {
                            "HEADER_BLOCKS" => "header_blocks",
                            "TILES_PER_BLOCK" => "tiles_per_block",
                            "NODE_SEGMENT_LEN" => "4096",
                            _ => name,
                        }
                        .into());
                    }
                }
                Err("unsupported pool index variable".into())
            }
            Expr::Lit(x) if x.attrs.is_empty() => match &x.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    let value: u64 = n.base10_parse().map_err(|_| "index literal overflow")?;
                    Ok(value.to_string())
                }
                _ => Err("unsupported pooled index literal".into()),
            },
            Expr::Binary(x) => {
                let op = match x.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Div(_) => "div",
                    BinOp::Rem(_) => "mod",
                    _ => return Err("unsupported pooled index operator".into()),
                };
                Ok(format!("({} {op} {})", children[0], children[1]))
            }
            _ => Err("unsupported pooled index term".into()),
        },
    )
}

pub(super) fn verify_population(file: &syn::File) -> Result<(String, String), String> {
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let pop_read = method_item_with_attrs(file, "NodeColumns", "population_word", &attrs)?;
    let pop_write = method_item_with_attrs(file, "NodeColumns", "set_population_word", &attrs)?;
    let expected_read: syn::Block = parse_quote!({
        let (segment, row) = self.location(index);
        let column = if high {
            &segment.population_his
        } else {
            &segment.population_los
        };
        match column {
            PopulationColumn::Owned(values) => values[row],
            PopulationColumn::Pooled(offset) => Self::pool_word(&self.loader_pool, offset + row),
        }
    });
    let expected_write: syn::Block = parse_quote!({
        let row = index & NODE_SEGMENT_MASK;
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let column = if high {
            &mut segment.population_his
        } else {
            &mut segment.population_los
        };
        match column {
            PopulationColumn::Owned(values) => values[row] = value,
            PopulationColumn::Pooled(offset) => {
                Self::set_pool_word(&mut self.loader_pool, *offset + row, value)
            }
        }
    });
    let read_sig: syn::Signature =
        parse_quote!(fn population_word(&self, index: usize, high: bool) -> u64);
    let write_sig: syn::Signature =
        parse_quote!(fn set_population_word(&mut self, index: usize, high: bool, value: u64));
    let split_write_sig: syn::Signature =
        parse_quote!(fn set_population_word(&mut self, index: usize, high: bool, value: u64,));
    if pop_read.sig != read_sig
        || (pop_write.sig != write_sig && pop_write.sig != split_write_sig)
        || pop_read.block != expected_read
        || pop_write.block != expected_write
    {
        return Err("pooled population accessor changed".into());
    }
    let Some(Stmt::Expr(Expr::Match(read_match), None)) = pop_read.block.stmts.last() else {
        return Err("pooled population read match".into());
    };
    let Some(read_arm) = read_match.arms.last() else {
        return Err("pooled population read arm".into());
    };
    let Expr::Call(read_call) = read_arm.body.as_ref() else {
        return Err("pooled population read call".into());
    };
    let read_address = lower_index(
        read_call
            .args
            .iter()
            .nth(1)
            .ok_or("pooled population read address")?,
    )?;
    let Some(Stmt::Expr(Expr::Match(write_match), None)) = pop_write.block.stmts.last() else {
        return Err("pooled population write match".into());
    };
    let Some(write_arm) = write_match.arms.last() else {
        return Err("pooled population write arm".into());
    };
    let Expr::Block(write_block) = write_arm.body.as_ref() else {
        return Err("pooled population write block".into());
    };
    let [Stmt::Expr(Expr::Call(write_call), None)] = write_block.block.stmts.as_slice() else {
        return Err("pooled population write call".into());
    };
    let write_address = lower_index(
        write_call
            .args
            .iter()
            .nth(1)
            .ok_or("pooled population write address")?,
    )?;
    Ok((read_address, write_address))
}

pub(super) fn verify_pool_access(file: &syn::File) -> Result<(&[Stmt], &[Stmt]), String> {
    verify_pool_access_for(file, false)
}

pub(super) fn verify_block_pool_access<'a>(
    file: &'a syn::File,
    block: &str,
) -> Result<(&'a [Stmt], &'a [Stmt]), String> {
    verify_block_index(block)?;
    verify_pool_access_for(file, true)
}

fn verify_pool_access_for(file: &syn::File, block: bool) -> Result<(&[Stmt], &[Stmt]), String> {
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let tile_struct: syn::ItemStruct = parse_quote!(
        #[cfg(feature = "pooled-loader-scratch")]
        #[derive(Clone, Copy, Debug)]
        pub(in crate::hashlife) struct LoanTile {
            pub(in crate::hashlife) key_words: [u64; 2],
            pub(in crate::hashlife) payload: u64,
        }
    );
    if file
        .items
        .iter()
        .filter(|item| matches!(item, syn::Item::Struct(value) if *value == tile_struct))
        .count()
        != 1
    {
        return Err("pooled tile layout changed".into());
    }
    let read_fn = method_item_with_attrs(file, "NodeColumns", "pool_word", &attrs)?;
    let write_fn = method_item_with_attrs(file, "NodeColumns", "set_pool_word", &attrs)?;
    let read_sig: syn::Signature = if block {
        parse_quote!(fn pool_word(pool: &block_pool::BlockPool, word: usize) -> u64)
    } else {
        parse_quote!(fn pool_word(pool: &[LoanTile], word: usize) -> u64)
    };
    let write_sig: syn::Signature = if block {
        parse_quote!(fn set_pool_word(pool: &mut block_pool::BlockPool, word: usize, value: u64))
    } else {
        parse_quote!(fn set_pool_word(pool: &mut [LoanTile], word: usize, value: u64))
    };
    let split_write_sig: syn::Signature =
        parse_quote!(fn set_pool_word(pool: &mut block_pool::BlockPool, word: usize, value: u64,));
    if read_fn.sig != read_sig
        || (write_fn.sig != write_sig && !(block && write_fn.sig == split_write_sig))
        || !super::gc_reserved_ticket::arena_internal(&read_fn.vis)
        || !super::gc_reserved_ticket::arena_internal(&write_fn.vis)
    {
        return Err("pool access signature changed".into());
    }
    let read = read_fn.block.stmts.as_slice();
    let write = write_fn.block.stmts.as_slice();
    let expected_read: syn::Block = parse_quote!({
        let tile = &pool[word / 3];
        match word % 3 {
            0 => tile.key_words[0],
            1 => tile.key_words[1],
            _ => tile.payload,
        }
    });
    let expected_write: syn::Block = parse_quote!({
        let tile = &mut pool[word / 3];
        match word % 3 {
            0 => tile.key_words[0] = value,
            1 => tile.key_words[1] = value,
            _ => tile.payload = value,
        }
    });
    if read != expected_read.stmts || write != expected_write.stmts {
        return Err("unsupported pool read/write access".into());
    }
    Ok((read, write))
}

pub(super) fn verify_segment_constants(file: &syn::File) -> Result<(), String> {
    let shift_const: syn::ItemConst = parse_quote!(
        pub(super) const NODE_SEGMENT_SHIFT: usize = 12;
    );
    let length_const: syn::ItemConst = parse_quote!(
        pub(super) const NODE_SEGMENT_LEN: usize = 1 << NODE_SEGMENT_SHIFT;
    );
    for expected in [&shift_const, &length_const] {
        if file
            .items
            .iter()
            .filter(|item| matches!(item, syn::Item::Const(value) if value.ident == expected.ident))
            .count()
            != 1
            || !file
                .items
                .iter()
                .any(|item| matches!(item, syn::Item::Const(value) if value == expected))
        {
            return Err("pooled segment constants changed".into());
        }
    }
    Ok(())
}

pub fn translate(source: &str, columns_source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let columns = syn::parse_file(columns_source).map_err(|e| e.to_string())?;
    translate_files(&file, &columns)
}

pub(super) fn translate_files(file: &syn::File, columns: &syn::File) -> Result<String, String> {
    translate_files_for(file, columns, false)
}

/// Split-block projection. Indexing and the reserved tail are checked against
/// the actual block and arena implementations before the projection is emitted.
pub fn translate_block(
    source: &str,
    columns_source: &str,
    block_source: &str,
) -> Result<String, String> {
    verify_block_index(block_source)?;
    translate_segment_limit(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let columns = syn::parse_file(columns_source).map_err(|e| e.to_string())?;
    translate_files_for(&file, &columns, true)
}

fn translate_files_for(
    file: &syn::File,
    columns: &syn::File,
    block: bool,
) -> Result<String, String> {
    verify_segment_constants(file)?;
    let (read, _) = verify_pool_access_for(file, block)?;
    let [Stmt::Local(local), Stmt::Expr(Expr::Match(arms), None)] = read else {
        return Err("pool reader shape".into());
    };
    let Some(init) = &local.init else {
        return Err("pool reader binding".into());
    };
    let Expr::Reference(reference) = init.expr.as_ref() else {
        return Err("pool reader reference".into());
    };
    let Expr::Index(index) = reference.expr.as_ref() else {
        return Err("pool reader index".into());
    };
    let tile = lower_index(&index.index)?;
    let lane = lower_index(&arms.expr)?;
    let current = method_item_with_attrs(columns, "PreparedNodeColumns", "pool_current", &[])?;
    let current_sig: syn::Signature =
        parse_quote!(fn pool_current(&self, columns: &NodeColumns) -> bool);
    if current.sig != current_sig || !matches!(current.vis, syn::Visibility::Inherited) {
        return Err("pooled freshness signature changed".into());
    }
    let expected_current: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        {
            columns.pool_used_words == self.old_pool_used
                && columns.pool_epoch == self.old_pool_epoch
                && columns.loader_pool.len() == self.old_pool_len
                && columns.loader_pool.capacity() == self.old_pool_capacity
                && columns.loader_pool.as_ptr() as usize == self.old_pool_address
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let _ = columns;
            true
        }
    });
    if current.block != expected_current {
        return Err("pooled owner freshness changed".into());
    }
    let can_publish = method_item_with_attrs(columns, "PreparedNodeColumns", "can_publish", &[])?;
    let publish_sig: syn::Signature =
        parse_quote!(fn can_publish(&self, columns: &NodeColumns) -> bool);
    let published_vis: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    if can_publish.sig != publish_sig || can_publish.vis != published_vis {
        return Err("pooled publication guard signature changed".into());
    }
    let publish_guard: Expr = parse_quote!(
        ((self.direct_append && self.pending.is_some() && self.segments.is_empty())
            || (!self.direct_append
                && self.segments.len() == self.missing
                && self.pending.is_none()))
            && self.builder.is_none()
            && self.provisioned_builders.is_empty()
            && columns.len == self.old_len
            && columns.segments.len() == self.old_count
            && columns.segments.capacity() == self.old_capacity
            && columns.slot_revision == self.old_revision
            && self.pool_current(columns)
    );
    if can_publish.block.stmts != [Stmt::Expr(publish_guard, None)] {
        return Err("pooled publication freshness guard changed".into());
    }
    let begin = method_item_with_attrs(columns, "PreparedNodeColumns", "begin_with_slack", &[])?;
    let begin_sig: syn::Signature = parse_quote!(fn begin_with_slack(columns: &NodeColumns, additional: usize, receipt: &mut NodeAllocationReceipt, allow_slack: bool,) -> Result<Option<Self>, ()>);
    if begin.sig != begin_sig || begin.vis != published_vis {
        return Err("pooled preparation signature changed".into());
    }
    let claim: Stmt = if block {
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            let pool_offset = if missing == 1
                && columns.pool_used_words.checked_add(23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                    .is_some_and(|end| { columns.pool_segment_limit_words().is_some_and(|limit| end <= limit) })
            { Some(columns.pool_used_words) } else { None };
        )
    } else {
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            let pool_offset = if missing == 1
                && columns.pool_used_words.checked_add(23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                    .is_some_and(|end| end <= columns.loader_pool.len().saturating_mul(3))
            { Some(columns.pool_used_words) } else { None };
        )
    };
    if begin
        .block
        .stmts
        .iter()
        .filter(|stmt| **stmt == claim)
        .count()
        != 1
    {
        return Err("pooled claim guard changed".into());
    }
    let publish = method_item_with_attrs(columns, "PreparedNodeColumns", "publish_ready", &[])?;
    let ready_sig: syn::Signature =
        parse_quote!(fn publish_ready(&mut self, columns: &mut NodeColumns));
    if publish.sig != ready_sig || publish.vis != published_vis {
        return Err("pooled publication signature changed".into());
    }
    let commit_claim: Stmt = parse_quote!(
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pool_offset.is_some() {
            columns.pool_used_words += 23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64;
            columns.pooled_segments += 1;
        }
    );
    if publish.block.stmts.first() != Some(&commit_claim) {
        return Err("pooled claim publication changed".into());
    }
    let commit = method_item_with_attrs(columns, "PreparedNodeColumns", "commit", &[])?;
    let commit_sig: syn::Signature = parse_quote!(fn commit(&mut self, columns: &mut NodeColumns, budget: &mut usize,) -> Result<bool, ()>);
    if commit.sig != commit_sig || commit.vis != published_vis {
        return Err("pooled commit signature changed".into());
    }
    let expected_commit: syn::Block = parse_quote!({
        if !self.can_publish(columns) {
            return Err(());
        }
        let cost = self
            .old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1);
        if *budget < cost {
            return Ok(false);
        }
        *budget -= cost;
        self.publish_ready(columns);
        Ok(true)
    });
    if commit.block != expected_commit {
        return Err("pooled commit protocol changed".into());
    }
    let poll = method_item_with_attrs(columns, "PreparedNodeColumns", "poll", &[])?;
    let poll_sig: syn::Signature = parse_quote!(fn poll(&mut self, columns: &mut NodeColumns, budget: &mut usize, receipt: &mut NodeAllocationReceipt,) -> Result<bool, ()>);
    if poll.sig != poll_sig || poll.vis != published_vis {
        return Err("pooled poll signature changed".into());
    }
    let stale: Stmt = parse_quote!(if columns.len != self.old_len
        || columns.segments.len() != self.old_count
        || columns.segments.capacity() != self.old_capacity
        || columns.slot_revision != self.old_revision
        || !self.pool_current(columns)
    {
        return Err(());
    });
    if poll.block.stmts.first() != Some(&stale) {
        return Err("pooled poll stale-owner guard changed".into());
    }
    let (read_address, write_address) = verify_population(file)?;
    let claim_bound = if block {
        "tile_count * 3 \\<le> max_usize \\<and> used + 23616 \\<le> tile_count * 3 - (tile_count * 3) div 8"
    } else {
        "used + 23616 \\<le> min max_usize (tile_count * 3)"
    };
    Ok(format!(
        r#"definition rust_gc_pool_tile_index :: "nat \<Rightarrow> nat" where
  "rust_gc_pool_tile_index word = {tile}"
definition rust_gc_pool_tile_lane :: "nat \<Rightarrow> nat" where
  "rust_gc_pool_tile_lane word = {lane}"
definition rust_gc_pool_fresh :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_gc_pool_fresh saved_used saved_epoch saved_len saved_capacity saved_address
    used epoch len capacity address \<longleftrightarrow>
      used = saved_used \<and> epoch = saved_epoch \<and> len = saved_len \<and>
      capacity = saved_capacity \<and> address = saved_address"
definition rust_gc_pool_claim :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_gc_pool_claim max_usize missing used tile_count =
    (if missing = 1 \<and> used + 23616 \<le> max_usize \<and>
       {claim_bound}
     then Some used else None)"
definition rust_gc_pool_read :: "64 word list list \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_gc_pool_read pool word = (pool ! rust_gc_pool_tile_index word) ! rust_gc_pool_tile_lane word"
definition rust_gc_pool_write :: "64 word list list \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word list list" where
  "rust_gc_pool_write pool word value = pool[rust_gc_pool_tile_index word :=
     (pool ! rust_gc_pool_tile_index word)[rust_gc_pool_tile_lane word := value]]"
definition rust_gc_population_read :: "64 word list list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_gc_population_read pool offset row = rust_gc_pool_read pool {read_address}"
definition rust_gc_population_write :: "64 word list list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word list list" where
  "rust_gc_population_write pool offset row value = rust_gc_pool_write pool {write_address} value"
"#
    ))
}

/// Checks the actual logical tile index path. The caller must separately prove
/// that admitted tile indices reference initialized tile blocks and that the
/// header/claim lifecycle remains valid; this check does not establish either.
pub fn verify_block_index(source: &str) -> Result<String, String> {
    let source = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected_tiles: syn::ItemConst = parse_quote! {
        const TILES_PER_BLOCK: usize = OWNER_BYTES.div_ceil(std::mem::size_of::<LoanTile>());
    };
    let expected_header: syn::ItemConst = parse_quote! {
        const HEADER_BLOCKS: usize = if cfg!(feature = "future-memory-audit") { 2 } else { 1 };
    };
    for expected in [&expected_tiles, &expected_header] {
        let matches: Vec<_> = source
            .items
            .iter()
            .filter_map(|item| match item {
                syn::Item::Const(item) if item.ident == expected.ident => Some(item),
                _ => None,
            })
            .collect();
        if matches.as_slice() != [expected] {
            return Err(format!("changed {}", expected.ident));
        }
    }
    let expected_read: syn::ItemImpl = parse_quote! {
        impl Index<usize> for BlockPool {
            type Output = LoanTile;
            fn index(&self, index: usize) -> &Self::Output {
                assert!(index < self.tile_len);
                if self.legacy_mode { return &self.legacy[index]; }
                match &self.blocks[HEADER_BLOCKS + index / TILES_PER_BLOCK] {
                    Block::Tiles(tiles) => &tiles[index % TILES_PER_BLOCK],
                    Block::Join(_) => crate::invariant_failure!("join block excluded from tile indexing"),
                    #[cfg(feature = "future-memory-audit")]
                    Block::Relocation(_) => { crate::invariant_failure!("relocation block excluded from tile indexing") }
                }
            }
        }
    };
    let expected_write: syn::ItemImpl = parse_quote! {
        impl IndexMut<usize> for BlockPool {
            fn index_mut(&mut self, index: usize) -> &mut Self::Output {
                assert!(index < self.tile_len);
                if self.legacy_mode { return &mut self.legacy[index]; }
                match &mut self.blocks[HEADER_BLOCKS + index / TILES_PER_BLOCK] {
                    Block::Tiles(tiles) => &mut tiles[index % TILES_PER_BLOCK],
                    Block::Join(_) => crate::invariant_failure!("join block excluded from tile indexing"),
                    #[cfg(feature = "future-memory-audit")]
                    Block::Relocation(_) => { crate::invariant_failure!("relocation block excluded from tile indexing") }
                }
            }
        }
    };
    for (name, expected) in [
        ("Index", expected_read.clone()),
        ("IndexMut", expected_write),
    ] {
        let matching: Vec<_> = source.items.iter().filter_map(|item| match item {
            syn::Item::Impl(item) if item.trait_.as_ref().is_some_and(|(path, _)| path.segments.last().is_some_and(|segment| segment.ident == name))
                && matches!(&*item.self_ty, syn::Type::Path(ty) if ty.path.is_ident("BlockPool")) => Some(item),
            _ => None,
        }).collect();
        if matching.as_slice() != [&expected] {
            return Err(format!("unsupported BlockPool {name} implementation"));
        }
    }
    let mut reads = source.items.iter().filter_map(|item| match item {
        syn::Item::Impl(item) if item == &expected_read => Some(item),
        _ => None,
    });
    let read = reads.next().ok_or("missing checked block index")?;
    let syn::ImplItem::Fn(read) = &read.items[1] else {
        return Err("block index method".into());
    };
    let Some(Stmt::Expr(Expr::Match(matched), _)) = read.block.stmts.last() else {
        return Err("block index match".into());
    };
    let Expr::Reference(reference) = matched.expr.as_ref() else {
        return Err("block index reference".into());
    };
    let Expr::Index(index) = reference.expr.as_ref() else {
        return Err("block index operation".into());
    };
    let block = lower_index(&index.index)?;
    let Some(arm) = matched.arms.first() else {
        return Err("block tile arm".into());
    };
    let Expr::Reference(reference) = arm.body.as_ref() else {
        return Err("tile reference".into());
    };
    let Expr::Index(index) = reference.expr.as_ref() else {
        return Err("tile index operation".into());
    };
    let lane = lower_index(&index.index)?;
    Ok(format!(
        r#"definition rust_gc_block_index :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_gc_block_index header_blocks tiles_per_block index = {block}"
definition rust_gc_block_lane :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_gc_block_lane tiles_per_block index = {lane}"
"#
    ))
}

/// Check the segment/shape-tail boundary; allocation and owner lifecycle are separate.
pub fn translate_segment_limit(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let method = method_item_with_attrs(&file, "NodeColumns", "pool_segment_limit_words", &attrs)?;
    let signature: syn::Signature =
        parse_quote!(fn pool_segment_limit_words(&self) -> Option<usize>);
    let expected: syn::Block = parse_quote!({
        let words = self.loader_pool.len().checked_mul(3)?;
        words.checked_sub(words / 8)
    });
    if method.sig != signature
        || !super::gc_reserved_ticket::arena_internal(&method.vis)
        || method.block != expected
    {
        return Err("changed checked segment limit".into());
    }
    let [
        Stmt::Local(binding),
        Stmt::Expr(Expr::MethodCall(subtract), None),
    ] = method.block.stmts.as_slice()
    else {
        return Err("segment limit structure".into());
    };
    let Some(init) = &binding.init else {
        return Err("segment word count".into());
    };
    let Expr::Try(checked) = init.expr.as_ref() else {
        return Err("segment checked product".into());
    };
    let Expr::MethodCall(product) = checked.expr.as_ref() else {
        return Err("segment product".into());
    };
    let factor = product.args.first().ok_or("segment word factor")?;
    let divisor = subtract.args.first().ok_or("segment tail divisor")?;
    let factor = lower_index(factor)?;
    let tail = lower_index(divisor)?;
    Ok(format!(
        r#"definition rust_gc_segment_limit :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_gc_segment_limit max_usize tile_count = (let words = tile_count * {factor} in if words \<le> max_usize then Some (words - {tail}) else None)"
"#
    ))
}

/// Source-bound segment allocation eligibility. Proves neither ownership nor publication.
pub fn translate_segment_claim(arena: &str, columns: &str) -> Result<String, String> {
    let mut output = translate_segment_limit(arena)?;
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    verify_segment_constants(&arena)?;
    let columns = syn::parse_file(columns).map_err(|e| e.to_string())?;
    let begin = method_item_with_attrs(&columns, "PreparedNodeColumns", "begin_with_slack", &[])?;
    let signature: syn::Signature = parse_quote!(fn begin_with_slack(columns: &NodeColumns, additional: usize, receipt: &mut NodeAllocationReceipt, allow_slack: bool,) -> Result<Option<Self>, ()>);
    if begin.sig != signature || begin.vis != parse_quote!(pub(in crate::hashlife)) {
        return Err("changed segment claim owner".into());
    }
    let expected: Stmt = parse_quote! {
        #[cfg(feature = "pooled-loader-scratch")]
        let pool_offset = if missing == 1
            && columns.pool_used_words.checked_add(23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
                .is_some_and(|end| { columns.pool_segment_limit_words().is_some_and(|limit| end <= limit) }) {
            Some(columns.pool_used_words)
        } else { None };
    };
    let matching: Vec<_> = begin
        .block
        .stmts
        .iter()
        .filter(|stmt| **stmt == expected)
        .collect();
    let [Stmt::Local(binding)] = matching.as_slice() else {
        return Err("changed segment claim guard".into());
    };
    let Some(init) = &binding.init else {
        return Err("segment claim initialization".into());
    };
    let Expr::If(branch) = init.expr.as_ref() else {
        return Err("segment claim branch".into());
    };
    let Expr::Binary(and) = branch.cond.as_ref() else {
        return Err("segment claim condition".into());
    };
    let Expr::MethodCall(guard) = and.right.as_ref() else {
        return Err("segment claim bound".into());
    };
    let Expr::MethodCall(add) = guard.receiver.as_ref() else {
        return Err("segment claim checked addition".into());
    };
    let claim = lower_index(add.args.first().ok_or("segment claim length")?)?;
    use std::fmt::Write as _;
    write!(&mut output, r#"definition rust_gc_bounded_segment_claim :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_gc_bounded_segment_claim max_usize missing used tiles = (case rust_gc_segment_limit max_usize tiles of None \<Rightarrow> None | Some limit \<Rightarrow> if missing = 1 \<and> used + {claim} \<le> max_usize \<and> used + {claim} \<le> limit then Some used else None)"
"#).map_err(|e| e.to_string())?;
    Ok(output)
}

/// Checks the actual prepare/commit control flow. The caller still owes exclusive
/// ownership, live source identity, initialized segments, and cancellation laws.
pub fn translate_split_publication(columns_source: &str) -> Result<String, String> {
    let file = syn::parse_file(columns_source).map_err(|e| e.to_string())?;
    let current = method_item_with_attrs(&file, "PreparedNodeColumns", "pool_current", &[])?;
    let expected_current: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        {
            columns.pool_used_words == self.old_pool_used
                && columns.pool_epoch == self.old_pool_epoch
                && columns.loader_pool.len() == self.old_pool_len
                && columns.loader_pool.capacity() == self.old_pool_capacity
                && columns.loader_pool.as_ptr() as usize == self.old_pool_address
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let _ = columns;
            true
        }
    });
    if current.sig != parse_quote!(fn pool_current(&self, columns: &NodeColumns) -> bool)
        || !matches!(current.vis, syn::Visibility::Inherited)
        || current.block != expected_current
    {
        return Err("changed pooled freshness guard".into());
    }
    let publish = method_item_with_attrs(&file, "PreparedNodeColumns", "can_publish", &[])?;
    let visible: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    let expected_publish: syn::Block = parse_quote!({
        ((self.direct_append && self.pending.is_some() && self.segments.is_empty())
            || (!self.direct_append
                && self.segments.len() == self.missing
                && self.pending.is_none()))
            && self.builder.is_none()
            && self.provisioned_builders.is_empty()
            && columns.len == self.old_len
            && columns.segments.len() == self.old_count
            && columns.segments.capacity() == self.old_capacity
            && columns.slot_revision == self.old_revision
            && self.pool_current(columns)
    });
    if publish.sig != parse_quote!(fn can_publish(&self, columns: &NodeColumns) -> bool)
        || publish.vis != visible
        || publish.block != expected_publish
    {
        return Err("changed pooled publication guard".into());
    }
    let commit = method_item_with_attrs(&file, "PreparedNodeColumns", "commit", &[])?;
    let expected_commit: syn::Block = parse_quote!({
        if !self.can_publish(columns) {
            return Err(());
        }
        let cost = self
            .old_count
            .saturating_add(self.missing)
            .saturating_mul(4)
            .max(1);
        if *budget < cost {
            return Ok(false);
        }
        *budget -= cost;
        self.publish_ready(columns);
        Ok(true)
    });
    if commit.sig
        != parse_quote!(fn commit(&mut self, columns: &mut NodeColumns, budget: &mut usize,) -> Result<bool, ()>)
        || commit.vis != visible
        || commit.block != expected_commit
    {
        return Err("changed pooled commit protocol".into());
    }
    let ready = method_item_with_attrs(&file, "PreparedNodeColumns", "publish_ready", &[])?;
    let expected_ready: syn::Block = parse_quote!({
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
    if ready.sig != parse_quote!(fn publish_ready(&mut self, columns: &mut NodeColumns))
        || ready.vis != visible
        || ready.block != expected_ready
    {
        return Err("changed pooled publication body".into());
    }
    Ok(r#"definition rust_gc_split_pool_fresh :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_gc_split_pool_fresh saved_used saved_epoch saved_len saved_capacity saved_address used epoch len capacity address \<longleftrightarrow> used = saved_used \<and> epoch = saved_epoch \<and> len = saved_len \<and> capacity = saved_capacity \<and> address = saved_address"
definition rust_gc_split_publish_guard :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_gc_split_publish_guard is_direct has_pending private_empty count_matches no_builder no_provisioned len_matches dir_len_matches cap_matches revision_matches pool_fresh \<longleftrightarrow>
    ((is_direct \<and> has_pending \<and> private_empty) \<or> (\<not> is_direct \<and> count_matches \<and> \<not> has_pending)) \<and> no_builder \<and> no_provisioned \<and> len_matches \<and> dir_len_matches \<and> cap_matches \<and> revision_matches \<and> pool_fresh"
"#.into())
}
