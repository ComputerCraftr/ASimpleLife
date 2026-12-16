//! Narrow source-derived lowering of the mark-word clearing loop.
//!
//! The generated step includes the exact zero-write address and cursor/budget
//! updates. Full array refinement and publication are separate obligations.
use syn::{Expr, ImplItem, Item, Lit, Stmt};

fn literal(expr: &Expr) -> Result<u64, String> {
    let Expr::Lit(expr) = expr else {
        return Err("expected integer literal".into());
    };
    let Lit::Int(value) = &expr.lit else {
        return Err("expected integer literal".into());
    };
    if !expr.attrs.is_empty() || !value.suffix().is_empty() {
        return Err("configured integer".into());
    }
    value.base10_parse::<u64>().map_err(|e| e.to_string())
}

fn constant<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ItemConst, String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Const(item) if item.ident == name => Some(item),
        _ => None,
    });
    let value = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some()
        || !value.attrs.is_empty()
        || !super::d4_composition::named_type(&value.ty, "usize")
    {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(value)
}

fn local<'a>(stmt: &'a Stmt, name: &str) -> Result<&'a Expr, String> {
    let Stmt::Local(local) = stmt else {
        return Err(format!("missing local {name}"));
    };
    if !local.attrs.is_empty()
        || !matches!(&local.pat, syn::Pat::Ident(id) if id.ident == name && id.attrs.is_empty() && id.by_ref.is_none() && id.mutability.is_none() && id.subpat.is_none())
    {
        return Err(format!("unexpected local {name}"));
    }
    let init = local
        .init
        .as_ref()
        .ok_or_else(|| format!("missing initializer {name}"))?;
    if init.diverge.is_some() {
        return Err("unsupported let-else".into());
    }
    Ok(&init.expr)
}

fn statement(stmt: &Stmt) -> Result<&Expr, String> {
    let Stmt::Expr(expr, _) = stmt else {
        return Err("unsupported statement".into());
    };
    Ok(expr)
}

fn require_expr(expr: &Expr, expected: &str) -> Result<(), String> {
    let parsed: Expr = syn::parse_str(expected).map_err(|e| format!("internal pattern: {e}"))?;
    if *expr != parsed {
        return Err("unsupported mark expression".into());
    }
    Ok(())
}

/// Derive one Rust loop step and its imported slice budget from parsed source.
pub fn render_gc_mark(arena: &str, gc: &str) -> Result<String, String> {
    render_gc_mark_for(arena, gc, None)
}

pub fn render_gc_mark_block(arena: &str, gc: &str, block: &str) -> Result<String, String> {
    render_gc_mark_for(arena, gc, Some(block))
}

fn render_gc_mark_for(arena: &str, gc: &str, block: Option<&str>) -> Result<String, String> {
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    let gc = syn::parse_file(gc).map_err(|e| e.to_string())?;
    if let Some(block_source) = block {
        super::gc_pool_address::verify_segment_constants(&arena)?;
        super::gc_pool_address::verify_block_pool_access(&arena, block_source)?;
        let write = super::gc_reserved::method_item_with_attrs(
            &arena,
            "NodeColumns",
            "set_mark_word",
            &[],
        )?;
        let expected: syn::Block = syn::parse_quote!({
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                self.segments[segment].mark_words[word] = value;
            }
            #[cfg(feature = "pooled-loader-scratch")]
            {
                match &mut self.segments[segment].mark_words {
                    PopulationColumn::Owned(values) => values[word] = value,
                    PopulationColumn::Pooled(offset) => {
                        Self::set_pool_word(&mut self.loader_pool, *offset + word, value)
                    }
                }
            }
        });
        if write.sig
            != syn::parse_quote!(fn set_mark_word(&mut self, segment: usize, word: usize, value: u64))
            || !matches!(write.vis, syn::Visibility::Inherited)
            || write.block != expected
        {
            return Err("unsupported owned or split-pool mark write".into());
        }
    }
    let slice = literal(&constant(&gc, "GC_SLICE_UNITS")?.expr)?;
    let shift = literal(&constant(&arena, "NODE_SEGMENT_SHIFT")?.expr)?;
    if shift >= 63 {
        return Err("segment shift exceeds machine bounds".into());
    }
    let Expr::Binary(len) = constant(&arena, "NODE_SEGMENT_LEN")?.expr.as_ref() else {
        return Err("invalid segment length".into());
    };
    if !matches!(len.op, syn::BinOp::Shl(_))
        || literal(&len.left)? != 1
        || !super::syntax_path::expression_path(&len.right, &["NODE_SEGMENT_SHIFT"])
    {
        return Err("invalid segment length expression".into());
    }
    let mut methods = arena
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(item)
                if item.trait_.is_none()
                    && super::d4_composition::named_type(&item.self_ty, "NodeColumns") =>
            {
                Some(item)
            }
            _ => None,
        })
        .flat_map(|item| item.items.iter())
        .filter_map(|item| match item {
            ImplItem::Fn(method) if method.sig.ident == "clear_marks_slice" => Some(method),
            _ => None,
        });
    let method = methods.next().ok_or("missing clear_marks_slice")?;
    if methods.next().is_some()
        || method.sig.asyncness.is_some()
        || !matches!(method.sig.safety, syn::Safety::Default)
        || method.sig
            != syn::parse_quote!(fn clear_marks_slice(&mut self, cursor: &mut usize, budget: &mut usize) -> bool)
        || method.attrs.iter().any(|attr| !attr.path().is_ident("doc"))
    {
        return Err("unsupported clear_marks_slice signature".into());
    }
    let [words, total, loop_stmt, result] = method.block.stmts.as_slice() else {
        return Err("unsupported clear_marks_slice body".into());
    };
    let Expr::Binary(divisor) = local(words, "words_per_segment")? else {
        return Err("unsupported words-per-segment expression".into());
    };
    if !matches!(divisor.op, syn::BinOp::Div(_))
        || !super::syntax_path::expression_path(&divisor.left, &["NODE_SEGMENT_LEN"])
    {
        return Err("unsupported words-per-segment expression".into());
    }
    let bits = literal(&divisor.right)?;
    let rows = 1_u64
        .checked_shl(u32::try_from(shift).map_err(|e| e.to_string())?)
        .ok_or("segment overflow")?;
    if bits != 64 || rows % bits != 0 || slice == 0 {
        return Err("unsupported mark word size or budget".into());
    }
    let words_per_segment = rows / bits;
    require_expr(
        local(total, "total")?,
        "self.segments.len() * words_per_segment",
    )?;
    let Expr::While(loop_expr) = statement(loop_stmt)? else {
        return Err("missing bounded while".into());
    };
    if !loop_expr.attrs.is_empty() || loop_expr.label.is_some() {
        return Err("configured mark loop".into());
    }
    require_expr(&loop_expr.cond, "*cursor < total && *budget > 0")?;
    let [segment, word, write, cursor, budget] = loop_expr.body.stmts.as_slice() else {
        return Err("unsupported mark loop body".into());
    };
    require_expr(local(segment, "segment")?, "*cursor / words_per_segment")?;
    require_expr(local(word, "word")?, "*cursor % words_per_segment")?;
    if block.is_some() {
        require_expr(statement(write)?, "self.set_mark_word(segment, word, 0)")?;
    } else {
        require_expr(
            statement(write)?,
            "self.segments[segment].mark_words[word] = 0",
        )?;
    }
    require_expr(statement(cursor)?, "*cursor += 1")?;
    require_expr(statement(budget)?, "*budget -= 1")?;
    require_expr(statement(result)?, "*cursor == total")?;
    Ok(format!(
        concat!(
            "definition rust_gc_slice_units :: nat where\n  \"rust_gc_slice_units = {slice}\"\n\n",
            "definition rust_gc_mark_clear_step :: \"nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> (nat \\<times> nat \\<times> 64 word \\<times> nat \\<times> nat) option\" where\n",
            "  \"rust_gc_mark_clear_step segments cursor budget = (if cursor < segments * {words_per_segment} \\<and> 0 < budget then Some (cursor div {words_per_segment}, cursor mod {words_per_segment}, 0, cursor + 1, budget - 1) else None)\"\n"
        ),
        slice = slice,
        words_per_segment = words_per_segment
    ))
}
