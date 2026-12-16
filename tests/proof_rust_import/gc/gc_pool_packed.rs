//! Checked extraction for pooled child bit lanes.
use super::gc_reserved::method_item_with_attrs;
// Draft: add to the existing pool importer after validating the final donor.
// Word terms are 64-bit; row/shift are naturals, and the NodeId conversion
// must separately establish that `value` is a zero-extension of a u32.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedTy {
    Nat,
    Word,
}
struct PackedTerm {
    ty: PackedTy,
    hol: String,
}
fn lower_packed(root: &syn::Expr) -> Result<PackedTerm, String> {
    super::lower_expression::<PackedTerm>(
        root,
        |expr| {
            Ok(match expr {
                syn::Expr::Paren(e) if e.attrs.is_empty() => vec![&e.expr],
                syn::Expr::Unary(e) if e.attrs.is_empty() => vec![&e.expr],
                syn::Expr::Binary(e) if e.attrs.is_empty() => vec![&e.left, &e.right],
                syn::Expr::Path(_) | syn::Expr::Lit(_) | syn::Expr::Call(_) => vec![],
                _ => return Err("unsupported pooled packed expression".into()),
            })
        },
        |expr, terms| match expr {
            syn::Expr::Paren(_) => Ok(PackedTerm {
                ty: terms[0].ty,
                hol: terms[0].hol.clone(),
            }),
            syn::Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() => {
                if p.path.is_ident("index") {
                    Ok(PackedTerm {
                        ty: PackedTy::Nat,
                        hol: "idx".into(),
                    })
                } else if p.path.is_ident("NODE_SEGMENT_MASK") {
                    Ok(PackedTerm {
                        ty: PackedTy::Nat,
                        hol: "4095".into(),
                    })
                } else if p.path.is_ident("row") {
                    Ok(PackedTerm {
                        ty: PackedTy::Nat,
                        hol: "row".into(),
                    })
                } else if p.path.is_ident("word") || p.path.is_ident("old") {
                    Ok(PackedTerm {
                        ty: PackedTy::Word,
                        hol: "packed".into(),
                    })
                } else if p.path.is_ident("shift") {
                    Ok(PackedTerm {
                        ty: PackedTy::Nat,
                        hol: "shift_nat".into(),
                    })
                } else {
                    Err("unsupported packed variable".into())
                }
            }
            syn::Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n)
                    if (n.suffix().is_empty() || n.suffix() == "u64")
                        && n.base10_parse::<u64>().ok() == Some(255) =>
                {
                    Ok(PackedTerm {
                        ty: PackedTy::Word,
                        hol: "(mask 8 :: 64 word)".into(),
                    })
                }
                syn::Lit::Int(n) if n.suffix().is_empty() => Ok(PackedTerm {
                    ty: PackedTy::Nat,
                    hol: n
                        .base10_parse::<u32>()
                        .map_err(|_| "packed literal overflow")?
                        .to_string(),
                }),
                _ => Err("unsupported packed literal".into()),
            },
            syn::Expr::Call(c) if c.attrs.is_empty() => {
                let max: syn::Expr = syn::parse_quote!(u64::from(u32::MAX));
                let val: syn::Expr = syn::parse_quote!(u64::from(value));
                if *expr == max {
                    Ok(PackedTerm {
                        ty: PackedTy::Word,
                        hol: "(mask 32 :: 64 word)".into(),
                    })
                } else if *expr == val {
                    Ok(PackedTerm {
                        ty: PackedTy::Word,
                        hol: "child_val".into(),
                    })
                } else {
                    let _ = c;
                    Err("unsupported packed conversion".into())
                }
            }
            syn::Expr::Unary(u)
                if matches!(u.op, syn::UnOp::Not(_)) && terms[0].ty == PackedTy::Word =>
            {
                Ok(PackedTerm {
                    ty: PackedTy::Word,
                    hol: format!("(NOT {})", terms[0].hol),
                })
            }
            syn::Expr::Binary(b) => {
                let (left, right) = (&terms[0], &terms[1]);
                let (ty, op) = match (&b.op, left.ty, right.ty) {
                    (syn::BinOp::Rem(_), PackedTy::Nat, PackedTy::Nat) => (PackedTy::Nat, "mod"),
                    (syn::BinOp::Mul(_), PackedTy::Nat, PackedTy::Nat) => (PackedTy::Nat, "*"),
                    (syn::BinOp::Shr(_), PackedTy::Word, PackedTy::Nat) => {
                        (PackedTy::Word, "drop_bit")
                    }
                    (syn::BinOp::Shl(_), PackedTy::Word, PackedTy::Nat) => {
                        (PackedTy::Word, "push_bit")
                    }
                    (syn::BinOp::BitAnd(_), PackedTy::Nat, PackedTy::Nat) => (PackedTy::Nat, "AND"),
                    (syn::BinOp::BitAnd(_), PackedTy::Word, PackedTy::Word) => {
                        (PackedTy::Word, "AND")
                    }
                    (syn::BinOp::BitOr(_), PackedTy::Word, PackedTy::Word) => {
                        (PackedTy::Word, "OR")
                    }
                    _ => return Err("unsupported packed binary types".into()),
                };
                Ok(PackedTerm {
                    ty,
                    hol: if op == "drop_bit" || op == "push_bit" {
                        format!("({op} {} {})", right.hol, left.hol)
                    } else {
                        format!("({} {op} {})", left.hol, right.hol)
                    },
                })
            }
            _ => Err("unsupported pooled packed term".into()),
        },
    )
}

// Extraction fails closed if the receiver or method shape changes.
fn pooled_arm<'a>(method: &'a syn::ImplItemFn, column: &str) -> Result<&'a syn::Block, String> {
    let Some(syn::Stmt::Expr(syn::Expr::Match(m), None)) = method.block.stmts.last() else {
        return Err("child column match changed".into());
    };
    if *m.expr != syn::parse_quote!(column) {
        return Err("column selector changed".into());
    }
    if m.arms.len() != 2 {
        return Err("pooled column arms changed".into());
    }
    let owned = &m.arms[0];
    let valid_owned = match &owned.pat {
        syn::Pat::TupleStruct(p) => {
            p.path.segments.len() == 2
                && p.path.segments[0].ident == column
                && p.path.segments[1].ident == "Owned"
                && p.elems.len() == 1
                && matches!(&p.elems[0], syn::Pat::Ident(id) if id.ident == "values")
        }
        _ => false,
    };
    let expected_owned: syn::Expr = if method.sig.ident == "set_child_word"
        || method.sig.ident == "set_byte_word"
        || method.sig.ident == "set_u32_word"
    {
        syn::parse_quote!(values[row] = value)
    } else {
        syn::parse_quote!(values[row])
    };
    if !valid_owned || *owned.body != expected_owned {
        return Err("owned column branch changed".into());
    }
    let mut selected = m.arms.iter().filter(|arm| match &arm.pat {
        syn::Pat::TupleStruct(p) => {
            p.path.segments.len() == 2
                && p.path.segments[0].ident == column
                && p.path.segments[1].ident == "Pooled"
                && p.elems.len() == 1
                && matches!(&p.elems[0], syn::Pat::Ident(id) if id.ident == "offset")
        }
        _ => false,
    });
    let arm = selected.next().ok_or("missing pooled arm")?;
    if selected.next().is_some() {
        return Err("duplicate pooled arm".into());
    }
    match arm.body.as_ref() {
        syn::Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => Ok(&b.block),
        _ => Err("pooled arm block changed".into()),
    }
}

// `child_word`: its pooled arm first reads offset + row/2, and its second
// binding performs a checked 64->usize->NodeId conversion on the extracted
// shifted/masked word. Both call targets and failure handling must be checked.
// `set_child_word`: the local word address, shift and previous value must each
// be extracted and typed, then its final set_pool_word argument passed through
// lower_packed. Also check `NodeId(u32)` and the exact From/TryFrom methods.
// Reject additional mutation, unsupported expressions or branch alternatives.

fn packed_asts(file: &syn::File) -> Result<(PackedTerm, PackedTerm, PackedTerm), String> {
    use syn::{Expr, Stmt, parse_quote};
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let reader = method_item_with_attrs(file, "NodeColumns", "child_word", &attrs)?;
    let writer = method_item_with_attrs(file, "NodeColumns", "set_child_word", &attrs)?;
    let read_sig: syn::Signature =
        parse_quote!(fn child_word(&self, index: usize, which: usize) -> NodeId);
    let write_sig: syn::Signature =
        parse_quote!(fn set_child_word(&mut self, index: usize, which: usize, value: NodeId));
    if !super::gc_reserved_ticket::same_signature(&reader.sig, &read_sig)
        || !super::gc_reserved_ticket::same_signature(&writer.sig, &write_sig)
        || !super::gc_reserved_ticket::arena_internal(&reader.vis)
        || !super::gc_reserved_ticket::arena_internal(&writer.vis)
    {
        return Err("child access signature changed".into());
    }
    let r = pooled_arm(reader, "ChildColumn")?;
    let w = pooled_arm(writer, "ChildColumn")?;
    let expected_r: syn::Block = parse_quote!({
        let word = Self::pool_word(&self.loader_pool, offset + row / 2);
        let value = usize::try_from((word >> ((row % 2) * 32)) & u64::from(u32::MAX))
            .or_invariant("pooled child id exceeds usize");
        NodeId::try_from(value).or_invariant("pooled child id exceeds u32")
    });
    let expected_w: syn::Block = parse_quote!({
        let word = *offset + row / 2;
        let shift = (row % 2) * 32;
        let old = Self::pool_word(&self.loader_pool, word);
        Self::set_pool_word(
            &mut self.loader_pool,
            word,
            (old & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift),
        );
    });
    if *r != expected_r || *w != expected_w {
        return Err("packed child branch changed".into());
    }
    let Some(Stmt::Local(read)) = r.stmts.get(1) else {
        return Err("read binding".into());
    };
    let Some(read_init) = &read.init else {
        return Err("read initializer".into());
    };
    let Expr::MethodCall(read_checked) = read_init.expr.as_ref() else {
        return Err("checked read".into());
    };
    let Expr::Call(to_usize) = read_checked.receiver.as_ref() else {
        return Err("usize read".into());
    };
    let read_expr = to_usize.args.first().ok_or("read argument")?;
    let Some(Stmt::Local(shift)) = w.stmts.get(1) else {
        return Err("shift binding".into());
    };
    let shift_expr = &shift.init.as_ref().ok_or("shift initializer")?.expr;
    let Some(Stmt::Expr(Expr::Call(store), Some(_))) = w.stmts.last() else {
        return Err("store call".into());
    };
    let store_expr = store.args.iter().nth(2).ok_or("store value")?;
    let (read_term, shift_term, write_term) = (
        lower_packed(read_expr)?,
        lower_packed(shift_expr)?,
        lower_packed(store_expr)?,
    );
    if read_term.ty != PackedTy::Word
        || shift_term.ty != PackedTy::Nat
        || write_term.ty != PackedTy::Word
    {
        return Err("packed lane types".into());
    }
    Ok((read_term, shift_term, write_term))
}

pub(super) struct ArenaProjection {
    row_term: PackedTerm,
    read: PackedTerm,
    shift: PackedTerm,
    write: PackedTerm,
    byte_read: PackedTerm,
    byte_shift: PackedTerm,
    byte_write: PackedTerm,
}
fn project_arena(arena: &syn::File) -> Result<ArenaProjection, String> {
    use syn::{Item, parse_quote};
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let reader = method_item_with_attrs(arena, "NodeColumns", "child_word", &attrs)?;
    let writer = method_item_with_attrs(arena, "NodeColumns", "set_child_word", &attrs)?;
    let read_prefix: syn::Block = parse_quote!({
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = match which {
            0 => &segment.nws,
            1 => &segment.nes,
            2 => &segment.sws,
            3 => &segment.ses,
            _ => &segment.remap,
        };
    });
    let write_prefix: syn::Block = parse_quote!({
        let row = index & NODE_SEGMENT_MASK;
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let column = match which {
            0 => &mut segment.nws,
            1 => &mut segment.nes,
            2 => &mut segment.sws,
            3 => &mut segment.ses,
            _ => &mut segment.remap,
        };
    });
    if !reader.block.stmts.starts_with(&read_prefix.stmts)
        || reader.block.stmts.len() != 4
        || !writer.block.stmts.starts_with(&write_prefix.stmts)
        || writer.block.stmts.len() != 4
    {
        return Err("packed segment/column selection changed".into());
    }
    let expected_mask: syn::ItemConst = parse_quote!(
        const NODE_SEGMENT_MASK: usize = NODE_SEGMENT_LEN - 1;
    );
    if arena
        .items
        .iter()
        .filter(|item| matches!(item, Item::Const(c) if *c == expected_mask))
        .count()
        != 1
    {
        return Err("segment row mask changed".into());
    }
    let Some(syn::Stmt::Local(row_binding)) = reader.block.stmts.get(1) else {
        return Err("packed row binding".into());
    };
    let row_term = lower_packed(
        &row_binding
            .init
            .as_ref()
            .ok_or("packed row initializer")?
            .expr,
    )?;
    if row_term.ty != PackedTy::Nat {
        return Err("packed row type".into());
    }
    let (read, shift, write) = packed_asts(arena)?;
    let (byte_read, byte_shift, byte_write) = byte_asts(arena)?;
    let (u32_read, u32_shift, u32_write) = u32_asts(arena)?;
    if u32_read.hol != read.hol || u32_shift.hol != shift.hol || u32_write.hol != write.hol {
        return Err("pooled child and u32 lane semantics diverged".into());
    }

    Ok(ArenaProjection {
        row_term,
        read,
        shift,
        write,
        byte_read,
        byte_shift,
        byte_write,
    })
}
pub(super) fn verify_arena(arena: &syn::File) -> Result<ArenaProjection, String> {
    project_arena(arena)
}

pub(super) fn verify_arena_lanes(arena: &syn::File) -> Result<(), String> {
    project_arena(arena)?;
    Ok(())
}

pub fn translate(arena_source: &str, handles_source: &str) -> Result<String, String> {
    use syn::{Item, parse_quote};
    let arena = syn::parse_file(arena_source).map_err(|e| e.to_string())?;
    let handles = syn::parse_file(handles_source).map_err(|e| e.to_string())?;
    verify_identity(&arena)?;
    let expected_id: syn::ItemStruct = parse_quote!(
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(super) struct NodeId(u32);
    );
    if handles
        .items
        .iter()
        .filter(|item| matches!(item, Item::Struct(s) if *s == expected_id))
        .count()
        != 1
    {
        return Err("NodeId u32 representation changed".into());
    }
    let from_id: syn::ItemImpl = parse_quote!(impl From<NodeId> for u64 {
        fn from(value: NodeId) -> Self { value.0.into() }
    });
    let to_id: syn::ItemImpl = parse_quote!(impl TryFrom<usize> for NodeId {
        type Error = std::num::TryFromIntError;
        fn try_from(value: usize) -> Result<Self, Self::Error> { u32::try_from(value).map(Self) }
    });
    for expected in [&from_id, &to_id] {
        if handles
            .items
            .iter()
            .filter(|item| matches!(item, Item::Impl(i) if i == expected))
            .count()
            != 1
        {
            return Err("NodeId conversion changed".into());
        }
    }
    let ArenaProjection {
        row_term,
        read,
        shift,
        write,
        byte_read,
        byte_shift,
        byte_write,
    } = verify_arena(&arena)?;
    Ok(format!(
        r#"definition rust_gc_packed_row :: "nat \<Rightarrow> nat" where
  "rust_gc_packed_row idx = {row_term}"
definition rust_gc_packed_shift :: "nat \<Rightarrow> nat" where
  "rust_gc_packed_shift row = {shift}"
definition rust_gc_packed_read :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_gc_packed_read packed row = {read}"
definition rust_gc_packed_write :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_gc_packed_write packed row child_val = (let shift_nat = rust_gc_packed_shift row in {write})"
definition rust_gc_byte_shift :: "nat \<Rightarrow> nat" where
  "rust_gc_byte_shift row = {byte_shift}"
definition rust_gc_byte_read :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_gc_byte_read packed row = {byte_read}"
definition rust_gc_byte_write :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_gc_byte_write packed row child_val = (let shift_nat = rust_gc_byte_shift row in {byte_write})"
definition rust_gc_identity_flags :: "8 word \<Rightarrow> 8 word \<Rightarrow> 8 word" where
  "rust_gc_identity_flags old_flags frame_val = (old_flags AND 1) OR push_bit 1 frame_val"
definition rust_gc_identity_frame :: "8 word \<Rightarrow> 8 word" where
  "rust_gc_identity_frame flags_val = drop_bit 1 flags_val"
"#,
        row_term = row_term.hol,
        read = read.hol,
        shift = shift.hol,
        write = write.hol,
        byte_read = byte_read.hol,
        byte_shift = byte_shift.hol,
        byte_write = byte_write.hol
    ))
}

fn byte_asts(file: &syn::File) -> Result<(PackedTerm, PackedTerm, PackedTerm), String> {
    use syn::{Expr, Stmt, parse_quote};
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let reader = method_item_with_attrs(file, "NodeColumns", "byte_word", &attrs)?;
    let writer = method_item_with_attrs(file, "NodeColumns", "set_byte_word", &attrs)?;
    let read_sig: syn::Signature =
        parse_quote!(fn byte_word(&self, index: usize, flags: bool) -> u8);
    let write_sig: syn::Signature =
        parse_quote!(fn set_byte_word(&mut self, index: usize, flags: bool, value: u8));
    if !super::gc_reserved_ticket::same_signature(&reader.sig, &read_sig)
        || !super::gc_reserved_ticket::same_signature(&writer.sig, &write_sig)
        || !super::gc_reserved_ticket::arena_internal(&reader.vis)
        || !super::gc_reserved_ticket::arena_internal(&writer.vis)
    {
        return Err("pooled byte access signature changed".into());
    }
    let read_prefix: syn::Block = parse_quote!({
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if flags {
            &segment.flags
        } else {
            &segment.levels
        };
    });
    let write_prefix: syn::Block = parse_quote!({
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if flags {
            &mut segment.flags
        } else {
            &mut segment.levels
        };
    });
    if !reader.block.stmts.starts_with(&read_prefix.stmts)
        || reader.block.stmts.len() != 4
        || !writer.block.stmts.starts_with(&write_prefix.stmts)
        || writer.block.stmts.len() != 4
    {
        return Err("pooled byte segment/column selection changed".into());
    }
    let r = pooled_arm(reader, "ByteColumn")?;
    let w = pooled_arm(writer, "ByteColumn")?;
    let expected_r: syn::Block = parse_quote!({
        let word = Self::pool_word(&self.loader_pool, offset + row / 8);
        u8::try_from((word >> ((row % 8) * 8)) & 255).or_invariant("level byte")
    });
    let expected_w: syn::Block = parse_quote!({
        let word = *offset + row / 8;
        let shift = (row % 8) * 8;
        let old = Self::pool_word(&self.loader_pool, word);
        Self::set_pool_word(
            &mut self.loader_pool,
            word,
            (old & !(255_u64 << shift)) | (u64::from(value) << shift),
        );
    });
    if *r != expected_r || *w != expected_w {
        return Err("pooled byte branch changed".into());
    }
    let Some(Stmt::Expr(Expr::MethodCall(checked), None)) = r.stmts.last() else {
        return Err("byte checked read".into());
    };
    let Expr::Call(to_u8) = checked.receiver.as_ref() else {
        return Err("byte conversion".into());
    };
    let read_expr = to_u8.args.first().ok_or("byte read argument")?;
    let Some(Stmt::Local(shift)) = w.stmts.get(1) else {
        return Err("byte shift binding".into());
    };
    let shift_expr = &shift.init.as_ref().ok_or("byte shift initializer")?.expr;
    let Some(Stmt::Expr(Expr::Call(store), Some(_))) = w.stmts.last() else {
        return Err("byte store call".into());
    };
    let store_expr = store.args.iter().nth(2).ok_or("byte store value")?;
    let (read, shift, write) = (
        lower_packed(read_expr)?,
        lower_packed(shift_expr)?,
        lower_packed(store_expr)?,
    );
    if read.ty != PackedTy::Word || shift.ty != PackedTy::Nat || write.ty != PackedTy::Word {
        return Err("pooled byte types".into());
    }
    Ok((read, shift, write))
}

fn u32_asts(file: &syn::File) -> Result<(PackedTerm, PackedTerm, PackedTerm), String> {
    use syn::{Expr, Stmt, parse_quote};
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let reader = method_item_with_attrs(file, "NodeColumns", "u32_word", &attrs)?;
    let writer = method_item_with_attrs(file, "NodeColumns", "set_u32_word", &attrs)?;
    let read_sig: syn::Signature =
        parse_quote!(fn u32_word(&self, index: usize, generation: bool) -> u32);
    let write_sig: syn::Signature =
        parse_quote!(fn set_u32_word(&mut self, index: usize, generation: bool, value: u32));
    if !super::gc_reserved_ticket::same_signature(&reader.sig, &read_sig)
        || !super::gc_reserved_ticket::same_signature(&writer.sig, &write_sig)
        || !super::gc_reserved_ticket::arena_internal(&reader.vis)
        || !super::gc_reserved_ticket::arena_internal(&writer.vis)
    {
        return Err("pooled u32 access signature changed".into());
    }
    let read_prefix: syn::Block = parse_quote!({
        let segment = &self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if generation {
            &segment.generations
        } else {
            &segment.orbit_words
        };
    });
    let write_prefix: syn::Block = parse_quote!({
        let segment = &mut self.segments[index >> NODE_SEGMENT_SHIFT];
        let row = index & NODE_SEGMENT_MASK;
        let column = if generation {
            &mut segment.generations
        } else {
            &mut segment.orbit_words
        };
    });
    if !reader.block.stmts.starts_with(&read_prefix.stmts)
        || reader.block.stmts.len() != 4
        || !writer.block.stmts.starts_with(&write_prefix.stmts)
        || writer.block.stmts.len() != 4
    {
        return Err("pooled u32 column selection changed".into());
    }
    let r = pooled_arm(reader, "U32Column")?;
    let w = pooled_arm(writer, "U32Column")?;
    let expected_r: syn::Block = parse_quote!({
        let word = Self::pool_word(&self.loader_pool, offset + row / 2);
        u32::try_from((word >> ((row % 2) * 32)) & u64::from(u32::MAX)).or_invariant("orbit word")
    });
    let expected_w: syn::Block = parse_quote!({
        let word = *offset + row / 2;
        let shift = (row % 2) * 32;
        let old = Self::pool_word(&self.loader_pool, word);
        Self::set_pool_word(
            &mut self.loader_pool,
            word,
            (old & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift),
        );
    });
    if *r != expected_r || *w != expected_w {
        return Err("pooled u32 branch changed".into());
    }
    let Some(Stmt::Expr(Expr::MethodCall(checked), None)) = r.stmts.last() else {
        return Err("u32 checked read".into());
    };
    let Expr::Call(to_u32) = checked.receiver.as_ref() else {
        return Err("u32 conversion".into());
    };
    let read_expr = to_u32.args.first().ok_or("u32 read argument")?;
    let Some(Stmt::Local(shift)) = w.stmts.get(1) else {
        return Err("u32 shift binding".into());
    };
    let shift_expr = &shift.init.as_ref().ok_or("u32 shift initializer")?.expr;
    let Some(Stmt::Expr(Expr::Call(store), Some(_))) = w.stmts.last() else {
        return Err("u32 store call".into());
    };
    let store_expr = store.args.iter().nth(2).ok_or("u32 store value")?;
    let (read, shift, write) = (
        lower_packed(read_expr)?,
        lower_packed(shift_expr)?,
        lower_packed(store_expr)?,
    );
    if read.ty != PackedTy::Word || shift.ty != PackedTy::Nat || write.ty != PackedTy::Word {
        return Err("pooled u32 types".into());
    }
    Ok((read, shift, write))
}

pub(super) fn verify_u32_lanes(file: &syn::File) -> Result<(), String> {
    u32_asts(file)?;
    Ok(())
}

pub(super) fn verify_identity(file: &syn::File) -> Result<(), String> {
    use syn::parse_quote;
    let saturated: syn::ItemConst = parse_quote!(
        const POPULATION_SATURATED: u8 = 1;
    );
    if file
        .items
        .iter()
        .filter(|item| matches!(item, syn::Item::Const(value) if *value == saturated))
        .count()
        != 1
    {
        return Err("identity flag mask changed".into());
    }
    let legacy = [parse_quote!(#[cfg(not(feature = "pooled-loader-scratch"))])];
    for (owner, name, attrs, expected) in [
        (
            "NodeSegment",
            "identity_ref",
            legacy.as_slice(),
            parse_quote!(fn identity_ref(&self, row: usize) -> CanonicalNodeRef),
        ),
        (
            "NodeSegment",
            "set_identity_ref",
            legacy.as_slice(),
            parse_quote!(fn set_identity_ref(&mut self, row: usize, identity: CanonicalNodeRef)),
        ),
        (
            "NodeColumns",
            "identity_ref",
            [].as_slice(),
            parse_quote!(fn identity_ref(&self, node: NodeId) -> CanonicalNodeRef),
        ),
        (
            "NodeColumns",
            "set_identity_ref",
            [].as_slice(),
            parse_quote!(fn set_identity_ref(&mut self, node: NodeId, identity: CanonicalNodeRef)),
        ),
    ] {
        let method = method_item_with_attrs(file, owner, name, attrs)?;
        if method.sig != expected || method.vis != parse_quote!(pub(super)) {
            return Err(format!(
                "identity accessor signature changed: {owner}::{name}"
            ));
        }
    }
    let getter =
        super::gc_reserved::method_with_attrs(file, "NodeSegment", "identity_ref", &legacy)?;
    let setter =
        super::gc_reserved::method_with_attrs(file, "NodeSegment", "set_identity_ref", &legacy)?;
    let expected_getter: syn::Block = parse_quote!({
        let orbit = CanonicalNodeRef::from_raw(self.orbit_words[row]);
        #[cfg(feature = "authoritative-d4")]
        let orbit = orbit.with_frame(super::Symmetry::ALL[usize::from(self.flags[row] >> 1)]);
        orbit
    });
    let split_getter: syn::Block = parse_quote!({
        let orbit = CanonicalNodeRef::from_raw(self.orbit_words[row]);
        #[cfg(feature = "authoritative-d4")]
        let orbit =
            orbit.with_frame(crate::hashlife::Symmetry::ALL[usize::from(self.flags[row] >> 1)]);
        orbit
    });
    let expected_setter: syn::Block = parse_quote!({
        self.orbit_words[row] = identity.raw();
        #[cfg(feature = "authoritative-d4")]
        {
            self.flags[row] =
                (self.flags[row] & POPULATION_SATURATED) | ((identity.frame() as u8) << 1);
        }
    });
    if (getter != expected_getter.stmts && getter != split_getter.stmts)
        || setter != expected_setter.stmts
    {
        return Err("owned identity storage changed".into());
    }
    let pooled_getter: syn::Block = parse_quote!({
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location(node.index());
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.identity_ref(row)
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let orbit = CanonicalNodeRef::from_raw(self.u32_word(node.index(), false));
            #[cfg(feature = "authoritative-d4")]
            let orbit = orbit.with_frame(
                super::Symmetry::ALL[usize::from(self.byte_word(node.index(), true) >> 1)],
            );
            orbit
        }
    });
    let pooled_setter: syn::Block = parse_quote!({
        #[cfg(all(feature = "pooled-loader-scratch", feature = "authoritative-d4"))]
        {
            let flags = self.byte_word(node.index(), true);
            self.set_byte_word(
                node.index(),
                true,
                (flags & POPULATION_SATURATED) | ((identity.frame() as u8) << 1),
            );
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.set_identity_ref(row, identity);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(node.index(), false, identity.raw());
    });
    if super::gc_reserved::method(file, "NodeColumns", "identity_ref")? != pooled_getter.stmts
        || super::gc_reserved::method(file, "NodeColumns", "set_identity_ref")?
            != pooled_setter.stmts
    {
        return Err("pooled identity storage changed".into());
    }
    Ok(())
}
