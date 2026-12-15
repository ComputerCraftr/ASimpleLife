//! Extract the source-shape test before the receiver traversal. An occurrence
//! denotes the full framed child. The arena must validate that interpretation.
use crate::sat_caller::{local, method_item};
use syn::{Expr, Stmt, parse_quote};

fn occurrence(expr: &Expr) -> Result<&'static str, String> {
    let Expr::Path(p) = expr else {
        return Err("expected framed occurrence".into());
    };
    ["nw", "ne", "sw", "se"]
        .into_iter()
        .find(|s| p.qself.is_none() && p.attrs.is_empty() && p.path.is_ident(*s))
        .ok_or("unbound child".into())
}

fn guard(expr: &Expr) -> Result<String, String> {
    if expr
        == &parse_quote!(
            meta.stabilizer & (1 << (crate::hashlife::Symmetry::MirrorXRotate180 as u8)) != 0
        )
    {
        return Ok("vertical".into());
    }
    match expr {
        Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => {
            let [Stmt::Expr(tail, None)] = b.block.stmts.as_slice() else {
                return Err("expected pure admission".into());
            };
            guard(tail)
        }
        Expr::Binary(b) if b.attrs.is_empty() => match b.op {
            syn::BinOp::And(_) => Ok(format!(
                "({} \\<and> {})",
                guard(&b.left)?,
                guard(&b.right)?
            )),
            syn::BinOp::Eq(_) => Ok(format!(
                "({} = {})",
                occurrence(&b.left)?,
                occurrence(&b.right)?
            )),
            _ => Err("unsupported admission operator".into()),
        },
        _ => Err("unsupported admission term".into()),
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let method = method_item(&file, "try_parent_extinction")?;
    let [
        limit,
        level,
        debit,
        remaining,
        cancelled,
        ladder,
        owner,
        meta,
        children,
        admission,
        rejected,
        ..,
    ] = method.block.stmts.as_slice()
    else {
        return Err("missing parent admission".into());
    };
    if method.sig
        != parse_quote!(fn try_parent_extinction(&mut self, node: NodeId) -> Option<NodeId>)
        || limit
            != &parse_quote!(let limit=self.future_state.experimental.constraint_separator.read_limit.min(200_000);)
        || level != &parse_quote!(let level=self.node_columns.level(node);)
        || debit
            != &parse_quote!(let debit=match level {4=>LEVEL4_SOURCE_DEBIT,5=>LEVEL5_SOURCE_DEBIT,_=>return None,};)
        || remaining != &parse_quote!(let remaining=limit.checked_sub(debit)?;)
        || cancelled
            != &parse_quote!(if self.poll_advance_cancellation() {
                return None;
            })
        || ladder
            != &parse_quote!(let result=*self.empty_by_level.get(usize::try_from(level-1).ok()?)?;)
        || owner != &parse_quote!(let owner=self.node_columns.identity_ref(node);)
        || meta != &parse_quote!(let meta=self.canonical_caches.shapes[owner.index()];)
        || children != &parse_quote!(let [nw,ne,sw,se]=meta.key.children;)
        || rejected
            != &parse_quote!(if !source_admitted || meta.prefix.bit_len != 128 {
                return None;
            })
    {
        return Err("changed parent admission bindings".into());
    }
    let Some(Expr::Match(m)) = local(admission, "source_admitted") else {
        return Err("missing source predicate".into());
    };
    let [four, five, other] = m.arms.as_slice() else {
        return Err("changed level cases".into());
    };
    if !m.attrs.is_empty()
        || *m.expr != parse_quote!(level)
        || m.arms.iter().any(|a| !a.attrs.is_empty())
        || four.pat != parse_quote!(4)
        || five.pat != parse_quote!(5)
        || other.pat != parse_quote!(_)
        || *other.body != parse_quote!(false)
    {
        return Err("unexpected source admission domain".into());
    }
    Ok(format!(
        r#"definition rust_parent_shape_guard :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_parent_shape_guard level nw ne sw se vertical width =
     (width = 128 \<and> (if level = 4 then {} else if level = 5 then {} else False))"
"#,
        guard(&four.body)?,
        guard(&five.body)?
    ))
}
