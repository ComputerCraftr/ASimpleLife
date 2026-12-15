//! Lower the bounded empty-peer decision, including budget and cancellation.
use syn::{Expr, Item, Stmt, parse_quote};

fn loop_body(stmt: &Stmt, pat: syn::Pat, iter: Expr) -> Result<&[Stmt], String> {
    let Stmt::Expr(Expr::ForLoop(loop_), None) = stmt else {
        return Err("missing empty-peer traversal".into());
    };
    if !loop_.attrs.is_empty() || loop_.label.is_some() || *loop_.pat != pat || *loop_.expr != iter
    {
        return Err("changed empty-peer traversal".into());
    }
    Ok(&loop_.body.stmts)
}

fn check_caller(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let method = crate::sat_caller::method_item(&file, "try_parent_extinction")?;
    let stmts = &method.block.stmts;
    if method.sig
        != parse_quote!(fn try_parent_extinction(&mut self, node: NodeId) -> Option<NodeId>)
        || method.vis != parse_quote!(pub(super))
        || !method.attrs.is_empty()
        || stmts.len() != 25
        || stmts[11]
            != parse_quote!(#[cfg(feature = "future-memory-audit")] let before = self.node_columns.quadrant_reads();)
        || stmts[12] != parse_quote!(self.stats.miter.parent.source_reads += 1;)
    {
        return Err("changed empty-peer caller sequence".into());
    }
    let factor_binding: Stmt = parse_quote!(let (ports, factor_work) = shared_exterior::factors(meta.prefix.words, level, debit, || { self.poll_advance_cancellation() }););
    let factor_accounting: Stmt = parse_quote!(self.stats.miter.parent.extinction_factor_work = self.stats.miter.parent.extinction_factor_work.saturating_add(factor_work););
    if stmts[stmts.len() - 12] != factor_binding || stmts[stmts.len() - 11] != factor_accounting {
        return Err("changed source factor binding".into());
    }
    let suffix = &stmts[stmts.len() - 10..];
    let expected: Vec<Stmt> = vec![
        parse_quote!(let ports = ports?;),
        parse_quote!(let (zero, proof_work) = empty_peer::check(&ports, remaining, || self.poll_advance_cancellation());),
        parse_quote!(self.stats.miter.parent.extinction_zero_work = self.stats.miter.parent.extinction_zero_work.saturating_add(proof_work);),
        parse_quote!(if zero != Some(true) || self.poll_advance_cancellation() {
            return None;
        }),
        parse_quote!(
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
        ),
        parse_quote!(self.stats.miter.parent.extinction_hits += 1;),
        parse_quote!(self.stats.miter.parent.extinction_zero_hits += 1;),
        parse_quote!(self.stats.miter.parent.extinction_level5_hits += usize::from(level == 5);),
        parse_quote!(
            #[cfg(feature = "future-memory-audit")]
            {
                self.stats.miter.parent.hit_child_reads +=
                    self.node_columns.quadrant_reads().saturating_sub(before);
            }
        ),
        Stmt::Expr(parse_quote!(Some(result)), None),
    ];
    if suffix != expected {
        return Err("changed empty-peer caller approval or fallback".into());
    }
    Ok(())
}

pub fn translate(source: &str, caller: &str) -> Result<String, String> {
    check_caller(caller)?;
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "check" => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("missing empty-peer check")?;
    let mut signature: syn::Signature = parse_quote!(fn check<F: FnMut() -> bool>(ports: &CorrelatedPorts, limit: usize, mut cancel: F) -> (Option<bool>, usize));
    let mut actual = f.sig.clone();
    if !signature.inputs.trailing_punct() {
        signature.inputs.push_punct(Default::default());
    }
    if !actual.inputs.is_empty() && !actual.inputs.trailing_punct() {
        actual.inputs.push_punct(Default::default());
    }
    if matches.next().is_some()
        || actual != signature
        || f.vis != parse_quote!(pub(super))
        || f.attrs.iter().any(|attr| !attr.path().is_ident("doc"))
    {
        return Err("changed empty-peer signature".into());
    }
    let [work, step, fixed, right, left, Stmt::Expr(tail, None)] = f.block.stmts.as_slice() else {
        return Err("changed empty-peer sequence".into());
    };
    let expected_step: Stmt = parse_quote!(let mut step = || {
        if work >= limit || cancel() { return false; }
        work += 1;
        true
    };);
    if *work != parse_quote!(let mut work = 0;)
        || *step != expected_step
        || *fixed
            != parse_quote!(if !step() || ports.fixed_disagreement {
                return (None, work);
            })
        || *tail != parse_quote!((Some(true), work))
    {
        return Err("changed empty-peer step, fixed guard, or success".into());
    }
    let right = loop_body(
        right,
        parse_quote!(row),
        parse_quote!(ports.right.iter().chain(&ports.unary_right)),
    )?;
    let [right_inner] = right else {
        return Err("changed right loop body".into());
    };
    let right_inner = loop_body(right_inner, parse_quote!(&bit), parse_quote!(row))?;
    if right_inner
        != [parse_quote!(if !step() || bit {
            return (None, work);
        })]
    {
        return Err("changed nonempty-peer refusal".into());
    }
    let left = loop_body(
        left,
        parse_quote!(row),
        parse_quote!(ports.left.iter().chain(&ports.unary_left)),
    )?;
    let [left_inner] = left else {
        return Err("changed left loop body".into());
    };
    let left_inner = loop_body(left_inner, parse_quote!(&bit), parse_quote!(row))?;
    if left_inner
        != [
            parse_quote!(if !step() {
                return (None, work);
            }),
            parse_quote!(if bit {
                return (Some(false), work);
            }),
        ]
    {
        return Err("changed left response or refusal".into());
    }
    Ok(r#"
definition rust_parent_zero_step :: "nat \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_parent_zero_step limit cancelled work =
    (if work \<ge> limit \<or> cancelled work then None else Some (Suc work))"

fun rust_parent_zero_right :: "bool list \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> bool \<times> nat" where
  "rust_parent_zero_right [] limit cancelled work = (True, work)"
| "rust_parent_zero_right (flag # rest) limit cancelled work =
    (case rust_parent_zero_step limit cancelled work of None \<Rightarrow> (False, work)
     | Some next \<Rightarrow> if flag then (False, next) else rust_parent_zero_right rest limit cancelled next)"

fun rust_parent_zero_left :: "bool list \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> bool option \<times> nat" where
  "rust_parent_zero_left [] limit cancelled work = (Some True, work)"
| "rust_parent_zero_left (flag # rest) limit cancelled work =
    (case rust_parent_zero_step limit cancelled work of None \<Rightarrow> (None, work)
     | Some next \<Rightarrow> if flag then (Some False, next) else rust_parent_zero_left rest limit cancelled next)"

definition rust_parent_zero_publish :: "bool option \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_parent_zero_publish zero cancelled allocation_failed \<longleftrightarrow>
     zero = Some True \<and> \<not> cancelled \<and> \<not> allocation_failed"

definition rust_parent_empty_check :: "bool \<Rightarrow> bool list \<Rightarrow> bool list \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> bool option \<times> nat" where
  "rust_parent_empty_check fixed right left limit cancelled =
    (case rust_parent_zero_step limit cancelled 0 of None \<Rightarrow> (None, 0)
     | Some next \<Rightarrow> if fixed then (None, next)
       else (case rust_parent_zero_right right limit cancelled next of (ok, after) \<Rightarrow>
         if ok then rust_parent_zero_left left limit cancelled after else (None, after)))"
"#.to_owned())
}
