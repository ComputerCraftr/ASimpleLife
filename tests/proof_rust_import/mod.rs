//! Narrow, fail-closed syntax-directed importer for the separator port geometry.

pub mod morton;

#[path = "../../src/test_support/source_policy/source_policy_duplicates_alpha.rs"]
mod source_policy_alpha;
mod syntax_path;
pub mod tile_layout;

#[path = "encoded/atlas_admission.rs"]
pub mod atlas_admission;
#[path = "encoded/atlas_arithmetic.rs"]
pub mod atlas_arithmetic;
#[path = "encoded/atlas_bind.rs"]
pub mod atlas_bind;
#[path = "encoded/atlas_caller.rs"]
pub mod atlas_caller;
#[path = "encoded/atlas_trace.rs"]
pub mod atlas_trace;
#[path = "bf/bf_cpu.rs"]
pub mod bf_cpu;
#[path = "bf/bf_ram.rs"]
pub mod bf_ram;
#[path = "bf/bf_read.rs"]
pub mod bf_read;
#[path = "bf/bf_rom.rs"]
pub mod bf_rom;
#[path = "separator/candidate_center.rs"]
pub mod candidate_center;
#[path = "separator/candidate_fold.rs"]
pub mod candidate_fold;
#[path = "separator/candidate_geometry.rs"]
pub mod candidate_geometry;
#[path = "separator/center_full.rs"]
pub mod center_full;
#[path = "faq/chart_frame.rs"]
pub mod chart_frame;
#[path = "separator/counts_full.rs"]
pub mod counts_full;
#[path = "packed/crop.rs"]
pub mod crop;
#[path = "d4/d4_composition.rs"]
pub mod d4_composition;
#[path = "d4/d4_coordinates.rs"]
pub mod d4_coordinates;
#[path = "d4/d4_corner.rs"]
pub mod d4_corner;
#[path = "d4/d4_morton.rs"]
pub mod d4_morton;
#[path = "d4/d4_normalization.rs"]
pub mod d4_normalization;
#[path = "d4/d4_occurrence_access.rs"]
pub mod d4_occurrence_access;
#[path = "d4/d4_occurrence_methods.rs"]
pub mod d4_occurrence_methods;
#[path = "d4/d4_occurrence_new.rs"]
pub mod d4_occurrence_new;
#[path = "d4/d4_packed_scalar.rs"]
pub mod d4_packed_scalar;
#[path = "d4/d4_physical.rs"]
pub mod d4_physical;
#[path = "d4/d4_prefix_parent.rs"]
pub mod d4_prefix_parent;
#[path = "d4/d4_task_frame.rs"]
pub mod d4_task_frame;
#[path = "d4/d4_uniform.rs"]
pub mod d4_uniform;
#[path = "packed/dense_extinction.rs"]
pub mod dense_extinction;
#[path = "encoded/encoded_dispatch.rs"]
pub mod encoded_dispatch;
#[path = "encoded/encoded_interval.rs"]
pub mod encoded_interval;
#[path = "encoded/encoded_masks.rs"]
pub mod encoded_masks;
#[path = "encoded/encoded_physical_seam.rs"]
pub mod encoded_physical_seam;
#[path = "encoded/encoded_physical_workload.rs"]
pub mod encoded_physical_workload;
#[path = "encoded/encoded_port.rs"]
pub mod encoded_port;
#[path = "encoded/encoded_shortcut_receipt.rs"]
pub mod encoded_shortcut_receipt;
#[path = "encoded/encoded_source.rs"]
pub mod encoded_source;
#[path = "faq/faq_chart_world.rs"]
pub mod faq_chart_world;
#[path = "faq/faq_circuit.rs"]
pub mod faq_circuit;
#[path = "faq/faq_coefficient.rs"]
pub mod faq_coefficient;
#[path = "faq/faq_cone.rs"]
pub mod faq_cone;
#[path = "faq/faq_fallback.rs"]
pub mod faq_fallback;
#[path = "faq/faq_forward.rs"]
pub mod faq_forward;
#[path = "faq/faq_initialization.rs"]
pub mod faq_initialization;
#[path = "faq/faq_masks.rs"]
pub mod faq_masks;
#[path = "faq/faq_memo.rs"]
pub mod faq_memo;
#[path = "faq/faq_observations.rs"]
pub mod faq_observations;
#[path = "faq/faq_response.rs"]
pub mod faq_response;
#[path = "faq/faq_schedule.rs"]
pub mod faq_schedule;
#[path = "faq/faq_session.rs"]
pub mod faq_session;
#[path = "faq/faq_trace.rs"]
pub mod faq_trace;
#[path = "gc/gc_backoff.rs"]
pub mod gc_backoff;
#[path = "gc/gc_batch_owner.rs"]
pub mod gc_batch_owner;
#[path = "gc/gc_crop.rs"]
mod gc_crop;
#[path = "gc/gc_idle_poll.rs"]
pub mod gc_idle_poll;
#[path = "gc/gc_jump.rs"]
pub mod gc_jump;
#[path = "gc/gc_mark.rs"]
pub mod gc_mark;
#[path = "gc/gc_pages.rs"]
pub mod gc_pages;
#[path = "gc/gc_pressure.rs"]
pub mod gc_pressure;
#[path = "gc/gc_reserved.rs"]
pub mod gc_reserved;
#[path = "gc/gc_retry_identity.rs"]
pub mod gc_retry_identity;
#[path = "gc/gc_shape_tail.rs"]
pub mod gc_shape_tail;
#[path = "gc/gc_slot.rs"]
pub mod gc_slot;
#[path = "gc/gc_walk.rs"]
pub mod gc_walk;
#[path = "packed/h1.rs"]
pub mod h1;
#[path = "h2/h2_guard.rs"]
pub mod h2_guard;
#[path = "separator/join.rs"]
pub mod join;
#[path = "separator/joined_full.rs"]
pub mod joined_full;
#[path = "monge/monge.rs"]
pub mod monge;
#[path = "monge/monge_inlets.rs"]
pub mod monge_inlets;
#[path = "monge/monge_literal.rs"]
pub mod monge_literal;
#[path = "monge/monge_receiver.rs"]
pub mod monge_receiver;
#[path = "monge/monge_schedule.rs"]
pub mod monge_schedule;
#[path = "monge/monge_session.rs"]
pub mod monge_session;
#[path = "sat/packet_caller.rs"]
pub mod packet_caller;
#[path = "sat/packet_source.rs"]
pub mod packet_source;
#[path = "packed/parent.rs"]
pub mod parent;
#[path = "sat/parent_empty_peer.rs"]
pub mod parent_empty_peer;
#[path = "sat/parent_extinction_geometry.rs"]
pub mod parent_extinction_geometry;
#[path = "sat/parent_extinction_guard.rs"]
pub mod parent_extinction_guard;
#[path = "monge/periodic_source.rs"]
pub mod periodic_source;
#[path = "faq/planar_circuit.rs"]
pub mod planar_circuit;
#[path = "sat/sat_caller.rs"]
pub mod sat_caller;
#[path = "sat/sat_crop.rs"]
pub mod sat_crop;
#[path = "sat/sat_packed.rs"]
pub mod sat_packed;
#[path = "sat/sat_phases.rs"]
pub mod sat_phases;
#[path = "sat/sat_scalar.rs"]
pub mod sat_scalar;
#[path = "sat/sat_scheduler.rs"]
pub mod sat_scheduler;
#[path = "separator/separator.rs"]
pub mod separator;
#[path = "d4/source_reuse.rs"]
pub mod source_reuse;

use syn::{BinOp, Expr, FnArg, Item, ItemFn, Lit, Pat, ReturnType, Stmt, Type};

enum SyntaxTask<'a> {
    Block(&'a syn::Block),
    Statement(&'a Stmt),
    Expression(&'a Expr),
    Pattern(&'a Pat),
}

/// Visit the supported statement and expression subset without recursive descent.
pub(crate) fn scan_block<'a>(
    block: &'a syn::Block,
    mut expression: impl FnMut(&'a Expr) -> Result<(), String>,
    mut pattern: impl FnMut(&'a Pat) -> Result<(), String>,
) -> Result<(), String> {
    let mut pending = vec![SyntaxTask::Block(block)];
    let mut visited = 0_usize;
    while let Some(task) = pending.pop() {
        visited += 1;
        if visited > 16_384 || pending.len() > 4_096 {
            return Err("import syntax exceeds traversal bound".into());
        }
        match task {
            SyntaxTask::Block(block) => {
                pending.extend(block.stmts.iter().rev().map(SyntaxTask::Statement))
            }
            SyntaxTask::Statement(stmt) => match stmt {
                Stmt::Local(local) => {
                    if let Some(init) = &local.init {
                        if let Some((_, branch)) = &init.diverge {
                            pending.push(SyntaxTask::Expression(branch));
                        }
                        pending.push(SyntaxTask::Expression(&init.expr));
                    }
                    pending.push(SyntaxTask::Pattern(&local.pat));
                }
                Stmt::Expr(expr, _) => pending.push(SyntaxTask::Expression(expr)),
                _ => return Err("unsupported local item or macro".into()),
            },
            SyntaxTask::Pattern(pat) => {
                pattern(pat)?;
                match pat {
                    Pat::Ident(p) => {
                        if let Some((_, sub)) = &p.subpat {
                            pending.push(SyntaxTask::Pattern(sub));
                        }
                    }
                    Pat::Tuple(p) => pending.extend(p.elems.iter().rev().map(SyntaxTask::Pattern)),
                    Pat::Slice(p) => pending.extend(p.elems.iter().rev().map(SyntaxTask::Pattern)),
                    Pat::Reference(p) => pending.push(SyntaxTask::Pattern(&p.pat)),
                    Pat::Wild(_) => (),
                    _ => return Err("unsupported local pattern".into()),
                }
            }
            SyntaxTask::Expression(expr) => {
                expression(expr)?;
                match expr {
                    Expr::Path(_) | Expr::Lit(_) | Expr::Continue(_) => (),
                    Expr::Paren(e) => pending.push(SyntaxTask::Expression(&e.expr)),
                    Expr::Unary(e) => pending.push(SyntaxTask::Expression(&e.expr)),
                    Expr::Reference(e) => pending.push(SyntaxTask::Expression(&e.expr)),
                    Expr::Try(e) => pending.push(SyntaxTask::Expression(&e.expr)),
                    Expr::Cast(e) => pending.push(SyntaxTask::Expression(&e.expr)),
                    Expr::Field(e) => pending.push(SyntaxTask::Expression(&e.base)),
                    Expr::Binary(e) => {
                        pending.push(SyntaxTask::Expression(&e.right));
                        pending.push(SyntaxTask::Expression(&e.left));
                    }
                    Expr::Assign(e) => {
                        pending.push(SyntaxTask::Expression(&e.right));
                        pending.push(SyntaxTask::Expression(&e.left));
                    }
                    Expr::Index(e) => {
                        pending.push(SyntaxTask::Expression(&e.index));
                        pending.push(SyntaxTask::Expression(&e.expr));
                    }
                    Expr::Call(e) => {
                        pending.extend(e.args.iter().rev().map(SyntaxTask::Expression));
                        pending.push(SyntaxTask::Expression(&e.func));
                    }
                    Expr::MethodCall(e) => {
                        pending.extend(e.args.iter().rev().map(SyntaxTask::Expression));
                        pending.push(SyntaxTask::Expression(&e.receiver));
                    }
                    Expr::ForLoop(e) => {
                        pending.push(SyntaxTask::Block(&e.body));
                        pending.push(SyntaxTask::Expression(&e.expr));
                        pending.push(SyntaxTask::Pattern(&e.pat));
                    }
                    Expr::If(e) => {
                        if let Some((_, branch)) = &e.else_branch {
                            pending.push(SyntaxTask::Expression(branch));
                        }
                        pending.push(SyntaxTask::Block(&e.then_branch));
                        pending.push(SyntaxTask::Expression(&e.cond));
                    }
                    Expr::Closure(e) => {
                        pending.push(SyntaxTask::Expression(&e.body));
                        pending.extend(e.inputs.iter().rev().map(SyntaxTask::Pattern));
                    }
                    Expr::Block(e) => pending.push(SyntaxTask::Block(&e.block)),
                    Expr::Range(e) => {
                        if let Some(start) = &e.start {
                            pending.push(SyntaxTask::Expression(start));
                        }
                        if let Some(end) = &e.end {
                            pending.push(SyntaxTask::Expression(end));
                        }
                    }
                    Expr::Return(e) => {
                        if let Some(value) = &e.expr {
                            pending.push(SyntaxTask::Expression(value));
                        }
                    }
                    Expr::Array(e) => {
                        pending.extend(e.elems.iter().rev().map(SyntaxTask::Expression))
                    }
                    Expr::Tuple(e) => {
                        pending.extend(e.elems.iter().rev().map(SyntaxTask::Expression))
                    }
                    Expr::Repeat(e) => {
                        pending.push(SyntaxTask::Expression(&e.expr));
                        pending.push(SyntaxTask::Expression(&e.len));
                    }
                    _ => return Err("unsupported local expression".into()),
                }
            }
        }
    }
    Ok(())
}

/// Lower a bounded expression tree without using the host call stack.
pub(crate) fn lower_expression<'a, T>(
    root: &'a Expr,
    children: impl Fn(&'a Expr) -> Result<Vec<&'a Expr>, String>,
    finish: impl Fn(&'a Expr, Vec<T>) -> Result<T, String>,
) -> Result<T, String> {
    let mut pending = vec![(root, false)];
    let mut values = Vec::new();
    let mut visited = 0_usize;
    while let Some((expr, ready)) = pending.pop() {
        visited += 1;
        if visited > 16_384 || pending.len() > 4_096 {
            return Err("import expression exceeds traversal bound".into());
        }
        let operands = children(expr)?;
        if ready {
            let first = values
                .len()
                .checked_sub(operands.len())
                .ok_or("invalid import stack")?;
            let args = values.split_off(first);
            values.push(finish(expr, args)?);
        } else {
            pending.push((expr, true));
            for operand in operands.into_iter().rev() {
                pending.push((operand, false));
            }
        }
    }
    if values.len() != 1 {
        return Err("invalid import result stack".into());
    }
    values.pop().ok_or_else(|| "missing import result".into())
}

/// Render a source-linked Isabelle theory from the exact supplied Rust files.
pub fn render_theory(
    separator_source: &str,
    h1_source: &str,
    parent_source: &str,
    layout_source: &str,
) -> Result<String, String> {
    let layout = tile_layout::translate(layout_source)?;
    verify_geometry(separator_source)?;
    let index = translate(separator_source, "port_index", Contract::Perimeter)?;
    let position = translate(separator_source, "port_position", Contract::PortIndex)?;
    let h1 = h1::parse(h1_source)?.theory();
    let parent = parent::translate(parent_source)?;
    let separator = separator::translate(separator_source)?;
    let counts = counts_full::translate(separator_source)?;
    let crop = crop::translate(separator_source)?;
    let join = join::translate(separator_source)?;
    let joined = joined_full::translate(separator_source)?;
    let center = center_full::translate(separator_source)?;
    Ok(format!(
        "theory Rust_Import\n  imports \"HOL-Library.Word\"\nbegin\n\nunbundle bit_operations_syntax\n\n{layout}\n{index}\n{position}\n{h1}\n{parent}\n{separator}\n{counts}\n{crop}\n{join}\n{joined}\n{center}\nend\n"
    ))
}

#[derive(Clone, Copy)]
pub enum Contract {
    Perimeter,
    PortIndex,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Word,
    Bool,
    Pair,
}

#[derive(Clone)]
enum Op {
    Var(usize),
    Num(u64),
    Add,
    Mul,
    Sub,
    Eq,
    Lt,
    If,
    Pair,
}

struct Node {
    op: Op,
    args: Vec<usize>,
    ty: Ty,
    hol: String,
}

enum Task<'a> {
    Visit(&'a Expr),
    Finish(&'a Expr),
}

fn block_expr(block: &syn::Block) -> Result<&Expr, String> {
    match block.stmts.as_slice() {
        [Stmt::Expr(expr, None)] => Ok(expr),
        _ => Err("only a single tail expression is supported".into()),
    }
}

fn word_type(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident("usize"))
}

fn signature(function: &ItemFn, contract: Contract) -> Result<Vec<String>, String> {
    let sig = &function.sig;
    if !function.attrs.is_empty()
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return Err("unsupported function attributes or signature".into());
    }
    let count = match contract {
        Contract::Perimeter => 2,
        Contract::PortIndex => 1,
    };
    if sig.inputs.len() != count {
        return Err("wrong argument count".into());
    }
    let mut names = Vec::new();
    for arg in &sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err("receiver unsupported".into());
        };
        if !arg.attrs.is_empty() || !word_type(&arg.ty) {
            return Err("unsupported parameter type".into());
        }
        let Pat::Ident(pat) = &*arg.pat else {
            return Err("unsupported binding".into());
        };
        if !pat.attrs.is_empty()
            || pat.by_ref.is_some()
            || pat.mutability.is_some()
            || pat.subpat.is_some()
        {
            return Err("unsupported parameter binding".into());
        }
        let name = pat.ident.to_string();
        if names.contains(&name) {
            return Err("duplicate binding".into());
        }
        names.push(name);
    }
    let ReturnType::Type(_, ty) = &sig.output else {
        return Err("missing return type".into());
    };
    let valid = match contract {
        Contract::Perimeter => word_type(ty),
        Contract::PortIndex => {
            matches!(&**ty, Type::Tuple(t) if t.elems.len() == 2 && t.elems.iter().all(word_type))
        }
    };
    if !valid {
        return Err("unsupported return type".into());
    }
    Ok(names)
}

fn children(expr: &Expr) -> Result<Vec<&Expr>, String> {
    match expr {
        Expr::Path(e)
            if e.attrs.is_empty()
                && e.qself.is_none()
                && e.path.leading_colon.is_none()
                && e.path.segments.len() == 1 =>
        {
            Ok(vec![])
        }
        Expr::Lit(e) if e.attrs.is_empty() => Ok(vec![]),
        Expr::Paren(e) if e.attrs.is_empty() => Ok(vec![&e.expr]),
        Expr::Binary(e) if e.attrs.is_empty() => Ok(vec![&e.left, &e.right]),
        Expr::Tuple(e) if e.attrs.is_empty() && e.elems.len() == 2 => Ok(e.elems.iter().collect()),
        Expr::If(e) if e.attrs.is_empty() => {
            let (_, otherwise) = e.else_branch.as_ref().ok_or("if requires else")?;
            Ok(vec![&e.cond, block_expr(&e.then_branch)?, otherwise])
        }
        Expr::Block(e) if e.attrs.is_empty() && e.label.is_none() => {
            Ok(vec![block_expr(&e.block)?])
        }
        _ => Err("unsupported expression or attributes".into()),
    }
}

fn build(expr: &Expr, names: &[String], last: Option<u64>) -> Result<Vec<Node>, String> {
    let mut tasks = vec![Task::Visit(expr)];
    let mut values: Vec<usize> = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(e) => {
                if tasks.len() + nodes.len() > 2048 {
                    return Err("expression too large".into());
                }
                let parts = children(e)?;
                tasks.push(Task::Finish(e));
                for part in parts.into_iter().rev() {
                    tasks.push(Task::Visit(part));
                }
            }
            Task::Finish(e) => {
                let arity = children(e)?.len();
                if values.len() < arity {
                    return Err("invalid lowering stack".into());
                }
                let args = values.split_off(values.len() - arity);
                let mut term_size = 128_usize;
                for index in &args {
                    let size = nodes.get(*index).ok_or("missing node")?.hol.len();
                    term_size = term_size.checked_add(size).ok_or("term size overflow")?;
                }
                if term_size > 65536 {
                    return Err("generated term too large".into());
                }
                let get = |i: usize| -> Result<&Node, String> {
                    nodes
                        .get(*args.get(i).ok_or("missing operand")?)
                        .ok_or_else(|| "missing node".into())
                };
                let node = match e {
                    Expr::Paren(_) | Expr::Block(_) => {
                        values.push(args[0]);
                        continue;
                    }
                    Expr::Path(p) => {
                        let name = p.path.segments[0].ident.to_string();
                        if !matches!(p.path.segments[0].arguments, syn::PathArguments::None) {
                            return Err("path arguments unsupported".into());
                        }
                        if let Some(n) = last.filter(|_| name == "last") {
                            values.push(nodes.len());
                            nodes.push(Node {
                                op: Op::Num(n),
                                args,
                                ty: Ty::Word,
                                hol: format!("({n} :: 64 word)"),
                            });
                            continue;
                        }
                        let index = names
                            .iter()
                            .position(|n| *n == name)
                            .ok_or("unresolved name")?;
                        Node {
                            op: Op::Var(index),
                            args,
                            ty: Ty::Word,
                            hol: format!("v{index}"),
                        }
                    }
                    Expr::Lit(l) => {
                        let Lit::Int(number) = &l.lit else {
                            return Err("only integer literals supported".into());
                        };
                        if !number.suffix().is_empty() && number.suffix() != "usize" {
                            return Err("unsupported literal type".into());
                        }
                        let n = number.base10_parse::<u64>().map_err(|e| e.to_string())?;
                        Node {
                            op: Op::Num(n),
                            args,
                            ty: Ty::Word,
                            hol: format!("({n} :: 64 word)"),
                        }
                    }
                    Expr::Binary(b) => {
                        let left = get(0)?;
                        let right = get(1)?;
                        if left.ty != Ty::Word || right.ty != Ty::Word {
                            return Err("binary operand types".into());
                        }
                        let (op, symbol, ty) = match b.op {
                            BinOp::Mul(_) if last.is_some() => (Op::Mul, "*", Ty::Word),
                            BinOp::Add(_) => (Op::Add, "+", Ty::Word),
                            BinOp::Sub(_) => (Op::Sub, "-", Ty::Word),
                            BinOp::Eq(_) => (Op::Eq, "=", Ty::Bool),
                            BinOp::Lt(_) => (Op::Lt, "<", Ty::Bool),
                            _ => return Err("unsupported binary operator".into()),
                        };
                        let hol = format!("({} {symbol} {})", left.hol, right.hol);
                        Node { op, args, ty, hol }
                    }
                    Expr::Tuple(_) => {
                        let left = get(0)?;
                        let right = get(1)?;
                        if left.ty != Ty::Word || right.ty != Ty::Word {
                            return Err("tuple types".into());
                        }
                        let hol = format!("({}, {})", left.hol, right.hol);
                        Node {
                            op: Op::Pair,
                            args,
                            ty: Ty::Pair,
                            hol,
                        }
                    }
                    Expr::If(_) => {
                        let cond = get(0)?;
                        let yes = get(1)?;
                        let no = get(2)?;
                        if cond.ty != Ty::Bool || yes.ty != no.ty {
                            return Err("if types".into());
                        }
                        let hol = format!("(if {} then {} else {})", cond.hol, yes.hol, no.hol);
                        let ty = yes.ty;
                        Node {
                            op: Op::If,
                            args,
                            ty,
                            hol,
                        }
                    }
                    _ => return Err("unsupported lowering".into()),
                };
                nodes.push(node);
                values.push(nodes.len() - 1);
            }
        }
    }
    if values.len() != 1 || nodes.len() > 4096 {
        return Err("invalid or oversized expression".into());
    }
    Ok(nodes)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Word(u64),
    Bool(bool),
    Pair(u64, u64),
}
enum Eval {
    Visit(usize),
    Finish(usize),
    Branch(usize),
}

fn evaluate(nodes: &[Node], vars: &[u64]) -> Result<Value, String> {
    let root = nodes.len().checked_sub(1).ok_or("empty expression")?;
    let mut tasks = vec![Eval::Visit(root)];
    let mut stack: Vec<Value> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Eval::Visit(i) => {
                let node = nodes.get(i).ok_or("bad node")?;
                match node.op {
                    Op::Var(n) => stack.push(Value::Word(*vars.get(n).ok_or("bad variable")?)),
                    Op::Num(n) => stack.push(Value::Word(n)),
                    Op::If => {
                        tasks.push(Eval::Branch(i));
                        tasks.push(Eval::Visit(node.args[0]));
                    }
                    _ => {
                        tasks.push(Eval::Finish(i));
                        for arg in node.args.iter().rev() {
                            tasks.push(Eval::Visit(*arg));
                        }
                    }
                }
            }
            Eval::Branch(i) => {
                let Some(Value::Bool(condition)) = stack.pop() else {
                    return Err("bad condition".into());
                };
                tasks.push(Eval::Visit(nodes[i].args[if condition { 1 } else { 2 }]));
            }
            Eval::Finish(i) => {
                let Some(Value::Word(b)) = stack.pop() else {
                    return Err("bad operand".into());
                };
                let Some(Value::Word(a)) = stack.pop() else {
                    return Err("bad operand".into());
                };
                let value = match nodes[i].op {
                    Op::Mul => Value::Word(a.checked_mul(b).ok_or("multiplication overflow")?),
                    Op::Add => Value::Word(a.checked_add(b).ok_or("addition overflow")?),
                    Op::Sub => Value::Word(a.checked_sub(b).ok_or("subtraction overflow")?),
                    Op::Eq => Value::Bool(a == b),
                    Op::Lt => Value::Bool(a < b),
                    Op::Pair => Value::Pair(a, b),
                    _ => return Err("bad operation".into()),
                };
                stack.push(value);
            }
        }
    }
    if stack.len() != 1 {
        return Err("invalid evaluation stack".into());
    }
    stack.pop().ok_or_else(|| "missing result".into())
}

fn parse_donor(source: &str, name: &str, contract: Contract) -> Result<Vec<Node>, String> {
    if usize::BITS != 64 {
        return Err("import requires a 64-bit Rust usize target".into());
    }
    if !matches!(
        (name, contract),
        ("port_index", Contract::Perimeter) | ("port_position", Contract::PortIndex)
    ) {
        return Err("unknown import contract".into());
    }
    if source.len() > 1_000_000 {
        return Err("source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for attr in &file.attrs {
        if !attr.path().is_ident("doc")
            || !matches!(&attr.meta, syn::Meta::NameValue(m) if matches!(&m.value, Expr::Lit(e) if matches!(e.lit, Lit::Str(_))))
        {
            return Err("unsupported file attribute".into());
        }
    }
    for item in &file.items {
        match item {
            Item::Use(u)
                if known_scalar_import(&u.tree)
                    && u.attrs.is_empty()
                    && u.leading_colon.is_none() => {}
            Item::Use(_) | Item::ExternCrate(_) | Item::Macro(_) | Item::Verbatim(_) => {
                return Err("unresolved module-level import or macro".into());
            }
            Item::Type(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::Struct(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::Enum(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::Union(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::Trait(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::TraitAlias(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::Mod(x) if x.ident == "usize" => return Err("shadowed primitive".into()),
            Item::ForeignMod(_) => return Err("foreign declarations unsupported".into()),
            _ => (),
        }
    }
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let function = functions.next().ok_or("missing donor")?;
    if functions.next().is_some() {
        return Err("ambiguous donor".into());
    }
    let names = signature(function, contract)?;
    let body = block_expr(&function.block)?;
    let nodes = match contract {
        Contract::Perimeter => tile_layout::port_nodes(body, &names)?,
        Contract::PortIndex => build(body, &names, None)?,
    };
    let root = nodes.last().ok_or("empty body")?;
    let expected = match contract {
        Contract::Perimeter => Ty::Word,
        Contract::PortIndex => Ty::Pair,
    };
    if root.ty != expected {
        return Err("return expression type mismatch".into());
    }
    match contract {
        Contract::PortIndex => {
            for i in 0..36 {
                evaluate(&nodes, &[i])?;
            }
        }
        Contract::Perimeter => {
            for x in 0..10 {
                for y in 0..10 {
                    if x == 0 || x == 9 || y == 0 || y == 9 {
                        evaluate(&nodes, &[x, y])?;
                    }
                }
            }
        }
    }
    Ok(nodes)
}

pub fn translate(source: &str, name: &str, contract: Contract) -> Result<String, String> {
    let nodes = parse_donor(source, name, contract)?;
    let root = nodes.last().ok_or("empty body")?;
    let (arguments, result, binders) = match contract {
        Contract::Perimeter => (
            r"64 word \<Rightarrow> 64 word \<Rightarrow> 64 word",
            "v0 v1",
            "0 <= x,y <= 9 and x=0 or x=9 or y=0 or y=9",
        ),
        Contract::PortIndex => (
            r"64 word \<Rightarrow> 64 word \<times> 64 word",
            "v0",
            "0 <= index < 36",
        ),
    };
    Ok(format!(
        "(* source: src/hashlife/scheduler/packed_parent/separator.rs::{name}; contract: {binders}; usize = 64 bits *)\ndefinition rust_{name} :: \"{arguments}\" where\n  \"rust_{name} {result} = {}\"\n",
        root.hol
    ))
}

/// Independent finite geometry oracle; not a substitute for an Isabelle proof.
pub fn verify_geometry(source: &str) -> Result<(), String> {
    let index = parse_donor(source, "port_index", Contract::Perimeter)?;
    let position = parse_donor(source, "port_position", Contract::PortIndex)?;
    let mut ring = Vec::new();
    for x in 0_u64..10 {
        ring.push((x, 0));
    }
    for y in 1_u64..10 {
        ring.push((9, y));
    }
    for x in (0_u64..9).rev() {
        ring.push((x, 9));
    }
    for y in (1_u64..9).rev() {
        ring.push((0, y));
    }
    for (i, &(x, y)) in ring.iter().enumerate() {
        let i = u64::try_from(i).map_err(|e| e.to_string())?;
        if evaluate(&position, &[i])? != Value::Pair(x, y)
            || evaluate(&index, &[x, y])? != Value::Word(i)
        {
            return Err(format!("geometry differs at port {i}"));
        }
    }
    Ok(())
}

fn known_scalar_import(tree: &syn::UseTree) -> bool {
    let mut cursor = tree;
    for expected in ["crate", "hashlife", "kernels"] {
        match cursor {
            syn::UseTree::Path(path) if path.ident == expected => cursor = &path.tree,
            _ => return false,
        }
    }
    matches!(cursor, syn::UseTree::Name(name) if name.ident == "scalar_h1")
}

#[path = "spatial/spatial_jump.rs"]
pub mod spatial_jump;

#[path = "separator/candidate_four_tick.rs"]
pub mod candidate_four_tick;

#[path = "spatial/spatial_method.rs"]
mod spatial_method;
#[path = "spatial/spatial_overlap.rs"]
pub mod spatial_overlap;

#[path = "faq/faq_reader.rs"]
pub mod faq_reader;

#[path = "d4/d4_carrier.rs"]
pub mod d4_carrier;

#[path = "gc/gc_task_slots.rs"]
pub mod gc_task_slots;

#[path = "d4/d4_shape_bytes.rs"]
pub mod d4_shape_bytes;

#[path = "d4/d4_group_probe.rs"]
pub mod d4_group_probe;

#[path = "scheduler/active_answer.rs"]
pub mod active_answer;

#[path = "packed/eight_crop.rs"]
pub mod eight_crop;

#[path = "faq/marked_parent_arithmetic.rs"]
mod marked_parent_arithmetic;
#[path = "faq/marked_parent_ordered.rs"]
pub mod marked_parent_ordered;

/// Reject declarations and imports that shadow primitive names used by a typed donor.
pub(crate) fn check_rust_namespace(file: &syn::File, reserved: &[&str]) -> Result<(), String> {
    check_rust_namespace_allow(file, reserved, &[])
}

pub(crate) fn check_rust_namespace_allow(
    file: &syn::File,
    reserved: &[&str],
    allowed: &[(&str, &str)],
) -> Result<(), String> {
    use syn::Item;
    for item in &file.items {
        let declared = match item {
            Item::Fn(x) => Some((&x.sig.ident, "fn")),
            Item::Const(x) => Some((&x.ident, "const")),
            Item::Static(x) => Some((&x.ident, "static")),
            Item::Type(x) => Some((&x.ident, "type")),
            Item::Struct(x) => Some((&x.ident, "struct")),
            Item::Enum(x) => Some((&x.ident, "enum")),
            Item::Union(x) => Some((&x.ident, "union")),
            Item::Trait(x) => Some((&x.ident, "trait")),
            Item::TraitAlias(x) => Some((&x.ident, "trait_alias")),
            Item::Mod(x) => Some((&x.ident, "mod")),
            _ => None,
        };
        if declared.is_some_and(|(n, kind)| {
            reserved.iter().any(|r| n == *r)
                && !allowed
                    .iter()
                    .any(|(a, expected)| n == *a && kind == *expected)
        }) || matches!(
            item,
            Item::Macro(_) | Item::ExternCrate(_) | Item::ForeignMod(_) | Item::Verbatim(_)
        ) {
            return Err("Rust namespace shadow".into());
        }
        if let Item::Use(u) = item {
            let mut pending = vec![&u.tree];
            while let Some(tree) = pending.pop() {
                match tree {
                    syn::UseTree::Path(p) => pending.push(&p.tree),
                    syn::UseTree::Group(g) => pending.extend(&g.items),
                    syn::UseTree::Name(n) if reserved.iter().any(|r| n.ident == *r) => {
                        return Err("Rust import shadow".into());
                    }
                    syn::UseTree::Rename(n) if reserved.iter().any(|r| n.rename == *r) => {
                        return Err("Rust import shadow".into());
                    }
                    syn::UseTree::Glob(_) => return Err("Rust glob import".into()),
                    _ => (),
                }
            }
        }
    }
    Ok(())
}

#[path = "faq/parent_polynomial.rs"]
pub mod parent_polynomial;

#[path = "faq/parent_modpow.rs"]
mod parent_modpow;

#[path = "faq/parent_matrix_power.rs"]
pub mod parent_matrix_power;

#[path = "faq/parent_jets.rs"]
mod parent_jets;

#[path = "encoded/encoded_session.rs"]
pub mod encoded_session;

#[path = "sat/miter_dispatch.rs"]
pub mod miter_dispatch;
#[path = "sat/miter_tri.rs"]
pub mod miter_tri;
#[path = "sat/packet_correlated.rs"]
pub mod packet_correlated;
#[path = "sat/packet_precision.rs"]
pub mod packet_precision;
#[path = "sat/packet_product.rs"]
pub mod packet_product;
#[path = "sat/packet_recovery.rs"]
pub mod packet_recovery;
#[path = "sat/packet_verifier.rs"]
pub mod packet_verifier;
