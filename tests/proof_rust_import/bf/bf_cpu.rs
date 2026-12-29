//! Narrow source import of the QFTASM primitive instruction sequences.
use syn::{Expr, Item, Pat, Stmt, visit::Visit};

#[derive(Default)]
struct Matches<'a> {
    matches: Vec<&'a syn::ExprMatch>,
}
impl<'ast> Visit<'ast> for Matches<'ast> {
    fn visit_expr_match(&mut self, value: &'ast syn::ExprMatch) {
        if matches!(value.expr.as_ref(), Expr::Path(p) if p.qself.is_none() && p.path.is_ident("node"))
        {
            self.matches.push(value);
        }
        syn::visit::visit_expr_match(self, value);
    }
}
fn commands(block: &syn::Block) -> Result<Vec<String>, String> {
    let mut result = Vec::new();
    for stmt in &block.stmts {
        let Stmt::Expr(Expr::Try(t), Some(_)) = stmt else {
            return Err("unsupported instruction statement".into());
        };
        let Expr::Call(call) = t.expr.as_ref() else {
            return Err("instruction call".into());
        };
        if *call.func != syn::parse_quote!(emit)
            || call.args.len() != 2
            || call.args[0] != syn::parse_quote!(&mut code)
        {
            return Err("instruction target".into());
        }
        let Expr::MethodCall(into) = &call.args[1] else {
            return Err("literal instruction".into());
        };
        if into.method != "into" || !into.args.is_empty() {
            return Err("instruction conversion".into());
        }
        let Expr::Lit(lit) = into.receiver.as_ref() else {
            return Err("instruction string".into());
        };
        let syn::Lit::Str(s) = &lit.lit else {
            return Err("instruction literal".into());
        };
        let op = s.value();
        if !op
            .bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b' ')
        {
            return Err("opcode is outside the QFT literal alphabet".into());
        }
        result.push(op);
    }
    Ok(result)
}
fn arm_block<'a>(arms: &'a [&syn::Arm], name: &str) -> Result<&'a syn::Block, String> {
    let is_variant = |path: &syn::Path| {
        path.leading_colon.is_none()
            && path.segments.len() == 2
            && path.segments[0].ident == "BfIr"
            && path.segments[1].ident == name
            && path.segments.iter().all(|s| s.arguments.is_empty())
    };
    let mut found = arms.iter().filter(|a| match &a.pat {
        Pat::TupleStruct(p) => is_variant(&p.path),
        Pat::Path(p) => is_variant(&p.path),
        _ => false,
    });
    let arm = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some() || !arm.attrs.is_empty() {
        return Err("ambiguous BF arm".into());
    }
    match arm.body.as_ref() {
        Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => Ok(&b.block),
        _ => Err("BF arm body".into()),
    }
}
fn list(xs: &[String]) -> String {
    format!(
        "[{}]",
        xs.iter()
            .map(|s| format!("''{s}''"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}
/// Bind emitted opcodes and the bounded arithmetic projection. Physical execution
/// and the semantics of arbitrary nested loops remain separate obligations.
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fns = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "emit_qftasm" => Some(f),
        _ => None,
    });
    let f = fns.next().ok_or("lowerer missing")?;
    let signature: syn::Signature = syn::parse_quote!(
        fn emit_qftasm(program: &[BfIr]) -> Result<String, String>
    );
    if fns.next().is_some()
        || f.vis != syn::parse_quote!(pub)
        || f.sig != signature
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("ambiguous lowerer".into());
    }
    let mut visitor = Matches::default();
    visitor.visit_block(&f.block);
    if visitor.matches.len() != 1 {
        return Err("ambiguous node dispatch".into());
    }
    let arms: Vec<_> = visitor.matches[0].arms.iter().collect();
    if arms.len() != 6
        || !matches!(arms[5].pat, Pat::Wild(_))
        || !visitor.matches[0].attrs.is_empty()
    {
        return Err("unsupported BF dispatch arm".into());
    }
    let expected_patterns: [Pat; 3] = [
        syn::parse_quote!(BfIr::MovePtr(n)),
        syn::parse_quote!(BfIr::Add(n)),
        syn::parse_quote!(BfIr::Loop(body)),
    ];
    for expected in expected_patterns {
        if !arms.iter().any(|a| a.pat == expected) {
            return Err("BF operand binding changed".into());
        }
    }
    let refusal: Expr =
        syn::parse_quote!(return Err("QFTASM lowering requires primitive parsed BF IR".into()));
    if !arms
        .iter()
        .any(|a| matches!(&a.pat, Pat::Wild(_)) && *a.body == refusal && a.attrs.is_empty())
    {
        return Err("missing unsupported-IR refusal".into());
    }
    let pointer = arm_block(&arms, "MovePtr")?;
    let add = arm_block(&arms, "Add")?;
    let pointer_expected: syn::Block = syn::parse_quote!({
        let delta = u16::try_from(n.rem_euclid(64)).or_invariant("bounded tape offset");
        emit(&mut code, "SUB A1 32 1".into())?;
        emit(&mut code, format!("ADD A1 {delta} 1"))?;
        emit(&mut code, "ANT A1 65472 1".into())?;
        emit(&mut code, "ADD A1 32 1".into())?;
    });
    let add_expected: syn::Block = syn::parse_quote!({
        emit(&mut code, format!("ADD B1 {} A1", n.rem_euclid(256)))?;
        emit(&mut code, "ANT B1 65280 A1".into())?;
    });
    if pointer.stmts != pointer_expected.stmts || add.stmts != add_expected.stmts {
        return Err("unsupported pointer or cell arithmetic".into());
    }
    let loop_arm = arm_block(&arms, "Loop")?;
    let loop_expected: syn::Block = syn::parse_quote!({
        let top = code.len();
        let branch = emit(&mut code, "MNZ B1 0 0".into())?;
        let exit = emit(&mut code, "MNZ 128 0 0".into())?;
        let body_start = code.len();
        stack.push(Frame::Close {
            top,
            branch,
            exit,
            body_start,
        });
        stack.push(Frame::Sequence {
            nodes: body,
            next: 0,
            in_loop: true,
        });
    });
    if loop_arm.stmts != loop_expected.stmts {
        return Err("loop entry changed".into());
    }
    let input_expected: syn::Block = syn::parse_quote!({
        if in_loop {
            return Err("QFTASM I/O inside loops is unsupported".into());
        }
        inputs += 1;
        emit(&mut code, "MNZ 128 A3 A1".into())?;
    });
    if arm_block(&arms, "Input")?.stmts != input_expected.stmts {
        return Err("input guard or address changed".into());
    }
    let output = arm_block(&arms, "Output")?;
    // The two guard/counter statements are checked independently of the opcode.
    if output.stmts.len() != 3
        || output.stmts[0]
            != syn::parse_quote!(if in_loop {
                return Err("QFTASM I/O inside loops is unsupported".into());
            })
        || output.stmts[1] != syn::parse_quote!(outputs += 1;)
    {
        return Err("output guard or counter changed".into());
    }
    let output_code = commands(&syn::Block {
        brace_token: output.brace_token,
        stmts: output.stmts[2..].to_vec(),
    })?;
    let stmts = &f.block.stmts;
    if stmts.len() != 14
        || stmts[0] != syn::parse_quote!(let mut code = Vec::<String>::new();)
        || stmts[1] != syn::parse_quote!(let mut inputs = 0;)
        || stmts[2] != syn::parse_quote!(let mut outputs = 0;)
        || stmts[6]
            != syn::parse_quote!(let mut stack = vec![Frame::Sequence { nodes: program, next: 0, in_loop: false, }];)
    {
        return Err("unexpected lowering traversal initialization".into());
    }
    let Stmt::Expr(Expr::While(w), None) = &stmts[7] else {
        return Err("missing lowering traversal".into());
    };
    let expected_condition: Expr = syn::parse_quote!(let Some(frame) = stack.pop());
    if *w.cond != expected_condition || w.label.is_some() || w.body.stmts.len() != 1 {
        return Err("unsupported traversal".into());
    }
    let Stmt::Expr(Expr::Match(frame_match), None) = &w.body.stmts[0] else {
        return Err("missing frame dispatch".into());
    };
    if *frame_match.expr != syn::parse_quote!(frame)
        || frame_match.arms.len() != 2
        || !frame_match.attrs.is_empty()
        || !w.attrs.is_empty()
    {
        return Err("frame dispatch changed".into());
    }
    let close = frame_match
        .arms
        .iter()
        .find(|arm| {
            arm.attrs.is_empty()
                && arm.pat
                    == syn::parse_quote!(Frame::Close {
                        top,
                        branch,
                        exit,
                        body_start,
                    })
        })
        .ok_or("close frame")?;
    let Expr::Block(close_body) = close.body.as_ref() else {
        return Err("close frame body".into());
    };
    let close_expected: syn::Block = syn::parse_quote!({
        emit(&mut code, format!("MNZ 128 {} 0", top - 1))?;
        let end = code.len();
        code[branch] = format!("MNZ B1 {} 0", body_start - 1);
        code[exit] = format!("MNZ 128 {} 0", end - 1);
    });
    if !close_body.attrs.is_empty() || close_body.block.stmts != close_expected.stmts {
        return Err("loop close changed".into());
    }
    let sequence = frame_match
        .arms
        .iter()
        .find(|arm| {
            arm.attrs.is_empty()
                && arm.pat
                    == syn::parse_quote!(Frame::Sequence {
                        nodes,
                        next,
                        in_loop,
                    })
        })
        .ok_or("sequence frame")?;
    let Expr::Block(sequence_body) = sequence.body.as_ref() else {
        return Err("sequence body".into());
    };
    let expected_first: Stmt =
        syn::parse_quote!(let Some(node) = nodes.get(next) else { continue; };);
    let expected_second: Stmt =
        syn::parse_quote!(stack.push(Frame::Sequence { nodes, next: next + 1, in_loop, }););
    if !sequence_body.attrs.is_empty()
        || sequence_body.block.stmts.len() != 3
        || sequence_body.block.stmts[0] != expected_first
        || sequence_body.block.stmts[1] != expected_second
        || !matches!(&sequence_body.block.stmts[2], Stmt::Expr(Expr::Match(m), None) if m == visitor.matches[0])
    {
        return Err("sequence traversal changed".into());
    }
    let start = stmts
        .iter()
        .position(|s| *s == syn::parse_quote!(emit(&mut code, "MNZ 128 32 1".into())?;))
        .ok_or("startup")?;
    #[rustfmt::skip]
    let end = stmts
        .iter()
        .position(|s| {
            *s == syn::parse_quote!(if inputs != 1 || outputs != 1 {
                return Err(
                    "QFTASM sector requires exactly one input and one output instruction".into()
                );
            })
        })
        .ok_or("I/O guard")?;
    if start != 5 || end != 8 || end + 2 >= stmts.len() {
        return Err("startup/termination ordering".into());
    }
    let suffix: syn::Block = syn::parse_quote!({
        let unique: std::collections::HashSet<_> = code.iter().collect();
        if unique.len() > 1024 {
            return Err("QFTASM program exceeds 10-bit instruction table".into());
        }
        Ok(code
            .iter()
            .enumerate()
            .map(|(i, op)| format!("{i}. {op}\n"))
            .collect())
    });
    if stmts[end + 3..] != suffix.stmts {
        return Err("instruction table guard or ROM emission changed".into());
    }
    let termination = commands(&syn::Block {
        brace_token: f.block.brace_token,
        stmts: stmts[end + 1..end + 3].to_vec(),
    })?;
    if output_code.len() != 1 || termination.len() != 2 {
        return Err("instruction count".into());
    }
    // Each emit appends one non-operation instruction, validated as Rust AST.
    let emit = stmts
        .iter()
        .find_map(|s| match s {
            Stmt::Item(Item::Fn(e)) if e.sig.ident == "emit" => Some(e),
            _ => None,
        })
        .ok_or("emit helper")?;
    let expected: syn::Block = syn::parse_quote!({
        if code.len() >= 4094 {
            return Err("QFTASM program exceeds 12-bit ROM".into());
        }
        let i = code.len();
        code.push(op);
        code.push("MNZ 0 0 0".into());
        Ok(i)
    });
    let expected_signature: syn::Signature =
        syn::parse_quote!(fn emit(code: &mut Vec<String>, op: String) -> Result<usize, String>);
    if !emit.attrs.is_empty() || emit.sig != expected_signature || *emit.block != expected {
        return Err("instruction emission semantics changed".into());
    }
    // The matched emit helper appends an instruction and its delay slot.
    // The two placeholders precede the body, then Close appends a jump
    // and patches each PC operand to its destination minus one.
    let stride = emit
        .block
        .stmts
        .iter()
        .filter(|stmt| {
            matches!(
                stmt, Stmt::Expr(Expr::MethodCall(call), Some(_)) if call.method == "push"
            )
        })
        .count();
    let placeholders = loop_arm.stmts.iter().filter(|stmt| matches!(
        stmt, Stmt::Local(local) if local.init.as_ref().is_some_and(|init| matches!(*init.expr, Expr::Try(_)))
    )).count();
    let header = stride * placeholders;
    let loop_ops = format!(
        r#"definition rust_bf_loop_rom :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> nat) list" where
  "rust_bf_loop_rom loop_pc body_words cell =
     [(loop_pc, cell, loop_pc + {header} - 1), (loop_pc + 1, 0, 0),
      (loop_pc + {stride}, 128, loop_pc + {header} + body_words + {stride} - 1), (loop_pc + {stride} + 1, 0, 0),
      (loop_pc + {header} + body_words, 128, loop_pc - 1), (loop_pc + {header} + body_words + 1, 0, 0)]"
"#
    );
    Ok(format!(
        "{loop_ops}definition rust_bf_pointer_offset :: \"int \\<Rightarrow> int \\<Rightarrow> int\" where \"rust_bf_pointer_offset x n = (x + n mod 64) mod 64\"\ndefinition rust_bf_cell_value :: \"int \\<Rightarrow> int \\<Rightarrow> int\" where \"rust_bf_cell_value x n = (x + n mod 256) mod 256\"\ndefinition rust_bf_output_ops :: \"string list\" where \"rust_bf_output_ops = {}\"\ndefinition rust_bf_final_ops :: \"string list\" where \"rust_bf_final_ops = {}\"\n",
        list(&output_code),
        list(&termination)
    ))
}
