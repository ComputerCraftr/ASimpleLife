//! Lower the reserved producer's per-tick 2x2 cache. A pending join
//! has not returned a node, and a failed join must not publish its value.
use syn::{Expr, Stmt, parse_quote};

pub(super) fn lower(arm: &syn::Arm) -> Result<String, String> {
    let Expr::Block(block) = arm.body.as_ref() else {
        return Err("reserved crop block".into());
    };
    let Some(Stmt::Expr(Expr::If(branch), None)) = block.block.stmts.first() else {
        return Err("missing crop cursor".into());
    };
    let Some(Stmt::Local(binding)) = branch.then_branch.stmts.get(5) else {
        return Err("missing crop leaves".into());
    };
    let Some(Expr::MethodCall(map)) = binding.init.as_ref().map(|i| i.expr.as_ref()) else {
        return Err("missing crop leaf map".into());
    };
    let Expr::Array(shifts) = map.receiver.as_ref() else {
        return Err("nonliteral crop leaf order".into());
    };
    if !shifts.attrs.is_empty() || shifts.elems.len() != 4 {
        return Err("crop leaf count".into());
    }
    let mut order = Vec::new();
    for shift in &shifts.elems {
        let Expr::Lit(syn::ExprLit {
            attrs,
            lit: syn::Lit::Int(n),
            ..
        }) = shift
        else {
            return Err("invalid crop leaf index".into());
        };
        let n_value = n.base10_parse::<usize>().map_err(|e| e.to_string())?;
        if !attrs.is_empty() || !n.suffix().is_empty() || n_value >= 4 {
            return Err("unsupported crop leaf index".into());
        }
        order.push(n_value.to_string());
    }
    let expected: Expr = parse_quote!({
        if *next < 4 {
            let masks = crop_nibbles(*bits);
            while *next < 4 {
                let Some(node) = scratch.nibbles[masks[*next]] else {
                    break;
                };
                children[*next] = node;
                *next += 1;
            }
            if *next == 4 {
                continue;
            }
            let nibble = masks[*next];
            let choices = [engine.dead_leaf, engine.live_leaf];
            let leaves = #shifts.map(|shift| choices[(nibble >> shift) & 1]);
            let join = scratch.join.get_or_insert_with(|| {
                crate::hashlife::node::join_preflight::ReservedJoin::new(engine, leaves)
            });
            let value = join.poll(engine, &mut budget)?;
            scratch.join = None;
            if !engine.allocation_failed() {
                scratch.nibbles[nibble] = Some(value);
            }
            children[*next] = value;
            *next += 1;
        } else {
            let join = scratch.join.get_or_insert_with(|| {
                crate::hashlife::node::join_preflight::ReservedJoin::new(engine, *children,)
            });
            let node = join.poll(engine, &mut budget)?;
            scratch.join = None;
            if !engine.allocation_failed() && *bits == 0 {
                scratch.empty_levels[2] = Some(node);
            }
            self.next += 1;
            self.phase = BuildPhase::Carry { node, depth: 0, path: *index, };
        }
        if engine.allocation_failed() {
            return None;
        }
    });
    // The staged variant requests bounded growth before polling the same
    // join. Keep both exact syntax alternatives; no other crop operation is
    // permitted to change.
    struct AddGrowth(usize);
    impl syn::visit_mut::VisitMut for AddGrowth {
        fn visit_expr_closure_mut(&mut self, closure: &mut syn::ExprClosure) {
            let inputs: [Expr; 2] = [parse_quote!(leaves), parse_quote!(*children)];
            for (index, input) in inputs.into_iter().enumerate() {
                let original: Expr = if index == 0 {
                    parse_quote!(crate::hashlife::node::join_preflight::ReservedJoin::new(engine, #input))
                } else {
                    parse_quote!(crate::hashlife::node::join_preflight::ReservedJoin::new(engine, #input,))
                };
                let expected: Expr = parse_quote!({ #original });
                if *closure.body == expected {
                    *closure.body = parse_quote!({
                        let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(engine, #input,);
                        join.enable_bounded_growth();
                        join
                    });
                    self.0 += 1;
                    return;
                }
            }
            syn::visit_mut::visit_expr_closure_mut(self, closure);
        }
    }
    let mut staged = expected.clone();
    let mut growth = AddGrowth(0);
    syn::visit_mut::VisitMut::visit_expr_mut(&mut growth, &mut staged);
    if growth.0 != 2 || (*arm.body != expected && *arm.body != staged) {
        return Err("changed reserved crop lookup or publication".into());
    }
    Ok(format!(
        r#"definition rust_crop_leaf :: "16 word \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_crop_leaf key i = bit key ([{}] ! i)"
definition rust_crop_fill :: "(16 word \<Rightarrow> 'a option) \<Rightarrow> 16 word \<Rightarrow> 'a option \<Rightarrow> bool \<Rightarrow> (16 word \<Rightarrow> 'a option)" where
  "rust_crop_fill cache key ready failed =
    (case ready of None \<Rightarrow> cache | Some node \<Rightarrow>
      if failed then cache else cache(key := Some node))"
fun rust_crop_hits :: "(16 word \<Rightarrow> 'a option) \<Rightarrow> 16 word \<Rightarrow> nat list \<Rightarrow> (nat \<times> 'a) list" where
  "rust_crop_hits cache bits [] = []"
| "rust_crop_hits cache bits (q # qs) =
    (case cache (rust_reserved_nibble bits q) of None \<Rightarrow> []
     | Some node \<Rightarrow> (q,node) # rust_crop_hits cache bits qs)"
"#,
        order.join(", ")
    ))
}
