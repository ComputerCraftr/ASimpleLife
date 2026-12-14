//! Conservative alpha normalization of locally bound values.
//!
//! Unknown binding syntax falls back to exact syntax; paths and members are
//! never renamed unless an unqualified expression resolves to a local binding.
use quote::ToTokens;
use std::collections::HashMap;
use syn::visit_mut::{self, VisitMut};
use syn::{Block, Expr, FnArg, Ident, Local, Pat, Signature};

const PREFIX: &str = "__source_policy_local_";

#[derive(Default)]
struct Normalizer {
    scopes: Vec<HashMap<String, Ident>>,
    next: usize,
    unsupported: bool,
}

impl Normalizer {
    fn enter(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn leave(&mut self) {
        self.scopes.pop();
    }

    fn binding(&mut self, pattern: &mut Pat, refutable: bool) {
        let mut pending = vec![pattern];
        while let Some(pattern) = pending.pop() {
            match pattern {
                Pat::Ident(pattern)
                    if !refutable
                        || pattern.by_ref.is_some()
                        || pattern.mutability.is_some()
                        || pattern.subpat.is_some() =>
                {
                    let normalized =
                        Ident::new(&format!("{PREFIX}{}", self.next), pattern.ident.span());
                    self.next += 1;
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert(pattern.ident.to_string(), normalized.clone());
                        pattern.ident = normalized;
                        if let Some((_, nested)) = &mut pattern.subpat {
                            pending.push(nested);
                        }
                    } else {
                        self.unsupported = true;
                    }
                }
                Pat::Tuple(pattern) => pending.extend(pattern.elems.iter_mut().rev()),
                Pat::TupleStruct(pattern) => pending.extend(pattern.elems.iter_mut().rev()),
                Pat::Slice(pattern) => pending.extend(pattern.elems.iter_mut().rev()),
                Pat::Type(pattern) => pending.push(&mut pattern.pat),
                Pat::Reference(pattern) => pending.push(&mut pattern.pat),
                Pat::Paren(pattern) => pending.push(&mut pattern.pat),
                Pat::Wild(_) | Pat::Lit(_) | Pat::Path(_) | Pat::Range(_) | Pat::Rest(_) => {}
                _ => self.unsupported = true,
            }
        }
    }
}

impl VisitMut for Normalizer {
    fn visit_block_mut(&mut self, block: &mut Block) {
        self.enter();
        for stmt in &mut block.stmts {
            self.visit_stmt_mut(stmt);
        }
        self.leave();
    }

    fn visit_local_mut(&mut self, local: &mut Local) {
        if !local.attrs.is_empty() {
            self.unsupported = true;
        }
        if let Some(init) = &mut local.init {
            self.visit_expr_mut(&mut init.expr);
            if let Some((_, diverge)) = &mut init.diverge {
                self.visit_expr_mut(diverge);
            }
        }
        let refutable = local
            .init
            .as_ref()
            .is_some_and(|init| init.diverge.is_some());
        self.binding(&mut local.pat, refutable);
    }

    fn visit_expr_path_mut(&mut self, path: &mut syn::ExprPath) {
        if path.qself.is_none()
            && path.path.leading_colon.is_none()
            && path.path.segments.len() == 1
        {
            let segment = &mut path.path.segments[0];
            if matches!(segment.arguments, syn::PathArguments::None) {
                let original = segment.ident.to_string();
                if let Some(normalized) = self.scopes.iter().rev().find_map(|s| s.get(&original)) {
                    segment.ident = normalized.clone();
                } else if original.starts_with(PREFIX) {
                    self.unsupported = true;
                }
            }
        }
    }

    fn visit_field_value_mut(&mut self, field: &mut syn::FieldValue) {
        if field.colon_token.is_none() {
            // Shorthand encodes both a field name and a value binding. Retain
            // the member spelling while normalizing only the value expression.
            field.colon_token = Some(Default::default());
        }
        self.visit_expr_mut(&mut field.expr);
    }

    fn visit_expr_for_loop_mut(&mut self, expr: &mut syn::ExprForLoop) {
        self.visit_expr_mut(&mut expr.expr);
        self.enter();
        self.binding(&mut expr.pat, false);
        self.visit_block_mut(&mut expr.body);
        self.leave();
    }

    fn visit_expr_closure_mut(&mut self, expr: &mut syn::ExprClosure) {
        self.enter();
        for pattern in &mut expr.inputs {
            self.binding(pattern, false);
        }
        self.visit_expr_mut(&mut expr.body);
        self.leave();
    }

    fn visit_expr_match_mut(&mut self, expr: &mut syn::ExprMatch) {
        self.visit_expr_mut(&mut expr.expr);
        for arm in &mut expr.arms {
            self.enter();
            // A bare name in a refutable pattern may resolve to a constant.
            if let Pat::Guard(guard) = &mut arm.pat {
                self.binding(&mut guard.pat, true);
                self.visit_expr_mut(&mut guard.guard);
            } else {
                self.binding(&mut arm.pat, true);
            }
            self.visit_expr_mut(&mut arm.body);
            self.leave();
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Let(_) | Expr::Macro(_) | Expr::Verbatim(_)) {
            self.unsupported = true;
            return;
        }
        visit_mut::visit_expr_mut(self, expr);
    }

    fn visit_item_mut(&mut self, _item: &mut syn::Item) {
        self.unsupported = true;
    }

    fn visit_macro_mut(&mut self, _mac: &mut syn::Macro) {
        self.unsupported = true;
    }
}

pub(super) fn alpha_pair(signature: &Signature, block: &Block) -> Option<(String, String)> {
    let mut signature = signature.clone();
    let mut block = block.clone();
    signature.ident = Ident::new("__implementation", signature.ident.span());
    let mut normalizer = Normalizer::default();
    normalizer.enter();
    for argument in &mut signature.inputs {
        if let FnArg::Typed(argument) = argument {
            normalizer.binding(&mut argument.pat, false);
        }
    }
    normalizer.visit_block_mut(&mut block);
    (!normalizer.unsupported).then(|| {
        (
            signature.to_token_stream().to_string(),
            block.to_token_stream().to_string(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::alpha_pair;
    use crate::RequiredExt;

    fn key(source: &str) -> Option<(String, String)> {
        let function: syn::ItemFn = syn::parse_str(source).or_invariant("function fixture");
        alpha_pair(&function.sig, &function.block)
    }

    #[test]
    fn normalizes_parameters_locals_and_shadowed_scopes() {
        let a = "fn a(x: usize) -> usize { let y = x + 1; let x = y * 2; { let y = x + 3; y } }";
        let b = "fn b(input: usize) -> usize { let value = input + 1; let input = value * 2; { let value = input + 3; value } }";
        let different = "fn c(input: usize) -> usize { let value = input + 1; let input = value * 2; { let value = input + 3; input } }";
        assert_eq!(key(a), key(b));
        assert_ne!(key(a), key(different));
    }

    #[test]
    fn distinguishes_fields_paths_literals_and_receiver_use() {
        let a = "fn a(&self, x: usize) -> usize { let y = self.left; let z = constants::VALUE; x + y + z + 1 }";
        let renamed = "fn b(&self, value: usize) -> usize { let first = self.left; let second = constants::VALUE; value + first + second + 1 }";
        assert_eq!(key(a), key(renamed));
        assert_ne!(key(a), key(&renamed.replace("self.left", "self.right")));
        assert_ne!(
            key(a),
            key(&renamed.replace("constants::VALUE", "other::VALUE"))
        );
        assert_ne!(key(a), key(&renamed.replace("+ 1", "+ 2")));
    }

    #[test]
    fn loop_and_closure_bindings_respect_scope() {
        let a = "fn a(x: usize) -> usize { let f = |y| y + x; let mut z = 0; for x in 0..x { z += f(x); } z }";
        let b = "fn b(n: usize) -> usize { let f2 = |t| t + n; let mut total = 0; for n in 0..n { total += f2(n); } total }";
        let different = "fn c(n: usize) -> usize { let f2 = |t| t + n; let mut total = 0; for v in 0..n { total += f2(n); } total }";
        assert_eq!(key(a), key(b));
        assert_ne!(key(a), key(different));
    }

    #[test]
    fn unsupported_patterns_and_macros_fall_back() {
        assert!(
            key("fn a(x: Option<u8>) -> u8 { let Some(y) = x else { return 0 }; y }").is_none()
        );
        assert!(key("fn a(x: usize) -> usize { let y = stringify!(x); let _ = y; x }").is_none());
        assert!(key("fn a(x: Option<u8>) -> u8 { match x { Some(y) => y, None => 0 } }").is_none());
    }

    #[test]
    fn unambiguous_match_bindings_and_guards_are_normalized() {
        let a = "fn a(x: Option<u8>) -> u8 { match x { Some(ref n) if *n > 1 => *n, _ => 0 } }";
        let b = "fn b(input: Option<u8>) -> u8 { match input { Some(ref value) if *value > 1 => *value, _ => 0 } }";
        assert!(key(a).is_some());
        assert_eq!(key(a), key(b));
    }
}
