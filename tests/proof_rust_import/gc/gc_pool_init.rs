//! Source-checked local pooled-column progress; outer scheduling, backing
//! identity, initialized data values, and publication are separate obligations.
use super::gc_reserved::method_item_with_attrs;
use proc_macro2::{TokenStream, TokenTree};
use syn::{Item, Stmt, parse_quote};

// Non-operator boundaries around metavariables and `?;` can differ in spacing.
// Only these non-compound pairs are normalized; every other
// delimiter, token and punctuation spacing remains exact.
fn same_macro_tokens(actual: TokenStream, expected: TokenStream) -> bool {
    let mut pending = vec![(actual, expected)];
    while let Some((left, right)) = pending.pop() {
        let left: Vec<_> = left.into_iter().collect();
        let right: Vec<_> = right.into_iter().collect();
        if left.len() != right.len() {
            return false;
        }
        for (i, (a, b)) in left.iter().zip(&right).enumerate() {
            match (a, b) {
                (TokenTree::Group(a), TokenTree::Group(b)) if a.delimiter() == b.delimiter() => {
                    pending.push((a.stream(), b.stream()))
                }
                (TokenTree::Ident(a), TokenTree::Ident(b)) if a == b => {}
                (TokenTree::Literal(a), TokenTree::Literal(b))
                    if a.to_string() == b.to_string() => {}
                (TokenTree::Punct(a), TokenTree::Punct(b)) if a.as_char() == b.as_char() => {
                    let question_semicolon = a.as_char() == '?'
                        && matches!((left.get(i + 1), right.get(i + 1)), (Some(TokenTree::Punct(x)), Some(TokenTree::Punct(y))) if x.as_char() == ';' && y.as_char() == ';');
                    let dot_metavariable = a.as_char() == '.'
                        && matches!((left.get(i + 1), right.get(i + 1)), (Some(TokenTree::Punct(x)), Some(TokenTree::Punct(y))) if x.as_char() == '$' && y.as_char() == '$');
                    let generic_colon = a.as_char() == ':'
                        && matches!((left.get(i + 1), right.get(i + 1)), (Some(TokenTree::Punct(x)), Some(TokenTree::Punct(y))) if x.as_char() == '<' && y.as_char() == '<');
                    let generic_metavariable = a.as_char() == '<'
                        && matches!((left.get(i + 1), right.get(i + 1)), (Some(TokenTree::Punct(x)), Some(TokenTree::Punct(y))) if x.as_char() == '$' && y.as_char() == '$');
                    if !question_semicolon
                        && !dot_metavariable
                        && !generic_colon
                        && !generic_metavariable
                        && a.spacing() != b.spacing()
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let poll = method_item_with_attrs(&file, "PreparedNodeSegment", "poll", &[])?;
    let signature: syn::Signature = parse_quote!(fn poll(&mut self, budget: &mut usize, receipt: &mut NodeAllocationReceipt, #[cfg(feature = "pooled-loader-scratch")] pool: &mut super::block_pool::BlockPool,) -> Result<Option<NodeSegment>, ()>);
    if poll.sig != signature || poll.vis != parse_quote!(pub(super)) {
        return Err("changed pooled initialization owner".into());
    }
    let expected: syn::ItemMacro = parse_quote! {
        #[cfg(feature = "pooled-loader-scratch")]
        macro_rules! initialize_pool {
            ($offset:expr, $n:expr, $value:expr) => {{
                let offset = $offset;
                let target = $n;
                if self.initialized > target
                    || offset.checked_add(target).is_none_or(|end| end > pool.len().saturating_mul(3))
                { return Err(()); }
                let count = (target - self.initialized).min(*budget);
                if count == 0 { return Ok(None); }
                let start = offset.checked_add(self.initialized).ok_or(())?;
                let end = start.checked_add(count).ok_or(())?;
                for word in start..end { super::NodeColumns::set_pool_word(pool, word, $value); }
                self.initialized += count;
                *budget -= count;
                if self.initialized == target { self.initialized = 0; self.step += 1; }
                return Ok(None);
            }};
        }
    };
    let owned: syn::ItemMacro = parse_quote! {
        macro_rules! initialize {
            ($field:ident, $ty:ty, $n:expr, $value:expr) => {{
                let target = $n;
                if self.initialized > target || self.$field.len() != self.initialized { return Err(()); }
                let count = (target - self.initialized).min(*budget);
                if count == 0 { return Ok(None); }
                let next = self.initialized.checked_add(count).ok_or(())?;
                self.$field.resize(next, $value);
                receipt.record_initialized::<$ty>(count);
                self.initialized = next;
                *budget -= count;
                if self.initialized == target { self.initialized = 0; self.step += 1; }
                return Ok(None);
            }};
        }
    };
    fn check_macro(stmts: &[Stmt], expected: &syn::ItemMacro) -> bool {
        let matches: Vec<_> = stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Item(Item::Macro(item)) if item.ident == expected.ident => Some(item),
                _ => None,
            })
            .collect();
        let [actual] = matches.as_slice() else {
            return false;
        };
        actual.attrs == expected.attrs
            && actual.ident == expected.ident
            && actual.mac.path == expected.mac.path
            && actual.mac.delimiter == expected.mac.delimiter
            && actual.semi_token.is_some() == expected.semi_token.is_some()
            && same_macro_tokens(actual.mac.tokens.clone(), expected.mac.tokens.clone())
    }
    if !check_macro(&poll.block.stmts, &expected) {
        return Err("changed pooled initialization macro".into());
    }
    if !check_macro(&poll.block.stmts, &owned) {
        return Err("changed owned initialization macro".into());
    }
    let stmts = &poll.block.stmts;
    if stmts.len() != 9
        || stmts[0]
            != parse_quote!(if self.terminated {
                return Ok(None);
            })
        || stmts[1]
            != parse_quote!(if self.reserved <= self.step && self.step < 13 {
                if *budget == 0 {
                    return Ok(None);
                }
                if let Err(error) = self.poll_reserve(budget, receipt) {
                    self.terminated = true;
                    return Err(error);
                }
                return Ok(None);
            })
        || !matches!(&stmts[2], Stmt::Item(Item::Macro(item)) if item.ident == owned.ident)
        || !matches!(&stmts[3], Stmt::Item(Item::Macro(item)) if item.ident == expected.ident)
        || !matches!(&stmts[4], Stmt::Expr(syn::Expr::Match(value), _) if *value.expr == parse_quote!(self.step))
        || stmts[5]
            != parse_quote!(if *budget < NODE_SEGMENT_LEN / 64 {
                return Ok(None);
            })
        || stmts[6] != parse_quote!(*budget -= NODE_SEGMENT_LEN / 64;)
        || stmts[7] != parse_quote!(self.terminated = true;)
        || !matches!(&stmts[8], Stmt::Expr(syn::Expr::Call(call), None) if *call.func == parse_quote!(Ok))
    {
        return Err("changed segment poll control".into());
    }

    Ok(r#"definition rust_gc_pool_init_progress :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> bool) option" where
  "rust_gc_pool_init_progress max_usize pool_len offset target initialized budget =
    (if initialized > target \<or> offset + target > max_usize \<or> offset + target > min max_usize (pool_len * 3) then None
     else let count = min (target - initialized) budget in
       Some (if count = 0 then (initialized,budget,False)
         else if initialized + count = target then (0,budget - count,True)
         else (initialized + count,budget - count,False)))"
"#.into())
}
