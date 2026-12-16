//! Source-linked entry guard for the shape-mark word coverage model.
use syn::{Stmt, parse_quote, visit::Visit};

#[derive(Default)]
struct CursorInitializers {
    count: usize,
    needed_bindings: usize,
    none_returns: usize,
    some_returns: usize,
    invalid: bool,
}

fn is_some_cursor(expr: &syn::Expr) -> bool {
    matches!(expr, syn::Expr::Call(call)
        if super::syntax_path::expression_path(&call.func, &["Some"])
            && call.args.len() == 1
            && matches!(call.args.first(), Some(syn::Expr::Struct(value)) if value.path.is_ident("ShapeMarkCursor")))
}

impl<'ast> Visit<'ast> for CursorInitializers {
    fn visit_expr_struct(&mut self, node: &'ast syn::ExprStruct) {
        if node.path.is_ident("ShapeMarkCursor") {
            self.count += 1;
            self.invalid |= node.rest.is_some();
            for name in ["snapshot", "words_needed"] {
                let fields: Vec<_> = node.fields.iter().filter(|field| {
                    matches!(&field.member, syn::Member::Named(member) if member == name)
                }).collect();
                if fields.len() != 1
                    || !matches!(&fields[0].expr, syn::Expr::Path(path) if path.qself.is_none() && path.path.is_ident(name))
                {
                    self.invalid = true;
                }
            }
        }
        syn::visit::visit_expr_struct(self, node);
    }

    fn visit_pat_ident(&mut self, node: &'ast syn::PatIdent) {
        if ["snapshot", "Some", "None", "usize", "u128"]
            .iter()
            .any(|name| node.ident == *name)
        {
            self.invalid = true;
        } else if node.ident == "words_needed" {
            self.needed_bindings += 1;
        }
        syn::visit::visit_pat_ident(self, node);
    }

    fn visit_expr_return(&mut self, node: &'ast syn::ExprReturn) {
        match node.expr.as_deref() {
            Some(expr) if super::syntax_path::expression_path(expr, &["None"]) => {
                self.none_returns += 1
            }
            Some(expr) if is_some_cursor(expr) => self.some_returns += 1,
            _ => self.invalid = true,
        }
        syn::visit::visit_expr_return(self, node);
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    super::namespace::check_rust_namespace(&file, &["usize", "u128", "Option", "Some", "None"])?;
    let constructor = super::gc_reserved::method_item_with_attrs(
        &file,
        "HashLifeEngine",
        "new_shape_mark_cursor",
        &[],
    )?;
    let constructor_sig: syn::Signature = parse_quote!(
        fn new_shape_mark_cursor(
            &mut self, snapshot: MarkSnapshot, hard_limit: u128,
            reserve_rows: usize, reserved: bool,
        ) -> Option<ShapeMarkCursor>
    );
    if constructor.sig != constructor_sig || !matches!(constructor.vis, syn::Visibility::Inherited)
    {
        return Err("shape coverage constructor signature".into());
    }
    let needed: Stmt = parse_quote!(let words_needed = snapshot.shape_count.checked_add(63)? / 64;);
    if constructor.block.stmts.first() != Some(&needed) {
        return Err("shape coverage checked word count".into());
    }
    let mut initializers = CursorInitializers::default();
    initializers.visit_block(&constructor.block);
    let final_cursor = matches!(constructor.block.stmts.last(), Some(Stmt::Expr(expr, None)) if is_some_cursor(expr));
    if initializers.count != 2
        || initializers.needed_bindings != 1
        || initializers.none_returns != 3
        || initializers.some_returns != 1
        || !final_cursor
        || initializers.invalid
    {
        return Err("shape coverage constructor publication".into());
    }
    let slice = super::gc_reserved::method_item_with_attrs(
        &file,
        "HashLifeEngine",
        "shape_mark_slice",
        &[],
    )?;
    let slice_sig: syn::Signature = parse_quote!(
        fn shape_mark_slice(&mut self, cursor: &mut ShapeMarkCursor, budget: &mut usize,) -> HashLifeShapeMarkPoll
    );
    if slice.sig != slice_sig || !matches!(slice.vis, syn::Visibility::Inherited) {
        return Err("shape coverage slice signature".into());
    }
    let prefix: syn::Block = parse_quote!({
        if !cursor.pool_is_current(&self.node_columns) {
            return HashLifeShapeMarkPoll::Unavailable;
        }
        while cursor.words_len() < cursor.words_needed && *budget != 0 {
            if cursor.push_zero(&mut self.node_columns).is_none() {
                return HashLifeShapeMarkPoll::Unavailable;
            }
            *budget -= 1;
        }
        if cursor.words_len() != cursor.words_needed {
            return HashLifeShapeMarkPoll::Pending;
        }
    });
    if !slice.block.stmts.starts_with(&prefix.stmts) {
        return Err("shape coverage initialization guard".into());
    }
    Ok(r#"definition rust_gc_shape_words_needed :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_gc_shape_words_needed count max_nat = (if count + 63 \<le> max_nat then Some ((count + 63) div 64) else None)"
definition rust_gc_shape_words_proceed :: "nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_gc_shape_words_proceed observed needed = (observed = needed)"
"#.to_owned())
}
