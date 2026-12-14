//! Exact production implementation clones in a common component or owner.
//!
//! This is deliberately not a semantic clone detector: it normalizes supported
//! lexical value bindings and preserves paths, types, members and literals.
use crate::RequiredExt;
use quote::ToTokens;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use syn::{Attribute, Item, Signature};

#[path = "source_policy_duplicates_alpha.rs"]
mod alpha;

#[derive(Debug)]
pub(super) struct Function {
    path: PathBuf,
    name: String,
    scope: String,
    signature: String,
    body: String,
}

fn test_only(attrs: &[Attribute]) -> bool {
    crate::test_support::attributes_are_test_only(attrs)
        || attrs.iter().any(|attr| attr.path().is_ident("test"))
}

fn cfg_key(attrs: &[Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
        .map(|attr| attr.to_token_stream().to_string())
        .collect()
}

fn normalized_signature(signature: &Signature) -> String {
    let mut signature = signature.clone();
    signature.ident = syn::Ident::new("__implementation", signature.ident.span());
    signature.to_token_stream().to_string()
}

fn nontrivial(block: &syn::Block) -> bool {
    if block.stmts.len() >= 3 {
        return true;
    }
    struct Operations(usize);
    impl<'ast> syn::visit::Visit<'ast> for Operations {
        fn visit_expr(&mut self, expr: &'ast syn::Expr) {
            if matches!(
                expr,
                syn::Expr::Binary(_)
                    | syn::Expr::If(_)
                    | syn::Expr::Match(_)
                    | syn::Expr::ForLoop(_)
                    | syn::Expr::While(_)
                    | syn::Expr::Loop(_)
                    | syn::Expr::Assign(_)
                    | syn::Expr::Call(_)
                    | syn::Expr::MethodCall(_)
            ) {
                self.0 += 1;
            }
            syn::visit::visit_expr(self, expr);
        }
    }
    let mut operations = Operations(0);
    syn::visit::Visit::visit_block(&mut operations, block);
    operations.0 >= 4
}

pub(super) fn collect(
    path: &Path,
    index: &crate::test_support::ast::RustIndex<'_>,
    inherited_cfg: &[String],
    free_scope: &str,
) -> Vec<Function> {
    let component = path.parent().unwrap_or(Path::new(""));
    let mut result = Vec::new();
    for item in &index.callables {
        if item.test_only || item.nested_callable || !item.module_scope || !nontrivial(item.block) {
            continue;
        }
        let scope = match item.kind {
            crate::test_support::ast::CallableKind::Function => {
                format!("free:{free_scope}")
            }
            crate::test_support::ast::CallableKind::Method => {
                let Some(owner) = item.owner_impl else {
                    continue;
                };
                if owner.trait_.is_some() {
                    continue;
                }
                let modules = item
                    .modules
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>()
                    .join("::");
                format!(
                    "method:{free_scope}:{}:{modules}:{}",
                    component.display(),
                    owner.self_ty.to_token_stream()
                )
            }
            crate::test_support::ast::CallableKind::TraitMethod => continue,
        };
        let mut cfg = inherited_cfg.to_vec();
        for attrs in &item.enclosing_attrs {
            cfg.extend(cfg_key(attrs));
        }
        cfg.extend(cfg_key(item.attrs));
        cfg.sort();
        cfg.dedup();
        let (signature, body) =
            alpha::alpha_pair(item.signature, item.block).unwrap_or_else(|| {
                (
                    normalized_signature(item.signature),
                    item.block.to_token_stream().to_string(),
                )
            });
        result.push(Function {
            path: path.to_path_buf(),
            name: item.signature.ident.to_string(),
            scope: format!("{scope}:{cfg:?}"),
            signature,
            body,
        });
    }
    result
}

pub(super) fn duplicates(functions: &[Function]) -> Vec<String> {
    let mut seen: BTreeMap<(&str, &str, &str), &Function> = BTreeMap::new();
    let mut duplicates = Vec::new();
    for function in functions {
        let key = (
            function.scope.as_str(),
            function.signature.as_str(),
            function.body.as_str(),
        );
        if let Some(first) = seen.get(&key) {
            duplicates.push(format!(
                "{}:{} duplicates {}:{}",
                function.path.display(),
                function.name,
                first.path.display(),
                first.name
            ));
        } else {
            seen.insert(key, function);
        }
    }
    duplicates
}

#[derive(Debug)]
pub(super) struct ModuleEdge {
    pub(super) candidates: Vec<PathBuf>,
    pub(super) test_only: bool,
    pub(super) cfg: Vec<String>,
    pub(super) directory_owned: bool,
}

#[derive(Clone)]
struct PathAlternative {
    path: Option<String>,
    cfg: Vec<String>,
    test_only: bool,
}

fn path_meta(meta: &syn::Meta) -> Option<String> {
    let syn::Meta::NameValue(value) = meta else {
        return None;
    };
    if !value.path.is_ident("path") {
        return None;
    }
    let syn::Expr::Lit(value) = &value.value else {
        return None;
    };
    let syn::Lit::Str(path) = &value.lit else {
        return None;
    };
    Some(path.value())
}

fn cfg_attr_parts(meta: &syn::Meta) -> Option<(syn::Meta, Vec<syn::Meta>)> {
    let syn::Meta::List(list) = meta else {
        return None;
    };
    if !list.path.is_ident("cfg_attr") {
        return None;
    }
    let args = list
        .parse_args_with(syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated)
        .ok()?;
    let mut args = args.into_iter();
    Some((args.next()?, args.collect()))
}

fn module_path_alternatives(attrs: &[Attribute]) -> Vec<PathAlternative> {
    let mut pending: Vec<_> = attrs
        .iter()
        .map(|attr| (attr.meta.clone(), Vec::<syn::Meta>::new()))
        .collect();
    let mut paths = Vec::new();
    let mut conditions = Vec::new();
    let mut has_unconditional_path = false;
    while let Some((meta, guards)) = pending.pop() {
        if let Some(path) = path_meta(&meta) {
            if guards.is_empty() {
                has_unconditional_path = true;
                paths.push(PathAlternative {
                    path: Some(path),
                    cfg: Vec::new(),
                    test_only: false,
                });
            } else {
                let condition: syn::Meta = syn::parse_quote!(all(#(#guards),*));
                let attribute: Attribute = syn::parse_quote!(#[cfg(#condition)]);
                paths.push(PathAlternative {
                    path: Some(path),
                    cfg: cfg_key(std::slice::from_ref(&attribute)),
                    test_only: test_only(std::slice::from_ref(&attribute)),
                });
                conditions.push(condition);
            }
        } else if let Some((condition, attributes)) = cfg_attr_parts(&meta) {
            let mut nested = guards;
            nested.push(condition);
            pending.extend(
                attributes
                    .into_iter()
                    .map(|attribute| (attribute, nested.clone())),
            );
        }
    }
    if !has_unconditional_path {
        let attribute: Attribute = syn::parse_quote!(#[cfg(not(any(#(#conditions),*)))]);
        paths.push(PathAlternative {
            path: None,
            cfg: if conditions.is_empty() {
                Vec::new()
            } else {
                cfg_key(std::slice::from_ref(&attribute))
            },
            test_only: test_only(std::slice::from_ref(&attribute)),
        });
    }
    paths
}

pub(super) fn module_edges(
    path: &Path,
    syntax: &syn::File,
    is_crate_root: bool,
) -> Vec<ModuleEdge> {
    let parent = path.parent().unwrap_or(Path::new(""));
    let stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let base = if is_crate_root || matches!(stem, "lib" | "main" | "mod") {
        parent.to_path_buf()
    } else {
        parent.join(stem)
    };
    let mut pending = vec![(
        syntax.items.as_slice(),
        base,
        parent.to_path_buf(),
        test_only(&syntax.attrs),
        cfg_key(&syntax.attrs),
    )];
    let mut edges = Vec::new();
    while let Some((items, module_dir, attribute_dir, inherited_test, inherited_cfg)) =
        pending.pop()
    {
        for item in items {
            if let Item::Macro(include) = item
                && include.mac.path.is_ident("include")
                && let Ok(file) = syn::parse2::<syn::LitStr>(include.mac.tokens.clone())
            {
                let mut cfg = inherited_cfg.clone();
                cfg.extend(cfg_key(&include.attrs));
                edges.push(ModuleEdge {
                    candidates: vec![parent.join(file.value())],
                    test_only: inherited_test || test_only(&include.attrs),
                    cfg,
                    directory_owned: true,
                });
            }
            let Item::Mod(module) = item else { continue };
            let mut cfg = inherited_cfg.clone();
            cfg.extend(cfg_key(&module.attrs));
            let test = inherited_test || test_only(&module.attrs);
            for alternative in module_path_alternatives(&module.attrs) {
                let mut branch_cfg = cfg.clone();
                branch_cfg.extend(alternative.cfg);
                let branch_test = test || alternative.test_only;
                let explicit = alternative.path.map(|path| attribute_dir.join(path));
                if let Some((_, nested)) = &module.content {
                    let nested_dir =
                        explicit.unwrap_or_else(|| module_dir.join(module.ident.to_string()));
                    pending.push((
                        nested.as_slice(),
                        nested_dir.clone(),
                        nested_dir,
                        branch_test,
                        branch_cfg,
                    ));
                } else {
                    let directory_owned = explicit.is_some();
                    let candidates = if let Some(path) = explicit {
                        vec![path]
                    } else {
                        let name = module.ident.to_string();
                        vec![
                            module_dir.join(format!("{name}.rs")),
                            module_dir.join(name).join("mod.rs"),
                        ]
                    };
                    edges.push(ModuleEdge {
                        candidates,
                        test_only: branch_test,
                        cfg: branch_cfg,
                        directory_owned,
                    });
                }
            }
        }
    }
    edges
}

#[test]
fn detects_exact_implementations_but_not_alternatives_or_wrappers() {
    let source = r#"
        struct Engine;
        impl Engine {
            fn first(&self, value: usize) -> usize {
                let a = value + 1;
                let b = a * 2;
                b + 3
            }
            fn second(&self, value: usize) -> usize {
                let a=value+1; // formatting and comments do not affect the AST
                let b=a*2;
                b+3
            }
            fn wrapper(&self, value: usize) -> usize { self.first(value) }
            fn other_wrapper(&self, value: usize) -> usize { self.first(value) }
            #[cfg(target_arch = "x86_64")]
            fn platform_a(&self, value: usize) -> usize { let a=value+1; let b=a*2; b+3 }
        }
        struct Other;
        impl Other {
            fn other(&self, value: usize) -> usize { let a=value+1; let b=a*2; b+3 }
        }
        #[cfg(test)]
        mod tests {
            fn helper(value: usize) -> usize { let a=value+1; let b=a*2; b+3 }
        }
    "#;
    let syntax = syn::parse_file(source).or_invariant("fixture Rust syntax");
    let index = crate::test_support::ast::RustIndex::new(&syntax);
    let found = duplicates(&collect(
        Path::new("src/component/file.rs"),
        &index,
        &[],
        "crate",
    ));
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("second") && found[0].contains("first"));
}

#[test]
fn detects_renamed_nested_expression_and_respects_cfg_context() {
    let source = r#"
        fn first(x: i32) -> i32 { if x > 1 { if x > 5 { x + 2 } else { x * 3 } } else { x - 4 } }
        fn renamed(value: i32) -> i32 { if value > 1 { if value > 5 { value + 2 } else { value * 3 } } else { value - 4 } }
        #[cfg(feature = "left")]
        fn platform_left(x: i32) -> i32 { if x > 1 { if x > 5 { x + 2 } else { x * 3 } } else { x - 4 } }
        #[cfg(feature = "right")]
        fn platform_right(x: i32) -> i32 { if x > 1 { if x > 5 { x + 2 } else { x * 3 } } else { x - 4 } }
        fn wrapper(x: i32) -> i32 { first(x) }
        fn other_wrapper(x: i32) -> i32 { first(x) }
    "#;
    let syntax = syn::parse_file(source).or_invariant("fixture Rust syntax");
    let index = crate::test_support::ast::RustIndex::new(&syntax);
    let found = duplicates(&collect(
        Path::new("src/component/file.rs"),
        &index,
        &[],
        "crate",
    ));
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("first") && found[0].contains("renamed"));
}

#[test]
fn free_implementation_scope_covers_sibling_directories_within_cargo_target() {
    let source = "fn f(value: usize) -> usize { let a = value + 1; let b = a * 2; b + 3 }";
    let syntax = syn::parse_file(source).or_invariant("fixture Rust syntax");
    let index = crate::test_support::ast::RustIndex::new(&syntax);
    let mut functions = collect(
        Path::new("workspace/src/hashlife/node.rs"),
        &index,
        &[],
        "workspace-hashlife",
    );
    functions.extend(collect(
        Path::new("workspace/src/hashlife/session/normalization.rs"),
        &index,
        &[],
        "workspace-hashlife",
    ));
    functions.extend(collect(
        Path::new("workspace/src/hashlife.rs"),
        &index,
        &[],
        "workspace-hashlife",
    ));
    functions.extend(collect(
        Path::new("workspace/src/oracle.rs"),
        &index,
        &[],
        "workspace-oracle",
    ));
    functions.extend(collect(
        Path::new("other/src/hashlife/node.rs"),
        &index,
        &[],
        "other-hashlife",
    ));
    assert_eq!(duplicates(&functions).len(), 2);
}

#[test]
fn module_edges_retain_inline_cfg_and_custom_root_paths() {
    let source = r#"
        #[cfg(test)] #[path = "helpers/cases.rs"] mod cases;
        #[cfg(target_arch = "x86_64")] mod inline { mod simd; }
    "#;
    let syntax = syn::parse_file(source).or_invariant("fixture modules");
    let edges = module_edges(Path::new("src/custom.rs"), &syntax, true);
    assert!(edges.iter().any(|edge| {
        edge.test_only
            && edge
                .candidates
                .contains(&PathBuf::from("src/helpers/cases.rs"))
    }));
    assert!(edges.iter().any(|edge| {
        !edge.test_only
            && !edge.cfg.is_empty()
            && edge
                .candidates
                .contains(&PathBuf::from("src/inline/simd.rs"))
    }));
}

#[test]
fn cfg_attr_module_paths_include_guarded_fallback_and_nested_paths() {
    let source = r#"
        #[cfg_attr(feature = "fast", path = "fast.rs")]
        mod simple;
        #[cfg_attr(unix, cfg_attr(feature = "special", path = "special.rs"))]
        mod nested;
    "#;
    let syntax = syn::parse_file(source).or_invariant("module fixture");
    let edges = module_edges(Path::new("crate/src/lib.rs"), &syntax, true);
    let matching = |suffix: &str| {
        edges
            .iter()
            .find(|edge| {
                edge.candidates
                    .iter()
                    .any(|candidate| candidate.ends_with(suffix))
            })
            .or_invariant("module edge")
    };
    let fast = matching("fast.rs");
    let simple = matching("simple.rs");
    let special = matching("special.rs");
    assert!(fast.directory_owned && !simple.directory_owned && special.directory_owned);
    assert!(
        fast.cfg
            .iter()
            .any(|key| key.contains("feature") && !key.contains("not"))
    );
    assert!(simple.cfg.iter().any(|key| key.contains("not")));
    assert!(special.cfg.iter().any(|key| key.contains("unix")));
    assert!(special.cfg.iter().any(|key| key.contains("special")));
    assert_eq!(
        edges
            .iter()
            .filter(|edge| edge
                .candidates
                .iter()
                .any(|candidate| candidate.ends_with("nested.rs")))
            .count(),
        1
    );
}

#[cfg(test)]
mod alpha_tests {
    use super::alpha::alpha_pair;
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
