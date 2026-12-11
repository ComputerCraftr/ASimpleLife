//! Exact production implementation clones in a common component or owner.
//!
//! This is deliberately not a semantic clone detector: it retains identifiers,
//! types and literals, skips conditional alternatives, and ignores small wrappers.
use crate::RequiredExt;
use quote::ToTokens;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use syn::{Attribute, Item, Signature};

#[derive(Debug)]
struct Function {
    path: PathBuf,
    name: String,
    scope: String,
    signature: String,
    body: String,
}

fn conditional(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            || attr.path().is_ident("cfg_attr")
            || attr.path().is_ident("test")
    })
}

fn normalized_signature(signature: &Signature) -> String {
    let mut signature = signature.clone();
    signature.ident = syn::Ident::new("__implementation", signature.ident.span());
    signature.to_token_stream().to_string()
}

fn rust_subsystem(path: &Path) -> PathBuf {
    let Some(src) = path
        .ancestors()
        .find(|parent| parent.file_name().is_some_and(|name| name == "src"))
    else {
        return path.parent().unwrap_or(Path::new("")).to_path_buf();
    };
    let Ok(relative) = path.strip_prefix(src) else {
        return src.to_path_buf();
    };
    let Some(first) = relative.components().next() else {
        return src.to_path_buf();
    };
    let first = Path::new(first.as_os_str());
    if first.extension().is_some_and(|extension| extension == "rs") {
        src.join(first.file_stem().unwrap_or(first.as_os_str()))
    } else {
        src.join(first)
    }
}

fn collect(path: &Path, source: &str) -> Vec<Function> {
    let syntax = syn::parse_file(source).unwrap_or_else(|error| {
        crate::invariant_failure!("failed to parse {}: {error}", path.display())
    });
    if conditional(&syntax.attrs) {
        return Vec::new();
    }
    let component = path.parent().unwrap_or(Path::new(""));
    let subsystem = rust_subsystem(path);
    let mut result = Vec::new();
    let mut pending = vec![(syntax.items.as_slice(), String::new())];
    while let Some((items, module)) = pending.pop() {
        for item in items {
            match item {
                Item::Mod(item) if !conditional(&item.attrs) && item.ident != "tests" => {
                    if let Some((_, nested)) = &item.content {
                        pending.push((nested, format!("{module}::{}", item.ident)));
                    }
                }
                Item::Fn(item) if !conditional(&item.attrs) && item.block.stmts.len() >= 3 => {
                    result.push(Function {
                        path: path.to_path_buf(),
                        name: item.sig.ident.to_string(),
                        scope: format!("free:{}", subsystem.display()),
                        signature: normalized_signature(&item.sig),
                        body: item.block.to_token_stream().to_string(),
                    });
                }
                Item::Impl(item) if item.trait_.is_none() && !conditional(&item.attrs) => {
                    let owner = item.self_ty.to_token_stream().to_string();
                    for method in &item.items {
                        if let syn::ImplItem::Fn(method) = method
                            && !conditional(&method.attrs)
                            && method.block.stmts.len() >= 3
                        {
                            result.push(Function {
                                path: path.to_path_buf(),
                                name: method.sig.ident.to_string(),
                                scope: format!("method:{}:{module}:{owner}", component.display()),
                                signature: normalized_signature(&method.sig),
                                body: method.block.to_token_stream().to_string(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    result
}

fn duplicates(functions: &[Function]) -> Vec<String> {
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

fn conditional_module_paths(path: &Path, source: &str) -> Vec<PathBuf> {
    let syntax = syn::parse_file(source).or_invariant("parse Rust modules");
    let parent = path.parent().unwrap_or(Path::new(""));
    let stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let base = if matches!(stem, "lib" | "main" | "mod") {
        parent.to_path_buf()
    } else {
        parent.join(stem)
    };
    let mut excluded = Vec::new();
    for item in syntax.items {
        if let Item::Mod(module) = item
            && module.content.is_none()
            && (module.ident == "tests" || conditional(&module.attrs))
        {
            let explicit_path = module.attrs.iter().find_map(|attr| {
                if !attr.path().is_ident("path") {
                    return None;
                }
                let syn::Meta::NameValue(value) = &attr.meta else {
                    return None;
                };
                let syn::Expr::Lit(value) = &value.value else {
                    return None;
                };
                let syn::Lit::Str(path) = &value.lit else {
                    return None;
                };
                Some(parent.join(path.value()))
            });
            if let Some(path) = explicit_path {
                excluded.push(path);
            } else {
                let name = module.ident.to_string();
                excluded.push(base.join(format!("{name}.rs")));
                excluded.push(base.join(name));
            }
        }
    }
    excluded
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
    let found = duplicates(&collect(Path::new("src/component/file.rs"), source));
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("second") && found[0].contains("first"));
}

#[test]
fn free_implementation_scope_covers_sibling_directories_only_within_subsystem() {
    let source = "fn f(value: usize) -> usize { let a = value + 1; let b = a * 2; b + 3 }";
    let mut functions = collect(Path::new("workspace/src/hashlife/node.rs"), source);
    functions.extend(collect(
        Path::new("workspace/src/hashlife/session/normalization.rs"),
        source,
    ));
    functions.extend(collect(Path::new("workspace/src/hashlife.rs"), source));
    functions.extend(collect(Path::new("workspace/src/oracle.rs"), source));
    functions.extend(collect(Path::new("other/src/hashlife/node.rs"), source));
    assert_eq!(duplicates(&functions).len(), 2);
}

#[test]
fn conditional_external_modules_are_excluded() {
    let source = r#"
        #[cfg(test)] #[path = "helpers/cases.rs"] mod cases;
        #[cfg(target_arch = "x86_64")] mod simd;
    "#;
    let excluded = conditional_module_paths(Path::new("src/core.rs"), source);
    assert!(excluded.contains(&PathBuf::from("src/helpers/cases.rs")));
    assert!(excluded.contains(&PathBuf::from("src/core/simd.rs")));
    assert!(excluded.contains(&PathBuf::from("src/core/simd")));
}

#[test]
fn production_functions_do_not_duplicate_implementations() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let paths = super::collect_source_files(root, &["rs"]);
    let sources: Vec<_> = paths
        .into_iter()
        .map(|path| {
            let source = std::fs::read_to_string(&path).or_invariant("read Rust source");
            (path, source)
        })
        .collect();
    let excluded: Vec<_> = sources
        .iter()
        .flat_map(|(path, source)| conditional_module_paths(path, source))
        .collect();
    let mut functions = Vec::new();
    for (path, source) in sources {
        if path.starts_with(root.join("tests"))
            || path.starts_with(root.join("src/tests"))
            || path.starts_with(root.join("src/test_support"))
            || excluded
                .iter()
                .any(|item| path == *item || path.starts_with(item))
        {
            continue;
        }
        functions.extend(collect(&path, &source));
    }
    let found = duplicates(&functions);
    assert!(
        found.is_empty(),
        "duplicate production implementations:\n{}",
        found.join("\n")
    );
}
