//! Inspect the shared Rust index for wildcard use trees.
//! Unexpanded macro token bodies are not Rust item declarations in this index.
use crate::test_support::ast::RustIndex;
use quote::ToTokens;

pub(super) fn imports(index: &RustIndex<'_>) -> Vec<String> {
    index
        .imports
        .iter()
        .filter_map(|item| {
            let mut pending = vec![&item.tree];
            while let Some(tree) = pending.pop() {
                match tree {
                    syn::UseTree::Glob(_) => return Some(item.to_token_stream().to_string()),
                    syn::UseTree::Path(path) => pending.push(&path.tree),
                    syn::UseTree::Group(group) => pending.extend(group.items.iter()),
                    syn::UseTree::Name(_) | syn::UseTree::Rename(_) => {}
                }
            }
            None
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::imports;
    use crate::test_support::ast::RustIndex;

    #[test]
    fn finds_real_nested_grouped_and_cfg_imports_but_not_strings() -> Result<(), syn::Error> {
        let file = syn::parse_file(
            r#"
            const EXAMPLE: &str = "use fake::*;";
            use std::fmt::Debug;
            #[cfg(windows)] use std::os::{windows::*, raw::c_int};
            mod nested { pub(super) use super::*; fn f() { use std::{io::*, fmt::Write}; } }
        "#,
        )?;
        let found = imports(&RustIndex::new(&file));
        assert_eq!(found.len(), 3);
        assert!(found.iter().all(|item| item.contains('*')));
        Ok(())
    }
}
