//! Shared borrowed index of Rust declarations and inherited test configuration.
use super::attributes_are_test_only;
use syn::visit::{self, Visit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallableKind {
    Function,
    Method,
    TraitMethod,
}

pub(crate) struct Callable<'a> {
    pub(crate) signature: &'a syn::Signature,
    pub(crate) attrs: &'a [syn::Attribute],
    pub(crate) block: &'a syn::Block,
    pub(crate) test_only: bool,
    pub(crate) kind: CallableKind,
    pub(crate) owner_impl: Option<&'a syn::ItemImpl>,
    pub(crate) owner_trait: Option<&'a syn::ItemTrait>,
    pub(crate) modules: Vec<&'a syn::Ident>,
    pub(crate) enclosing_attrs: Vec<&'a [syn::Attribute]>,
    /// Inside a free function or implementation method body.
    pub(crate) nested_callable: bool,
    pub(crate) module_scope: bool,
}

pub(crate) struct Structure<'a> {
    pub(crate) item: &'a syn::ItemStruct,
    pub(crate) module_scope: bool,
}

pub(crate) struct Implementation<'a> {
    pub(crate) item: &'a syn::ItemImpl,
    pub(crate) test_only: bool,
    pub(crate) module_scope: bool,
}

pub(crate) struct DeclaredType<'a> {
    pub(crate) name: &'a syn::Ident,
    pub(crate) test_only: bool,
    pub(crate) module_scope: bool,
}

#[derive(Default)]
pub(crate) struct RustIndex<'a> {
    pub(crate) callables: Vec<Callable<'a>>,
    pub(crate) structs: Vec<Structure<'a>>,
    pub(crate) implementations: Vec<Implementation<'a>>,
    pub(crate) types: Vec<DeclaredType<'a>>,
}

impl<'a> RustIndex<'a> {
    pub(crate) fn new(file: &'a syn::File) -> Self {
        let mut collector = Collector {
            index: Self::default(),
            test_only: false,
            callable_depth: 0,
            block_depth: 0,
            owner_impl: None,
            owner_trait: None,
            modules: Vec::new(),
            enclosing_attrs: Vec::new(),
        };
        collector.visit_file(file);
        collector.index
    }
}

struct Collector<'a> {
    index: RustIndex<'a>,
    test_only: bool,
    callable_depth: usize,
    block_depth: usize,
    owner_impl: Option<&'a syn::ItemImpl>,
    owner_trait: Option<&'a syn::ItemTrait>,
    modules: Vec<&'a syn::Ident>,
    enclosing_attrs: Vec<&'a [syn::Attribute]>,
}

impl<'ast> Visit<'ast> for Collector<'ast> {
    fn visit_block(&mut self, block: &'ast syn::Block) {
        self.block_depth += 1;
        visit::visit_block(self, block);
        self.block_depth -= 1;
    }
    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        self.modules.push(&item.ident);
        self.enclosing_attrs.push(&item.attrs);
        visit::visit_item_mod(self, item);
        self.enclosing_attrs.pop();
        self.modules.pop();
        self.test_only = previous;
    }
    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        self.index.implementations.push(Implementation {
            item,
            test_only: self.test_only,
            module_scope: self.block_depth == 0,
        });
        let previous_owner = self.owner_impl.replace(item);
        let previous_trait = self.owner_trait.take();
        self.enclosing_attrs.push(&item.attrs);
        visit::visit_item_impl(self, item);
        self.enclosing_attrs.pop();
        self.owner_impl = previous_owner;
        self.owner_trait = previous_trait;
        self.test_only = previous;
    }
    fn visit_item_trait(&mut self, item: &'ast syn::ItemTrait) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        let previous_trait = self.owner_trait.replace(item);
        let previous_owner = self.owner_impl.take();
        self.enclosing_attrs.push(&item.attrs);
        visit::visit_item_trait(self, item);
        self.enclosing_attrs.pop();
        self.owner_trait = previous_trait;
        self.owner_impl = previous_owner;
        self.test_only = previous;
    }
    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        self.index.callables.push(Callable {
            signature: &item.sig,
            attrs: &item.attrs,
            block: &item.block,
            test_only: self.test_only,
            kind: CallableKind::Function,
            owner_impl: self.owner_impl,
            owner_trait: self.owner_trait,
            modules: self.modules.clone(),
            enclosing_attrs: self.enclosing_attrs.clone(),
            nested_callable: self.callable_depth != 0,
            module_scope: self.block_depth == 0,
        });
        self.callable_depth += 1;
        self.enclosing_attrs.push(&item.attrs);
        visit::visit_item_fn(self, item);
        self.enclosing_attrs.pop();
        self.callable_depth -= 1;
        self.test_only = previous;
    }
    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        self.index.callables.push(Callable {
            signature: &item.sig,
            attrs: &item.attrs,
            block: &item.block,
            test_only: self.test_only,
            kind: CallableKind::Method,
            owner_impl: self.owner_impl,
            owner_trait: self.owner_trait,
            modules: self.modules.clone(),
            enclosing_attrs: self.enclosing_attrs.clone(),
            nested_callable: self.callable_depth != 0,
            module_scope: self.block_depth == 0,
        });
        self.callable_depth += 1;
        self.enclosing_attrs.push(&item.attrs);
        visit::visit_impl_item_fn(self, item);
        self.enclosing_attrs.pop();
        self.callable_depth -= 1;
        self.test_only = previous;
    }
    fn visit_trait_item_fn(&mut self, item: &'ast syn::TraitItemFn) {
        let previous = self.test_only;
        self.test_only |= attributes_are_test_only(&item.attrs);
        if let Some(block) = &item.default {
            self.index.callables.push(Callable {
                signature: &item.sig,
                attrs: &item.attrs,
                block,
                test_only: self.test_only,
                kind: CallableKind::TraitMethod,
                owner_impl: self.owner_impl,
                owner_trait: self.owner_trait,
                modules: self.modules.clone(),
                enclosing_attrs: self.enclosing_attrs.clone(),
                nested_callable: self.callable_depth != 0,
                module_scope: self.block_depth == 0,
            });
        }
        visit::visit_trait_item_fn(self, item);
        self.test_only = previous;
    }
    fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
        self.index.types.push(DeclaredType {
            name: &item.ident,
            test_only: self.test_only || attributes_are_test_only(&item.attrs),
            module_scope: self.block_depth == 0,
        });
        visit::visit_item_enum(self, item);
    }
    fn visit_item_union(&mut self, item: &'ast syn::ItemUnion) {
        self.index.types.push(DeclaredType {
            name: &item.ident,
            test_only: self.test_only || attributes_are_test_only(&item.attrs),
            module_scope: self.block_depth == 0,
        });
        visit::visit_item_union(self, item);
    }
    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        self.index.types.push(DeclaredType {
            name: &item.ident,
            test_only: self.test_only || attributes_are_test_only(&item.attrs),
            module_scope: self.block_depth == 0,
        });
        self.index.structs.push(Structure {
            item,
            module_scope: self.block_depth == 0,
        });
        visit::visit_item_struct(self, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;

    #[test]
    fn indexes_nested_declarations_with_inherited_test_configuration() {
        let file = syn::parse_file(
            r#"
            fn production() {}
            #[cfg(test)] mod tests {
                struct Fixture { value: u8 }
                impl Fixture { fn method(&self) {} }
                trait Example { fn provided(&self) {} }
                fn test_function() { fn nested() {} }
            }
        "#,
        )
        .or_invariant("fixture syntax");
        let index = RustIndex::new(&file);
        assert_eq!(index.structs.len(), 1);
        assert!(
            index
                .types
                .iter()
                .any(|item| item.name == "Fixture" && item.test_only)
        );
        for callable in &index.callables {
            assert_eq!(callable.test_only, callable.signature.ident != "production");
        }
        assert!(
            index
                .callables
                .iter()
                .any(|callable| callable.kind == CallableKind::TraitMethod)
        );
        assert!(
            index
                .callables
                .iter()
                .any(|callable| callable.signature.ident == "nested")
        );
    }
}
