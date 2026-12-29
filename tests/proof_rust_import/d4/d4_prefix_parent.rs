//! Source contract for the bounded equal-child semantic-prefix assembly.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut owners = file.items.iter().filter_map(|item| match item {
        Item::Impl(owner)
            if owner.trait_.is_none() && *owner.self_ty == parse_quote!(SemanticPrefix) =>
        {
            Some(owner)
        }
        _ => None,
    });
    let owner = owners
        .next()
        .ok_or("missing semantic prefix implementation")?;
    if owners.next().is_some() || !owner.attrs.is_empty() {
        return Err("ambiguous semantic prefix implementation".into());
    }
    let limits: Vec<_> = owner
        .items
        .iter()
        .filter_map(|item| match item {
            ImplItem::Const(value) if value.ident == "LIMIT" => Some(value),
            _ => None,
        })
        .collect();
    let [limit] = limits.as_slice() else {
        return Err("missing semantic prefix bound".into());
    };
    if limit.ty != parse_quote!(usize) || limit.expr != parse_quote!(128) || !limit.attrs.is_empty()
    {
        return Err("changed semantic prefix bound".into());
    }
    let mut leaves = owner.items.iter().filter_map(|item| match item {
        ImplItem::Fn(method) if method.sig.ident == "leaf" => Some(method),
        _ => None,
    });
    let leaf = leaves.next().ok_or("missing semantic prefix leaf")?;
    let leaf_signature: syn::Signature = parse_quote!(fn leaf(alive: bool) -> Self);
    let leaf_value: Expr = parse_quote! {
        Self { words: [u64::from(alive) << 63, 0], bit_len: 1, complete: true, }
    };
    if leaves.next().is_some()
        || leaf.sig != leaf_signature
        || !leaf.attrs.is_empty()
        || !matches!(leaf.block.stmts.as_slice(), [Stmt::Expr(value, None)] if *value == leaf_value)
    {
        return Err("changed semantic prefix leaf".into());
    }

    let mut methods = owner.items.iter().filter_map(|item| match item {
        ImplItem::Fn(method) if method.sig.ident == "parent" => Some(method),
        _ => None,
    });
    let method = methods.next().ok_or("missing semantic prefix parent")?;
    let signature: syn::Signature = parse_quote!(fn parent(children: [Self; 4]) -> Self);
    if methods.next().is_some() || method.sig != signature || !method.attrs.is_empty() {
        return Err("changed semantic prefix parent signature".into());
    }
    let [
        first,
        second,
        Stmt::Expr(Expr::ForLoop(loop_), None),
        result,
    ] = method.block.stmts.as_slice()
    else {
        return Err("changed semantic prefix parent structure".into());
    };
    let initial: [Stmt; 2] = [
        parse_quote!(let mut prefix = 0_u128;),
        parse_quote!(let mut output_bit = 0_usize;),
    ];
    if first != &initial[0]
        || second != &initial[1]
        || loop_.pat != parse_quote!(child)
        || *loop_.expr != parse_quote!(children)
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
    {
        return Err("changed semantic prefix iteration".into());
    }
    let expected: syn::Block = parse_quote!({
        let count = usize::from(child.bit_len).min(Self::LIMIT - output_bit);
        if count == 0 {
            continue;
        }
        let bits = u128::from(child.words[0]) << 64 | u128::from(child.words[1]);
        let keep = u128::MAX << (Self::LIMIT - count);
        prefix |= (bits & keep) >> output_bit;
        output_bit += count;
        if output_bit == Self::LIMIT {
            break;
        }
    });
    if loop_.body != expected {
        return Err("changed semantic prefix concatenation".into());
    }
    let returned: Expr = parse_quote! {
        Self {
            words: [u64::try_from(prefix >> 64).or_invariant("prefix high word fits"),
                    u64::try_from(prefix & u128::from(u64::MAX)).or_invariant("prefix low word fits"),],
            bit_len: u16::try_from(output_bit).or_invariant("semantic prefix exceeds 128 bits"),
            complete: children.iter().all(|child| child.complete) && children.iter().map(|child| usize::from(child.bit_len)).sum::<usize>() <= Self::LIMIT,
        }
    };
    if !matches!(result, Stmt::Expr(expr, None) if *expr == returned) {
        return Err("changed semantic prefix result or completeness".into());
    }
    let stored: Vec<_> = owner
        .items
        .iter()
        .filter_map(|item| match item {
            ImplItem::Fn(method) if method.sig.ident == "stored" => Some(method),
            _ => None,
        })
        .collect();
    let short: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "pressure-short-prefix")]
        fn stored(self) -> u64 { self.words[0] }
    };
    let full: syn::ImplItemFn = parse_quote! {
        #[cfg(not(feature = "pressure-short-prefix"))]
        fn stored(self) -> Self { self }
    };
    if stored != [&short, &full] {
        return Err("changed stored prefix projection".into());
    }
    Ok(include_str!("fixtures/rust_semantic_prefix_leaf.thy.fixture").into())
}
