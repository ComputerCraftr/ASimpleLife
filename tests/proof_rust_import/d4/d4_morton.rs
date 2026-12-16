//! Import the three bit permutations used for a complete level-three prefix.
use syn::{Expr, ImplItem, Item, Lit, Stmt, parse_quote};

fn unsigned(e: &Expr) -> Result<u64, String> {
    if let Expr::Lit(lit) = e
        && lit.attrs.is_empty()
        && let Lit::Int(n) = &lit.lit
        && matches!(n.suffix(), "" | "u64")
    {
        return n.base10_parse().map_err(|e| e.to_string());
    }
    Err("expected unsigned Morton constant".into())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut donors = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "pullback_packed_morton_prefix" => Some(f),
        _ => None,
    });
    let donor = donors.next().ok_or("missing Morton pullback")?;
    let Some(Stmt::Local(local)) = donor.block.stmts.first() else {
        return Err("missing digit masks".into());
    };
    let Some(Expr::Array(array)) = local.init.as_ref().map(|i| i.expr.as_ref()) else {
        return Err("nonliteral Morton stages".into());
    };
    let expected: syn::ItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        fn pullback_packed_morton_prefix(mut word: u64, level: u32, frame: Symmetry) -> u64 {
            let digit_masks = #array;
            let permutation = frame.quadrant_perm();
            let digits = usize::try_from(level).or_invariant("packed Morton depth fits");
            for &(span, mask) in &digit_masks[..digits] {
                let mut reordered = 0;
                for (output, input) in permutation.into_iter().enumerate() {
                    let bits = (word >> ((3 - input) * span)) & mask;
                    reordered |= bits << ((3 - output) * span);
                }
                word = reordered;
            }
            word
        }
    };
    if donors.next().is_some()
        || *donor != expected
        || array.elems.len() != 3
        || !array.attrs.is_empty()
    {
        return Err("unsupported Morton pullback".into());
    }
    // Check the authoritative caller, including both storage layouts. A shallow
    // row never reaches the deeper traversal after this return.
    let cfg: syn::Attribute = parse_quote!(#[cfg(feature = "authoritative-d4")]);
    let mut callers = file.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.is_none() && i.attrs.is_empty() &&
            matches!(&*i.self_ty, syn::Type::Path(p) if p.path.is_ident("HashLifeEngine")) => Some(&i.items),
        _ => None
    }).flatten().filter_map(|item|match item{
        ImplItem::Fn(f) if f.sig.ident=="canonical_prefix" && f.attrs==[cfg.clone()] => Some(f),
        _=>None
    });
    let caller = callers.next().ok_or("missing authoritative prefix")?;
    let [Stmt::Expr(Expr::Loop(body), None)] = caller.block.stmts.as_slice() else {
        return Err("unexpected prefix entry".into());
    };
    let shallow: syn::Block = parse_quote!({
        let meta = self.canonical_caches.shapes[shape.index()];
        let frame = shape.frame();
        #[cfg(not(feature = "pressure-short-prefix"))]
        if frame == Symmetry::Identity || meta.key.level == 0 {
            return meta.prefix;
        }
        if meta.key.level <= 3 {
            #[cfg(feature = "pressure-short-prefix")]
            let word = meta.prefix;
            #[cfg(not(feature = "pressure-short-prefix"))]
            let word = meta.prefix.words[0];
            let physical = if frame == Symmetry::Identity {
                word
            } else {
                pullback_packed_morton_prefix(word, meta.key.level, frame)
            };
            return SemanticPrefix {
                words: [physical, 0],
                bit_len: 1 << (2 * meta.key.level),
                complete: true,
            };
        }
    });
    let sig: syn::Signature =
        parse_quote!(fn canonical_prefix(&self, mut shape: CanonicalNodeRef,) -> SemanticPrefix);
    if callers.next().is_some()
        || caller.sig != sig
        || !body.attrs.is_empty()
        || !body.body.stmts.starts_with(&shallow.stmts)
    {
        return Err("changed shallow prefix selection".into());
    }
    let deeper: syn::Block = parse_quote!({
        if meta.key.level == 4 {
            return self.physical_parent_prefix(4, self.oriented_shape_children(shape));
        }
        let leading = meta.key.children[frame.quadrant_perm()[0]];
        shape = self.apply_shape_frame(leading, frame);
    });
    if body.body.stmts.get(shallow.stmts.len()..) != Some(deeper.stmts.as_slice()) {
        return Err("changed recursive prefix descent".into());
    }
    let mut parents = file.items.iter().filter_map(|item| match item {
        Item::Impl(owner) if owner.trait_.is_none() && owner.attrs.is_empty() &&
            matches!(&*owner.self_ty, syn::Type::Path(p) if p.path.is_ident("HashLifeEngine")) => Some(&owner.items),
        _ => None,
    }).flatten().filter_map(|item| match item {
        ImplItem::Fn(function) if function.sig.ident == "physical_parent_prefix" => Some(function),
        _ => None,
    });
    let parent: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        fn physical_parent_prefix(&self, level: u32, children: [CanonicalNodeRef; 4],) -> SemanticPrefix {
            match level {
                1..=3 => SemanticPrefix::parent(children.map(|child| self.canonical_prefix(child))),
                4 => {
                    let left = self.canonical_prefix(children[0]);
                    let right = self.canonical_prefix(children[1]);
                    SemanticPrefix { words: [left.words[0], right.words[0]], bit_len: 128, complete: false, }
                }
                _ => SemanticPrefix { complete: false, ..self.canonical_prefix(children[0]) },
            }
        }
    };
    if parents.next() != Some(&parent) || parents.next().is_some() {
        return Err("changed physical parent prefix".into());
    }
    let mut action = "w".to_owned();
    let mut actions = Vec::new();
    for e in &array.elems {
        let Expr::Tuple(pair) = e else {
            return Err("invalid Morton pair".into());
        };
        if !pair.attrs.is_empty() || pair.elems.len() != 2 {
            return Err("invalid digit arity".into());
        }
        let span = unsigned(&pair.elems[0])?;
        let mask = unsigned(&pair.elems[1])?;
        if !(1..=21).contains(&span) {
            return Err("invalid u64 shift".into());
        }
        action = format!("rust_morton_digit {span} {mask} f ({action})");
        actions.push(action.clone());
    }
    Ok(format!(
        r#"
definition rust_large_parent_prefix_words :: "nat \<Rightarrow> (64 word \<times> 64 word) \<Rightarrow> (64 word \<times> 64 word) \<Rightarrow> (64 word \<times> 64 word)" where
  "rust_large_parent_prefix_words level left right =
    (if level = 4 then (fst left, fst right) else left)"
definition rust_morton_digit :: "nat \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_morton_digit s m f w = foldr (\<lambda>q acc.
    push_bit ((3-q)*s) (drop_bit ((3-(rust_uniform_quad_perms ! f ! q))*s) w AND m) OR acc)
    [0,1,2,3] 0"
definition rust_morton_level_one :: "nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_morton_level_one f w = (if f=0 then w else {one})"
definition rust_morton_level_two :: "nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_morton_level_two f w = (if f=0 then w else {two})"
definition rust_morton_level_three :: "nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_morton_level_three f w = (if f=0 then w else {action})"
"#,
        one = actions[0],
        two = actions[1],
    ))
}
