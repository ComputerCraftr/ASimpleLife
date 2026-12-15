//! Bind the bounded packet's modular arithmetic and successful recovery tail.
use super::packet_verifier::{arg, binding, local};
use std::collections::BTreeSet;
use syn::{Item, Stmt};

fn arithmetic(file: &syn::File, name: &str, multiply: bool) -> Result<(), String> {
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing packet arithmetic")?;
    if fs.next().is_some() || !f.attrs.is_empty() || f.sig.inputs.len() != 2 {
        return Err("ambiguous packet arithmetic".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let left = arg(args[0], false)?;
    let right = arg(args[1], false)?;
    if left == right
        || ["MODULUS", "i128"].contains(&left.to_string().as_str())
        || ["MODULUS", "i128"].contains(&right.to_string().as_str())
    {
        return Err("packet arithmetic shadow".into());
    }
    let func = &f.sig.ident;
    let signature: syn::Signature = syn::parse_quote!(fn #func(#left:i128,#right:i128)->i128);
    // Build the identifier structurally, never by interpreting source text.
    let mut expected = signature;
    expected.ident = f.sig.ident.clone();
    let mut actual = f.sig.clone();
    if actual.inputs.trailing_punct() {
        actual.inputs.pop_punct();
    }
    if actual != expected || !matches!(f.vis, syn::Visibility::Inherited) {
        return Err("packet arithmetic signature".into());
    }
    let expected_block: syn::Block = if multiply {
        syn::parse_quote!({ (#left * #right).rem_euclid(MODULUS) })
    } else {
        syn::parse_quote!({ (#left + #right).rem_euclid(MODULUS) })
    };
    if *f.block != expected_block {
        return Err("packet arithmetic operation changed".into());
    }
    Ok(())
}

fn wire(file: &syn::File) -> Result<(), String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "wire" => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("missing packet wire")?;
    let expected: syn::ItemFn = syn::parse_quote! {
        fn wire<F: FnMut() -> bool>(t: i128, x: usize, y: usize, budget: &mut Budget<'_, F>,) -> Option<Jet> {
            let difference = y as i128 - x as i128;
            let mut p = [0_i128; Q];
            p[0] = 1;
            for q in [-2_i128, -1, 0, 1] {
                if q == difference { continue; }
                let mut next = [0; Q];
                for i in 0..Q {
                    budget.charge()?;
                    next[i] += p[i] * (t - q);
                    if i + 1 < Q { next[i + 1] += 4 * p[i]; }
                }
                p = next;
            }
            for value in &mut p {
                budget.charge()?;
                if *value % 2 != 0 { return None; }
                *value = (-*value / 2).rem_euclid(MODULUS);
            }
            Some(p)
        }
    };
    if matches.next().is_some() || *f != expected {
        return Err("packet wire polynomial changed".into());
    }
    Ok(())
}

fn weight(file: &syn::File) -> Result<(), String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "weight" => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("missing packet weight")?;
    let expected: syn::ItemFn = syn::parse_quote! {
        fn weight<F: FnMut() -> bool>(j: usize, budget: &mut Budget<'_, F>) -> Option<i128> {
            let mut binomial = 1_i128;
            let mut sum = 0;
            for k in 0..=(11 - j) {
                budget.charge()?;
                if k > 0 {
                    binomial = binomial * (11 + k) as i128 / k as i128;
                }
                sum += binomial * (1_i128 << k) * (1_i128 << (2 * (11 - j - k)));
            }
            Some(sum)
        }
    };
    if matches.next().is_some() || *f != expected {
        return Err("packet interpolation weight changed".into());
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    // Pins constants, Certificate layout and the independent verifier as well.
    super::packet_precision::translate(source)?;
    super::packet_verifier::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    super::check_rust_namespace_allow(
        &file,
        &[
            "add",
            "mul",
            "jets",
            "weight",
            "Budget",
            "Q",
            "MODULUS",
            "RECOVERY_SCALE",
            "u8",
            "Option",
            "Some",
        ],
        &[
            ("add", "fn"),
            ("mul", "fn"),
            ("jets", "fn"),
            ("weight", "fn"),
            ("Budget", "struct"),
            ("Q", "const"),
            ("MODULUS", "const"),
            ("RECOVERY_SCALE", "const"),
        ],
    )?;
    arithmetic(&file, "add", false)?;
    arithmetic(&file, "mul", true)?;
    weight(&file)?;
    wire(&file)?;
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "analyze" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing packet analyze")?;
    if fs.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.inputs.len() != 4
    {
        return Err("ambiguous packet analyze".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let ports = arg(args[0], false)?;
    let precision = arg(args[1], false)?;
    let work = arg(args[2], false)?;
    let cancel = arg(args[3], true)?;
    let signature: syn::Signature = syn::parse_quote!(fn analyze<F: FnMut()->bool>(#ports:&Ports,#precision:u8,#work:usize,mut #cancel:F)->Option<Certificate>);
    let mut actual = f.sig.clone();
    if actual.inputs.trailing_punct() {
        actual.inputs.pop_punct();
    }
    let vis_super: syn::Visibility = syn::parse_quote!(pub(super));
    let vis_crate: syn::Visibility = syn::parse_quote!(pub(in crate::hashlife));
    if actual != signature || (f.vis != vis_super && f.vis != vis_crate) {
        return Err("packet analyze signature".into());
    }
    let [
        _,
        budget_stmt,
        minus_stmt,
        plus_stmt,
        total_stmt,
        Stmt::Expr(syn::Expr::ForLoop(loop_), None),
        _,
        count_stmt,
        _,
        _,
    ] = f.block.stmts.as_slice()
    else {
        return Err("packet analyze body".into());
    };
    let budget = local(budget_stmt, true)?;
    let minus = local(minus_stmt, false)?;
    let plus = local(plus_stmt, false)?;
    let total = local(total_stmt, true)?;
    let index = binding(&loop_.pat, false)?;
    let count = local(count_stmt, false)?;
    let [_, term_stmt, _] = loop_.body.stmts.as_slice() else {
        return Err("packet recovery loop".into());
    };
    let term = local(term_stmt, false)?;
    let mut names = BTreeSet::new();
    for id in [
        &ports, &precision, &work, &cancel, &budget, &minus, &plus, &total, &index, &count, &term,
    ] {
        if [
            "add",
            "mul",
            "jets",
            "weight",
            "Budget",
            "Q",
            "MODULUS",
            "RECOVERY_SCALE",
            "u8",
            "Option",
            "Some",
        ]
        .contains(&id.to_string().as_str())
            || !names.insert(id.to_string())
        {
            return Err("packet analyze shadow".into());
        }
    }
    let count_field: syn::FieldValue = if count == "count" {
        syn::parse_quote!(#count)
    } else {
        syn::parse_quote!(count: #count)
    };
    let expected: syn::Block = syn::parse_quote!({
        if #precision != 39 {return None;}
        let mut #budget = Budget {left:#work,used:0,cancel:&mut #cancel,};
        let #minus=jets(#ports,-1,&mut #budget)?;
        let #plus=jets(#ports,1,&mut #budget)?;
        let mut #total=0;
        for #index in 0..Q {
            #budget.charge()?;
            let #term=if #index % 2 == 0 {add(#minus[#index],#plus[#index])} else {add(#minus[#index],-#plus[#index])};
            #total=add(#total,mul(weight(#index,&mut #budget)?,#term));
        }
        if #total % RECOVERY_SCALE != 0 {return None;}
        let #count=u8::try_from(#total / RECOVERY_SCALE).ok()?;
        if #count > 16 {return None;}
        Some(Certificate {ports:*#ports,#count_field,work:#budget.used,})
    });
    if *f.block != expected {
        return Err("packet recovery path changed".into());
    }
    Ok(r#"definition rust_packet_add :: "int \<Rightarrow> int \<Rightarrow> int" where
  "rust_packet_add a b = (a+b) mod int rust_packet_modulus"
definition rust_packet_mul :: "int \<Rightarrow> int \<Rightarrow> int" where
  "rust_packet_mul a b = (a*b) mod int rust_packet_modulus"
definition rust_packet_wire_numerator :: "int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> int" where
  "rust_packet_wire_numerator t x y =
    -(\<Prod>q \<in> set [-2,-1,0,1] - {y-x}. t-q)"
definition rust_packet_weight :: "nat \<Rightarrow> nat" where
  "rust_packet_weight j = snd (foldl (\<lambda>(b,s) k.
    let next = (if k = 0 then b else b * (11 + k) div k)
    in (next, s + next * 2 ^ k * 4 ^ (11 - j - k))) (1,0) [0..<12-j])"
definition rust_packet_recover :: "nat \<Rightarrow> nat option" where
  "rust_packet_recover residue = (if residue mod rust_packet_scale = 0 \<and> residue div rust_packet_scale \<le> 16 then Some (residue div rust_packet_scale) else None)"
"#.into())
}
