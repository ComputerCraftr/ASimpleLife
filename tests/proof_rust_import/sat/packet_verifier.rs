//! Bind the supported successful product-verifier path to the Rust AST.
use std::collections::BTreeSet;
use syn::{FnArg, Item, Pat, Stmt};

pub(super) fn binding(pat: &Pat, mutable: bool) -> Result<syn::Ident, String> {
    match pat {
        Pat::Ident(id)
            if id.attrs.is_empty()
                && id.by_ref.is_none()
                && id.subpat.is_none()
                && id.mutability.is_some() == mutable =>
        {
            Ok(id.ident.clone())
        }
        _ => Err("unsupported packet verifier binder".into()),
    }
}
pub(super) fn local(stmt: &Stmt, mutable: bool) -> Result<syn::Ident, String> {
    let Stmt::Local(local) = stmt else {
        return Err("packet verifier local".into());
    };
    if !local.attrs.is_empty() {
        return Err("configured packet local".into());
    }
    binding(&local.pat, mutable)
}
pub(super) fn arg(arg: &FnArg, mutable: bool) -> Result<syn::Ident, String> {
    let FnArg::Typed(arg) = arg else {
        return Err("packet verifier receiver".into());
    };
    if !arg.attrs.is_empty() {
        return Err("configured packet argument".into());
    }
    binding(&arg.pat, mutable)
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured packet source".into());
    }
    super::check_rust_namespace_allow(
        &file,
        &[
            "Ports",
            "Certificate",
            "VerificationReport",
            "Budget",
            "u8",
            "Option",
            "Some",
        ],
        &[
            ("Ports", "struct"),
            ("Certificate", "struct"),
            ("VerificationReport", "struct"),
            ("Budget", "struct"),
        ],
    )?;
    for (name, expected) in [
        (
            "Ports",
            syn::parse_quote!(
                #[derive(Clone, Copy, PartialEq, Eq)]
                pub(super) struct Ports {
                    pub left: [[bool; 2]; 4],
                    pub right: [[bool; 2]; 4],
                    pub fixed_disagreement: bool,
                }
            ),
        ),
        (
            "Certificate",
            syn::parse_quote!(
                #[derive(Clone, Copy)]
                pub(super) struct Certificate {
                    ports: Ports,
                    pub count: u8,
                    pub work: usize,
                }
            ),
        ),
        (
            "VerificationReport",
            syn::parse_quote!(
                #[derive(Debug, PartialEq, Eq)]
                pub(super) struct VerificationReport {
                    pub valid: bool,
                    pub work: usize,
                }
            ),
        ),
    ] {
        let mut found = file.items.iter().filter_map(|item| match item {
            Item::Struct(s) if s.ident == name => Some(s),
            _ => None,
        });
        let actual = found.next().ok_or("missing packet verifier structure")?;
        let super_vis: syn::Visibility = syn::parse_quote!(pub(super));
        let crate_vis: syn::Visibility = syn::parse_quote!(pub(in crate::hashlife));
        if found.next().is_some() || (actual.vis != super_vis && actual.vis != crate_vis) {
            return Err("unsupported packet verifier visibility".into());
        }
        let mut normalized = actual.clone();
        normalized.vis = super_vis;
        if normalized != expected {
            return Err("unsupported packet verifier structure".into());
        }
    }
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "verify" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("packet verifier missing")?;
    if fs.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.inputs.len() != 4
    {
        return Err("ambiguous packet verifier".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let ports = arg(args[0], false)?;
    let cert = arg(args[1], false)?;
    let work = arg(args[2], false)?;
    let cancel = arg(args[3], true)?;
    let expected_sig: syn::Signature = syn::parse_quote!(fn verify<F: FnMut() -> bool>(#ports: &Ports, #cert: &Certificate, #work: usize, mut #cancel: F) -> Option<VerificationReport>);
    let expected_vis: syn::Visibility = syn::parse_quote!(pub(super));
    let crate_vis: syn::Visibility = syn::parse_quote!(pub(in crate::hashlife));
    let mut actual_sig = f.sig.clone();
    if actual_sig.inputs.trailing_punct() {
        actual_sig.inputs.pop_punct();
    }
    if actual_sig != expected_sig || (f.vis != expected_vis && f.vis != crate_vis) {
        return Err("unsupported packet verifier signature".into());
    }
    let [
        budget_stmt,
        _,
        _,
        equal_stmt,
        Stmt::Expr(syn::Expr::ForLoop(loop_), None),
        exact_stmt,
        _,
    ] = f.block.stmts.as_slice()
    else {
        return Err("unsupported packet verifier body".into());
    };
    let budget = local(budget_stmt, true)?;
    let equal = local(equal_stmt, true)?;
    let index = binding(&loop_.pat, false)?;
    let exact = local(exact_stmt, false)?;
    let [_, choices_stmt, _] = loop_.body.stmts.as_slice() else {
        return Err("unsupported packet choice loop".into());
    };
    let choices = local(choices_stmt, false)?;
    let mut names = BTreeSet::new();
    for id in [
        &ports, &cert, &work, &cancel, &budget, &equal, &index, &exact, &choices,
    ] {
        if [
            "u8",
            "Option",
            "Some",
            "Budget",
            "Ports",
            "Certificate",
            "VerificationReport",
            "FnMut",
        ]
        .contains(&id.to_string().as_str())
            || !names.insert(id.to_string())
        {
            return Err("packet verifier binding shadow".into());
        }
    }
    let expected: syn::Block = syn::parse_quote!({
        let mut #budget = Budget { left: #work, used: 0, cancel: &mut #cancel, };
        #budget.charge()?;
        if #cert.ports != *#ports { return Some(VerificationReport { valid: false, work: #budget.used, }); }
        let mut #equal = 1_u8;
        for #index in 0..4 {
            #budget.charge()?;
            let #choices = u8::from(#ports.left[#index][0] == #ports.right[#index][0]) + u8::from(#ports.left[#index][1] == #ports.right[#index][1]);
            #equal = #equal.checked_mul(#choices)?;
        }
        let #exact = if #ports.fixed_disagreement { 16 } else { 16 - #equal };
        Some(VerificationReport { valid: #cert.count == #exact, work: #budget.used, })
    });
    if *f.block != expected {
        return Err("unsupported packet verifier operation".into());
    }
    Ok(String::from(
        "definition rust_packet_choice :: \"bool \\<Rightarrow> bool \\<Rightarrow> bool \\<Rightarrow> bool \\<Rightarrow> nat\" where\n  \"rust_packet_choice l0 l1 r0 r1 = (if l0 = r0 then 1 else 0) + (if l1 = r1 then 1 else 0)\"\ndefinition rust_packet_product :: \"nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat\" where\n  \"rust_packet_product c0 c1 c2 c3 = (((1 * c0) * c1) * c2) * c3\"\ndefinition rust_packet_discrepancy :: \"bool \\<Rightarrow> nat \\<Rightarrow> nat\" where\n  \"rust_packet_discrepancy fixed agreements = (if fixed then 16 else 16 - agreements)\"\n",
    ))
}
