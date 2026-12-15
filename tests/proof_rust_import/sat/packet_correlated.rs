//! Bind the successful correlated joint-output verifier to its Rust AST.
use super::packet_verifier::{arg, binding, local};
use std::collections::BTreeSet;
use syn::{Item, Stmt};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured correlated source".into());
    }
    super::check_rust_namespace_allow(
        &file,
        &[
            "CorrelatedPorts",
            "Certificate",
            "Report",
            "u8",
            "Option",
            "Some",
        ],
        &[
            ("CorrelatedPorts", "struct"),
            ("Certificate", "struct"),
            ("Report", "struct"),
        ],
    )?;
    let imports: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(use_) => Some(use_),
            _ => None,
        })
        .collect();
    let expected_import: syn::ItemUse = syn::parse_quote!(
        use super::{
            Budget, Factor, Jet, MODULUS, Ports, Q, RECOVERY_SCALE, add, combine, mul, packet,
            product, weight, wire,
        };
    );
    if imports != [&expected_import] {
        return Err("correlated budget import".into());
    }
    for (name, expected) in [
        (
            "CorrelatedPorts",
            syn::parse_quote!(
                #[derive(Clone, Copy, PartialEq, Eq)]
                pub(super) struct CorrelatedPorts {
                    pub left: [[bool; 2]; 4],
                    pub right: [[bool; 2]; 4],
                    pub unary_left: [[bool; 2]; 2],
                    pub unary_right: [[bool; 2]; 2],
                    pub fixed_disagreement: bool,
                }
            ),
        ),
        (
            "Certificate",
            syn::parse_quote!(
                #[derive(Clone, Copy)]
                pub(super) struct Certificate {
                    ports: CorrelatedPorts,
                    pub count: u8,
                    pub work: usize,
                }
            ),
        ),
        (
            "Report",
            syn::parse_quote!(
                #[derive(Debug, PartialEq, Eq)]
                pub(super) struct Report {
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
        let actual = found.next().ok_or("missing correlated structure")?;
        let super_vis: syn::Visibility = syn::parse_quote!(pub(super));
        let crate_vis: syn::Visibility = syn::parse_quote!(pub(in crate::hashlife));
        if found.next().is_some() || (actual.vis != super_vis && actual.vis != crate_vis) {
            return Err("correlated visibility".into());
        }
        let mut normalized = actual.clone();
        normalized.vis = super_vis;
        for field in &mut normalized.fields {
            field.attrs.retain(|a| !a.path().is_ident("doc"));
        }
        if normalized != expected {
            return Err("correlated structure changed".into());
        }
    }
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "verify" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("correlated verifier missing")?;
    if fs.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.inputs.len() != 4
    {
        return Err("ambiguous correlated verifier".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let ports = arg(args[0], false)?;
    let cert = arg(args[1], false)?;
    let work = arg(args[2], false)?;
    let cancel = arg(args[3], true)?;
    let expected_sig: syn::Signature = syn::parse_quote!(fn verify<F: FnMut() -> bool>(#ports: &CorrelatedPorts, #cert: &Certificate, #work: usize, mut #cancel: F) -> Option<Report>);
    let super_vis: syn::Visibility = syn::parse_quote!(pub(super));
    let crate_vis: syn::Visibility = syn::parse_quote!(pub(in crate::hashlife));
    let mut actual_sig = f.sig.clone();
    if actual_sig.inputs.trailing_punct() {
        actual_sig.inputs.pop_punct();
    }
    if actual_sig != expected_sig || (f.vis != super_vis && f.vis != crate_vis) {
        return Err("correlated signature".into());
    }
    let [
        budget_stmt,
        _,
        _,
        equal_stmt,
        Stmt::Expr(syn::Expr::ForLoop(joint_loop), None),
        Stmt::Expr(syn::Expr::ForLoop(unary_loop), None),
        exact_stmt,
        _,
    ] = f.block.stmts.as_slice()
    else {
        return Err("correlated verifier body".into());
    };
    let budget = local(budget_stmt, true)?;
    let equal = local(equal_stmt, true)?;
    let joint = binding(&joint_loop.pat, false)?;
    let unary = binding(&unary_loop.pat, false)?;
    let exact = local(exact_stmt, false)?;
    let [_, choice_stmt, _] = unary_loop.body.stmts.as_slice() else {
        return Err("correlated unary loop".into());
    };
    let choice = local(choice_stmt, false)?;
    let mut names = BTreeSet::new();
    // The two loop binders occupy disjoint scopes and may have the same name.
    for id in [
        &ports, &cert, &work, &cancel, &budget, &equal, &exact, &choice,
    ] {
        if [
            "u8",
            "Option",
            "Some",
            "Budget",
            "CorrelatedPorts",
            "Certificate",
            "Report",
            "FnMut",
        ]
        .contains(&id.to_string().as_str())
            || !names.insert(id.to_string())
        {
            return Err("correlated binding shadow".into());
        }
    }
    for id in [&joint, &unary] {
        if names.contains(&id.to_string())
            || ["u8", "Option", "Some", "Budget"].contains(&id.to_string().as_str())
        {
            return Err("correlated loop shadow".into());
        }
    }
    let expected: syn::Block = syn::parse_quote!({
        let mut #budget = Budget { left: #work, used: 0, cancel: &mut #cancel, };
        #budget.charge()?;
        if *#ports != #cert.ports { return Some(Report { valid: false, work: #budget.used, }); }
        let mut #equal = 0_u8;
        for #joint in 0..4 { #budget.charge()?; #equal += u8::from(#ports.left[#joint] == #ports.right[#joint]); }
        for #unary in 0..2 {
            #budget.charge()?;
            let #choice = u8::from(#ports.unary_left[#unary][0] == #ports.unary_right[#unary][0]) + u8::from(#ports.unary_left[#unary][1] == #ports.unary_right[#unary][1]);
            #equal = #equal.checked_mul(#choice)?;
        }
        let #exact = if #ports.fixed_disagreement { 16 } else { 16 - #equal };
        Some(Report { valid: #exact == #cert.count, work: #budget.used, })
    });
    if *f.block != expected {
        return Err("correlated verifier operation changed".into());
    }
    Ok(r#"definition rust_corr_joint :: "(bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> (bool \<times> bool) \<Rightarrow> nat" where
  "rust_corr_joint a0 a1 a2 a3 b0 b1 b2 b3 = (if a0=b0 then 1 else 0) + (if a1=b1 then 1 else 0) + (if a2=b2 then 1 else 0) + (if a3=b3 then 1 else 0)"
definition rust_corr_choice :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat" where
  "rust_corr_choice a0 a1 b0 b1 = (if a0=b0 then 1 else 0) + (if a1=b1 then 1 else 0)"
definition rust_corr_product :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_corr_product joint c0 c1 = (joint*c0)*c1"
definition rust_corr_difference :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_corr_difference fixed agreements = (if fixed then 16 else 16-agreements)"
"#.into())
}
