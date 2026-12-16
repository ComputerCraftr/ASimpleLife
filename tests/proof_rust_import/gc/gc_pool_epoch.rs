//! Checked local pool-identity transfer guards. Global mutation ownership is separate.
use super::gc_reserved::method_item_with_attrs;
use syn::{Item, parse::Parser, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut owners = file.items.iter().filter_map(|item| match item {
        Item::Struct(item) if item.ident == "NodeColumns" => Some(item),
        _ => None,
    });
    let owner = owners.next().ok_or("missing pool owner")?;
    if owners.next().is_some() {
        return Err("duplicate pool owner".into());
    }
    let expected_epoch: syn::Field = syn::Field::parse_named
        .parse2(quote::quote!(
            #[cfg(feature = "pooled-loader-scratch")] pool_epoch: u64
        ))
        .map_err(|e| e.to_string())?;
    if owner
        .fields
        .iter()
        .filter(|f| f.ident.as_ref().is_some_and(|id| id == "pool_epoch"))
        .count()
        != 1
        || !owner.fields.iter().any(|field| field == &expected_epoch)
    {
        return Err("pool epoch field changed".into());
    }
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let visible: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    let take = method_item_with_attrs(&file, "NodeColumns", "take_unused_loader_pool", &attrs)?;
    let install =
        method_item_with_attrs(&file, "NodeColumns", "install_unused_loader_pool", &attrs)?;
    let release =
        method_item_with_attrs(&file, "NodeColumns", "release_unused_loader_pool", &attrs)?;
    let take_sig: syn::Signature =
        parse_quote!(fn take_unused_loader_pool(&mut self) -> block_pool::BlockPool);
    let install_sig: syn::Signature = parse_quote!(fn install_unused_loader_pool(&mut self, pool: &mut block_pool::BlockPool,) -> bool);
    let release_sig: syn::Signature =
        parse_quote!(fn release_unused_loader_pool(&mut self) -> usize);
    if take.sig != take_sig
        || install.sig != install_sig
        || release.sig != release_sig
        || take.vis != visible
        || install.vis != visible
        || release.vis != visible
    {
        return Err("pool transfer signature changed".into());
    }
    let take_body: syn::Block = parse_quote!({
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.pooled_join_published
            || self.loader_pool.join_reserved()
            || self.pool_relocation_busy()
            || self.loader_pool.capacity() == 0
        {
            return block_pool::BlockPool::default();
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return block_pool::BlockPool::default();
        };
        self.pool_epoch = next_epoch;
        self.pool_used_words = 0;
        std::mem::take(&mut self.loader_pool)
    });
    let install_body: syn::Block = parse_quote!({
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.loader_pool.capacity() != 0
            || pool.capacity() == 0
            || (!pool.has_join() && !pool.is_legacy())
        {
            return false;
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return false;
        };
        self.pool_epoch = next_epoch;
        self.loader_pool = std::mem::take(pool);
        true
    });
    let release_body: syn::Block = parse_quote!({
        if self.pooled_segments != 0
            || self.shape_pool_claim.is_some()
            || self.pooled_join_published
            || self.loader_pool.join_reserved()
            || self.pool_relocation_busy()
            || self.loader_pool.capacity() == 0
        {
            return 0;
        }
        let Some(next_epoch) = self.pool_epoch.checked_add(1) else {
            return 0;
        };
        self.pool_epoch = next_epoch;
        let bytes = self.loader_pool.reserved_bytes();
        self.loader_pool = block_pool::BlockPool::default();
        self.pool_used_words = 0;
        bytes
    });
    let busy = method_item_with_attrs(&file, "NodeColumns", "pool_relocation_busy", &attrs)?;
    let busy_body: syn::Block = parse_quote!({
        #[cfg(feature = "future-memory-audit")]
        {
            self.relocation_in_pool || self.loader_pool.relocation_reserved()
        }
        #[cfg(not(feature = "future-memory-audit"))]
        {
            false
        }
    });
    if busy.sig != parse_quote!(fn pool_relocation_busy(&self) -> bool)
        || !super::gc_reserved_ticket::arena_internal(&busy.vis)
        || busy.block != busy_body
    {
        return Err("pool relocation ownership guard changed".into());
    }
    if take.block != take_body || install.block != install_body || release.block != release_body {
        return Err("pool transfer epoch protocol changed".into());
    }
    let Some(syn::Stmt::Local(binding)) = take.block.stmts.get(1) else {
        return Err("epoch binding".into());
    };
    let Some(init) = &binding.init else {
        return Err("epoch increment".into());
    };
    let syn::Expr::MethodCall(call) = init.expr.as_ref() else {
        return Err("checked epoch increment".into());
    };
    let Some(syn::Expr::Lit(lit)) = call.args.first() else {
        return Err("epoch increment literal".into());
    };
    let syn::Lit::Int(integer) = &lit.lit else {
        return Err("epoch increment integer".into());
    };
    let increment: u64 = integer
        .base10_parse()
        .map_err(|_| "epoch increment overflow")?;
    Ok(format!(
        r#"definition rust_gc_pool_next_epoch :: "nat \<Rightarrow> nat option" where
  "rust_gc_pool_next_epoch epoch = (if epoch + {increment} \<le> 18446744073709551615 then Some (epoch + {increment}) else None)"

definition rust_gc_pool_take :: "nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> (nat \<times> bool \<times> bool) option" where
  "rust_gc_pool_take epoch segments shape_claim join_published join_claim relocation_busy capacity =
    (if segments \<noteq> 0 \<or> shape_claim \<or> join_published \<or> join_claim \<or> relocation_busy \<or> capacity = 0 then None
     else map_option (\<lambda>next. (next, False, True)) (rust_gc_pool_next_epoch epoch))"

definition rust_gc_pool_install :: "nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> (nat \<times> bool \<times> bool) option" where
  "rust_gc_pool_install epoch segments shape_claim owner_capacity donor_capacity has_join legacy =
    (if segments \<noteq> 0 \<or> shape_claim \<or> owner_capacity \<noteq> 0 \<or> donor_capacity = 0 \<or> (\<not> has_join \<and> \<not> legacy) then None
     else map_option (\<lambda>next. (next, True, False)) (rust_gc_pool_next_epoch epoch))"
"#
    ))
}
