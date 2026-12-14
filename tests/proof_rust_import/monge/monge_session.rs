//! Closed typed source check for the public Monge session boundary.
use syn::{ImplItem, Item};

const EXPECTED: &str = r###"    pub(in crate::hashlife) fn try_monge_four_tick(
        &mut self,
        origin: (Coord, Coord),
        demand: crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostDemand,
        budget: usize,
    ) -> Option<
        crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostResult,
    > {
        let options = &self.engine.future_state.experimental.constraint_separator;
        if !options.monge_marked
            || budget > options.read_limit
            || self.engine.poll_advance_cancellation()
        {
            return None;
        }
        origin.0.checked_add(15)?;
        origin.1.checked_add(15)?;
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        let reads = if demand.carry_sector {
            93_usize
        } else {
            92_usize
        };
        let node_work = reads.checked_mul(
            usize::try_from(self.engine.node_columns.level(root))
                .ok()?
                .checked_add(1)?,
        )?;
        let remaining = budget.checked_sub(node_work)?;
        let mut result =
            crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                demand,
                remaining,
                |x, y| {
                    self.engine.node_cell_alive(
                        root,
                        self.current_origin_x,
                        self.current_origin_y,
                        origin.0 + Coord::from(x),
                        origin.1 + Coord::from(y),
                    )
                },
            )?;
        result.work_bound = result.work_bound.checked_add(node_work)?;
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        Some(result)
    }"###;

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut methods=file.items.iter().filter_map(|item|match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(i), _=>None,
    }).flat_map(|i| i.items.iter().filter_map(move |item|match item {ImplItem::Fn(f) if f.sig.ident=="try_monge_four_tick" =>Some((i,f)), _=>None}));
    let (owner, actual) = methods.next().ok_or("Monge session missing")?;
    let required: syn::Attribute =
        syn::parse_quote!(#[cfg(any(test, feature = "experimental-future"))]);
    if methods.next().is_some()
        || !owner.attrs.is_empty()
        || actual
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .ne([&required])
    {
        return Err("configured or ambiguous Monge session".into());
    }
    let expected: syn::ImplItemFn =
        syn::parse_str(EXPECTED).map_err(|e| format!("Monge session expected syntax: {e}"))?;
    if actual.vis != expected.vis || actual.sig != expected.sig || actual.block != expected.block {
        return Err("Monge session source boundary changed".into());
    }
    Ok(r#"definition rust_monge_session_reads :: "bool \<Rightarrow> nat" where
  "rust_monge_session_reads carry = (if carry then 93 else 92)"
definition rust_monge_session_node_work :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_monge_session_node_work carry level = rust_monge_session_reads carry * (level + 1)"
definition rust_monge_session :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> ('a \<times> nat) option) \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> ('a \<times> nat) option" where
  "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok =
    (let work = rust_monge_session_node_work carry level in
      if \<not> enabled \<or> budget > limit \<or> budget > usize_max \<or> cancelled \<or> \<not> origin_ok \<or> \<not> root_ok \<or>
         level + 1 > usize_max \<or> work > usize_max \<or> work > budget then None
      else case solve (budget - work) of None \<Rightarrow> None | Some (value,inner_work) \<Rightarrow>
        if inner_work + work > usize_max \<or> post_cancel \<or> \<not> epoch_ok then None
        else Some (value,inner_work + work))"
"#.into())
}
