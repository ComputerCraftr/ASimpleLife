//! Source-checked bounded twelve-chart admission.
use super::source_policy_alpha as alpha;
use syn::{ImplItem, Item};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    super::atlas_arithmetic::check_count(&file)?;
    super::atlas_arithmetic::check_const(&file, "SIDE", 7)?;
    super::check_rust_namespace(&file, &["u8", "usize", "Option", "Some", "None"])?;
    let mut reads = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "READS" => Some(c),
        _ => None,
    });
    let reads_const = reads.next().ok_or("missing atlas reads constant")?;
    if reads.next().is_some()
        || !reads_const.attrs.is_empty()
        || !matches!(reads_const.vis, syn::Visibility::Inherited)
        || *reads_const.ty != syn::parse_quote!(usize)
        || *reads_const.expr != syn::parse_quote!(COUNT * SIDE * SIDE)
    {
        return Err("unsupported atlas reads constant".into());
    }
    let mut owners = file.items.iter().filter_map(|item| match item {
        Item::Impl(owner) if matches!(owner.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(owner),
        _ => None,
    });
    let owner = owners.next().ok_or("missing atlas source owner")?;
    if owners.next().is_some() || owner.trait_.is_some() || !owner.attrs.is_empty() {
        return Err("ambiguous atlas source owner".into());
    }
    let wrappers: [syn::ImplItemFn; 2] = [
        syn::parse_quote!(
            pub fn disconnected_atlas(
                &mut self,
                origin: (Coord, Coord),
                budget: usize,
            ) -> Option<DisconnectedAtlas<'_>> {
                self.bind_disconnected_atlas(origin, budget, None)
            }
        ),
        syn::parse_quote!(
            pub fn disconnected_atlas_cancellable<'a>(
                &'a mut self,
                origin: (Coord, Coord),
                budget: usize,
                cancelled: &'a dyn Fn() -> bool,
            ) -> Option<DisconnectedAtlas<'a>> {
                self.bind_disconnected_atlas(origin, budget, Some(cancelled))
            }
        ),
    ];
    for expected in wrappers {
        let mut actual = owner.items.iter().filter_map(|item| match item {
            ImplItem::Fn(f) if f.sig.ident == expected.sig.ident => Some(f),
            _ => None,
        });
        let wrapper = actual.next().ok_or("missing atlas wrapper")?;
        let mut actual_sig = wrapper.sig.clone();
        let mut expected_sig = expected.sig.clone();
        actual_sig.inputs = actual_sig.inputs.into_iter().collect();
        expected_sig.inputs = expected_sig.inputs.into_iter().collect();
        let actual_alpha = alpha::alpha_pair(&actual_sig, &wrapper.block);
        if actual.next().is_some()
            || !matches!(wrapper.vis, syn::Visibility::Public(_))
            || wrapper.attrs.iter().any(|a| !a.path().is_ident("doc"))
            || actual_alpha.is_none()
            || actual_alpha != alpha::alpha_pair(&expected_sig, &expected.block)
        {
            return Err("unsupported atlas wrapper".into());
        }
    }
    let mut methods = owner.items.iter().filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == "bind_disconnected_atlas" => Some(f),
        _ => None,
    });
    let method = methods.next().ok_or("missing atlas binder")?;
    let expected: syn::ImplItemFn = syn::parse_quote! {
        fn bind_disconnected_atlas<'a>(&'a mut self, origin: (Coord, Coord), budget: usize, cancelled: Option<&'a dyn Fn() -> bool>) -> Option<DisconnectedAtlas<'a>> {
            origin.0.checked_add(27)?;
            origin.1.checked_add(20)?;
            let root = self.current_root?;
            let epoch = self.engine.arena_epoch;
            let level = usize::try_from(self.engine.node_columns.level(root)).ok()?;
            let work = READS.checked_mul(level.checked_add(1)?)?.checked_add(12 * 9)?;
            if work > budget || cancelled.is_some_and(|check| check()) || self.engine.poll_advance_cancellation() { return None; }
            let mut marks = [false; COUNT];
            let mut source_reads = 0;
            for (chart, mark) in marks.iter_mut().enumerate() {
                let ox = origin.0.checked_add(Coord::try_from((chart % 4) * SIDE).ok()?)?;
                let oy = origin.1.checked_add(Coord::try_from((chart / 4) * SIDE).ok()?)?;
                let mut live = [[false; SIDE]; SIDE];
                for (y, row) in live.iter_mut().enumerate() {
                    if cancelled.is_some_and(|check| check()) || self.engine.poll_advance_cancellation() { return None; }
                    for (x, cell) in row.iter_mut().enumerate() {
                        *cell = self.engine.node_cell_alive(root, self.current_origin_x, self.current_origin_y,
                            ox.checked_add(Coord::try_from(x).ok()?)?, oy.checked_add(Coord::try_from(y).ok()?)?,);
                        source_reads += 1;
                        if *cell && atlas_border(x, y) { return None; }
                    }
                }
                let mut neighbors = 0;
                for (y, row) in live.iter().enumerate().skip(2).take(3) {
                    for (x, &cell) in row.iter().enumerate().skip(2).take(3) {
                        if x != 3 || y != 3 { neighbors += usize::from(cell); }
                    }
                }
                *mark = atlas_life(live[3][3], neighbors);
            }
            if self.engine.arena_epoch != epoch || self.current_root != Some(root)
                || cancelled.is_some_and(|check| check()) || self.engine.poll_advance_cancellation() { return None; }
            Some(DisconnectedAtlas { session: self, marks, epoch, source_reads, cancelled, })
        }
    };
    let mut actual_sig = method.sig.clone();
    let mut expected_sig = expected.sig.clone();
    actual_sig.inputs = actual_sig.inputs.into_iter().collect();
    expected_sig.inputs = expected_sig.inputs.into_iter().collect();
    let actual = alpha::alpha_pair(&actual_sig, &method.block);
    let reference = alpha::alpha_pair(&expected_sig, &expected.block);
    if methods.next().is_some()
        || !matches!(method.vis, syn::Visibility::Inherited)
        || method.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || actual.is_none()
        || actual != reference
    {
        return Err("unsupported atlas admission control or sample".into());
    }
    Ok(r#"definition rust_atlas_cell :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_atlas_cell reader chart x y = reader ((chart mod 4) * 7 + x) ((chart div 4) * 7 + y)"

definition rust_atlas_clear :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_atlas_clear reader chart \<longleftrightarrow> (\<forall>x<7. \<forall>y<7. rust_atlas_border x y \<longrightarrow> \<not> rust_atlas_cell reader chart x y)"

definition rust_atlas_mark :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_atlas_mark reader chart = rust_atlas_life (rust_atlas_cell reader chart 3 3)
    (length (filter id (map (\<lambda>(x,y). rust_atlas_cell reader chart x y) [(2,2),(3,2),(4,2),(2,3),(4,3),(2,4),(3,4),(4,4)])))"

definition rust_atlas_bind :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> (bool list \<times> nat) option" where
  "rust_atlas_bind reader level budget preflight_ok cancel_during epoch_ok cancel_after =
    (if \<not> preflight_ok \<or> 588 * (level + 1) + 108 > budget \<or> cancel_during \<or> \<not> epoch_ok \<or> cancel_after \<or> (\<exists>chart<12. \<not> rust_atlas_clear reader chart)
     then None else Some (map (rust_atlas_mark reader) [0..<12], 588))"
"#.into())
}
