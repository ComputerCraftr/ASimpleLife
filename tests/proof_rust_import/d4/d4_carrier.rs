//! Source checks for ordinary/projected task frame carriage and publication.
use syn::{Expr, ImplItem, Item, Member, Stmt, parse_quote, visit::Visit};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut fs=file.items.iter().filter_map(|item|match item { Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&i.items), _=>None }).flatten().filter_map(|i|match i { ImplItem::Fn(f) if f.sig.ident==name => Some(f), _=>None });
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
#[derive(Default)]
struct Nodes<'a> {
    statements: Vec<&'a Stmt>,
    structs: Vec<&'a syn::ExprStruct>,
    assigns: Vec<&'a syn::ExprAssign>,
    loops: Vec<&'a syn::ExprForLoop>,
}
impl<'ast> Visit<'ast> for Nodes<'ast> {
    fn visit_stmt(&mut self, s: &'ast Stmt) {
        self.statements.push(s);
        syn::visit::visit_stmt(self, s);
    }
    fn visit_expr_struct(&mut self, e: &'ast syn::ExprStruct) {
        self.structs.push(e);
        syn::visit::visit_expr_struct(self, e);
    }
    fn visit_expr_assign(&mut self, e: &'ast syn::ExprAssign) {
        self.assigns.push(e);
        syn::visit::visit_expr_assign(self, e);
    }
    fn visit_expr_for_loop(&mut self, e: &'ast syn::ExprForLoop) {
        self.loops.push(e);
        syn::visit::visit_expr_for_loop(self, e);
    }
}
fn contains_field(nodes: &Nodes<'_>, name: &str, field: &str, expression: Expr) -> bool {
    nodes
        .structs
        .iter()
        .filter(|s| s.path.is_ident(name))
        .flat_map(|s| s.fields.iter())
        .any(|f| matches!(&f.member,Member::Named(n) if n==field) && f.expr == expression)
}
fn contains_stmt(nodes: &Nodes<'_>, s: Stmt) -> bool {
    nodes.statements.contains(&&s)
}
fn contains_assign(nodes: &Nodes<'_>, left: Expr, right: Expr) -> bool {
    nodes
        .assigns
        .iter()
        .any(|a| *a.left == left && *a.right == right)
}

pub fn translate(
    discovery: &str,
    spatial: &str,
    arena: &str,
    builders: &str,
    flush: &str,
) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let discovery = parse(discovery)?;
    let spatial = parse(spatial)?;
    let arena = parse(arena)?;
    let builders = parse(builders)?;
    let flush = parse(flush)?;
    let frame = method(&flush, "step0_physical_to_owner")?;
    let frame_expected: syn::Block = parse_quote!({
        #[cfg(feature = "authoritative-d4")]
        if task.key.symmetry_admitted {
            return self
                .node_columns
                .identity_ref(task.source_node)
                .frame()
                .inverse();
        }
        let _ = task;
        Symmetry::Identity
    });
    if frame.block != frame_expected {
        return Err("physical to owner frame".into());
    }
    let publish = method(&flush, "publish_step0_task")?;
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "authoritative-d4")]
        if key.symmetry_admitted && frame != Symmetry::Identity {
            let entry = PackedSymmetryKey {
                packed: self.node_columns.packed_key(result),
                symmetry: frame.inverse(),
            };
            #[cfg(any(test, feature = "future-memory-audit"))]
            {
                self.stats.scheduler.frames.framed_publications += 1;
            }
            self.record_and_publish_jump_entry(key, key.fingerprint(), entry);
            return;
        }
        let owner = if frame == Symmetry::Identity {
            result
        } else {
            let packed = self.node_columns.packed_key(result);
            self.materialize_oriented_packed_result(packed, Symmetry::Identity, frame)
        };
        if !self.allocation_failed() {
            self.insert_canonical_jump_result(key, owner);
        }
    });
    if publish.block != expected {
        return Err("step0 owner publication".into());
    }
    let physical = method(&arena, "physical_discovered_identity")?;
    let expected_physical: syn::Block = parse_quote!({
        if self.poll_advance_cancellation() {
            return None;
        }
        #[cfg(feature = "authoritative-d4")]
        if task.key.symmetry_admitted {
            let occurrence = self.node_columns.identity_ref(task.source_node);
            let packed = self.node_columns.packed_key(task.source_node);
            let structural = if occurrence.frame() == Symmetry::Identity || packed.level == 0 {
                self.oriented_shape_key(occurrence)
            } else {
                #[cfg(any(test, feature = "future-memory-audit"))]
                {
                    self.stats.scheduler.frames.physical_child_labels += 1;
                }
                self.canonical_parent_key(
                    packed.level,
                    packed
                        .children
                        .map(|child| self.node_columns.identity_ref(child)),
                )
            };
            return Some(CanonicalNodeIdentity {
                packed,
                structural,
                symmetry: Symmetry::Identity,
            });
        }
        Some(CanonicalNodeIdentity {
            packed: self.realize_discovered_packed(task)?,
            structural: task.key.structural,
            symmetry: Symmetry::Identity,
        })
    });
    if physical.block != expected_physical {
        return Err("physical source and fallback".into());
    }
    let mut an = Nodes::default();
    an.visit_block(&method(&arena, "probe_and_attach_recursive_parent_overlaps")?.block);
    if !contains_stmt(
        &an,
        parse_quote!(let Some(identity) = self.physical_discovered_identity(parent_records[lane].discovered) else { return false; };),
    ) || !contains_assign(&an, parse_quote!(identities[lane]), parse_quote!(identity))
    {
        return Err("ordinary physical overlap source".into());
    }
    let mut bn = Nodes::default();
    bn.visit_block(&method(&builders, "build_step0_provisional_records_staged")?.block);
    let physical_choice: Expr = parse_quote!(self.physical_discovered_identity(*discovered_task)?);
    if !contains_assign(&bn, parse_quote!(identities[lane]), physical_choice) {
        return Err("physical overlap input selection".into());
    }
    let mut dn = Nodes::default();
    dn.visit_block(&method(&discovery, "advance_power_of_two_recursive_in_scope")?.block);
    let mut ordinary_loops = dn
        .loops
        .iter()
        .filter(|f| *f.expr == parse_quote!(&parent_records));
    let ordinary = ordinary_loops.next().ok_or("ordinary parent loop")?;
    if ordinary_loops.next().is_some() {
        return Err("ambiguous ordinary parent loop".into());
    }
    let mut ordinary_nodes = Nodes::default();
    ordinary_nodes.visit_block(&ordinary.body);
    if !contains_stmt(
        &ordinary_nodes,
        parse_quote!(let frame = self.step0_physical_to_owner(record.discovered);),
    ) || !contains_field(
        &ordinary_nodes,
        "TaskRecord",
        "physical_to_owner",
        parse_quote!(frame),
    ) {
        return Err("ordinary parent frame binding".into());
    }
    let frame_stmt: Stmt =
        parse_quote!(let frame = self.step0_physical_to_owner(record.discovered););
    let task_stmt: Stmt = parse_quote!(let task_record = TaskRecord {
        physical_to_owner: frame,
        remaining: 0,
        task: PendingTask::PhaseOne {
            next_exp: record.next_exp,
            a: q00, b: q01, c: q02, d: q10, e: q11, f: q12, g: q20, h: q21, i: q22,
        },
    };);
    let install_stmt: Stmt = parse_quote!(let Some(task_id) = self.install_recursive_task(
        &mut tasks, // Preserve source punctuation.
        &mut task_keys,
        &mut task_index,
        canonical_task,
        task_record,
    ) else { return self.dead_leaf; };);
    let pos = ordinary
        .body
        .stmts
        .iter()
        .position(|s| *s == frame_stmt)
        .ok_or("ordinary frame")?;
    if ordinary.body.stmts.get(pos + 1) != Some(&task_stmt)
        || ordinary.body.stmts.get(pos + 2) != Some(&install_stmt)
    {
        return Err("ordinary task installation".into());
    }
    if !contains_stmt(
        &dn,
        parse_quote!(let frame = self.step0_physical_to_owner(record.discovered);),
    ) || !contains_field(&dn, "TaskRecord", "physical_to_owner", parse_quote!(frame))
        || !contains_field(
            &dn,
            "Phase1ReadyLane",
            "physical_to_owner",
            parse_quote!(task.physical_to_owner),
        )
        || !contains_field(
            &dn,
            "Phase2ReadyLane",
            "physical_to_owner",
            parse_quote!(task.physical_to_owner),
        )
    {
        return Err("ordinary carrier propagation".into());
    }
    let mut sn = Nodes::default();
    sn.visit_block(&method(&spatial, "schedule_spatial_batch")?.block);
    if !contains_stmt(
        &sn,
        parse_quote!(let Some(records) = self.build_step0_provisional_records_staged(projected) else { return false; };),
    ) || !contains_assign(
        &sn,
        parse_quote!(record.physical_to_owner),
        parse_quote!(self.step0_physical_to_owner(*task)),
    ) {
        return Err("projected carrier propagation".into());
    }
    let mut projected_loops = sn
        .loops
        .iter()
        .filter(|f| *f.expr == parse_quote!(records.into_iter().zip(projected.iter())));
    let projected = projected_loops.next().ok_or("projected record loop")?;
    if projected_loops.next().is_some() || *projected.pat != parse_quote!((mut record, task)) {
        return Err("projected record pairing".into());
    }
    let mut projected_nodes = Nodes::default();
    projected_nodes.visit_block(&projected.body);
    if !contains_assign(
        &projected_nodes,
        parse_quote!(record.physical_to_owner),
        parse_quote!(self.step0_physical_to_owner(*task)),
    ) {
        return Err("projected frame binding".into());
    }
    let slot_stmt: Stmt = parse_quote!(let Some(task_id) = self.claim_recursive_task_slot(state.tasks, state.task_keys) else { return false; };);
    let payload_stmt: Stmt = parse_quote!(record.payload = SimdProvisionalPayload::PhaseOne {
        source_task_id: task_id, // Preserve source punctuation.
        next_exp: record.cache_key.step_exp,
    };);
    let push_stmt: Stmt = parse_quote!(if !self.try_push_transient(candidates, record) {
        return false;
    });
    let slot = projected
        .body
        .stmts
        .iter()
        .position(|s| *s == slot_stmt)
        .ok_or("projected slot claim")?;
    if projected.body.stmts.get(slot + 1) != Some(&payload_stmt)
        || projected.body.stmts.get(slot + 2) != Some(&push_stmt)
    {
        return Err("projected task publication".into());
    }
    for name in [
        "build_phase1_provisional_records_batch",
        "build_phase2_provisional_records_batch",
    ] {
        let mut bn = Nodes::default();
        bn.visit_block(&method(&builders, name)?.block);
        if !contains_field(
            &bn,
            "SimdProvisionalRecord",
            "physical_to_owner",
            parse_quote!(ready.physical_to_owner),
        ) {
            return Err(format!("{name} frame"));
        }
    }
    let mut fnodes = Nodes::default();
    fnodes.visit_block(&method(&flush, "commit_phase1_provisional_batch")?.block);
    if !contains_field(
        &fnodes,
        "TaskRecord",
        "physical_to_owner",
        parse_quote!(provisional.physical_to_owner),
    ) {
        return Err("phase-one carrier".into());
    }
    let phase2 = method(&flush, "commit_phase2_provisional_batch")?;
    let mut pn = Nodes::default();
    pn.visit_block(&phase2.block);
    let expected_framed: Stmt = parse_quote!(#[cfg(feature = "authoritative-d4")]
    let (owner, owner_symmetry) = {
        #[cfg(any(test, feature = "future-memory-audit"))]
        if provisional.physical_to_owner != Symmetry::Identity {
            self.stats.scheduler.frames.framed_publications += 1;
        }
        (physical, provisional.physical_to_owner.inverse())
    };);
    let expected_owner: Stmt = parse_quote!(#[cfg(not(feature = "authoritative-d4"))]
    let owner = if provisional.physical_to_owner == Symmetry::Identity {
        physical
    } else {
        self.oriented_packed_result(
            physical, // Preserve source punctuation.
            Symmetry::Identity,
            provisional.physical_to_owner,
        )
    };);
    let mut matching = pn
        .loops
        .iter()
        .filter(|f| f.body.stmts.contains(&expected_framed));
    let lane = matching.next().ok_or("owner projection")?;
    if matching.next().is_some() {
        return Err("ambiguous owner projection".into());
    }
    let i = lane
        .body
        .stmts
        .iter()
        .position(|s| *s == expected_framed)
        .ok_or("owner projection")?;
    if i == 0
        || lane.body.stmts.get(i - 1)
            != Some(&parse_quote!(let physical = self.node_columns.packed_key(lane_state.result);))
        || lane.body.stmts.get(i + 1) != Some(&expected_owner)
        || lane.body.stmts.get(i + 2)
            != Some(
                &parse_quote!(#[cfg(not(feature = "authoritative-d4"))] let owner_symmetry = Symmetry::Identity;),
            )
        || lane.body.stmts.get(i + 3)
            != Some(&parse_quote!(if self.allocation_failed() {
                return;
            }))
        || lane.body.stmts.get(i + 4)
            != Some(
                &parse_quote!(lane_state.packed_input = PackedSymmetryKey { packed: owner, symmetry: owner_symmetry, };),
            )
    {
        return Err("owner publication ordering".into());
    }
    Ok(r#"definition rust_d4_carrier_frame :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_d4_carrier_frame authoritative admitted frame = (if authoritative \<and> admitted then rust_d4_inverse_code frame else 0)"
definition rust_d4_carrier_publish :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> (nat \<Rightarrow> 'a \<Rightarrow> 'a) \<Rightarrow> nat \<Rightarrow> 'a \<Rightarrow> ('a \<times> nat) option" where
  "rust_d4_carrier_publish failed authoritative admitted transform frame physical = (if failed then None else if authoritative \<and> admitted \<and> frame \<noteq> 0 then Some (physical,rust_d4_inverse_code frame) else Some ((if frame = 0 then physical else transform frame physical),0))"
"#.into())
}
