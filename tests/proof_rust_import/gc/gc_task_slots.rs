//! Source-checked task-slot release and dependency notification projection.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote, visit::Visit};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut fs=file.items.iter().filter_map(|i|match i {Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine"))=>Some(&x.items), _=>None}).flatten().filter_map(|i|match i {ImplItem::Fn(f) if f.sig.ident==name=>Some(f),_=>None});
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ItemFn, String> {
    let mut fs = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
#[derive(Default)]
struct Finds<'a> {
    whiles: Vec<&'a syn::ExprWhile>,
    calls: Vec<&'a syn::ExprMethodCall>,
}
impl<'ast> Visit<'ast> for Finds<'ast> {
    fn visit_expr_while(&mut self, e: &'ast syn::ExprWhile) {
        self.whiles.push(e);
        syn::visit::visit_expr_while(self, e);
    }
    fn visit_expr_method_call(&mut self, e: &'ast syn::ExprMethodCall) {
        self.calls.push(e);
        syn::visit::visit_expr_method_call(self, e);
    }
}
// Only project the successful pop from an initialized, nonempty free list.
// The caller supplies the previously looked-up dependent head and task ID.
fn check_edge_pop(deps: &syn::File) -> Result<(), String> {
    let push = function(deps, "push_dependent")?;
    let [_, unwrap, init, select, disabled, claim, publish] = push.block.stmts.as_slice() else {
        return Err("dependency insertion structure".into());
    };
    let expected: syn::Block = parse_quote!({
        let next = next.unwrap_or(NO_DEPENDENT);
        #[cfg(feature = "pressure-reuse-edges")]
        if dependent_edges.is_empty()
            && !engine.try_push_transient(
                dependent_edges,
                DependentEdge {
                    task_id: usize::MAX,
                    next: NO_DEPENDENT,
                },
            )
        {
            return false;
        }
        #[cfg(feature = "pressure-reuse-edges")]
        let free = dependent_edges
            .first()
            .filter(|edge| edge.task_id == usize::MAX)
            .map_or(NO_DEPENDENT, |edge| edge.next);
        #[cfg(not(feature = "pressure-reuse-edges"))]
        let free = NO_DEPENDENT;
        let head = if free != NO_DEPENDENT {
            dependent_edges[0].next = dependent_edges[free].next;
            dependent_edges[free] = DependentEdge { task_id, next };
            free
        } else {
            let head = dependent_edges.len();
            if !engine.try_push_transient(dependent_edges, DependentEdge { task_id, next }) {
                return false;
            }
            head
        };
        engine.try_insert_transient_table(dependents, key, head)
    });
    if ![unwrap, init, select, disabled, claim, publish]
        .into_iter()
        .eq(&expected.stmts)
    {
        return Err("dependency free-list head, claim or publication".into());
    }
    Ok(())
}
pub fn translate(slots: &str, deps: &str, discovery: &str) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let slots = parse(slots)?;
    let deps = parse(deps)?;
    let discovery = parse(discovery)?;
    let mut end = slots.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "END" => Some(c),
        _ => None,
    });
    let end_item = end.next().ok_or("free-list end")?;
    if end.next().is_some()
        || end_item.attrs != [parse_quote!(#[cfg(feature = "pressure-reuse-tasks")])]
        || *end_item.ty != parse_quote!(u32)
        || *end_item.expr != parse_quote!(u32::MAX)
    {
        return Err("free-list end sentinel".into());
    }
    let link = function(&slots, "link")?;
    let link_body: syn::Block = parse_quote!({
        TaskRecord {
            physical_to_owner: Symmetry::Identity,
            remaining: u8::MAX,
            task: PendingTask::PhaseTwo {
                next_exp: next,
                nw: NodeId::ZERO,
                ne: NodeId::ZERO,
                sw: NodeId::ZERO,
                se: NodeId::ZERO,
            },
        }
    });
    let next = function(&slots, "next_link")?;
    let next_body: syn::Block = parse_quote!({
        match record {
            Some(TaskRecord {
                remaining: u8::MAX,
                task: PendingTask::PhaseTwo { next_exp, .. },
                ..
            }) => Some(next_exp),
            _ => None,
        }
    });
    if link.attrs != [parse_quote!(#[cfg(feature = "pressure-reuse-tasks")])]
        || *link.block != link_body
        || next.attrs != [parse_quote!(#[cfg(feature = "pressure-reuse-tasks")])]
        || *next.block != next_body
    {
        return Err("free-list sentinel encoding".into());
    }
    let release = method(&slots, "release_recursive_task_slot")?;
    let expected: syn::Block = parse_quote!({
        let Some(head) = tasks.first().copied().and_then(next_link) else {
            return;
        };
        let Ok(id32) = u32::try_from(id) else {
            return;
        };
        if id32 == END || tasks[id].is_some() {
            return;
        }
        tasks[id] = Some(link(head));
        tasks[0] = Some(link(id32));
        self.record_task_reuse_work();
    });
    if release.attrs != [parse_quote!(#[cfg(feature = "pressure-reuse-tasks")])]
        || release.block != expected
    {
        return Err("task slot release".into());
    }
    let claim = method(&slots, "claim_recursive_task_slot")?;
    let expected_claim: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-reuse-tasks")]
        {
            if tasks.is_empty()
                && (!self.try_push_transient(tasks, Some(link(END)))
                    || !self.try_push_transient(keys, None))
            {
                return None;
            }
            if let Some(head) = next_link(tasks[0])
                && head != END
            {
                let id = usize::try_from(head).or_invariant("task slot index");
                let next = next_link(tasks[id]).or_invariant("task free link");
                tasks[0] = Some(link(next));
                tasks[id] = None;
                self.record_task_reuse_work();
                return Some(id);
            }
        }
        let id = tasks.len();
        if !self.try_push_transient(tasks, None) || !self.try_push_transient(keys, None) {
            return None;
        }
        Some(id)
    });
    if claim.block != expected_claim {
        return Err("task slot claim".into());
    }
    let install = method(&slots, "install_recursive_task")?;
    let install_body: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-reuse-tasks")]
        {
            let id = self.claim_recursive_task_slot(tasks, keys)?;
            if !self.try_insert_transient_table(index, key, id) {
                return None;
            }
            tasks[id] = Some(record);
            keys[id] = Some(key);
            Some(id)
        }
        #[cfg(not(feature = "pressure-reuse-tasks"))]
        {
            let id = tasks.len();
            if !self.try_insert_transient_table(index, key, id)
                || !self.try_push_transient(tasks, Some(record))
                || !self.try_push_transient(keys, Some(key))
            {
                return None;
            }
            Some(id)
        }
    });
    if install.block != install_body {
        return Err("task installation order".into());
    }
    check_edge_pop(&deps)?;
    let finish = function(&deps, "finish_edge")?;
    let finish_body: syn::Block = parse_quote!({
        let next = edges[head].next;
        #[cfg(feature = "pressure-reuse-edges")]
        if edges[0].task_id == usize::MAX {
            edges[head].next = edges[0].next;
            edges[0].next = head;
        }
        next
    });
    if *finish.block != finish_body {
        return Err("edge detach order".into());
    }
    let notify = function(&deps, "notify_dependents")?;
    let expected_notify: syn::Block = parse_quote!({
        if engine.allocation_failed() {
            return;
        }
        if let Some(mut head) = take_dependents(engine, dependents, key) {
            while head != NO_DEPENDENT {
                record_dependency_visit(engine);
                let waiter_id = dependent_edges[head].task_id;
                let Some(task) = tasks[waiter_id].as_mut() else {
                    crate::invariant_failure!(
                        "dependent edge referenced missing recursive task waiter_id={waiter_id}"
                    );
                };
                task.remaining -= 1;
                if task.remaining == 0 && !engine.try_push_transient(ready, waiter_id) {
                    return;
                }
                head = finish_edge(dependent_edges, head);
            }
        }
    });
    if *notify.block != expected_notify {
        return Err("recursive dependency notification".into());
    }
    let advance = method(&discovery, "advance_power_of_two_recursive_in_scope")?;
    let mut found = Finds::default();
    found.visit_block(&advance.block);
    let mut ready = found
        .whiles
        .iter()
        .filter(|w| *w.cond == parse_quote!(let Some(task_id) = ready.pop()));
    let ready_loop = ready.next().ok_or("ready loop")?;
    if ready.next().is_some() {
        return Err("ambiguous ready loop".into());
    }
    let ready = ready_loop;
    let first: Stmt = parse_quote!(let Some(task) = tasks[task_id].take() else { crate::invariant_failure!("drained recursive task missing state for task_id={task_id}"); };);
    if ready.body.stmts.first() != Some(&first) || ready.body.stmts.len() != 2 {
        return Err("ready take".into());
    }
    let Stmt::Expr(Expr::Match(dispatch), None) = &ready.body.stmts[1] else {
        return Err("ready dispatch".into());
    };
    if *dispatch.expr != parse_quote!(task.task) || dispatch.arms.len() != 2 {
        return Err("ready phase dispatch".into());
    }
    let mut phase2=dispatch.arms.iter().filter(|arm|matches!(&arm.pat,syn::Pat::Struct(p) if p.path.segments.last().is_some_and(|s|s.ident=="PhaseTwo")));
    let arm = phase2.next().ok_or("phase-two drain")?;
    if phase2.next().is_some() {
        return Err("ambiguous phase-two drain".into());
    }
    let Expr::Block(block) = arm.body.as_ref() else {
        return Err("phase-two body".into());
    };
    let statements = &block.block.stmts;
    let release_stmt: Stmt = parse_quote!(#[cfg(feature = "pressure-reuse-tasks")] self.release_recursive_task_slot(&mut tasks, task_id););
    let i = statements
        .iter()
        .position(|s| *s == release_stmt)
        .ok_or("phase-two release")?;
    if statements.first() != Some(&parse_quote!(assert_eq!(task.remaining, 0);)) {
        return Err("phase-two readiness assertion".into());
    }
    if i != 6
        || statements[1]
            != parse_quote!(let task_key = task_keys[task_id].or_invariant("phase2 task should always have a cached key");)
        || statements[i - 1] != parse_quote!(phase2_pending += 1;)
        || statements[i - 2]
            != parse_quote!(phase2_ready[phase2_pending] = Phase2ReadyLane { physical_to_owner: task.physical_to_owner, key: task_key, next_exp, inputs: [nw,ne,sw,se], };)
        || statements[i - 3] != parse_quote!(task_index.remove(&task_key);)
        || statements[i - 4] != parse_quote!(task_keys[task_id] = None;)
    {
        return Err("release before key removal or ready copy".into());
    }
    if found
        .calls
        .iter()
        .filter(|c| c.method == "release_recursive_task_slot")
        .count()
        != 1
    {
        return Err("unexpected release site".into());
    }
    Ok(
        r#"type_synonym rust_edge_store = "nat \<Rightarrow> nat \<times> nat"
definition rust_edge_finish :: "rust_edge_store \<Rightarrow> nat \<Rightarrow> nat \<times> rust_edge_store" where
  "rust_edge_finish e i =
    (snd (e i), e(i := (fst (e i), snd (e 0)), 0 := (fst (e 0), i)))"
definition rust_edge_pop :: "rust_edge_store \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> rust_edge_store" where
  "rust_edge_pop e task link =
    (let i = snd (e 0) in
      (i, e(0 := (fst (e 0), snd (e i)), i := (task, link))))"
datatype rust_task_phase = TaskWaiting | TaskPhaseOne | TaskPhaseTwo | TaskFree
record rust_task_ghost =
  task_phase :: rust_task_phase
  task_generation :: nat
  task_edges :: "nat list"
definition rust_task_ghost_valid :: "rust_task_ghost \<Rightarrow> bool" where
  "rust_task_ghost_valid s = ((\<forall>g \<in> set (task_edges s). g = task_generation s) \<and>
    (task_phase s = TaskFree \<longrightarrow> task_edges s = []))"
"#
        .into(),
    )
}
