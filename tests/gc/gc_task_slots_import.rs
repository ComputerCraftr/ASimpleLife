#[path = "../proof_rust_import/gc/gc_task_slots.rs"]
mod gc_task_slots;

#[test]
fn task_release_and_dependency_paths_reject_mutations() -> Result<(), String> {
    let slots = include_str!("../../src/hashlife/scheduler/task_slots.rs");
    let deps = include_str!("../../src/hashlife/scheduler/deps.rs");
    let discovery = include_str!("../../src/hashlife/scheduler/discovery.rs");
    let original = gc_task_slots::translate(slots, deps, discovery)?;
    assert!(original.contains("rust_task_ghost_valid"));
    for (before, after) in [
        ("remaining: u8::MAX,", "remaining: 0,"),
        ("const END: u32 = u32::MAX;", "const END: u32 = 0;"),
        ("tasks[id] = Some(record);", "tasks[id] = None;"),
        ("tasks[id] = Some(link(head));", "tasks[id] = None;"),
        (
            "tasks[0] = Some(link(id32));",
            "tasks[0] = Some(link(END));",
        ),
        ("tasks[id] = None;", "tasks[id] = Some(link(END));"),
        (
            "id32 == END || tasks[id].is_some()",
            "id32 == END || tasks[id].is_none()",
        ),
    ] {
        let changed = slots.replacen(before, after, 1);
        assert_ne!(changed, slots, "{before}");
        assert!(
            gc_task_slots::translate(&changed, deps, discovery).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        ("task.remaining -= 1;", "task.remaining += 1;"),
        (
            "task.remaining == 0 && !engine.try_push_transient(ready, waiter_id)",
            "task.remaining != 0 && !engine.try_push_transient(ready, waiter_id)",
        ),
        (
            "head = finish_edge(dependent_edges, head);",
            "head = NO_DEPENDENT;",
        ),
        (
            "dependent_edges[0].next = dependent_edges[free].next;",
            "dependent_edges[0].next = free;",
        ),
        (
            "dependent_edges[free] = DependentEdge { task_id, next };",
            "dependent_edges[0] = DependentEdge { task_id, next };",
        ),
        (
            "edges[head].next = edges[0].next;",
            "edges[head].next = head;",
        ),
        ("let next = edges[head].next;", "let next = NO_DEPENDENT;"),
    ] {
        let changed = deps.replacen(before, after, 1);
        assert_ne!(changed, deps, "{before}");
        assert!(
            gc_task_slots::translate(slots, &changed, discovery).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "self.release_recursive_task_slot(&mut tasks, task_id);",
            "self.release_recursive_task_slot(&mut tasks, 0);",
        ),
        ("phase2_pending += 1;", "phase2_pending += 2;"),
        (
            "assert_eq!(task.remaining, 0);",
            "assert_eq!(task.remaining, 1);",
        ),
    ] {
        let changed = if before.starts_with("assert_eq!") {
            let start = discovery
                .find("PendingTask::PhaseTwo {")
                .ok_or("missing phase two")?;
            let mut changed = discovery.to_owned();
            let offset = changed[start..]
                .find(before)
                .ok_or("missing phase two assertion")?
                + start;
            changed.replace_range(offset..offset + before.len(), after);
            changed
        } else {
            discovery.replacen(before, after, 1)
        };
        assert_ne!(changed, discovery, "{before}");
        assert!(
            gc_task_slots::translate(slots, deps, &changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
