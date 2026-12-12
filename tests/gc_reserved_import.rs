#[path = "proof_rust_import/gc_reserved.rs"]
mod gc_reserved;

const STREAM: &str = include_str!("../src/hashlife/session/collection/reserved_step.rs");
const MEMORY: &str = include_str!("../src/hashlife/memory.rs");
const OWNER: &str = include_str!("../src/hashlife/session/collection/tail_advance.rs");

#[test]
fn refusal_and_publication_are_bound_to_the_stream() -> Result<(), String> {
    let lower = gc_reserved::translate;
    let expected = lower(STREAM, MEMORY, OWNER)?;
    for (a, b) in [
        (
            "self.source_root = root;",
            "self.source_root = self.source_root;",
        ),
        (
            "self.source_epoch = s.engine.arena_epoch;",
            "self.source_epoch = 0;",
        ),
        (
            "s.current_generation = start + 1;",
            "s.current_generation = start + 2;",
        ),
        ("let result = ready?;", "let result = Some(root)?;"),
    ] {
        let m = STREAM.replace(a, b);
        assert_ne!(m, STREAM);
        assert!(lower(&m, MEMORY, OWNER).is_err(), "{a}");
    }
    assert_ne!(
        expected,
        lower(
            &STREAM.replace(
                "s.engine.scheduler_active = true;",
                "s.engine.scheduler_active = false;"
            ),
            MEMORY,
            OWNER
        )?
    );
    assert!(
        lower(
            STREAM,
            &MEMORY.replace("!self.scheduler_active &&", "self.scheduler_active &&"),
            OWNER
        )
        .is_err()
    );
    assert!(
        lower(
            STREAM,
            MEMORY,
            &OWNER.replace(
                "session.engine.scheduler_active = false;",
                "session.engine.scheduler_active = true;"
            )
        )
        .is_err()
    );
    Ok(())
}
