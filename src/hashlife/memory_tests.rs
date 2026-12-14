use super::{HashLifeEngine, size_of, vector_growth, wide_allocated_bytes};
use crate::RequiredExt;
use crate::hashlife::future::promotion::WorkPhaseV1;

#[test]
fn allocator_accounting_distinguishes_growth_from_preflight_denial() {
    let mut engine = HashLifeEngine::default();
    let before = engine.future_state.admission.work_snapshot();
    engine.begin_allocation_transaction(u128::MAX);
    let mut values = engine
        .try_transient_vec::<u64>(8)
        .or_invariant("initial transient buffer should fit");
    let after_initial = engine.future_state.admission.work_snapshot();
    let initial_allocation = after_initial
        .phase(WorkPhaseV1::OrdinaryExecution)
        .allocation;
    let before_allocation = before.phase(WorkPhaseV1::OrdinaryExecution).allocation;
    assert_eq!(
        initial_allocation.allocations - before_allocation.allocations,
        1
    );
    assert!(initial_allocation.bytes > before_allocation.bytes);

    values.extend_from_slice(&[0; 8]);
    assert!(engine.try_push_transient(&mut values, 1));
    let after_replacement = engine.future_state.admission.work_snapshot();
    let replacement_allocation = after_replacement
        .phase(WorkPhaseV1::OrdinaryExecution)
        .allocation;
    assert_eq!(
        replacement_allocation.allocations,
        initial_allocation.allocations + 1,
        "validated non-ZST growth must report one logical allocator API attempt"
    );
    assert_eq!(
        replacement_allocation.bytes,
        initial_allocation.bytes + 16 * size_of::<u64>() as u128,
        "allocation evidence records the requested replacement capacity"
    );
    assert_eq!(
        after_replacement
            .phase(WorkPhaseV1::OrdinaryExecution)
            .primitives
            .copy_word,
        after_initial
            .phase(WorkPhaseV1::OrdinaryExecution)
            .primitives
            .copy_word,
        "Vec reallocation may be in-place and cannot mint copy work"
    );
    assert_eq!(engine.take_allocation_failure(), None);

    let mut denied = HashLifeEngine::default();
    let denied_before = denied.future_state.admission.work_snapshot();
    denied.begin_allocation_transaction(wide_allocated_bytes(denied.allocated_bytes()));
    assert!(denied.try_transient_vec::<u64>(8).is_none());
    let denied_after = denied.future_state.admission.work_snapshot();
    assert_eq!(
        denied_after
            .phase(WorkPhaseV1::OrdinaryExecution)
            .allocation,
        denied_before
            .phase(WorkPhaseV1::OrdinaryExecution)
            .allocation,
        "preflight denial must not masquerade as an allocator attempt"
    );
    assert!(denied.take_allocation_failure().is_some());

    let mut zst = HashLifeEngine::default();
    let zst_before = zst.future_state.admission.work_snapshot();
    zst.begin_allocation_transaction(u128::MAX);
    assert!(zst.try_transient_vec::<()>(8).is_some());
    let zst_after = zst.future_state.admission.work_snapshot();
    assert_eq!(
        zst_after.phase(WorkPhaseV1::OrdinaryExecution).allocation,
        zst_before.phase(WorkPhaseV1::OrdinaryExecution).allocation,
        "ZST Vec reserve must not report an allocator API attempt"
    );
    assert_eq!(zst.take_allocation_failure(), None);
}

#[test]
fn persistent_vector_reservation_covers_replacement_and_spare_capacity() {
    assert_eq!(vector_growth::<u64>(6, 8, 3), Some((10, 128)));
    assert_eq!(vector_growth::<u64>(8, 8, 1), Some((8, 128)));
    assert_eq!(vector_growth::<u64>(6, 8, 2), Some((0, 0)));
    let mut values = vec![0_u64; 8];
    values.truncate(6);
    let (additional, bytes) = vector_growth::<u64>(values.len(), values.capacity(), 3)
        .or_invariant("bounded fixture should fit");
    values
        .try_reserve_exact(additional)
        .or_invariant("fixture should reserve");
    assert_eq!(values.capacity(), 16);
    assert_eq!(bytes, values.capacity() as u128 * size_of::<u64>() as u128);
}
