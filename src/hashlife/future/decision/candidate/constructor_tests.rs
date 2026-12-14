use super::{Candidate, CandidateError, SymbolicCandidate, SymbolicCandidateMode};
use crate::RequiredExt;

#[test]
fn failed_symbolic_constructors_return_metadata_receipts() {
    for mode in [
        SymbolicCandidateMode::LeafH2,
        SymbolicCandidateMode::ParentH1,
        SymbolicCandidateMode::ParentH2,
    ] {
        let (candidate, receipt) = SymbolicCandidate::new_metered(mode, 1_024);

        assert!(candidate.is_err(), "mode={mode:?}");
        assert_eq!(receipt.allocator_calls(), 1, "mode={mode:?}");
        assert!(receipt.allocated_bytes() > 0, "mode={mode:?}");
        assert!(!receipt.is_complete(), "mode={mode:?}");
    }
}

#[test]
fn successful_symbolic_constructor_receipts_fit_preflight_bounds() {
    for mode in [
        SymbolicCandidateMode::LeafH2,
        SymbolicCandidateMode::ParentH1,
        SymbolicCandidateMode::ParentH2,
    ] {
        let (candidate, receipt) =
            SymbolicCandidate::new_metered(mode, SymbolicCandidate::MAX_BYTES);
        let candidate = candidate.or_invariant("bounded symbolic constructor");
        let primitives = receipt
            .primitives()
            .checked_total()
            .or_invariant("constructor primitive receipt");

        assert!(primitives <= SymbolicCandidate::construction_work_bound(mode) as u128);
        assert_eq!(candidate.work_receipt(), receipt);
        assert!(!receipt.is_complete());
    }
}

#[test]
fn h1_constructor_receipt_survives_preallocation_failure() {
    let (candidate, receipt) = Candidate::new_metered(Candidate::MAX_BYTES - 1);

    assert_eq!(candidate.err(), Some(CandidateError::ByteBudget));
    assert_eq!(receipt.allocator_calls(), 0);
    assert!(!receipt.is_complete());
    let (candidate, receipt) = Candidate::new_metered(Candidate::MAX_BYTES);
    assert!(candidate.is_ok());
    assert!(
        receipt
            .primitives()
            .checked_total()
            .is_some_and(|work| work <= Candidate::construction_work_bound() as u128)
    );
}
