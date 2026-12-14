use super::{
    CandidateError, CandidateHorizon, DecisionWorkReceipt, H2LeafCandidate, ParentCandidate,
    SymbolicCandidate, SymbolicCandidateInner, SymbolicCandidateMode,
};

impl SymbolicCandidate {
    const MANAGER_CONSTRUCTION_PRIMITIVE_BOUND: usize = 4_096;

    pub(in crate::hashlife::future) fn new(
        mode: SymbolicCandidateMode,
        byte_limit: usize,
    ) -> Result<Self, CandidateError> {
        Self::new_metered(mode, byte_limit).0
    }

    pub(in crate::hashlife::future) fn new_metered(
        mode: SymbolicCandidateMode,
        byte_limit: usize,
    ) -> (Result<Self, CandidateError>, DecisionWorkReceipt) {
        let (inner, receipt) = match mode {
            SymbolicCandidateMode::LeafH2 => {
                let (result, receipt) = H2LeafCandidate::new_metered(byte_limit);
                (result.map(SymbolicCandidateInner::LeafH2), receipt)
            }
            SymbolicCandidateMode::ParentH1 => {
                let (result, receipt) =
                    ParentCandidate::new_metered(byte_limit, CandidateHorizon::One);
                (result.map(SymbolicCandidateInner::Parent), receipt)
            }
            SymbolicCandidateMode::ParentH2 => {
                let (result, receipt) =
                    ParentCandidate::new_metered(byte_limit, CandidateHorizon::Two);
                (result.map(SymbolicCandidateInner::Parent), receipt)
            }
        };
        (
            inner.map(|inner| Self {
                mode,
                byte_limit,
                peak_bytes: 0,
                inner: Some(inner),
            }),
            receipt,
        )
    }

    /// Conservative cold-construction ceiling; incomplete receipts debit it in full.
    pub(in crate::hashlife::future) const fn construction_work_bound(
        mode: SymbolicCandidateMode,
    ) -> usize {
        match mode {
            SymbolicCandidateMode::LeafH2 => {
                super::super::template::ComposableTemplate::CONSTRUCTION_WORK_BOUND
                    + Self::MANAGER_CONSTRUCTION_PRIMITIVE_BOUND
            }
            SymbolicCandidateMode::ParentH1 | SymbolicCandidateMode::ParentH2 => {
                2 * (super::super::template::ComposableTemplate::CONSTRUCTION_WORK_BOUND
                    + Self::MANAGER_CONSTRUCTION_PRIMITIVE_BOUND)
            }
        }
    }
}
