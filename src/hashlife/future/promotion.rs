//! Versioned, fail-closed evidence for promoting experimental future engines.
//!
//! This module owns measurement vocabulary and approval validation only. It
//! deliberately does not select a candidate or change runtime admission.

pub(crate) mod cost;
mod evidence;
#[cfg(test)]
mod runner;
mod validator;

// Version-one corpus limits are independent of the interactive app default.
pub(super) const CORPUS_V1_SOFT_MEMORY_BYTES: u128 = 704 * 1024 * 1024;
pub(super) const CORPUS_V1_HARD_MEMORY_BYTES: u128 = 896 * 1024 * 1024;

pub(super) fn corpus_v1_hard_limit(explicit: Option<u128>) -> u128 {
    explicit.unwrap_or(CORPUS_V1_HARD_MEMORY_BYTES)
}

pub(super) fn corpus_v1_soft_limit(hard: u128, pressure: bool) -> u128 {
    if pressure {
        hard.saturating_mul(3) / 4
    } else {
        CORPUS_V1_SOFT_MEMORY_BYTES.min(hard)
    }
}

#[cfg(any(test, feature = "future-work-audit"))]
pub(crate) use cost::WorkPhaseV1;
#[cfg(test)]
pub(crate) use cost::{AllocationCostV1, WorkPrimitiveV1};
pub(crate) use cost::{WorkCostSnapshotV1, WorkCostV1};
#[cfg(test)]
pub(crate) use evidence::{
    ApprovalManifestV1, ApprovedBucketV1, ArchitectureV1, BenchmarkIdentityV1, ColdEvidenceV1,
    EvidenceCaseV1, EvidenceContractV1, EvidenceFamilyV1, EvidenceStatusV1, ExpectedPromotionV1,
    FrozenCorpusV1, PairedRunV1, ProofEvidenceV1, ResourceEvidenceV1, ResourceLimitsV1,
};
pub(crate) use evidence::{CorpusCaseV1, WorkloadV1};
#[cfg(test)]
pub(crate) use validator::{PromotionRejectionV1, validate_approval_v1};

#[cfg(test)]
mod tests;
