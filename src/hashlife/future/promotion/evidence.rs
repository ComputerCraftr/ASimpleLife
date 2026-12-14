use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::cost::WorkCostSnapshotV1;

#[cfg(test)]
pub(crate) const PROMOTION_SCHEMA_V1: u32 = 1;
#[cfg(test)]
pub(crate) const REQUIRED_MEASURED_RUNS_V1: usize = 7;

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ArchitectureV1 {
    pub(crate) target_triple: String,
    pub(crate) cpu_family: String,
    pub(crate) pointer_width: u8,
    pub(crate) endianness: String,
    pub(crate) dispatch_identity: String,
    pub(crate) native_scalar_identity: String,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct BenchmarkIdentityV1 {
    pub(crate) candidate: String,
    pub(crate) cost_model: String,
    pub(crate) corpus: String,
    pub(crate) build: String,
    pub(crate) split: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct CorpusCaseV1 {
    pub(crate) name: String,
    pub(crate) family: String,
    pub(crate) seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) allocation_hard_limit_bytes: Option<u128>,
    pub(crate) workload: WorkloadV1,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) enum WorkloadV1 {
    Pattern {
        name: String,
        generations: u64,
    },
    SeededSoup {
        side: u32,
        generations: u64,
    },
    TilePair {
        bits_a: u64,
        bits_b: u64,
        level: u32,
        exponent: u32,
        repetitions: u32,
    },
    H2EmptyQuadrants {
        tiles: Vec<u64>,
        quadrants: Vec<u8>,
        exponent: u32,
        repetitions: u32,
    },
    D4Orbit {
        bits: u64,
        shape_class: String,
        level: u32,
        exponent: u32,
        repetitions: u32,
    },
    D4Session {
        operation: String,
        side: u32,
        generations: u64,
    },
    ThroughFirstHit {
        words: [u64; 16],
        frames: [[u8; 4]; 2],
        covector: [i16; 4],
        modulus: u16,
        prior: u16,
        physical_seam: [u8; 4],
    },
    FaqMarkedSeam {
        words: [u64; 4],
        frame: u8,
        seam: [u8; 6],
        marks: [(u8, u8); 2],
        weights: [u8; 2],
        live_range: [i16; 2],
    },
    MongeMarkedSeam {
        words: [u64; 4],
        frame: u8,
        seam: [u8; 6],
        marks: [(u8, u8); 2],
        weights: [u8; 2],
        #[serde(default)]
        repetitions: u32,
        #[serde(default)]
        background_side: u32,
        #[serde(default)]
        prelude_generations: u64,
    },
    MongeFourTick {
        words: [u64; 4],
        frame: u8,
        seam: [u8; 6],
        marks: [(u8, u8); 2],
        weights: [u8; 2],
        rows: [u8; 4],
        columns: [u8; 4],
        work_budget: usize,
        #[serde(default)]
        carry_sector: bool,
        #[serde(default)]
        repetitions: u32,
        #[serde(default)]
        background_side: u32,
        #[serde(default)]
        prelude_generations: u64,
    },
    FaqFourTick {
        words: [u64; 4],
        frame: u8,
        seam: [u8; 6],
        marks: [(u8, u8); 2],
        weights: [u8; 2],
        work_budget: usize,
        #[serde(default)]
        repetitions: u32,
        #[serde(default)]
        background_side: u32,
        #[serde(default)]
        prelude_generations: u64,
    },
    TileFamily {
        base: u64,
        variable_bits: u64,
        max_members: u32,
        level: u32,
        exponent: u32,
    },
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct FrozenCorpusV1 {
    pub(crate) selection: Vec<CorpusCaseV1>,
    pub(crate) holdout: Vec<CorpusCaseV1>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ResourceLimitsV1 {
    pub(crate) max_nodes: u128,
    pub(crate) max_scalar_work: u128,
    pub(crate) max_scratch_bytes: u128,
    pub(crate) max_resident_bytes: u128,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ResourceEvidenceV1 {
    pub(crate) limits: ResourceLimitsV1,
    pub(crate) peak_nodes: u128,
    pub(crate) peak_scalar_work: u128,
    pub(crate) peak_scratch_bytes: u128,
    pub(crate) peak_resident_bytes: u128,
    pub(crate) materialized_state: bool,
    pub(crate) credit_reset: bool,
    pub(crate) exhausted: bool,
    pub(crate) incremental_merges: u128,
    pub(crate) served_hits_beyond_interface8: u128,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ProofEvidenceV1 {
    pub(crate) exact_contract_proved: bool,
    pub(crate) arbitrary_exterior_proved: bool,
    pub(crate) frame_equivalence_proved: bool,
    pub(crate) exhaustive_domain_complete: bool,
    pub(crate) proof_budget_complete: bool,
    pub(crate) composition_proved: bool,
    pub(crate) full_d4_mapping_proved: bool,
    pub(crate) raw_corpus_passed: bool,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct PairedRunV1 {
    pub(crate) pair_id: u64,
    pub(crate) fresh_process: bool,
    pub(crate) baseline_instance_nonce: String,
    pub(crate) candidate_instance_nonce: String,
    pub(crate) baseline_zero_start_state: bool,
    pub(crate) candidate_zero_start_state: bool,
    pub(crate) baseline_available: bool,
    pub(crate) candidate_available: bool,
    pub(crate) baseline_work: WorkCostSnapshotV1,
    pub(crate) candidate_work: WorkCostSnapshotV1,
    pub(crate) baseline_time_ns: u128,
    pub(crate) candidate_time_ns: u128,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct EvidenceCaseV1 {
    pub(crate) case: CorpusCaseV1,
    pub(crate) warmup_excluded: bool,
    pub(crate) warmup_runs: u8,
    pub(crate) measured: Vec<PairedRunV1>,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct EvidenceFamilyV1 {
    pub(crate) name: String,
    pub(crate) cases: Vec<EvidenceCaseV1>,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ColdEvidenceV1 {
    pub(crate) cases: Vec<EvidenceCaseV1>,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct EvidenceContractV1 {
    pub(crate) schema_version: u32,
    pub(crate) contract: String,
    pub(crate) bucket: String,
    pub(crate) architecture: ArchitectureV1,
    pub(crate) selection_identity: BenchmarkIdentityV1,
    pub(crate) heldout_identity: BenchmarkIdentityV1,
    pub(crate) corpus: FrozenCorpusV1,
    pub(crate) proof: ProofEvidenceV1,
    pub(crate) resources: ResourceEvidenceV1,
    pub(crate) heldout_families: Vec<EvidenceFamilyV1>,
    pub(crate) cold: ColdEvidenceV1,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ApprovedBucketV1 {
    pub(crate) contract: String,
    pub(crate) bucket: String,
    pub(crate) architecture: ArchitectureV1,
    pub(crate) selection_identity: BenchmarkIdentityV1,
    pub(crate) heldout_identity: BenchmarkIdentityV1,
}

#[cfg(test)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ApprovalManifestV1 {
    pub(crate) schema_version: u32,
    pub(crate) contract: String,
    pub(crate) cost_model: String,
    pub(crate) evidence_status: EvidenceStatusV1,
    pub(crate) measured_runs_per_family: u8,
    pub(crate) excluded_warmup_runs: u8,
    pub(crate) selection_sha256: String,
    pub(crate) holdout_sha256: String,
    pub(crate) expected_corpus: FrozenCorpusV1,
    pub(crate) approved_buckets: Vec<ApprovedBucketV1>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum EvidenceStatusV1 {
    Incomplete,
    Complete,
}

#[cfg(test)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ExpectedPromotionV1 {
    pub(crate) contract: String,
    pub(crate) bucket: String,
    pub(crate) architecture: ArchitectureV1,
    pub(crate) selection_identity: BenchmarkIdentityV1,
    pub(crate) heldout_identity: BenchmarkIdentityV1,
    pub(crate) corpus: FrozenCorpusV1,
    pub(crate) limits: ResourceLimitsV1,
}
