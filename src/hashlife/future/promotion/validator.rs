use std::collections::{BTreeMap, BTreeSet};

use super::cost::WorkPhaseV1;
use super::evidence::{
    ApprovalManifestV1, CorpusCaseV1, EvidenceCaseV1, EvidenceContractV1, EvidenceStatusV1,
    ExpectedPromotionV1, FrozenCorpusV1, PROMOTION_SCHEMA_V1, PairedRunV1,
    REQUIRED_MEASURED_RUNS_V1, WorkloadV1,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PromotionApprovalV1 {
    pub(crate) contract: String,
    pub(crate) bucket: String,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum PromotionRejectionV1 {
    SchemaMismatch,
    ManifestIncomplete,
    NotApproved,
    ContractMismatch,
    BucketMismatch,
    ArchitectureMismatch,
    FingerprintMismatch,
    FrozenIdentityMismatch,
    SelectionHoldoutAliased,
    CorpusMismatch,
    InvalidCorpusCase,
    MissingCorpusCoverage,
    DuplicateCorpusCase,
    ProofIncomplete,
    ResourceLimitMismatch,
    ResourceViolation,
    MaterializationUsed,
    CreditResetUsed,
    MissingIncrementalBehavior,
    InsufficientIndependentFamilies,
    InvalidWarmupPolicy,
    InvalidRunCount,
    DuplicatePair,
    DuplicateProcessInstance,
    NotFreshProcess,
    NonzeroStartState,
    MeasurementUnavailable,
    MissingOrZeroWork,
    MissingOrdinaryWork,
    MissingOrZeroTiming,
    ArithmeticOverflow,
    HeldoutImprovementTooSmall,
    ColdRegressionTooLarge,
}

pub(crate) fn validate_approval_v1(
    manifest: &ApprovalManifestV1,
    evidence: &EvidenceContractV1,
    expected: &ExpectedPromotionV1,
) -> Result<PromotionApprovalV1, Vec<PromotionRejectionV1>> {
    let mut failures = BTreeSet::new();
    validate_manifest(manifest, evidence, expected, &mut failures);
    compare_expected(evidence, expected, &mut failures);
    validate_identity_isolation(evidence, &mut failures);
    validate_proof(evidence, &mut failures);
    validate_resources(evidence, expected, &mut failures);
    validate_corpus_and_cases(manifest, evidence, expected, &mut failures);
    validate_process_nonce_inventory(evidence, &mut failures);

    let approved = manifest.approved_buckets.iter().any(|approval| {
        approval.contract == expected.contract
            && approval.bucket == expected.bucket
            && approval.architecture == expected.architecture
            && approval.selection_identity == expected.selection_identity
            && approval.heldout_identity == expected.heldout_identity
    });
    if !approved {
        failures.insert(PromotionRejectionV1::NotApproved);
    }
    if failures.is_empty() {
        Ok(PromotionApprovalV1 {
            contract: expected.contract.clone(),
            bucket: expected.bucket.clone(),
        })
    } else {
        Err(failures.into_iter().collect())
    }
}

fn validate_manifest(
    manifest: &ApprovalManifestV1,
    evidence: &EvidenceContractV1,
    expected: &ExpectedPromotionV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    if manifest.schema_version != PROMOTION_SCHEMA_V1
        || evidence.schema_version != PROMOTION_SCHEMA_V1
    {
        failures.insert(PromotionRejectionV1::SchemaMismatch);
    }
    if manifest.evidence_status != EvidenceStatusV1::Complete {
        failures.insert(PromotionRejectionV1::ManifestIncomplete);
    }
    if manifest.contract != expected.contract {
        failures.insert(PromotionRejectionV1::ContractMismatch);
    }
    if manifest.cost_model != expected.selection_identity.cost_model
        || manifest.measured_runs_per_family != 7
        || manifest.excluded_warmup_runs != 1
    {
        failures.insert(PromotionRejectionV1::FingerprintMismatch);
    }
    if frozen_cases_sha256(&manifest.expected_corpus.selection)
        .is_none_or(|digest| digest != manifest.selection_sha256)
        || frozen_cases_sha256(&manifest.expected_corpus.holdout)
            .is_none_or(|digest| digest != manifest.holdout_sha256)
    {
        failures.insert(PromotionRejectionV1::FrozenIdentityMismatch);
    }
}

fn compare_expected(
    evidence: &EvidenceContractV1,
    expected: &ExpectedPromotionV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    if evidence.contract != expected.contract {
        failures.insert(PromotionRejectionV1::ContractMismatch);
    }
    if evidence.bucket != expected.bucket {
        failures.insert(PromotionRejectionV1::BucketMismatch);
    }
    if evidence.architecture != expected.architecture
        || evidence.architecture.dispatch_identity.is_empty()
        || evidence.architecture.native_scalar_identity.is_empty()
    {
        failures.insert(PromotionRejectionV1::ArchitectureMismatch);
    }
    if evidence.selection_identity != expected.selection_identity
        || evidence.heldout_identity != expected.heldout_identity
    {
        failures.insert(PromotionRejectionV1::FingerprintMismatch);
    }
}

fn validate_identity_isolation(
    evidence: &EvidenceContractV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    let selection = &evidence.selection_identity;
    let heldout = &evidence.heldout_identity;
    if selection.candidate.is_empty()
        || selection.cost_model.is_empty()
        || selection.corpus.is_empty()
        || selection.build.is_empty()
        || selection.split.is_empty()
        || heldout.candidate.is_empty()
        || heldout.cost_model.is_empty()
        || heldout.corpus.is_empty()
        || heldout.build.is_empty()
        || heldout.split.is_empty()
        || selection.candidate != heldout.candidate
        || selection.cost_model != heldout.cost_model
        || selection.build != heldout.build
        || selection.corpus == heldout.corpus
        || selection.split == heldout.split
    {
        failures.insert(PromotionRejectionV1::SelectionHoldoutAliased);
    }
}

fn validate_proof(evidence: &EvidenceContractV1, failures: &mut BTreeSet<PromotionRejectionV1>) {
    let proof = evidence.proof;
    if !(proof.exact_contract_proved
        && proof.arbitrary_exterior_proved
        && proof.frame_equivalence_proved
        && proof.exhaustive_domain_complete
        && proof.proof_budget_complete
        && proof.composition_proved
        && proof.full_d4_mapping_proved
        && proof.raw_corpus_passed)
    {
        failures.insert(PromotionRejectionV1::ProofIncomplete);
    }
}

fn validate_resources(
    evidence: &EvidenceContractV1,
    expected: &ExpectedPromotionV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    let resources = evidence.resources;
    if resources.limits != expected.limits {
        failures.insert(PromotionRejectionV1::ResourceLimitMismatch);
    }
    if resources.exhausted
        || resources.peak_nodes > resources.limits.max_nodes
        || resources.peak_scalar_work > resources.limits.max_scalar_work
        || resources.peak_scratch_bytes > resources.limits.max_scratch_bytes
        || resources.peak_resident_bytes > resources.limits.max_resident_bytes
    {
        failures.insert(PromotionRejectionV1::ResourceViolation);
    }
    if resources.materialized_state {
        failures.insert(PromotionRejectionV1::MaterializationUsed);
    }
    if resources.credit_reset {
        failures.insert(PromotionRejectionV1::CreditResetUsed);
    }
    if resources.incremental_merges == 0 || resources.served_hits_beyond_interface8 == 0 {
        failures.insert(PromotionRejectionV1::MissingIncrementalBehavior);
    }
    for run in all_runs(evidence) {
        for snapshot in [run.baseline_work, run.candidate_work] {
            match snapshot.scalar_equivalent_total() {
                Ok(total) if total <= resources.peak_scalar_work => {}
                Ok(_) => {
                    failures.insert(PromotionRejectionV1::ResourceViolation);
                }
                Err(_) => {
                    failures.insert(PromotionRejectionV1::ArithmeticOverflow);
                }
            }
        }
    }
}

fn validate_corpus_and_cases(
    manifest: &ApprovalManifestV1,
    evidence: &EvidenceContractV1,
    expected: &ExpectedPromotionV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    if manifest.expected_corpus != expected.corpus || evidence.corpus != expected.corpus {
        failures.insert(PromotionRejectionV1::CorpusMismatch);
    }
    validate_inventory(&expected.corpus.selection, failures);
    validate_inventory(&expected.corpus.holdout, failures);
    if underlying_states_overlap(&expected.corpus.selection, &expected.corpus.holdout) {
        failures.insert(PromotionRejectionV1::SelectionHoldoutAliased);
    }
    let expected_cases: BTreeMap<_, _> = expected
        .corpus
        .holdout
        .iter()
        .map(|case| (case.name.as_str(), case))
        .collect();
    let expected_families: BTreeSet<_> = expected
        .corpus
        .holdout
        .iter()
        .map(|case| case.family.as_str())
        .collect();
    for required in [
        "reuse-dense-interface",
        "reuse-live-residual",
        "cold",
        "soups",
        "near-pressure",
    ] {
        if !expected_families.contains(required) {
            failures.insert(PromotionRejectionV1::MissingCorpusCoverage);
        }
    }

    let mut observed_names = BTreeSet::new();
    let mut passing_families = BTreeSet::new();
    for family in &evidence.heldout_families {
        let mut passed =
            !family.name.is_empty() && family.name != "cold" && !family.cases.is_empty();
        for case in &family.cases {
            passed &= validate_evidence_case(
                case,
                &family.name,
                true,
                &expected_cases,
                &mut observed_names,
                failures,
            );
        }
        if passed {
            passing_families.insert(family.name.as_str());
        }
    }
    let mut cold_families = BTreeSet::new();
    for case in &evidence.cold.cases {
        let allowed = ["cold", "soups", "near-pressure"].contains(&case.case.family.as_str());
        if allowed {
            cold_families.insert(case.case.family.as_str());
        } else {
            failures.insert(PromotionRejectionV1::CorpusMismatch);
        }
        validate_evidence_case(
            case,
            &case.case.family,
            false,
            &expected_cases,
            &mut observed_names,
            failures,
        );
    }
    if cold_families != BTreeSet::from(["cold", "soups", "near-pressure"])
        || observed_names.len() != expected_cases.len()
    {
        failures.insert(PromotionRejectionV1::MissingCorpusCoverage);
    }
    if passing_families.len() < 2
        || !passing_families.contains("reuse-dense-interface")
        || !passing_families.contains("reuse-live-residual")
    {
        failures.insert(PromotionRejectionV1::InsufficientIndependentFamilies);
    }
}

pub(crate) fn frozen_cases_sha256(cases: &[CorpusCaseV1]) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(cases).ok()?;
    Some(
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

pub(super) fn validate_runner_inventory(
    corpus: &FrozenCorpusV1,
) -> Result<(), Vec<PromotionRejectionV1>> {
    let mut failures = BTreeSet::new();
    if corpus.selection.is_empty() || corpus.holdout.is_empty() {
        failures.insert(PromotionRejectionV1::MissingCorpusCoverage);
    }
    validate_inventory(&corpus.selection, &mut failures);
    validate_inventory(&corpus.holdout, &mut failures);
    if underlying_states_overlap(&corpus.selection, &corpus.holdout) {
        failures.insert(PromotionRejectionV1::SelectionHoldoutAliased);
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.into_iter().collect())
    }
}

fn underlying_states_overlap(selection: &[CorpusCaseV1], holdout: &[CorpusCaseV1]) -> bool {
    selection.iter().any(|left| {
        holdout
            .iter()
            .any(|right| left.name == right.name || same_underlying_state(left, right))
    })
}

fn same_underlying_state(left: &CorpusCaseV1, right: &CorpusCaseV1) -> bool {
    match (&left.workload, &right.workload) {
        (WorkloadV1::Pattern { name: left, .. }, WorkloadV1::Pattern { name: right, .. }) => {
            left == right
        }
        (
            WorkloadV1::SeededSoup {
                side: left_side, ..
            },
            WorkloadV1::SeededSoup {
                side: right_side, ..
            },
        ) => left_side == right_side && left.seed == right.seed,
        (
            WorkloadV1::TilePair {
                bits_a: left_a,
                bits_b: left_b,
                level: left_level,
                ..
            },
            WorkloadV1::TilePair {
                bits_a: right_a,
                bits_b: right_b,
                level: right_level,
                ..
            },
        ) => {
            left_level == right_level
                && tile_pairs_are_d4_equivalent([*left_a, *left_b], [*right_a, *right_b])
        }
        (
            WorkloadV1::TileFamily {
                base: left_base,
                variable_bits: left_variables,
                max_members: left_members,
                level: left_level,
                ..
            },
            WorkloadV1::TileFamily {
                base: right_base,
                variable_bits: right_variables,
                max_members: right_members,
                level: right_level,
                ..
            },
        ) => {
            left_level == right_level
                && tile_families_overlap(
                    (*left_base, *left_variables, *left_members),
                    (*right_base, *right_variables, *right_members),
                )
        }
        (
            WorkloadV1::TilePair {
                bits_a,
                bits_b,
                level,
                ..
            },
            WorkloadV1::TileFamily {
                base,
                variable_bits,
                max_members,
                level: family_level,
                ..
            },
        )
        | (
            WorkloadV1::TileFamily {
                base,
                variable_bits,
                max_members,
                level: family_level,
                ..
            },
            WorkloadV1::TilePair {
                bits_a,
                bits_b,
                level,
                ..
            },
        ) => {
            level == family_level
                && tile_sources_overlap(
                    [*bits_a, *bits_b],
                    tile_family_members(*base, *variable_bits, *max_members),
                )
        }
        _ => false,
    }
}

fn tile_families_overlap(left: (u64, u64, u32), right: (u64, u64, u32)) -> bool {
    tile_sources_overlap(
        tile_family_members(left.0, left.1, left.2),
        tile_family_members(right.0, right.1, right.2),
    )
}

fn tile_sources_overlap(
    left: impl IntoIterator<Item = u64>,
    right: impl IntoIterator<Item = u64>,
) -> bool {
    let right: BTreeSet<_> = right.into_iter().collect();
    left.into_iter()
        .any(|bits| (0..8).any(|symmetry| right.contains(&transform_8x8(bits, symmetry))))
}

fn tile_family_members(base: u64, variable_bits: u64, max_members: u32) -> Vec<u64> {
    (0..max_members)
        .map(|subset| base ^ deposit_subset(subset, variable_bits))
        .collect()
}

pub(super) fn tile_family_d4_orbits(base: u64, variable_bits: u64, max_members: u32) -> usize {
    tile_family_members(base, variable_bits, max_members)
        .into_iter()
        .map(|bits| {
            (0..8)
                .map(|symmetry| transform_8x8(bits, symmetry))
                .min()
                .unwrap_or(bits)
        })
        .collect::<BTreeSet<_>>()
        .len()
}

fn deposit_subset(mut subset: u32, mut variable_bits: u64) -> u64 {
    let mut mask = 0_u64;
    while variable_bits != 0 {
        let bit = variable_bits.trailing_zeros();
        if subset & 1 != 0 {
            mask |= 1_u64 << bit;
        }
        subset >>= 1;
        variable_bits &= variable_bits - 1;
    }
    mask
}

fn tile_pairs_are_d4_equivalent(left: [u64; 2], right: [u64; 2]) -> bool {
    (0..8).any(|symmetry| {
        let transformed = left.map(|bits| transform_8x8(bits, symmetry));
        transformed == right || transformed == [right[1], right[0]]
    })
}

pub(super) fn transform_8x8(bits: u64, symmetry: u8) -> u64 {
    let mut transformed = 0_u64;
    for y in 0..8 {
        for x in 0..8 {
            if bits & (1_u64 << (y * 8 + x)) == 0 {
                continue;
            }
            let (mut tx, mut ty) = (x, y);
            if symmetry >= 4 {
                tx = 7 - tx;
            }
            for _ in 0..symmetry % 4 {
                (tx, ty) = (7 - ty, tx);
            }
            transformed |= 1_u64 << (ty * 8 + tx);
        }
    }
    transformed
}

fn validate_inventory(cases: &[CorpusCaseV1], failures: &mut BTreeSet<PromotionRejectionV1>) {
    let mut names = BTreeSet::new();
    for case in cases {
        let allocation_limit_valid = case.allocation_hard_limit_bytes.is_none_or(|limit| {
            (256 * 1024..=crate::hashlife::HashLifeLimits::default().hard_memory_bytes)
                .contains(&limit)
        });
        let pressure_limit_valid =
            case.family != "near-pressure" || case.allocation_hard_limit_bytes.is_some();
        let reuse_family = matches!(
            case.family.as_str(),
            "reuse-dense-interface" | "reuse-live-residual"
        );
        let reuse_without_family =
            reuse_family && !matches!(&case.workload, WorkloadV1::TileFamily { .. });
        let reuse_without_distinct_orbits = reuse_family
            && matches!(
                &case.workload,
                WorkloadV1::TileFamily {
                    base,
                    variable_bits,
                    max_members,
                    ..
                } if tile_family_d4_orbits(*base, *variable_bits, *max_members) < 2
            );
        if case.name.is_empty()
            || case.family.is_empty()
            || !names.insert(case.name.as_str())
            || !valid_workload(&case.workload)
            || !allocation_limit_valid
            || !pressure_limit_valid
            || reuse_without_family
            || reuse_without_distinct_orbits
        {
            failures.insert(PromotionRejectionV1::InvalidCorpusCase);
        }
    }
}

fn valid_workload(workload: &WorkloadV1) -> bool {
    match workload {
        WorkloadV1::Pattern { name, generations } => {
            crate::generators::pattern_by_name(name).is_some() && (1..=8192).contains(generations)
        }
        WorkloadV1::SeededSoup { side, generations } => {
            (1..=64).contains(side) && (1..=8192).contains(generations)
        }
        WorkloadV1::TilePair {
            level,
            exponent,
            repetitions,
            ..
        } => {
            (3..=8).contains(level)
                && *exponent <= level.saturating_sub(2)
                && (1..=8192).contains(repetitions)
        }
        // Compiled guard trials use the exact-join paired gate.
        WorkloadV1::H2EmptyQuadrants { .. }
        | WorkloadV1::D4Orbit { .. }
        | WorkloadV1::D4Session { .. }
        | WorkloadV1::ThroughFirstHit { .. }
        | WorkloadV1::FaqMarkedSeam { .. }
        | WorkloadV1::MongeMarkedSeam { .. }
        | WorkloadV1::MongeFourTick { .. }
        | WorkloadV1::FaqFourTick { .. } => false,
        WorkloadV1::TileFamily {
            base,
            variable_bits,
            max_members,
            level,
            exponent,
        } => {
            let variables = variable_bits.count_ones();
            let capacity = if variables >= 7 {
                128
            } else {
                1_u32 << variables
            };
            (3..=4).contains(level)
                && *exponent <= 1
                && (2..=128).contains(max_members)
                && variables <= 8
                && *max_members <= capacity
                && base & variable_bits == *variable_bits
        }
    }
}

fn validate_evidence_case(
    case: &EvidenceCaseV1,
    family: &str,
    require_improvement: bool,
    expected: &BTreeMap<&str, &CorpusCaseV1>,
    observed_names: &mut BTreeSet<String>,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) -> bool {
    if !observed_names.insert(case.case.name.clone()) {
        failures.insert(PromotionRejectionV1::DuplicateCorpusCase);
        return false;
    }
    if case.case.family != family
        || !expected
            .get(case.case.name.as_str())
            .is_some_and(|expected_case| *expected_case == &case.case)
    {
        failures.insert(PromotionRejectionV1::CorpusMismatch);
        return false;
    }
    let mut case_failures = BTreeSet::new();
    validate_runs(
        case.warmup_excluded,
        case.warmup_runs,
        &case.measured,
        require_improvement,
        &mut case_failures,
    );
    let passed = case_failures.is_empty();
    failures.extend(case_failures);
    passed
}

fn all_runs(evidence: &EvidenceContractV1) -> impl Iterator<Item = &PairedRunV1> {
    evidence
        .heldout_families
        .iter()
        .flat_map(|family| family.cases.iter())
        .chain(evidence.cold.cases.iter())
        .flat_map(|case| case.measured.iter())
}

fn validate_process_nonce_inventory(
    evidence: &EvidenceContractV1,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    let mut nonces = BTreeSet::new();
    for run in all_runs(evidence) {
        if run.baseline_instance_nonce.is_empty()
            || run.candidate_instance_nonce.is_empty()
            || !nonces.insert(run.baseline_instance_nonce.as_str())
            || !nonces.insert(run.candidate_instance_nonce.as_str())
        {
            failures.insert(PromotionRejectionV1::DuplicateProcessInstance);
        }
    }
}

fn validate_runs(
    warmup_excluded: bool,
    warmup_runs: u8,
    runs: &[PairedRunV1],
    require_improvement: bool,
    failures: &mut BTreeSet<PromotionRejectionV1>,
) {
    if !warmup_excluded || warmup_runs != 1 {
        failures.insert(PromotionRejectionV1::InvalidWarmupPolicy);
    }
    if runs.len() != REQUIRED_MEASURED_RUNS_V1 {
        failures.insert(PromotionRejectionV1::InvalidRunCount);
        return;
    }
    let mut pair_ids = BTreeSet::new();
    let mut process_nonces = BTreeSet::new();
    let mut work_totals = [0_u128; 2];
    let mut baseline_times = [0_u128; REQUIRED_MEASURED_RUNS_V1];
    let mut candidate_times = [0_u128; REQUIRED_MEASURED_RUNS_V1];
    let mut usable = true;
    for (run_index, run) in runs.iter().enumerate() {
        if !pair_ids.insert(run.pair_id) {
            failures.insert(PromotionRejectionV1::DuplicatePair);
            usable = false;
        }
        if run.baseline_instance_nonce.is_empty()
            || run.candidate_instance_nonce.is_empty()
            || !process_nonces.insert(run.baseline_instance_nonce.as_str())
            || !process_nonces.insert(run.candidate_instance_nonce.as_str())
        {
            failures.insert(PromotionRejectionV1::DuplicateProcessInstance);
            usable = false;
        }
        if !run.fresh_process {
            failures.insert(PromotionRejectionV1::NotFreshProcess);
            usable = false;
        }
        if !run.baseline_zero_start_state || !run.candidate_zero_start_state {
            failures.insert(PromotionRejectionV1::NonzeroStartState);
            usable = false;
        }
        if !run.baseline_available || !run.candidate_available {
            failures.insert(PromotionRejectionV1::MeasurementUnavailable);
            usable = false;
        }
        if !run.baseline_work.is_complete() || !run.candidate_work.is_complete() {
            failures.insert(PromotionRejectionV1::MissingOrZeroWork);
            usable = false;
        }
        for snapshot in [run.baseline_work, run.candidate_work] {
            if !matches!(snapshot.phase(WorkPhaseV1::OrdinaryExecution).scalar_equivalent_total(), Ok(value) if value != 0)
            {
                failures.insert(PromotionRejectionV1::MissingOrdinaryWork);
                usable = false;
            }
        }
        let values = [
            run.baseline_work.scalar_equivalent_total(),
            run.candidate_work.scalar_equivalent_total(),
        ];
        match values {
            [Ok(left), Ok(right)] if left != 0 && right != 0 => {
                match (
                    work_totals[0].checked_add(left),
                    work_totals[1].checked_add(right),
                ) {
                    (Some(left), Some(right)) => {
                        work_totals[0] = left;
                        work_totals[1] = right;
                    }
                    _ => {
                        failures.insert(PromotionRejectionV1::ArithmeticOverflow);
                        usable = false;
                    }
                }
            }
            [Err(_), _] | [_, Err(_)] => {
                failures.insert(PromotionRejectionV1::ArithmeticOverflow);
                usable = false;
            }
            _ => {
                failures.insert(PromotionRejectionV1::MissingOrZeroWork);
                usable = false;
            }
        }
        if run.baseline_time_ns == 0 || run.candidate_time_ns == 0 {
            failures.insert(PromotionRejectionV1::MissingOrZeroTiming);
            usable = false;
        }
        baseline_times[run_index] = run.baseline_time_ns;
        candidate_times[run_index] = run.candidate_time_ns;
    }
    if !usable {
        return;
    }
    baseline_times.sort_unstable();
    candidate_times.sort_unstable();
    let median_index = REQUIRED_MEASURED_RUNS_V1 / 2;
    let comparison = if require_improvement {
        checked_ratio_at_most(work_totals[1], 10, work_totals[0], 9).zip(checked_ratio_at_most(
            candidate_times[median_index],
            10,
            baseline_times[median_index],
            9,
        ))
    } else {
        checked_ratio_at_most(work_totals[1], 20, work_totals[0], 21).zip(checked_ratio_at_most(
            candidate_times[median_index],
            20,
            baseline_times[median_index],
            21,
        ))
    };
    match comparison {
        Some((true, true)) => {}
        Some(_) if require_improvement => {
            failures.insert(PromotionRejectionV1::HeldoutImprovementTooSmall);
        }
        Some(_) => {
            failures.insert(PromotionRejectionV1::ColdRegressionTooLarge);
        }
        None => {
            failures.insert(PromotionRejectionV1::ArithmeticOverflow);
        }
    }
}

fn checked_ratio_at_most(
    left: u128,
    left_scale: u128,
    right: u128,
    right_scale: u128,
) -> Option<bool> {
    Some(left.checked_mul(left_scale)? <= right.checked_mul(right_scale)?)
}
