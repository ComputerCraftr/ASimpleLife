use super::{
    AllocationCostV1, ApprovalManifestV1, ApprovedBucketV1, ArchitectureV1, BenchmarkIdentityV1,
    ColdEvidenceV1, CorpusCaseV1, EvidenceCaseV1, EvidenceContractV1, EvidenceFamilyV1,
    EvidenceStatusV1, ExpectedPromotionV1, FrozenCorpusV1, PairedRunV1, PromotionRejectionV1,
    ProofEvidenceV1, ResourceEvidenceV1, ResourceLimitsV1, WorkCostSnapshotV1, WorkCostV1,
    WorkPhaseV1, WorkloadV1, corpus_v1_hard_limit, corpus_v1_soft_limit, validate_approval_v1,
};
use crate::RequiredExt;
use crate::hashlife::work::PrimitiveWorkV1;

#[test]
fn corpus_v1_limits_remain_independent_of_public_defaults() {
    let mib = 1024_u128 * 1024;
    assert_eq!(corpus_v1_hard_limit(None), 896 * mib);
    assert_eq!(
        corpus_v1_soft_limit(corpus_v1_hard_limit(None), false),
        704 * mib
    );
    assert_eq!(corpus_v1_hard_limit(Some(32 * mib)), 32 * mib);
    assert_eq!(corpus_v1_soft_limit(32 * mib, false), 32 * mib);
    assert_eq!(corpus_v1_soft_limit(32 * mib, true), 24 * mib);
    assert_eq!(corpus_v1_soft_limit(896 * mib, true), 672 * mib);
    assert_eq!(corpus_v1_soft_limit(2048 * mib, false), 704 * mib);
    assert_eq!(
        crate::hashlife::HashLifeLimits::default().hard_memory_bytes,
        2048 * mib
    );
}

fn identity(corpus: &str, split: &str) -> BenchmarkIdentityV1 {
    BenchmarkIdentityV1 {
        candidate: "candidate-sha256".into(),
        cost_model: "work-cost-v1".into(),
        corpus: corpus.into(),
        build: "build-sha256".into(),
        split: split.into(),
    }
}

fn case(name: &str, family: &str, seed: u64, workload: WorkloadV1) -> CorpusCaseV1 {
    CorpusCaseV1 {
        name: name.into(),
        family: family.into(),
        seed,
        allocation_hard_limit_bytes: None,
        workload,
    }
}

fn pressure_case(name: &str, seed: u64, workload: WorkloadV1) -> CorpusCaseV1 {
    let mut case = case(name, "near-pressure", seed, workload);
    case.allocation_hard_limit_bytes = Some(500_000);
    case
}

fn corpus() -> FrozenCorpusV1 {
    FrozenCorpusV1 {
        selection: vec![case(
            "selection-dense",
            "reuse-dense-interface",
            1,
            WorkloadV1::TileFamily {
                base: u64::MAX,
                variable_bits: 0x0024_4200_0042_2400,
                max_members: 8,
                level: 3,
                exponent: 0,
            },
        )],
        holdout: vec![
            case(
                "holdout-dense",
                "reuse-dense-interface",
                2,
                WorkloadV1::TileFamily {
                    base: u64::MAX ^ 0b11,
                    variable_bits: 0x0024_4200_0040_2000,
                    max_members: 8,
                    level: 3,
                    exponent: 0,
                },
            ),
            case(
                "holdout-live-residual",
                "reuse-live-residual",
                3,
                WorkloadV1::TileFamily {
                    base: u64::MAX ^ 1 ^ (1 << 63),
                    variable_bits: 0x0004_0200_0040_2000,
                    max_members: 8,
                    level: 3,
                    exponent: 1,
                },
            ),
            case(
                "holdout-cold",
                "cold",
                4,
                WorkloadV1::Pattern {
                    name: "gosper_glider_gun".into(),
                    generations: 4096,
                },
            ),
            case(
                "holdout-soup",
                "soups",
                5,
                WorkloadV1::SeededSoup {
                    side: 48,
                    generations: 4096,
                },
            ),
            pressure_case(
                "holdout-pressure",
                6,
                WorkloadV1::TilePair {
                    bits_a: 0x1234,
                    bits_b: 0x5678,
                    level: 8,
                    exponent: 6,
                    repetitions: 4096,
                },
            ),
        ],
    }
}

fn work(value: u128) -> WorkCostSnapshotV1 {
    let mut cost = WorkCostV1::default();
    assert_eq!(
        cost.record_primitives(
            WorkPhaseV1::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_scalar_arithmetic: value,
                ..Default::default()
            },
        ),
        Ok(())
    );
    // Synthetic imported evidence for validator tests, not a production
    // assertion that the runtime instrumentation covers every operation.
    let mut fixture = serde_json::to_value(cost.snapshot()).or_invariant("cost fixture");
    for value in fixture["completeness"]
        .as_object_mut()
        .or_invariant("coverage fixture")
        .values_mut()
    {
        *value = serde_json::Value::Bool(true);
    }
    serde_json::from_value(fixture).or_invariant("synthetic complete evidence")
}

fn runs(prefix: &str, candidate_work: u128, candidate_time: u128) -> Vec<PairedRunV1> {
    (0..7)
        .map(|pair_id| PairedRunV1 {
            pair_id,
            fresh_process: true,
            baseline_instance_nonce: format!("{prefix}-baseline-{pair_id}"),
            candidate_instance_nonce: format!("{prefix}-candidate-{pair_id}"),
            baseline_zero_start_state: true,
            candidate_zero_start_state: true,
            baseline_available: true,
            candidate_available: true,
            baseline_work: work(100),
            candidate_work: work(candidate_work),
            baseline_time_ns: 100,
            candidate_time_ns: candidate_time,
        })
        .collect()
}

fn evidence_case(case: CorpusCaseV1, candidate_work: u128, candidate_time: u128) -> EvidenceCaseV1 {
    let prefix = case.name.clone();
    EvidenceCaseV1 {
        case,
        warmup_excluded: true,
        warmup_runs: 1,
        measured: runs(&prefix, candidate_work, candidate_time),
    }
}

fn fixture() -> (ApprovalManifestV1, EvidenceContractV1, ExpectedPromotionV1) {
    let architecture = ArchitectureV1 {
        target_triple: "x86_64-unknown-linux-gnu".into(),
        cpu_family: "x86-64-v3".into(),
        pointer_width: 64,
        endianness: "little".into(),
        dispatch_identity: "scalar".into(),
        native_scalar_identity: "rust-u64-v1".into(),
    };
    let selection_identity = identity("selection-sha256", "selection");
    let heldout_identity = identity("holdout-sha256", "holdout");
    let corpus = corpus();
    let limits = ResourceLimitsV1 {
        max_nodes: 1_000,
        max_scalar_work: 100_000,
        max_scratch_bytes: 8_000,
        max_resident_bytes: 16_000,
    };
    let approval = ApprovedBucketV1 {
        contract: "future-promotion-v1".into(),
        bucket: "level-8/horizon-2".into(),
        architecture: architecture.clone(),
        selection_identity: selection_identity.clone(),
        heldout_identity: heldout_identity.clone(),
    };
    let heldout_families = corpus
        .holdout
        .iter()
        .filter(|case| case.family.starts_with("reuse-"))
        .map(|case| EvidenceFamilyV1 {
            name: case.family.clone(),
            cases: vec![evidence_case(case.clone(), 90, 90)],
        })
        .collect();
    let cold = ColdEvidenceV1 {
        cases: corpus
            .holdout
            .iter()
            .filter(|case| ["cold", "soups", "near-pressure"].contains(&case.family.as_str()))
            .map(|case| evidence_case(case.clone(), 105, 105))
            .collect(),
    };
    let evidence = EvidenceContractV1 {
        schema_version: 1,
        contract: approval.contract.clone(),
        bucket: approval.bucket.clone(),
        architecture: architecture.clone(),
        selection_identity: selection_identity.clone(),
        heldout_identity: heldout_identity.clone(),
        corpus: corpus.clone(),
        proof: ProofEvidenceV1 {
            exact_contract_proved: true,
            arbitrary_exterior_proved: true,
            frame_equivalence_proved: true,
            exhaustive_domain_complete: true,
            proof_budget_complete: true,
            composition_proved: true,
            full_d4_mapping_proved: true,
            raw_corpus_passed: true,
        },
        resources: ResourceEvidenceV1 {
            limits,
            peak_nodes: 900,
            peak_scalar_work: 90_000,
            peak_scratch_bytes: 7_000,
            peak_resident_bytes: 15_000,
            materialized_state: false,
            credit_reset: false,
            exhausted: false,
            incremental_merges: 10,
            served_hits_beyond_interface8: 10,
        },
        heldout_families,
        cold,
    };
    let manifest = ApprovalManifestV1 {
        schema_version: 1,
        contract: approval.contract.clone(),
        cost_model: "work-cost-v1".into(),
        evidence_status: EvidenceStatusV1::Complete,
        measured_runs_per_family: 7,
        excluded_warmup_runs: 1,
        selection_sha256: super::validator::frozen_cases_sha256(&corpus.selection)
            .or_invariant("selection digest"),
        holdout_sha256: super::validator::frozen_cases_sha256(&corpus.holdout)
            .or_invariant("holdout digest"),
        expected_corpus: corpus.clone(),
        approved_buckets: vec![approval],
    };
    let expected = ExpectedPromotionV1 {
        contract: evidence.contract.clone(),
        bucket: evidence.bucket.clone(),
        architecture,
        selection_identity,
        heldout_identity,
        corpus,
        limits,
    };
    (manifest, evidence, expected)
}

#[test]
fn exact_threshold_evidence_passes() {
    let (manifest, evidence, expected) = fixture();
    assert!(validate_approval_v1(&manifest, &evidence, &expected).is_ok());
}

#[test]
fn incomplete_empty_manifest_is_fail_closed() {
    let (mut manifest, evidence, expected) = fixture();
    manifest.evidence_status = EvidenceStatusV1::Incomplete;
    manifest.approved_buckets.clear();
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::ManifestIncomplete)
            && errors.contains(&PromotionRejectionV1::NotApproved)
    ));
}

#[test]
fn frozen_manifest_identity_mismatch_rejects() {
    let (mut manifest, evidence, expected) = fixture();
    manifest.selection_sha256 = "invalid".into();
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::FrozenIdentityMismatch)
    ));
}

#[test]
fn shared_underlying_selection_and_holdout_state_rejects() {
    let (manifest, evidence, mut expected) = fixture();
    expected.corpus.holdout[0].workload = expected.corpus.selection[0].workload.clone();
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::SelectionHoldoutAliased)
    ));
}

#[test]
fn d4_rotated_tile_family_does_not_count_as_heldout_state() -> Result<(), String> {
    let (manifest, evidence, mut expected) = fixture();
    let WorkloadV1::TileFamily {
        base,
        variable_bits,
        max_members,
        level,
        ..
    } = &expected.corpus.selection[0].workload
    else {
        return Err("selection fixture must be a tile family".into());
    };
    expected.corpus.holdout[0].workload = WorkloadV1::TileFamily {
        base: super::validator::transform_8x8(*base, 1),
        variable_bits: super::validator::transform_8x8(*variable_bits, 1),
        max_members: *max_members,
        level: *level,
        exponent: 0,
    };
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::SelectionHoldoutAliased)
    ));
    Ok(())
}

#[test]
fn incomplete_ordinary_work_and_unavailable_timing_reject() {
    let (manifest, mut evidence, expected) = fixture();
    let run = &mut evidence.heldout_families[0].cases[0].measured[0];
    run.candidate_work = WorkCostSnapshotV1::default();
    run.candidate_available = false;
    run.candidate_time_ns = 0;
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::MissingOrZeroWork)
            && errors.contains(&PromotionRejectionV1::MissingOrdinaryWork)
            && errors.contains(&PromotionRejectionV1::MeasurementUnavailable)
            && errors.contains(&PromotionRejectionV1::MissingOrZeroTiming)
    ));
}

#[test]
fn missing_case_and_duplicate_process_nonce_reject() {
    let (manifest, mut evidence, expected) = fixture();
    evidence.heldout_families.pop();
    let reused = evidence.heldout_families[0].cases[0].measured[0]
        .baseline_instance_nonce
        .clone();
    evidence.cold.cases[0].measured[0].candidate_instance_nonce = reused;
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::MissingCorpusCoverage)
            && errors.contains(&PromotionRejectionV1::DuplicateProcessInstance)
    ));
}

#[test]
fn timing_uses_median_not_outlier_sensitive_sum() {
    let (manifest, mut evidence, expected) = fixture();
    let runs = &mut evidence.heldout_families[0].cases[0].measured;
    for (run, candidate_time) in runs.iter_mut().zip([1, 1, 1, 100, 100, 100, 100]) {
        run.candidate_time_ns = candidate_time;
    }
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::HeldoutImprovementTooSmall)
    ));
}

#[test]
fn resource_and_incremental_gates_reject() {
    let (manifest, mut evidence, expected) = fixture();
    evidence.resources.peak_scalar_work = evidence.resources.limits.max_scalar_work + 1;
    evidence.resources.materialized_state = true;
    evidence.resources.credit_reset = true;
    evidence.resources.incremental_merges = 0;
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::ResourceViolation)
            && errors.contains(&PromotionRejectionV1::MaterializationUsed)
            && errors.contains(&PromotionRejectionV1::CreditResetUsed)
            && errors.contains(&PromotionRejectionV1::MissingIncrementalBehavior)
    ));
}

#[test]
fn corpus_and_proof_mismatch_reject() {
    let (manifest, mut evidence, expected) = fixture();
    evidence.corpus.holdout[0].seed += 1;
    evidence.proof.full_d4_mapping_proved = false;
    assert!(matches!(
        validate_approval_v1(&manifest, &evidence, &expected),
        Err(errors) if errors.contains(&PromotionRejectionV1::CorpusMismatch)
            && errors.contains(&PromotionRejectionV1::ProofIncomplete)
    ));
}

#[test]
fn allocation_accounting_remains_separate() {
    let mut cost = WorkCostV1::default();
    assert_eq!(
        cost.record_primitives(
            WorkPhaseV1::DerivationComposition,
            PrimitiveWorkV1 {
                copy_word: 3,
                ..Default::default()
            },
        ),
        Ok(())
    );
    assert_eq!(
        cost.record_allocation(WorkPhaseV1::DerivationComposition, 2, 4096),
        Ok(())
    );
    let snapshot = cost.snapshot();
    assert_eq!(snapshot.scalar_equivalent_total(), Ok(3));
    assert_eq!(
        snapshot.allocation_total(),
        Ok(AllocationCostV1 {
            allocations: 2,
            bytes: 4096,
        })
    );
}

#[test]
fn checked_in_manifest_is_incomplete_and_empty() {
    let manifest: ApprovalManifestV1 = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benchmarks/policies/future_promotion_v1.json"
    )))
    .or_invariant("versioned promotion manifest must parse");
    assert_eq!(manifest.evidence_status, EvidenceStatusV1::Incomplete);
    assert!(manifest.approved_buckets.is_empty());
    assert_eq!(
        super::validator::frozen_cases_sha256(&manifest.expected_corpus.selection).as_deref(),
        Some(manifest.selection_sha256.as_str())
    );
    assert_eq!(
        super::validator::frozen_cases_sha256(&manifest.expected_corpus.holdout).as_deref(),
        Some(manifest.holdout_sha256.as_str())
    );
    for case in manifest
        .expected_corpus
        .selection
        .iter()
        .chain(&manifest.expected_corpus.holdout)
    {
        if let WorkloadV1::Pattern { name, .. } = &case.workload {
            assert!(
                crate::generators::pattern_by_name(name).is_some(),
                "unknown corpus pattern {name}"
            );
        }
    }
}

#[test]
fn frozen_selection_reuse_families_execute_exactly_and_fail_closed() -> Result<(), String> {
    let manifest: ApprovalManifestV1 = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benchmarks/policies/future_promotion_v1.json"
    )))
    .map_err(|error| error.to_string())?;
    for case in manifest
        .expected_corpus
        .selection
        .iter()
        .filter(|case| case.family.starts_with("reuse-"))
    {
        let mut smoke_case = case.clone();
        let WorkloadV1::TileFamily {
            max_members,
            level,
            exponent,
            ..
        } = &mut smoke_case.workload
        else {
            return Err(format!("reuse case {:?} is not a tile family", case.name));
        };
        *max_members = (*max_members).min(4);
        let expected_members = u64::from(*max_members);
        let profile = match (*level, *exponent) {
            (3, 0) => "candidate",
            (3, 1) => "candidate-h2",
            (4, 0) => "composed-parent-h1",
            (4, 1) => "composed-parent-h2",
            geometry => return Err(format!("unsupported reuse geometry {geometry:?}")),
        };
        let request = serde_json::json!({
            "schemaVersion": 1,
            "profile": profile,
            "case": smoke_case,
            "warmPrefix": true,
        });
        let report: serde_json::Value = serde_json::from_str(
            &crate::hashlife::future::runtime::measure_request_json(&request.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let measurement = &report["measurement"];
        let hits = measurement["candidateHits"].as_u64().unwrap_or_default();
        let merges = measurement["candidateMerges"].as_u64().unwrap_or_default();
        let unavailable = measurement["candidateUnavailable"]
            .as_u64()
            .unwrap_or_default();
        assert!(
            (hits >= 1 && merges >= 1) || unavailable > 0,
            "{} neither served incremental reuse nor recorded unavailability",
            case.name
        );
        assert_eq!(
            measurement["provedFamilyMembers"].as_u64(),
            Some(expected_members),
            "{} did not independently prove every family member",
            case.name,
        );
        assert!(
            measurement["exactDigest"]
                .as_str()
                .is_some_and(|digest| !digest.is_empty()),
            "{} did not produce an exact-state digest",
            case.name
        );
    }
    Ok(())
}
