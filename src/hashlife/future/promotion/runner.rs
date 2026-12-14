//! Opt-in selection and heldout measurement pipeline.

mod control;
mod io;

use self::control::RunControl;
use self::io::{file_sha256, required_executable, sha256};
use super::cost::WorkCostSnapshotV1;
use super::evidence::{
    ApprovalManifestV1, CorpusCaseV1, EvidenceStatusV1, REQUIRED_MEASURED_RUNS_V1,
};
use super::validator::{frozen_cases_sha256, validate_runner_inventory};
use crate::hashlife::future::measurement_output;
use crate::hashlife::future::runtime::{ExecutionProfile, Measurement, MemoryEvidence};
use crate::test_support::compiled_c::{IsolatedProcessWorkspace, run_isolated_process};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENABLE_ENV: &str = "ASIMPLELIFE_FUTURE_PROMOTION_RUN";
const AUDIT_EXE_ENV: &str = "ASIMPLELIFE_FUTURE_AUDIT_EXE";
const TIMING_EXE_ENV: &str = "ASIMPLELIFE_FUTURE_TIMING_EXE";
const OUTPUT_ENV: &str = "ASIMPLELIFE_FUTURE_PROMOTION_OUTPUT";
const REPORT_NAME: &str = "promotion-measurement.json";
const REPORT_LIMIT: u64 = 4 * 1024 * 1024;
const FROZEN_SELECTION_SHA256: &str =
    "b9b9fce7c91034b5496cd88a44886dd3d0058687178fb676677ef2a75009ec9f";
const FROZEN_HOLDOUT_SHA256: &str =
    "3b229e67930b87045fadfa4c354a5c04ed13c39668790211cec0e447bf9659b4";
const CANDIDATES: [ExecutionProfile; 4] = [
    ExecutionProfile::Candidate,
    ExecutionProfile::CandidateH2,
    ExecutionProfile::ComposedParentH1,
    ExecutionProfile::ComposedParentH2,
];

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MeasurementRequest<'a> {
    schema_version: u32,
    profile: ExecutionProfile,
    case: &'a CorpusCaseV1,
    warm_prefix: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MeasurementEnvelope {
    schema_version: u32,
    request_sha256: String,
    warm_prefix_complete: bool,
    process_id: u32,
    process_nonce: String,
    zero_start_state: bool,
    tracked_memory_limit_bytes: u128,
    observed_retained_high_water_bytes: u128,
    measurement: Measurement,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PipelineReport {
    schema_version: u32,
    manifest_path: String,
    manifest_sha256: String,
    audit_executable_sha256: String,
    timing_executable_sha256: String,
    selection_sha256: String,
    holdout_sha256: String,
    warmup_pairs_excluded: u8,
    measured_pairs_per_case: usize,
    process_executions_planned: usize,
    process_executions_started: usize,
    selection_accounting_complete: bool,
    holdout_accounting_complete: Option<bool>,
    resource_peak_coverage_complete: bool,
    selection: Vec<CandidateSelection>,
    selected_profile: Option<ExecutionProfile>,
    holdout_opened_after_selection: bool,
    holdout: Vec<CaseMeasurement>,
    disposition: PipelineDisposition,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CandidateSelection {
    profile: ExecutionProfile,
    cases: Vec<CaseMeasurement>,
    baseline_scalar_work: Option<u128>,
    candidate_scalar_work: Option<u128>,
    baseline_timing_nanos: Option<u128>,
    candidate_timing_nanos: Option<u128>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CaseMeasurement {
    case_name: String,
    family: String,
    required_reuse_hits: usize,
    required_reuse_merges: usize,
    required_family_members: usize,
    reuse_level: Option<u32>,
    reuse_exponent: Option<u32>,
    pressure_assertion_passed: bool,
    warmup_excluded: bool,
    warmup_pairs: u8,
    warmup: MeasuredPair,
    measured: Vec<MeasuredPair>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MeasuredPair {
    pair_id: u64,
    baseline_first: bool,
    baseline: SideMeasurement,
    candidate: SideMeasurement,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SideMeasurement {
    audit_process_id: u32,
    audit_instance_nonce: String,
    timing_process_id: u32,
    timing_instance_nonce: String,
    zero_start_state: bool,
    available: bool,
    work_complete: bool,
    trace_complete: bool,
    exact_digest: String,
    candidate_trace: serde_json::Value,
    work: WorkCostSnapshotV1,
    time_nanos: u128,
    allocated_bytes: u128,
    tracked_memory_limit_bytes: u128,
    observed_retained_high_water_bytes: u128,
    pressure_satisfied: bool,
    candidate_hits: usize,
    candidate_merges: usize,
    candidate_unavailable: usize,
    proved_family_members: usize,
    memory_evidence: MemoryEvidence,
}

#[derive(Serialize)]
#[serde(rename_all = "kebab-case")]
enum PipelineDisposition {
    InstrumentationIncomplete,
    Inconclusive,
}

struct Executables {
    audit: PathBuf,
    timing: PathBuf,
}

#[derive(Clone, Copy)]
struct SelectionScore {
    baseline_work: u128,
    candidate_work: u128,
    baseline_time: u128,
    candidate_time: u128,
}

struct Invocation {
    process_id: u32,
    process_nonce: String,
    zero_start_state: bool,
    tracked_memory_limit_bytes: u128,
    observed_retained_high_water_bytes: u128,
    measurement: Measurement,
}

fn profile_geometry(profile: ExecutionProfile) -> Option<(u32, u32)> {
    match profile {
        ExecutionProfile::Candidate => Some((3, 0)),
        ExecutionProfile::CandidateH2 => Some((3, 1)),
        ExecutionProfile::ComposedParentH1 => Some((4, 0)),
        ExecutionProfile::ComposedParentH2 => Some((4, 1)),
        ExecutionProfile::StructuralOnly | ExecutionProfile::Interface8 => None,
    }
}

fn case_reuse_geometry(case: &CorpusCaseV1) -> Option<(u32, u32)> {
    if !is_reuse_family(&case.family) {
        return None;
    }
    match &case.workload {
        super::evidence::WorkloadV1::TileFamily {
            level, exponent, ..
        } => Some((*level, *exponent)),
        _ => None,
    }
}

fn case_applies_to_profile(profile: ExecutionProfile, case: &CorpusCaseV1) -> bool {
    !is_reuse_family(&case.family) || case_reuse_geometry(case) == profile_geometry(profile)
}

fn validate_profile_inventory(cases: &[CorpusCaseV1], split: &str) -> Result<(), String> {
    for profile in CANDIDATES {
        let applicable: Vec<_> = cases
            .iter()
            .filter(|case| case_applies_to_profile(profile, case))
            .collect();
        for family in ["reuse-dense-interface", "reuse-live-residual"] {
            let count = applicable
                .iter()
                .filter(|case| case.family == family)
                .count();
            if count != 1 {
                return Err(format!(
                    "{split} corpus requires exactly one {family} family for profile {:?}, found {count}",
                    profile
                ));
            }
        }
        for family in ["cold", "soups", "near-pressure"] {
            let count = applicable
                .iter()
                .filter(|case| case.family == family)
                .count();
            if count != 1 {
                return Err(format!(
                    "{split} corpus requires exactly one {family} case, found {count}"
                ));
            }
        }
        if applicable.len() != 5 {
            return Err(format!(
                "{split} corpus has unexpected cases applicable to profile {:?}",
                profile
            ));
        }
    }
    Ok(())
}

fn planned_process_executions(manifest: &ApprovalManifestV1) -> Result<usize, String> {
    let pairs_per_case = REQUIRED_MEASURED_RUNS_V1
        .checked_add(usize::from(manifest.excluded_warmup_runs))
        .ok_or("pair inventory overflow")?;
    let processes_per_case = pairs_per_case
        .checked_mul(4)
        .ok_or("process inventory overflow")?;
    let selection_cases = CANDIDATES.iter().try_fold(0_usize, |total, profile| {
        total
            .checked_add(
                manifest
                    .expected_corpus
                    .selection
                    .iter()
                    .filter(|case| case_applies_to_profile(*profile, case))
                    .count(),
            )
            .ok_or("selection case inventory overflow")
    })?;
    let holdout_cases = CANDIDATES
        .iter()
        .map(|profile| {
            manifest
                .expected_corpus
                .holdout
                .iter()
                .filter(|case| case_applies_to_profile(*profile, case))
                .count()
        })
        .max()
        .ok_or("holdout case inventory is empty")?;
    selection_cases
        .checked_add(holdout_cases)
        .and_then(|cases| cases.checked_mul(processes_per_case))
        .ok_or_else(|| "process inventory overflow".into())
}

fn run_pipeline(manifest_path: &Path, executables: &Executables) -> Result<PipelineReport, String> {
    let manifest_bytes = fs::read(manifest_path)
        .map_err(|error| format!("cannot read promotion manifest: {error}"))?;
    let manifest: ApprovalManifestV1 = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| format!("invalid promotion manifest: {error}"))?;
    let manifest_sha256 = sha256(&manifest_bytes);
    let selection_sha256 = frozen_cases_sha256(&manifest.expected_corpus.selection)
        .ok_or("cannot hash frozen selection corpus")?;
    let holdout_sha256 = frozen_cases_sha256(&manifest.expected_corpus.holdout)
        .ok_or("cannot hash frozen holdout corpus")?;
    if selection_sha256 != manifest.selection_sha256
        || selection_sha256 != FROZEN_SELECTION_SHA256
        || holdout_sha256 != manifest.holdout_sha256
        || holdout_sha256 != FROZEN_HOLDOUT_SHA256
    {
        return Err("frozen selection corpus identity mismatch".into());
    }
    if manifest.evidence_status != EvidenceStatusV1::Incomplete
        || !manifest.approved_buckets.is_empty()
    {
        return Err("measurement runner requires an unapproved incomplete manifest".into());
    }
    if manifest.measured_runs_per_family as usize != REQUIRED_MEASURED_RUNS_V1
        || manifest.excluded_warmup_runs != 1
        || manifest.expected_corpus.selection.is_empty()
        || manifest.expected_corpus.holdout.is_empty()
    {
        return Err("manifest has invalid or empty measurement policy".into());
    }
    validate_runner_inventory(&manifest.expected_corpus)
        .map_err(|failures| format!("invalid promotion corpus inventory: {failures:?}"))?;
    validate_profile_inventory(&manifest.expected_corpus.selection, "selection")?;
    validate_profile_inventory(&manifest.expected_corpus.holdout, "holdout")?;
    let planned_executions = planned_process_executions(&manifest)?;
    let audit_executable_sha256 = file_sha256(&executables.audit)?;
    let timing_executable_sha256 = file_sha256(&executables.timing)?;
    if audit_executable_sha256 == timing_executable_sha256 {
        return Err("audit and timing executables must be distinct build artifacts".into());
    }

    let mut control = RunControl::new(planned_executions)?;
    let mut selection = Vec::with_capacity(CANDIDATES.len());
    for profile in CANDIDATES {
        let applicable: Vec<_> = manifest
            .expected_corpus
            .selection
            .iter()
            .filter(|case| case_applies_to_profile(profile, case))
            .collect();
        let mut cases = Vec::with_capacity(applicable.len());
        for case in applicable {
            cases.push(measure_case(executables, &mut control, profile, case)?);
        }
        let score = selection_score(profile, &cases)?;
        selection.push(CandidateSelection {
            profile,
            cases,
            baseline_scalar_work: score.map(|score| score.baseline_work),
            candidate_scalar_work: score.map(|score| score.candidate_work),
            baseline_timing_nanos: score.map(|score| score.baseline_time),
            candidate_timing_nanos: score.map(|score| score.candidate_time),
        });
    }
    let selection_accounting_complete = selection
        .iter()
        .flat_map(|candidate| &candidate.cases)
        .all(case_accounting_complete);
    let resource_peak_coverage_complete = selection
        .iter()
        .flat_map(|candidate| &candidate.cases)
        .all(case_memory_coverage_complete);
    let selected_profile = control::select_profile(
        &selection,
        selection_accounting_complete,
        resource_peak_coverage_complete,
    );
    let Some(selected_profile) = selected_profile else {
        return Ok(PipelineReport {
            schema_version: 1,
            manifest_path: manifest_path.display().to_string(),
            manifest_sha256,
            audit_executable_sha256,
            timing_executable_sha256,
            selection_sha256,
            holdout_sha256: manifest.holdout_sha256,
            warmup_pairs_excluded: 1,
            measured_pairs_per_case: REQUIRED_MEASURED_RUNS_V1,
            process_executions_planned: control.planned,
            process_executions_started: control.executions_started(),
            selection_accounting_complete,
            holdout_accounting_complete: None,
            resource_peak_coverage_complete,
            selection,
            selected_profile: None,
            holdout_opened_after_selection: false,
            holdout: Vec::new(),
            disposition: PipelineDisposition::Inconclusive,
        });
    };

    // Traverse holdout measurements only after selection has frozen a winner.
    let applicable_holdout: Vec<_> = manifest
        .expected_corpus
        .holdout
        .iter()
        .filter(|case| case_applies_to_profile(selected_profile, case))
        .collect();
    let mut holdout = Vec::with_capacity(applicable_holdout.len());
    for case in applicable_holdout {
        holdout.push(measure_case(
            executables,
            &mut control,
            selected_profile,
            case,
        )?);
    }
    let holdout_complete = holdout.iter().try_fold(true, |complete, case| {
        Ok::<_, String>(complete && case_is_promotable(selected_profile, case)?)
    })?;
    let holdout_accounting_complete = holdout.iter().all(case_accounting_complete);
    Ok(PipelineReport {
        schema_version: 1,
        manifest_path: manifest_path.display().to_string(),
        manifest_sha256,
        audit_executable_sha256,
        timing_executable_sha256,
        selection_sha256,
        holdout_sha256,
        warmup_pairs_excluded: 1,
        measured_pairs_per_case: REQUIRED_MEASURED_RUNS_V1,
        process_executions_planned: control.planned,
        process_executions_started: control.executions_started(),
        selection_accounting_complete,
        holdout_accounting_complete: Some(holdout_accounting_complete),
        resource_peak_coverage_complete: resource_peak_coverage_complete
            && !holdout.is_empty()
            && holdout.iter().all(case_memory_coverage_complete),
        selection,
        selected_profile: Some(selected_profile),
        holdout_opened_after_selection: true,
        holdout,
        // Candidate traces do not establish full scheduler or proof coverage.
        disposition: if holdout_complete {
            PipelineDisposition::InstrumentationIncomplete
        } else {
            PipelineDisposition::Inconclusive
        },
    })
}

fn case_memory_coverage_complete(case: &CaseMeasurement) -> bool {
    std::iter::once(&case.warmup)
        .chain(&case.measured)
        .all(|pair| {
            pair.baseline.memory_evidence.lifetime_coverage_complete
                && pair.candidate.memory_evidence.lifetime_coverage_complete
        })
}

fn measure_case(
    executables: &Executables,
    control: &mut RunControl,
    candidate_profile: ExecutionProfile,
    case: &CorpusCaseV1,
) -> Result<CaseMeasurement, String> {
    let warmup = measure_pair(executables, control, candidate_profile, case, u64::MAX)?;
    let mut measured = Vec::with_capacity(REQUIRED_MEASURED_RUNS_V1);
    for pair_id in 0..REQUIRED_MEASURED_RUNS_V1 {
        measured.push(measure_pair(
            executables,
            control,
            candidate_profile,
            case,
            u64::try_from(pair_id).map_err(|_| "pair id overflow")?,
        )?);
    }
    let reuse = reuse_requirements(case)?;
    let pressure_assertion_passed = measured.iter().all(|pair| {
        pressure_assertion_satisfied(
            &case.family,
            pair.baseline.pressure_satisfied,
            pair.candidate.pressure_satisfied,
            pair.candidate.candidate_unavailable,
        )
    });
    Ok(CaseMeasurement {
        case_name: case.name.clone(),
        family: case.family.clone(),
        required_reuse_hits: reuse.required_hits,
        required_reuse_merges: reuse.required_merges,
        required_family_members: reuse.required_family_members,
        reuse_level: reuse.level,
        reuse_exponent: reuse.exponent,
        pressure_assertion_passed,
        warmup_excluded: true,
        warmup_pairs: 1,
        warmup,
        measured,
    })
}

fn measure_pair(
    executables: &Executables,
    control: &mut RunControl,
    candidate_profile: ExecutionProfile,
    case: &CorpusCaseV1,
    pair_id: u64,
) -> Result<MeasuredPair, String> {
    let baseline_first = pair_id.is_multiple_of(2);
    let (baseline, candidate) = if baseline_first {
        (
            measure_side(executables, control, ExecutionProfile::Interface8, case)?,
            measure_side(executables, control, candidate_profile, case)?,
        )
    } else {
        let candidate = measure_side(executables, control, candidate_profile, case)?;
        let baseline = measure_side(executables, control, ExecutionProfile::Interface8, case)?;
        (baseline, candidate)
    };
    if baseline.exact_digest != candidate.exact_digest {
        return Err(format!(
            "profile exact-state mismatch for case {:?} pair {pair_id}",
            case.name
        ));
    }
    Ok(MeasuredPair {
        pair_id,
        baseline_first,
        baseline,
        candidate,
    })
}

fn measure_side(
    executables: &Executables,
    control: &mut RunControl,
    profile: ExecutionProfile,
    case: &CorpusCaseV1,
) -> Result<SideMeasurement, String> {
    let audit = invoke(&executables.audit, control, profile, case)?;
    if audit.measurement.profile != profile
        || audit.measurement.fixture != case.name
        || audit.measurement.exact_digest.is_empty()
    {
        return Err(format!(
            "audit measurement did not match case {:?}",
            case.name
        ));
    }
    let work: WorkCostSnapshotV1 = serde_json::from_value(audit.measurement.work.clone())
        .map_err(|error| format!("invalid audited work snapshot: {error}"))?;
    let timing = invoke(&executables.timing, control, profile, case)?;
    if timing.measurement.profile != profile
        || timing.measurement.fixture != case.name
        || audit.measurement.exact_digest != timing.measurement.exact_digest
        || audit.measurement.generation != timing.measurement.generation
        || !same_semantic_path(&audit.measurement, &timing.measurement)
    {
        return Err(format!(
            "audit/timing semantic or candidate-path trace mismatch for {:?}",
            case.name
        ));
    }
    let trace = serde_json::to_value(audit.measurement.candidate_trace)
        .map_err(|error| format!("cannot serialize candidate trace: {error}"))?;
    let trace_exhausted = trace
        .get("exhausted")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let available =
        !audit.measurement.exact_digest.is_empty() && timing.measurement.elapsed_nanos != 0;
    let expected_limit = super::corpus_v1_hard_limit(case.allocation_hard_limit_bytes);
    if audit.tracked_memory_limit_bytes != expected_limit
        || timing.tracked_memory_limit_bytes != expected_limit
        || audit.observed_retained_high_water_bytes == 0
        || timing.observed_retained_high_water_bytes == 0
        || audit.observed_retained_high_water_bytes > expected_limit
        || timing.observed_retained_high_water_bytes > expected_limit
    {
        return Err(format!(
            "measurement memory evidence did not match case {:?}",
            case.name
        ));
    }
    let pressure_satisfied = case.family != "near-pressure"
        || (pressure_ratio_satisfied(audit.observed_retained_high_water_bytes, expected_limit)
            && pressure_ratio_satisfied(timing.observed_retained_high_water_bytes, expected_limit));
    Ok(SideMeasurement {
        audit_process_id: audit.process_id,
        audit_instance_nonce: audit.process_nonce,
        timing_process_id: timing.process_id,
        timing_instance_nonce: timing.process_nonce,
        zero_start_state: audit.zero_start_state && timing.zero_start_state,
        available,
        work_complete: work.is_complete(),
        trace_complete: !trace_exhausted,
        exact_digest: audit.measurement.exact_digest,
        candidate_trace: trace,
        work,
        time_nanos: timing.measurement.elapsed_nanos,
        allocated_bytes: audit
            .measurement
            .allocated_bytes
            .max(timing.measurement.allocated_bytes),
        tracked_memory_limit_bytes: expected_limit,
        observed_retained_high_water_bytes: audit
            .observed_retained_high_water_bytes
            .max(timing.observed_retained_high_water_bytes),
        pressure_satisfied,
        candidate_hits: audit.measurement.candidate_hits,
        candidate_merges: audit.measurement.candidate_merges,
        candidate_unavailable: audit.measurement.candidate_unavailable,
        proved_family_members: audit.measurement.proved_family_members,
        memory_evidence: audit.measurement.memory_evidence,
    })
}

fn pressure_ratio_satisfied(observed_retained: u128, limit: u128) -> bool {
    observed_retained
        .checked_mul(4)
        .zip(limit.checked_mul(3))
        .is_some_and(|(peak, limit)| peak >= limit)
}

fn pressure_assertion_satisfied(
    family: &str,
    baseline_pressure: bool,
    candidate_pressure: bool,
    candidate_unavailable: usize,
) -> bool {
    family != "near-pressure"
        || (baseline_pressure && candidate_pressure && candidate_unavailable == 0)
}

fn same_semantic_path(audit: &Measurement, timing: &Measurement) -> bool {
    audit.profile == timing.profile
        && audit.fixture == timing.fixture
        && audit.exact_digest == timing.exact_digest
        && audit.generation == timing.generation
        && audit.scheduler_tasks == timing.scheduler_tasks
        && audit.native_lanes == timing.native_lanes
        && audit.packed_native_lanes == timing.packed_native_lanes
        && audit.cutover_counters.path_receipt.tiles == timing.cutover_counters.path_receipt.tiles
        && audit.packed_scalar_lanes == timing.packed_scalar_lanes
        && audit.future_hits == timing.future_hits
        && audit.candidate_hits == timing.candidate_hits
        && audit.candidate_classes == timing.candidate_classes
        && audit.candidate_merges == timing.candidate_merges
        && audit.candidate_unavailable == timing.candidate_unavailable
        && audit.candidate_operations == timing.candidate_operations
        && audit.candidate_peak_bytes == timing.candidate_peak_bytes
        && audit.proved_family_members == timing.proved_family_members
        && audit.full_grid_materializations == timing.full_grid_materializations
        && audit.candidate_trace == timing.candidate_trace
        && audit.memory_evidence == timing.memory_evidence
}

fn invoke(
    executable: &Path,
    control: &mut RunControl,
    profile: ExecutionProfile,
    case: &CorpusCaseV1,
) -> Result<Invocation, String> {
    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create promotion process workspace: {error}"))?;
    let request_path = workspace.path.join("request.json");
    let report_path = workspace.path.join(REPORT_NAME);
    let request = MeasurementRequest {
        schema_version: 1,
        profile,
        case,
        warm_prefix: true,
    };
    let request_bytes = serde_json::to_vec(&request)
        .map_err(|error| format!("cannot serialize measurement request: {error}"))?;
    let request_sha256 = sha256(&request_bytes);
    fs::write(&request_path, request_bytes)
        .map_err(|error| format!("cannot write measurement request: {error}"))?;
    let mut command = Command::new(executable);
    command
        .arg("--request")
        .arg(&request_path)
        .arg("--report")
        .arg(&report_path);
    let timeout = control.reserve_timeout()?;
    let output = run_isolated_process(
        &mut command,
        &workspace.path,
        "future-promotion",
        timeout,
        4 * 1024 * 1024,
    )
    .map_err(|error| format!("measurement process failed: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "measurement executable failed for {:?}/{}: stdout={} stderr={}",
            profile,
            case.name,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let metadata = fs::symlink_metadata(&report_path)
        .map_err(|error| format!("measurement report missing: {error}"))?;
    let mut report_files = 0_usize;
    for entry in fs::read_dir(&workspace.path)
        .map_err(|error| format!("cannot inspect measurement workspace: {error}"))?
    {
        let entry = entry.map_err(|error| format!("cannot inspect measurement entry: {error}"))?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("promotion-measurement"))
        {
            report_files += 1;
        }
    }
    if report_files != 1 || !metadata.file_type().is_file() || metadata.len() > REPORT_LIMIT {
        return Err("measurement report is non-regular or oversized".into());
    }
    let envelope: MeasurementEnvelope = serde_json::from_slice(
        &fs::read(&report_path).map_err(|error| format!("cannot read measurement: {error}"))?,
    )
    .map_err(|error| format!("malformed measurement report: {error}"))?;
    if envelope.schema_version != 1
        || envelope.request_sha256 != request_sha256
        || !envelope.warm_prefix_complete
        || envelope.process_id == 0
        || envelope.process_nonce.is_empty()
    {
        return Err(
            "measurement report did not attest its request, process identity, and warm prefix"
                .into(),
        );
    }
    control.register_process(envelope.process_id, &envelope.process_nonce)?;
    workspace
        .finish()
        .map_err(|error| format!("cannot clean promotion process workspace: {error}"))?;
    Ok(Invocation {
        process_id: envelope.process_id,
        process_nonce: envelope.process_nonce,
        zero_start_state: envelope.zero_start_state,
        tracked_memory_limit_bytes: envelope.tracked_memory_limit_bytes,
        observed_retained_high_water_bytes: envelope.observed_retained_high_water_bytes,
        measurement: envelope.measurement,
    })
}

fn selection_score(
    profile: ExecutionProfile,
    cases: &[CaseMeasurement],
) -> Result<Option<SelectionScore>, String> {
    if cases.is_empty() {
        return Err("candidate selection had no cases".into());
    }
    let mut score = SelectionScore {
        baseline_work: 0,
        candidate_work: 0,
        baseline_time: 0,
        candidate_time: 0,
    };
    let mut reuse_families = BTreeSet::new();
    for case in cases {
        let Some(economics) = case_economics(profile, case)? else {
            return Ok(None);
        };
        score.baseline_work = score
            .baseline_work
            .checked_add(economics.baseline_work)
            .ok_or("baseline selection work overflow")?;
        score.candidate_work = score
            .candidate_work
            .checked_add(economics.candidate_work)
            .ok_or("candidate selection work overflow")?;
        score.baseline_time = score
            .baseline_time
            .checked_add(economics.baseline_time)
            .ok_or("baseline selection timing overflow")?;
        score.candidate_time = score
            .candidate_time
            .checked_add(economics.candidate_time)
            .ok_or("candidate selection timing overflow")?;
        if profile_serves_reuse_case(profile, case) {
            reuse_families.insert(case.family.as_str());
        }
    }
    Ok(
        (reuse_families == BTreeSet::from(["reuse-dense-interface", "reuse-live-residual"]))
            .then_some(score),
    )
}

#[derive(Clone, Copy)]
struct CaseEconomics {
    baseline_work: u128,
    candidate_work: u128,
    baseline_time: u128,
    candidate_time: u128,
}

fn case_economics(
    profile: ExecutionProfile,
    case: &CaseMeasurement,
) -> Result<Option<CaseEconomics>, String> {
    if case.measured.len() != REQUIRED_MEASURED_RUNS_V1 {
        return Err(format!(
            "case {:?} had an invalid run count",
            case.case_name
        ));
    }
    let mut economics = CaseEconomics {
        baseline_work: 0,
        candidate_work: 0,
        baseline_time: 0,
        candidate_time: 0,
    };
    let mut baseline_times = [0_u128; REQUIRED_MEASURED_RUNS_V1];
    let mut candidate_times = [0_u128; REQUIRED_MEASURED_RUNS_V1];
    for (index, pair) in case.measured.iter().enumerate() {
        if !side_is_promotable(&pair.baseline) || !side_is_promotable(&pair.candidate) {
            return Ok(None);
        }
        if !pressure_assertion_satisfied(
            &case.family,
            pair.baseline.pressure_satisfied,
            pair.candidate.pressure_satisfied,
            pair.candidate.candidate_unavailable,
        ) {
            return Ok(None);
        }
        if profile_serves_reuse_case(profile, case) && !reuse_side_is_served(case, &pair.candidate)
        {
            return Ok(None);
        }
        economics.baseline_work = economics
            .baseline_work
            .checked_add(
                pair.baseline
                    .work
                    .scalar_equivalent_total()
                    .map_err(|_| "baseline work overflow")?,
            )
            .ok_or("baseline case work overflow")?;
        economics.candidate_work = economics
            .candidate_work
            .checked_add(
                pair.candidate
                    .work
                    .scalar_equivalent_total()
                    .map_err(|_| "candidate work overflow")?,
            )
            .ok_or("candidate case work overflow")?;
        baseline_times[index] = pair.baseline.time_nanos;
        candidate_times[index] = pair.candidate.time_nanos;
    }
    baseline_times.sort_unstable();
    candidate_times.sort_unstable();
    economics.baseline_time = baseline_times[REQUIRED_MEASURED_RUNS_V1 / 2];
    economics.candidate_time = candidate_times[REQUIRED_MEASURED_RUNS_V1 / 2];

    let (candidate_factor, baseline_factor) = if is_reuse_family(&case.family) {
        (10_u128, 9_u128)
    } else {
        (20_u128, 21_u128)
    };
    let work_passes = paired_threshold(
        economics.candidate_work,
        candidate_factor,
        economics.baseline_work,
        baseline_factor,
    )?;
    let timing_passes = paired_threshold(
        economics.candidate_time,
        candidate_factor,
        economics.baseline_time,
        baseline_factor,
    )?;
    Ok((work_passes && timing_passes).then_some(economics))
}

fn paired_threshold(
    candidate: u128,
    candidate_factor: u128,
    baseline: u128,
    baseline_factor: u128,
) -> Result<bool, String> {
    let candidate = candidate
        .checked_mul(candidate_factor)
        .ok_or("paired candidate threshold overflow")?;
    let baseline = baseline
        .checked_mul(baseline_factor)
        .ok_or("paired baseline threshold overflow")?;
    Ok(candidate <= baseline)
}

fn side_is_promotable(side: &SideMeasurement) -> bool {
    side.available && side.work_complete && side.trace_complete && side.zero_start_state
}

fn case_accounting_complete(case: &CaseMeasurement) -> bool {
    case.measured
        .iter()
        .all(|pair| pair.baseline.work_complete && pair.candidate.work_complete)
}

fn is_reuse_family(family: &str) -> bool {
    matches!(family, "reuse-dense-interface" | "reuse-live-residual")
}

struct ReuseRequirements {
    required_hits: usize,
    required_merges: usize,
    required_family_members: usize,
    level: Option<u32>,
    exponent: Option<u32>,
}

fn reuse_requirements(case: &CorpusCaseV1) -> Result<ReuseRequirements, String> {
    if !is_reuse_family(&case.family) {
        return Ok(ReuseRequirements {
            required_hits: 0,
            required_merges: 0,
            required_family_members: 0,
            level: None,
            exponent: None,
        });
    }
    let super::evidence::WorkloadV1::TileFamily {
        base,
        variable_bits,
        max_members,
        level,
        exponent,
        ..
    } = &case.workload
    else {
        return Err(format!(
            "reuse case {:?} must use a tile-family workload",
            case.name
        ));
    };
    let canonical_members =
        super::validator::tile_family_d4_orbits(*base, *variable_bits, *max_members);
    let required_hits = canonical_members.saturating_sub(2).max(1);
    let required_merges = canonical_members.saturating_sub(2).max(1);
    Ok(ReuseRequirements {
        required_hits,
        required_merges,
        required_family_members: usize::try_from(*max_members)
            .map_err(|_| "tile-family member count does not fit usize")?,
        level: Some(*level),
        exponent: Some(*exponent),
    })
}

fn reuse_side_is_served(case: &CaseMeasurement, side: &SideMeasurement) -> bool {
    side.proved_family_members == case.required_family_members
        && reuse_counts_are_served(
            case.required_reuse_hits,
            side.candidate_hits,
            case.required_reuse_merges,
            side.candidate_merges,
        )
}

fn reuse_counts_are_served(
    required_hits: usize,
    hits: usize,
    required_merges: usize,
    merges: usize,
) -> bool {
    hits >= required_hits && merges >= required_merges
}

fn profile_serves_reuse_case(profile: ExecutionProfile, case: &CaseMeasurement) -> bool {
    profile_geometry(profile) == case.reuse_level.zip(case.reuse_exponent)
}

fn case_is_promotable(profile: ExecutionProfile, case: &CaseMeasurement) -> Result<bool, String> {
    Ok(case_economics(profile, case)?.is_some())
}

fn workspace_root() -> PathBuf {
    measurement_output::root().join("promotion-work")
}

#[test]
fn one_merge_does_not_qualify_an_incremental_family() {
    assert!(!reuse_counts_are_served(126, 1, 126, 1));
    assert!(!reuse_counts_are_served(126, 126, 126, 1));
    assert!(reuse_counts_are_served(126, 126, 126, 126));
}

#[test]
fn promotion_pipeline_controller() -> Result<(), String> {
    if std::env::var(ENABLE_ENV).as_deref() != Ok("1") {
        return Ok(());
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let manifest_path = root.join("benchmarks/policies/future_promotion_v1.json");
    let executables = Executables {
        audit: required_executable(AUDIT_EXE_ENV)?,
        timing: required_executable(TIMING_EXE_ENV)?,
    };
    let report = run_pipeline(&manifest_path, &executables)?;
    let output = measurement_output::report_path(OUTPUT_ENV, "promotion-report.json");
    let bytes = serde_json::to_vec_pretty(&report)
        .map_err(|error| format!("cannot serialize promotion report: {error}"))?;
    measurement_output::write_report(&output, &bytes)?;
    println!("promotion report: {}", output.display());
    Ok(())
}
