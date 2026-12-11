//! Fresh-process measurements for experimental Future execution profiles.

use super::measurement_output;
use super::runtime::{self, ExecutionProfile, Measurement};
use crate::test_support::compiled_c::{IsolatedProcessWorkspace, run_isolated_process};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const CHILD_REQUEST_ENV: &str = "ASIMPLELIFE_FUTURE_PROFILE_CHILD";
const BENCHMARK_ENV: &str = "ASIMPLELIFE_FUTURE_ISOLATED_BENCH";
const OUTPUT_ENV: &str = "ASIMPLELIFE_FUTURE_ISOLATED_OUTPUT";
const CORPUS_ENV: &str = "ASIMPLELIFE_FUTURE_ISOLATED_CORPUS";
const REPORT_FILE_NAME: &str = "measurement-report.json";
const REPORT_FILE_PREFIX: &str = "measurement-report";
const REPORT_BYTE_LIMIT: u64 = 1024 * 1024;
const PROCESS_TIMEOUT: Duration = Duration::from_secs(60);
const PROCESS_OUTPUT_LIMIT: usize = 4 * 1024 * 1024;
const SMOKE_FIXTURES: &[&str] = &["block", "interface-pair", "dense-border-pair"];

#[derive(Serialize, Deserialize)]
struct ChildRequest {
    profile: ExecutionProfile,
    fixture: String,
    report_path: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct ChildReport {
    fixture: String,
    measurement: Measurement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum InstrumentationStatus {
    SnapshotComplete,
    InstrumentationIncomplete,
}

#[derive(Serialize)]
pub(crate) struct ProfileMeasurement {
    pub(crate) profile: ExecutionProfile,
    pub(crate) fixture: String,
    pub(crate) measurement: Measurement,
}

#[derive(Serialize)]
pub(crate) struct IsolatedProfileReport {
    pub(crate) instrumentation: InstrumentationStatus,
    pub(crate) promotion_claimed: bool,
    pub(crate) measurements: Vec<ProfileMeasurement>,
}

pub(crate) fn measure_profiles_isolated(
    fixtures: &[&str],
) -> Result<IsolatedProfileReport, String> {
    validate_fixtures(fixtures)?;
    let mut measurements = Vec::with_capacity(fixtures.len() * 3);
    for fixture in fixtures {
        let mut expected_digest = None;
        for profile in [
            ExecutionProfile::StructuralOnly,
            ExecutionProfile::Interface8,
            ExecutionProfile::Candidate,
        ] {
            let measurement = run_child(&profile, fixture)?;
            require_candidate_activity(&profile, fixture, &measurement)?;
            let digest = exact_state_digest(&measurement)?;
            if let Some(expected) = &expected_digest {
                if expected != &digest {
                    return Err(format!(
                        "exact-state digest mismatch for fixture {fixture:?} under profile {}",
                        profile_name(&profile)
                    ));
                }
            } else {
                expected_digest = Some(digest);
            }
            measurements.push(ProfileMeasurement {
                profile,
                fixture: (*fixture).to_owned(),
                measurement,
            });
        }
    }
    let instrumentation = if measurements
        .iter()
        .all(|item| snapshot_complete(&item.measurement))
    {
        InstrumentationStatus::SnapshotComplete
    } else {
        InstrumentationStatus::InstrumentationIncomplete
    };
    Ok(IsolatedProfileReport {
        instrumentation,
        promotion_claimed: false,
        measurements,
    })
}

fn run_child(profile: &ExecutionProfile, fixture: &str) -> Result<Measurement, String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("cannot locate current test executable: {error}"))?;
    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create isolated process workspace: {error}"))?;
    let report_path = workspace.path.join(REPORT_FILE_NAME);
    let request = serde_json::to_string(&serde_json::json!({
        "profile": profile,
        "fixture": fixture,
        "report_path": &report_path,
    }))
    .map_err(|error| format!("cannot serialize child request: {error}"))?;
    let mut command = Command::new(executable);
    command
        .args([
            "--exact",
            "hashlife::future::runner::isolated_profile_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_REQUEST_ENV, request);
    let output = run_isolated_process(
        &mut command,
        &workspace.path,
        "future-profile",
        PROCESS_TIMEOUT,
        PROCESS_OUTPUT_LIMIT,
    )
    .map_err(|error| format!("isolated profile process failed: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "isolated profile child failed profile={} fixture={fixture:?}: stdout={} stderr={}",
            profile_name(profile),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let measurement = read_child_report(&workspace.path, &report_path, profile, fixture)?;
    workspace
        .check_size()
        .map_err(|error| format!("isolated profile workspace invalid: {error}"))?;
    workspace
        .finish()
        .map_err(|error| format!("isolated profile workspace cleanup failed: {error}"))?;
    Ok(measurement)
}

fn read_child_report(
    workspace: &Path,
    report_path: &Path,
    expected_profile: &ExecutionProfile,
    expected_fixture: &str,
) -> Result<Measurement, String> {
    let mut reports = Vec::new();
    for entry in fs::read_dir(workspace)
        .map_err(|error| format!("cannot inspect child report workspace: {error}"))?
    {
        let entry = entry.map_err(|error| format!("cannot inspect child report entry: {error}"))?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(REPORT_FILE_PREFIX))
        {
            reports.push(entry.path());
        }
    }
    if reports.len() != 1 || reports[0] != report_path {
        return Err(format!(
            "expected exactly one finalized child measurement report, found {}",
            reports.len()
        ));
    }
    let metadata = fs::symlink_metadata(report_path)
        .map_err(|error| format!("cannot inspect child measurement report: {error}"))?;
    if !metadata.file_type().is_file() {
        return Err("child measurement report is not a regular non-symlink file".into());
    }
    if metadata.len() > REPORT_BYTE_LIMIT {
        return Err(format!(
            "child measurement report exceeds {REPORT_BYTE_LIMIT} bytes"
        ));
    }
    let bytes = fs::read(report_path)
        .map_err(|error| format!("cannot read child measurement report: {error}"))?;
    let report: ChildReport = serde_json::from_slice(&bytes)
        .map_err(|error| format!("malformed child measurement report: {error}"))?;
    if &report.measurement.profile != expected_profile
        || report.fixture != expected_fixture
        || report.measurement.fixture != expected_fixture
    {
        return Err("child measurement report did not match its request".into());
    }
    Ok(report.measurement)
}

fn write_child_report(path: &Path, report: &ChildReport) -> Result<(), String> {
    if path.file_name().and_then(|name| name.to_str()) != Some(REPORT_FILE_NAME) {
        return Err("isolated child report path has an invalid file name".into());
    }
    let temporary = path.with_file_name(format!("{REPORT_FILE_PREFIX}-{}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("cannot create child measurement report: {error}"))?;
    serde_json::to_writer(&mut file, report)
        .map_err(|error| format!("cannot serialize child measurement report: {error}"))?;
    file.flush()
        .map_err(|error| format!("cannot flush child measurement report: {error}"))?;
    file.sync_all()
        .map_err(|error| format!("cannot sync child measurement report: {error}"))?;
    drop(file);
    if path.exists() {
        return Err("child measurement report already exists".into());
    }
    fs::rename(&temporary, path)
        .map_err(|error| format!("cannot finalize child measurement report: {error}"))
}

fn profile_name(profile: &ExecutionProfile) -> String {
    serde_json::to_value(profile)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "<invalid-profile>".into())
}

fn exact_state_digest(measurement: &Measurement) -> Result<String, String> {
    if measurement.exact_digest.is_empty() {
        return Err("measurement contained an empty exact_digest".into());
    }
    Ok(measurement.exact_digest.clone())
}

fn require_candidate_activity(
    profile: &ExecutionProfile,
    fixture: &str,
    measurement: &Measurement,
) -> Result<(), String> {
    if fixture == "dense-border-pair"
        && *profile == ExecutionProfile::Candidate
        && measurement.candidate_hits == 0
    {
        return Err("dense-border-pair did not exercise a candidate hit".into());
    }
    Ok(())
}

fn snapshot_complete(measurement: &Measurement) -> bool {
    serde_json::to_value(measurement)
        .ok()
        .and_then(|value| {
            value
                .get("snapshot_complete")
                .or_else(|| value.get("stats")?.get("snapshot_complete"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false)
}

fn validate_fixtures(fixtures: &[&str]) -> Result<(), String> {
    if fixtures.is_empty() {
        return Err("isolated measurement requires at least one fixture".into());
    }
    for fixture in fixtures {
        if !runtime::FIXTURES.contains(fixture) {
            return Err(format!("unknown isolated measurement fixture {fixture:?}"));
        }
    }
    Ok(())
}

fn requested_fixtures() -> Result<Vec<String>, String> {
    if std::env::var_os(BENCHMARK_ENV).is_none() {
        return Ok(SMOKE_FIXTURES
            .iter()
            .map(|fixture| (*fixture).into())
            .collect());
    }
    let Some(value) = std::env::var_os(CORPUS_ENV) else {
        return Ok(runtime::FIXTURES
            .iter()
            .map(|fixture| (*fixture).into())
            .collect());
    };
    let value = value
        .into_string()
        .map_err(|_| format!("{CORPUS_ENV} must be UTF-8"))?;
    let fixtures: Vec<_> = value
        .split(',')
        .map(str::trim)
        .filter(|fixture| !fixture.is_empty())
        .map(str::to_owned)
        .collect();
    let borrowed: Vec<_> = fixtures.iter().map(String::as_str).collect();
    validate_fixtures(&borrowed)?;
    Ok(fixtures)
}

fn workspace_root() -> PathBuf {
    measurement_output::root().join("profile-work")
}

#[test]
fn isolated_profile_child() -> Result<(), String> {
    let Some(request) = std::env::var_os(CHILD_REQUEST_ENV) else {
        let profile = ExecutionProfile::Candidate;
        let fixture = "dense-border-pair";
        let measurement = runtime::measure(profile, fixture)?;
        require_candidate_activity(&profile, fixture, &measurement)?;
        return Ok(());
    };
    let request = request
        .into_string()
        .map_err(|_| format!("{CHILD_REQUEST_ENV} must be UTF-8"))?;
    let request: ChildRequest = serde_json::from_str(&request)
        .map_err(|error| format!("invalid isolated child request: {error}"))?;
    validate_fixtures(&[request.fixture.as_str()])?;
    let report = ChildReport {
        measurement: runtime::measure(request.profile, &request.fixture)?,
        fixture: request.fixture,
    };
    write_child_report(&request.report_path, &report)
}

#[test]
fn isolated_profiles_smoke_controller() -> Result<(), String> {
    let fixtures = requested_fixtures()?;
    let borrowed: Vec<_> = fixtures.iter().map(String::as_str).collect();
    let report = measure_profiles_isolated(&borrowed)?;
    if std::env::var_os(BENCHMARK_ENV).is_some() {
        let output = measurement_output::report_path(OUTPUT_ENV, "profile-report.json");
        let bytes = serde_json::to_vec_pretty(&report)
            .map_err(|error| format!("cannot serialize benchmark report: {error}"))?;
        measurement_output::write_report(&output, &bytes)?;
        println!("profile report: {}", output.display());
    }
    Ok(())
}

#[test]
fn rejects_zero_and_unknown_fixture_sets() {
    assert!(validate_fixtures(&[]).is_err());
    assert!(validate_fixtures(&["not-a-fixture"]).is_err());
}

#[test]
fn rejects_missing_duplicate_and_malformed_child_reports() -> Result<(), String> {
    let profile = ExecutionProfile::Candidate;
    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create report parser workspace: {error}"))?;
    let report_path = workspace.path.join(REPORT_FILE_NAME);
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    fs::write(&report_path, b"not-json")
        .map_err(|error| format!("cannot write malformed report fixture: {error}"))?;
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    fs::write(
        workspace.path.join("measurement-report-copy.json"),
        b"not-json",
    )
    .map_err(|error| format!("cannot write duplicate report fixture: {error}"))?;
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    workspace
        .finish()
        .map_err(|error| format!("cannot clean report parser workspace: {error}"))
}

#[test]
fn rejects_nonregular_oversized_and_mismatched_child_reports() -> Result<(), String> {
    let profile = ExecutionProfile::StructuralOnly;

    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create nonregular report workspace: {error}"))?;
    let report_path = workspace.path.join(REPORT_FILE_NAME);
    fs::create_dir(&report_path)
        .map_err(|error| format!("cannot create nonregular report fixture: {error}"))?;
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    workspace
        .finish()
        .map_err(|error| format!("cannot clean nonregular report workspace: {error}"))?;

    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create oversized report workspace: {error}"))?;
    let report_path = workspace.path.join(REPORT_FILE_NAME);
    let oversized = usize::try_from(REPORT_BYTE_LIMIT)
        .map_err(|_| "report byte limit does not fit usize")?
        .checked_add(1)
        .ok_or("oversized report fixture length overflow")?;
    fs::write(&report_path, vec![b'x'; oversized])
        .map_err(|error| format!("cannot write oversized report fixture: {error}"))?;
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    workspace
        .finish()
        .map_err(|error| format!("cannot clean oversized report workspace: {error}"))?;

    let workspace = IsolatedProcessWorkspace::create(&workspace_root())
        .map_err(|error| format!("cannot create mismatched report workspace: {error}"))?;
    let report_path = workspace.path.join(REPORT_FILE_NAME);
    let mut measurement = runtime::measure(profile, "block")?;
    measurement.fixture = "glider".into();
    write_child_report(
        &report_path,
        &ChildReport {
            fixture: "block".into(),
            measurement,
        },
    )?;
    assert!(read_child_report(&workspace.path, &report_path, &profile, "block").is_err());
    workspace
        .finish()
        .map_err(|error| format!("cannot clean mismatched report workspace: {error}"))
}
