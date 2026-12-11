use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

const PROCESS_TIMEOUT: Duration = Duration::from_secs(180);
const CONTROLLER_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const MAX_PROCESS_EXECUTIONS: usize = 2_048;

pub(super) fn select_profile(
    selection: &[super::CandidateSelection],
    accounting_complete: bool,
    resource_peak_complete: bool,
) -> Option<super::ExecutionProfile> {
    if !accounting_complete || !resource_peak_complete {
        return None;
    }
    selection
        .iter()
        .filter_map(|candidate| {
            Some((
                (
                    candidate.candidate_scalar_work?,
                    candidate.candidate_timing_nanos?,
                ),
                candidate.profile,
            ))
        })
        .min_by_key(|entry| entry.0)
        .map(|entry| entry.1)
}

#[derive(Default)]
struct ProcessInventory {
    nonces: BTreeSet<String>,
    by_pid: BTreeMap<u32, BTreeSet<String>>,
}

pub(super) struct RunControl {
    processes: ProcessInventory,
    started: Instant,
    pub(super) planned: usize,
    remaining: usize,
}

impl RunControl {
    pub(super) fn new(planned: usize) -> Result<Self, String> {
        if planned == 0 || planned > MAX_PROCESS_EXECUTIONS {
            return Err(format!(
                "promotion inventory requires {planned} processes; maximum is {MAX_PROCESS_EXECUTIONS}"
            ));
        }
        Ok(Self {
            processes: ProcessInventory::default(),
            started: Instant::now(),
            planned,
            remaining: planned,
        })
    }

    pub(super) fn reserve_timeout(&mut self) -> Result<Duration, String> {
        if self.remaining == 0 {
            return Err("promotion process inventory exhausted".into());
        }
        let remaining_time = CONTROLLER_TIMEOUT
            .checked_sub(self.started.elapsed())
            .ok_or("promotion controller exceeded its 30 minute deadline")?;
        if remaining_time.is_zero() {
            return Err("promotion controller exceeded its 30 minute deadline".into());
        }
        self.remaining -= 1;
        Ok(PROCESS_TIMEOUT.min(remaining_time))
    }

    pub(super) fn register_process(&mut self, process_id: u32, nonce: &str) -> Result<(), String> {
        self.processes.register(process_id, nonce)
    }

    pub(super) fn executions_started(&self) -> usize {
        self.planned - self.remaining
    }
}

impl ProcessInventory {
    fn register(&mut self, process_id: u32, nonce: &str) -> Result<(), String> {
        if process_id == 0 || nonce.is_empty() {
            return Err("measurement process identity is empty".into());
        }
        if !self.nonces.insert(nonce.to_owned()) {
            return Err("measurement process nonce was reused".into());
        }
        let pid_nonces = self.by_pid.entry(process_id).or_default();
        if !pid_nonces.insert(nonce.to_owned()) {
            return Err("reused process id did not carry a distinct nonce".into());
        }
        Ok(())
    }
}

#[test]
fn process_inventory_accepts_pid_reuse_only_with_distinct_nonces() {
    let mut inventory = ProcessInventory::default();
    assert!(inventory.register(7, "first").is_ok());
    assert!(inventory.register(7, "second").is_ok());
    assert!(inventory.register(8, "first").is_err());
    assert!(inventory.register(0, "third").is_err());
    assert!(inventory.register(9, "").is_err());
}

#[test]
fn incomplete_selection_evidence_cannot_open_holdout() {
    use super::{CandidateSelection, ExecutionProfile};

    let selections = [CandidateSelection {
        profile: ExecutionProfile::Candidate,
        cases: Vec::new(),
        baseline_scalar_work: Some(100),
        candidate_scalar_work: Some(1),
        baseline_timing_nanos: Some(100),
        candidate_timing_nanos: Some(1),
    }];
    for (work, peak) in [(false, false), (true, false), (false, true)] {
        assert_eq!(select_profile(&selections, work, peak), None);
    }
    assert_eq!(
        select_profile(&selections, true, true),
        Some(ExecutionProfile::Candidate),
    );
    assert_eq!(select_profile(&[], true, true), None);
}
