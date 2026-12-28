use super::{Duration, Serialize};
use crate::RequiredExt;
use std::collections::BTreeMap;
use std::io::Write;

const STATS_FILE: &str = "ASIMPLELIFE_C_TEST_STATS_FILE";
const MAX_EVENT_BYTES: usize = 64 * 1024;

fn emit(prefix: &str, json: &str, fallback: &str) {
    let Some(path) = std::env::var_os(STATS_FILE) else {
        eprintln!("{prefix} {fallback}");
        return;
    };
    let path = std::path::Path::new(&path);
    let line = format!("{prefix} {json}\n");
    let write = || -> std::io::Result<()> {
        if !path.is_absolute() || line.len() > MAX_EVENT_BYTES {
            return Err(std::io::Error::other("invalid C test statistics event"));
        }
        let metadata = std::fs::symlink_metadata(path)?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(std::io::Error::other("unsafe C test statistics file"));
        }
        let mut file = std::fs::OpenOptions::new().append(true).open(path)?;
        file.write_all(line.as_bytes())
    };
    write().or_invariant("cannot append C test statistics");
}

pub(super) fn cache_bypass(message: &str) {
    if std::env::var_os("ASIMPLELIFE_C_TEST_STATS").is_some() {
        let json = serde_json::to_string(message).or_invariant("serialize cache bypass");
        emit("C_TEST_CACHE_BYPASS", &json, message);
    }
}

#[derive(Default, Serialize)]
pub struct Request {
    pub(super) outcome: Option<&'static str>,
    pub(super) compiler_invocations: u64,
    compiler_outcome: Option<&'static str>,
    pub(super) execution_attempts: u64,
    milliseconds: BTreeMap<&'static str, u128>,
    pub(super) notes: Vec<String>,
}
impl Request {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn time(&mut self, phase: &'static str, elapsed: Duration) {
        self.milliseconds.insert(phase, elapsed.as_millis());
    }
    pub fn outcome(&mut self, outcome: &'static str) {
        self.outcome = Some(outcome);
    }
    pub fn compiler_started(&mut self) {
        self.compiler_invocations += 1;
    }
    pub fn compiler_finished(&mut self, outcome: &'static str) {
        self.compiler_outcome = Some(outcome);
    }
    pub fn execution_started(&mut self) {
        self.execution_attempts += 1;
    }
    pub fn failed(&mut self) {
        if self.outcome.is_none() {
            self.outcome = Some("request_failure");
        }
    }
    pub fn note(&mut self, message: &str) {
        self.notes.push(message.to_string());
    }
}
impl Drop for Request {
    fn drop(&mut self) {
        if std::env::var_os("ASIMPLELIFE_C_TEST_STATS").is_some()
            && let Ok(json) = serde_json::to_string(self)
        {
            emit("C_TEST_WORK", &json, &json);
        }
    }
}
