//! Optional per-segment attribution. No user data or filesystem paths are logged.
use super::HashLifeSession;
use std::sync::OnceLock;
use std::time::Instant;

static ENABLED: OnceLock<bool> = OnceLock::new();
static RECEIPT: OnceLock<bool> = OnceLock::new();

pub(super) struct Progress {
    previous: Option<Instant>,
    events: u64,
    target: u64,
    legacy: bool,
    receipt: bool,
}

impl Progress {
    pub(super) fn new(target: u64) -> Self {
        let enabled = *ENABLED.get_or_init(|| {
            std::env::var_os("ASL_TRACE_HASHLIFE_MEMORY").as_deref()
                == Some(std::ffi::OsStr::new("1"))
        });
        let receipt = *RECEIPT.get_or_init(|| {
            std::env::var_os("ASL_TRACE_HASHLIFE_RECEIPT").as_deref()
                == Some(std::ffi::OsStr::new("1"))
        });
        Self {
            previous: (enabled || receipt).then(Instant::now),
            events: 0,
            target,
            legacy: enabled,
            receipt,
        }
    }

    pub(super) fn report(&mut self, session: &HashLifeSession, phase: &str, start: u64, exp: u32) {
        let Some(previous) = self.previous else {
            return;
        };
        self.events = self.events.saturating_add(1);
        if !should_report(self.events, phase, session.current_generation, self.target) {
            return;
        }
        let now = Instant::now();
        self.previous = Some(now);
        let e = &session.engine;
        if self.receipt && matches!(phase, "denied" | "reclaimed" | "committed") {
            // All strings are fixed choices and all other fields are integers;
            // formatting does not construct an owned JSON buffer.
            eprintln!(
                concat!(
                    "hashlife_receipt ",
                    "{{\"version\":1,\"kind\":\"segment\",\"phase\":\"{}\",",
                    "\"start\":{},\"generation\":{},\"nodes\":{},\"gc_runs_total\":{},",
                    "\"compacted\":{}}}"
                ),
                phase,
                start,
                session.current_generation,
                e.node_count(),
                e.stats.gc.gc_runs,
                e.stats.gc.gc_reason == "compacted"
            );
        }
        if !self.legacy {
            return;
        }
        // Only a compiler-provided source basename and line are emitted; paths
        // and user input are never included in the diagnostic.
        let denial_site = e
            .allocation_lifetime
            .last_denial
            .map(|(file, line, ..)| (source_basename(file), line));
        let releasable_canonical = e.canonical_caches.releasable_mapping_bytes();
        let denial = e
            .allocation_lifetime
            .last_denial
            .map(|(_, _, request, retained, transient)| (request, retained, transient));
        eprintln!(
            "hashlife_segment phase={phase} start={start} generation={} exponent={exp} elapsed_ns={} owned={} nodes={} shape_rows={} shape_storage={} arena={} node_index={} shape_index={} canonical={} transform={} result={} active={} gc_runs_total={} gc_reason={} retries_total={} jump_hits_total={} jump_misses_total={} orientation_requests_total={} releasable_canonical={releasable_canonical} denial_site={denial_site:?} last_denial={denial:?}",
            session.current_generation,
            now.duration_since(previous).as_nanos(),
            session.allocated_bytes(),
            e.node_count(),
            e.canonical_caches.shapes.len(),
            e.canonical_shape_rows_allocated_bytes(),
            e.node_columns.allocated_bytes(),
            e.intern.allocated_bytes(),
            e.canonical_caches.shape_intern.allocated_bytes(),
            e.canonical_caches.allocated_bytes(),
            e.transform_state.allocated_bytes(),
            e.result_caches.allocated_bytes(),
            e.active_jump_results.allocated_bytes(),
            e.stats.gc.gc_runs,
            e.stats.gc.gc_reason,
            e.allocation_lifetime.pressure_retries,
            e.stats.result_cache.jump_result_cache_hits,
            e.stats.result_cache.jump_result_cache_misses,
            e.stats.transform.orientation_requests,
        );
    }
}

fn source_basename(file: &str) -> &str {
    file.rsplit(['/', '\\']).next().unwrap_or("unknown")
}

fn should_report(events: u64, phase: &str, generation: u64, target: u64) -> bool {
    events <= 64 || events.is_power_of_two() || phase != "committed" || generation == target
}

#[cfg(test)]
mod tests {
    use super::{should_report, source_basename};

    #[test]
    fn source_site_omits_directory_on_supported_hosts() {
        assert_eq!(source_basename("src/hashlife/memory.rs"), "memory.rs");
        assert_eq!(source_basename(r"C:\workspace\memory.rs"), "memory.rs");
    }

    #[test]
    fn long_run_trace_is_bounded_and_reports_retry_and_final_events() {
        assert!(should_report(64, "committed", 128, 1024));
        assert!(!should_report(65, "committed", 129, 1024));
        assert!(should_report(128, "committed", 256, 1024));
        assert!(should_report(131, "denied", 300, 1024));
        assert!(should_report(133, "committed", 1024, 1024));
    }
}
