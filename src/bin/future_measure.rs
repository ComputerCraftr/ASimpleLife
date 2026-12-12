//! One workload per process. The controller owns process isolation and pairing.
#[cfg(not(feature = "future-memory-audit"))]
use a_simple_life::hashlife::measure_request_json;
#[cfg(feature = "future-memory-audit")]
use a_simple_life::hashlife::measure_request_json_with_allocation_bound;
use a_simple_life::hashlife::{ExecutionProfile, measure_future_workload};
use std::io::{Read, Write};

#[cfg(feature = "future-memory-audit")]
#[path = "future_measure/allocation_audit.rs"]
mod allocation_audit;

#[cfg(all(feature = "future-memory-audit", feature = "resumable-gc"))]
#[path = "future_measure/gc_pressure.rs"]
mod gc_pressure;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let first = args
        .next()
        .ok_or("expected execution profile or --request")?;
    #[cfg(all(feature = "future-memory-audit", feature = "resumable-gc"))]
    if first == "--gc-pressure-audit" {
        return gc_pressure::run(args.collect());
    }
    if first == "--request" {
        let request = args.next().ok_or("expected request file")?;
        if args.next().as_deref() != Some("--report") {
            return Err("expected --report".into());
        }
        let report = std::path::PathBuf::from(args.next().ok_or("expected report file")?);
        if args.next().is_some() {
            return Err("unexpected request arguments".into());
        }
        let metadata = std::fs::symlink_metadata(&request)?;
        if !metadata.file_type().is_file() || metadata.len() > 64 * 1024 {
            return Err("request must be a bounded regular file".into());
        }
        let mut input = String::new();
        std::fs::File::open(request)?
            .take(64 * 1024 + 1)
            .read_to_string(&mut input)?;
        #[cfg(not(feature = "future-memory-audit"))]
        let output = measure_request_json(&input)?;
        #[cfg(feature = "future-memory-audit")]
        let output =
            measure_request_json_with_allocation_bound(&input, allocation_audit::checkpoint)?;
        let partial = report.with_extension("partial");
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&partial)?;
        file.write_all(output.as_bytes())?;
        file.sync_all()?;
        drop(file);
        // Linking a complete private file publishes atomically without replacing
        // an existing report, including on a colliding writer.
        std::fs::hard_link(&partial, &report)?;
        std::fs::remove_file(partial)?;
        return Ok(());
    }
    let profile = ExecutionProfile::from_name(&first)?;
    let fixture = args.next().ok_or("expected exactly one workload name")?;
    if args.next().is_some() {
        return Err("unexpected workload arguments".into());
    }
    let report = measure_future_workload(profile, &fixture)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
