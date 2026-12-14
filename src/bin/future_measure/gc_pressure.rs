//! Run in a fresh process. No formatting, fixture I/O or oracle work inside the window.
use super::allocation_audit::{attempts, checkpoint};
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::generators::random_soup;
use a_simple_life::hashlife::{
    AllocationAuditCheckpoint, GridExtractionPolicy, HashLifeAdvanceError, HashLifeAdvancePoll,
    HashLifeLimits, HashLifeSession,
};
use std::{
    fs::File,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
const CAP: u128 = 32 * 1024 * 1024;

const INLINE: u128 = size_of::<a_simple_life::hashlife::HashLifeOwnedAdvance>() as u128;

const LEGACY_SIDE: i64 = 1600;
const LEGACY_SEED: u64 = 0x5d91_c324_73a1_026b;
const WIDE_SIDE: i64 = 1728;
const WIDE_SEED: u64 = 0xc487_03ab_952e_61fd;

fn apply_edits(grid: &mut BitGrid, side: i64) {
    assert!(side > 0);
    let side = side.cast_unsigned();
    for i in 0_u64..4096 {
        let x = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % side).cast_signed();
        let y = ((i.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 17) % side).cast_signed();
        grid.set(x, y, !grid.get(x, y));
    }
}

fn expected(mut ticks: u64, side: i64, seed: u64) -> BitGrid {
    let mut grid = random_soup(side, side, 37, seed);
    apply_edits(&mut grid, side);
    let mut radius = 0;
    while ticks > 0 {
        radius += 1;
        let mut next = BitGrid::empty();
        for y in -radius..side + radius {
            for x in -radius..side + radius {
                let mut count = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        count += u8::from((dx != 0 || dy != 0) && grid.get(x + dx, y + dy));
                    }
                }
                if count == 3 || (count == 2 && grid.get(x, y)) {
                    next.set(x, y, true);
                }
            }
        }
        grid = next;
        ticks -= 1;
    }
    grid
}

fn read(session: &mut HashLifeSession) -> Result<BitGrid, String> {
    session
        .extract_grid(GridExtractionPolicy::FullGridIfUnder {
            max_population: 2_000_000,
            max_chunks: 100_000,
            max_bounds_span: 4096,
        })
        .map_err(|e| format!("read: {e:?}"))
}

#[derive(Debug)]
struct Window {
    result: HashLifeAdvancePoll,
    calls: [usize; 3],
    by_phase: [[usize; 3]; 6],
    polls: usize,
    advance_polls: usize,
    worst_ns: u128,
    p99_upper_ns: u128,
    elapsed_ns: u128,
    reserved_stream: bool,
}

fn advance(
    session: HashLifeSession,
    pause: &Arc<AtomicBool>,
    stop: &Arc<AtomicBool>,
    mode: &str,
    ticks: u64,
) -> (HashLifeSession, Window) {
    let before = attempts();
    let start = Instant::now();
    let mut op =
        session.into_polled_advance_interruptible(ticks, Arc::clone(pause), Arc::clone(stop));
    let reserved_stream = op.audit_reserved_stream();
    let mut by_phase = [[0_usize; 3]; 6];
    let mut polls = 0;
    let mut advance_polls = 0;
    let mut worst_ns = 0;
    // Fixed storage keeps the allocation audit armed across all polls. Each
    // bin records an inclusive power-of-two upper bound.
    let mut poll_histogram = [0_usize; 128];
    let result = loop {
        let phase = op.audit_phase();
        let previous = attempts();
        let at = Instant::now();
        let r = op.poll();
        let poll_ns = at.elapsed().as_nanos();
        worst_ns = worst_ns.max(poll_ns);
        let bucket = (u128::BITS - poll_ns.leading_zeros()).min(127) as usize;
        poll_histogram[bucket] += 1;
        for (i, call) in attempts().into_iter().enumerate() {
            by_phase[phase][i] += call.wrapping_sub(previous[i]);
        }
        polls += 1;
        advance_polls += usize::from(phase == 4);
        if (matches!(mode, "cancel" | "interrupt") && polls == 3)
            || (matches!(mode, "rollback" | "recover") && advance_polls == 16)
            || (mode == "late-rollback" && advance_polls == 4096)
            || (mode == "partial" && op.audit_committed_generations() == 1)
        {
            pause.store(true, Ordering::Relaxed);
        }
        if matches!(r, HashLifeAdvancePoll::Complete(_)) || polls >= 200_000 {
            break r;
        }
    };
    let p99_rank = polls - polls / 100;
    let mut seen = 0;
    let mut p99_upper_ns = u128::MAX;
    for (bucket, count) in poll_histogram.into_iter().enumerate() {
        seen += count;
        if seen >= p99_rank {
            p99_upper_ns = if bucket == 127 {
                u128::MAX
            } else {
                (1_u128 << bucket) - 1
            };
            break;
        }
    }
    let reserved_stream = reserved_stream && op.audit_reserved_stream();
    let session = op.into_session();
    let elapsed_ns = start.elapsed().as_nanos();
    let after = attempts();
    let calls = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
    (
        session,
        Window {
            result,
            calls,
            by_phase,
            polls,
            advance_polls,
            worst_ns,
            p99_upper_ns,
            elapsed_ns,
            reserved_stream,
        },
    )
}

impl Window {
    fn finished(&self, ticks: u64) -> bool {
        matches!(self.result,HashLifeAdvancePoll::Complete(Ok(stats)) if stats.completed_generations==ticks)
    }
    fn cancelled(&self) -> bool {
        matches!(
            self.result,
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
                completed_generations: 0,
                ..
            }))
        )
    }
    fn cancelled_at(&self, completed: u64) -> bool {
        matches!(self.result, HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled { completed_generations, .. })) if completed_generations == completed)
    }
    fn report(&self) {
        println!(
            "mark/reclaim/shape-mark/shape-reclaim/advance/done={:?}",
            self.by_phase
        );
        println!(
            "result={:?} alloc={} zeroed={} realloc={} polls={} advance_polls={} p99_upper_ns={} max_ns={} elapsed_ns={} reserved_stream={}",
            self.result,
            self.calls[0],
            self.calls[1],
            self.calls[2],
            self.polls,
            self.advance_polls,
            self.p99_upper_ns,
            self.worst_ns,
            self.elapsed_ns,
            self.reserved_stream
        );
    }
}

pub(super) fn run(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let (mode, files, wide) = match args.as_slice() {
        [mode, flag] if flag == "--wide-soup" => (mode, None, true),
        [mode, original, edited] => (mode, Some((original, edited)), false),
        _ => return Err("expected MODE ORIGINAL.mc EDITED.mc or MODE --wide-soup".into()),
    };
    let (side, seed) = if wide {
        (WIDE_SIDE, WIDE_SEED)
    } else {
        (LEGACY_SIDE, LEGACY_SEED)
    };
    if !matches!(
        mode.as_str(),
        "advance"
            | "interrupt"
            | "repeat"
            | "cancel"
            | "rollback"
            | "recover"
            | "multi"
            | "partial"
    ) {
        return Err("invalid audit mode".into());
    }
    let mut session = HashLifeSession::new();
    if let Some((original, edited)) = files {
        for path in [original, edited] {
            session
                .load_macrocell_reader(File::open(path)?)
                .map_err(|e| format!("load: {e:?}"))?;
            session
                .shift_origin(1024, 1023)
                .map_err(|e| format!("origin: {e:?}"))?;
        }
    } else {
        let mut grid = random_soup(side, side, 37, seed);
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("original load: {e:?}"))?;
        apply_edits(&mut grid, side);
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("edited load: {e:?}"))?;
    }
    let pause = Arc::new(AtomicBool::new(true));
    let stop = Arc::new(AtomicBool::new(false));
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: CAP * 3 / 5,
        hard_memory_bytes: CAP,
    });
    #[cfg(feature = "reserved-gc-step")]
    {
        // These reservations happen before the bounded poll loop and can
        // allocate or rebuild indexes. Report their cost separately so the
        // poll percentile cannot hide the initial foreground pause.
        let preparation_started = Instant::now();
        let rows_ready = session.reserve_step_rows(if wide { 225_280 } else { 192_512 });
        let rows_elapsed = preparation_started.elapsed().as_nanos();
        let shapes_started = Instant::now();
        let shapes_ready =
            rows_ready && session.reserve_gc_shape_workspace(if wide { 229_376 } else { 200_000 });
        let shapes_elapsed = shapes_started.elapsed().as_nanos();
        println!("preparation_row_ns={rows_elapsed} preparation_shape_ns={shapes_elapsed}");
        if !shapes_ready {
            return Err(format!("preparation denied: {:?}", session.reclamation_stats()).into());
        }
    }
    if wide {
        println!(
            "fixture=wide-soup side={side} density=37 seed={seed:#018x} edits=4096 row_workspace=225280 shape_workspace=229376"
        );
    }
    let before = session.allocated_bytes();
    if before + INLINE > CAP || session.generation() != 0 {
        return Err("invalid initial generation or budget".into());
    }
    let initial_cap = session.limits().hard_memory_bytes;
    let initial_slices = session.reclamation_stats().gc_slices;
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let begin = attempts();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: CAP * 3 / 5,
        hard_memory_bytes: CAP,
    });
    let (session, cancel) = advance(session, &pause, &stop, "advance", 1);
    let cancelled = cancel.cancelled() && session.generation() == 0;
    pause.store(false, Ordering::Relaxed);
    let ticks = if matches!(mode.as_str(), "multi" | "partial") {
        2
    } else {
        1
    };
    let before_first_reuses = session.execution_stats().reclaimed_slot_reuses;
    let (session, first) = advance(session, &pause, &stop, mode, ticks);
    // The wider board can still be traversing empty space at poll 16.
    // Exercise both early cancellation and rollback after actual slot reuse.
    let (session, late) = if wide
        && matches!(mode.as_str(), "rollback" | "recover")
        && first.cancelled()
        && session.generation() == 0
    {
        pause.store(false, Ordering::Relaxed);
        let (s, r) = advance(session, &pause, &stop, "late-rollback", 1);
        (s, Some(r))
    } else {
        (session, None)
    };
    let rollback_ok = !wide
        || !matches!(mode.as_str(), "rollback" | "recover")
        || (late
            .as_ref()
            .is_some_and(|r| r.cancelled() && r.advance_polls >= 4096)
            && session.execution_stats().reclaimed_slot_reuses > 0);
    let first_generation = session.generation();
    let retry_cap = session.limits().hard_memory_bytes;
    let first_reuses = session.execution_stats().reclaimed_slot_reuses;
    let (mut session, second) = if (matches!(mode.as_str(), "interrupt" | "recover")
        && first.cancelled())
        || (mode == "repeat" && first.finished(1))
        || (mode == "partial" && first.cancelled_at(1))
    {
        pause.store(false, Ordering::Relaxed);
        let (s, r) = advance(session, &pause, &stop, "advance", 1);
        (s, Some(r))
    } else {
        (session, None)
    };
    let end = attempts();
    let calls: [usize; 3] = std::array::from_fn(|i| end[i].wrapping_sub(begin[i]));
    let audit =
        checkpoint(AllocationAuditCheckpoint::AfterSolver).ok_or("invalid allocation audit")?;
    let generation = session.generation();
    let owned = session.allocated_bytes();
    let stats = session.execution_stats();
    let reclamation = session.reclamation_stats();
    let peak = (audit.process_logical_upper_bound as u128)
        .max(before)
        .max(owned)
        .max(reclamation.engine_scoped_total_peak_bytes)
        + INLINE;
    println!("inline={INLINE} conservative_peak={peak}");
    cancel.report();
    first.report();
    if let Some(r) = &late {
        r.report();
    }
    if let Some(r) = &second {
        r.report();
    }
    println!(
        "calls={calls:?} before={before} owned={owned} solver_heap_peak={} slots={} reclamation={reclamation:?}",
        audit.process_logical_upper_bound, stats.reclaimed_slot_reuses
    );
    if generation > 2 {
        return Err("invalid generation".into());
    }
    // Never raise the engine cap, even for the export. The independent decoder
    // and dense reference are separate owners outside the advance window.
    let mut bytes = Vec::new();
    let written = session.write_binary_snapshot(&mut bytes)?;
    let mut restored = HashLifeSession::new();
    restored.set_limits(session.limits());
    restored
        .load_binary_snapshot_reader(bytes.as_slice())
        .map_err(|e| format!("restore: {e:?}"))?;
    let oracle = expected(generation, side, seed);
    let board_exact = read(&mut session)? == oracle;
    let exact = written && restored.generation() == generation && read(&mut restored)? == oracle;
    println!("generation={generation} snapshot_exact={exact}");
    if mode == "repeat" {
        println!(
            "repeat_slot_reuses first={} second={}",
            first_reuses.saturating_sub(before_first_reuses),
            stats.reclaimed_slot_reuses.saturating_sub(first_reuses)
        );
    }
    // Measure the entire process, including the independent oracle and
    // snapshot readback, outside the allocation-audited pressure window.
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(peak) = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
    {
        println!("process_peak_rss={}", peak.trim());
    }
    #[cfg(feature = "reserved-gc-step")]
    if !cancel.reserved_stream
        || !first.reserved_stream
        || late.as_ref().is_some_and(|r| !r.reserved_stream)
        || second.as_ref().is_some_and(|r| !r.reserved_stream)
    {
        return Err("ordinary scheduler left the prepared stream".into());
    }
    let reserved = cancel.reserved_stream
        && first.reserved_stream
        && second.as_ref().is_some_and(|r| r.reserved_stream);
    let progress = match mode.as_str() {
        "cancel" | "rollback" => first.cancelled() && generation == 0,
        "interrupt" | "recover" => {
            first.cancelled()
                && first_generation == 0
                && generation == 1
                && second.is_some_and(|r| r.finished(1))
        }
        "multi" => first.reserved_stream && first.finished(2) && generation == 2,
        "partial" => {
            first.reserved_stream
                && first.cancelled_at(1)
                && first_generation == 1
                && generation == 2
                && second.is_some_and(|r| r.finished(1))
        }
        "repeat" => {
            first_reuses > before_first_reuses
                && stats.reclaimed_slot_reuses > first_reuses
                && first.reserved_stream
                && first.finished(1)
                && first_generation == 1
                && generation == 2
                && second.is_some_and(|r| r.reserved_stream && r.finished(1))
        }
        _ => first.finished(1) && generation == 1,
    };
    if !cancelled
        || !rollback_ok
        || !progress
        || initial_cap != CAP
        || retry_cap != initial_cap
        || session.limits().hard_memory_bytes != initial_cap
        || !board_exact
        || !exact
        || calls != [0; 3]
        || before < CAP * 3 / 4
        || peak > CAP
        || (matches!(mode.as_str(), "rollback" | "recover") && first.advance_polls < 16)
        || (mode != "cancel" && stats.reclaimed_slot_reuses == 0)
    {
        return Err("pressure audit failed".into());
    }
    if wide && mode == "repeat" {
        let slices = reclamation
            .gc_slices
            .checked_sub(initial_slices)
            .ok_or("GC counters reset")?;
        if !reserved || slices == 0 || !(1..=4096).contains(&reclamation.gc_max_slice_units) {
            return Err("missing or unbounded reserved GC reclamation".into());
        }
        // Only successful fresh-process runs can produce this receipt. Keep
        // formatting and the two independent board reads outside the audit.
        println!(
            "{}",
            serde_json::json!({
                "schema": "asl-gc-pressure-v2", "fixture": "wide-soup", "mode": mode,
                "capBytes": initial_cap, "retryCapBytes": retry_cap,
                "initialBytes": before, "peakBytes": peak,
                "firstGeneration": first_generation, "generation": generation,
                "snapshotGeneration": restored.generation(), "snapshotExact": exact,
                "boardExact": board_exact, "firstReuses": first_reuses - before_first_reuses,
                "secondReuses": stats.reclaimed_slot_reuses - first_reuses,
                "gcSlices": slices, "maxSliceUnits": reclamation.gc_max_slice_units,
                "allocations": calls, "reservedStream": reserved
            })
        );
    }
    Ok(())
}
