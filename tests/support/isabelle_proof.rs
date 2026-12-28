//! Stage the exact Rust donors and build their Isabelle theories with the shared watchdog.
use asl_proof_import as rust_import;

#[path = "isabelle_lifecycle.rs"]
mod lifecycle;
#[cfg(unix)]
use lifecycle::ProofTermination;
use lifecycle::{
    git_identity, process_start_token, publish_receipt, recover_closed_runs, remove_empty_log,
    scratch_fingerprint, sync_directory,
};

use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

enum ProofMode {
    Syntax,
    Typed,
}

const DONORS: &[(&str, &str)] = &[
    (
        "eight_crop.rs",
        "src/hashlife/scheduler/packed_parent/eight_crop.rs",
    ),
    ("active_index.rs", "src/hashlife/active_index.rs"),
    ("dense.rs", "src/hashlife/active_index/dense.rs"),
    ("Cargo.toml", "Cargo.toml"),
    ("shape_handle.rs", "src/probe_table/shape_handle.rs"),
    ("probe_table.rs", "src/probe_table.rs"),
    (
        "separator.rs",
        "src/hashlife/scheduler/packed_parent/separator.rs",
    ),
    ("scalar_h1.rs", "src/hashlife/kernels/future.rs"),
    ("h2_guard.rs", "src/hashlife/canonical/h2_guard.rs"),
    ("symmetry.rs", "src/symmetry.rs"),
    ("hashlife.rs", "src/hashlife.rs"),
    (
        "d4_occurrence.rs",
        "src/hashlife/canonical/d4_occurrence.rs",
    ),
    ("d4_adapters.rs", "src/hashlife/canonical/d4_adapters.rs"),
    ("d4_results.rs", "src/hashlife/canonical/results.rs"),
    ("handles.rs", "src/hashlife/handles.rs"),
    ("packed_leaf.rs", "src/hashlife/node/packed_leaf.rs"),
    ("node.rs", "src/hashlife/node.rs"),
    ("simd.rs", "src/hashlife/simd.rs"),
    ("builders.rs", "src/hashlife/simd/builders.rs"),
    ("d4_flush.rs", "src/hashlife/scheduler/flush.rs"),
    ("canonical_mod.rs", "src/hashlife/canonical/mod.rs"),
    (
        "separator_candidate.rs",
        "src/hashlife/scheduler/packed_parent/separator_candidate.rs",
    ),
    (
        "packed_parent.rs",
        "src/hashlife/scheduler/packed_parent.rs",
    ),
    (
        "port_transport.rs",
        "src/hashlife/scheduler/packed_parent/port_transport.rs",
    ),
    (
        "deep_constraint.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint.rs",
    ),
    (
        "through_glider.rs",
        "src/hashlife/scheduler/packed_parent/through_glider.rs",
    ),
    (
        "through_physical.rs",
        "src/hashlife/scheduler/packed_parent/through_glider/physical.rs",
    ),
    (
        "through_workload.rs",
        "src/hashlife/future/runtime/workloads/through_first_hit.rs",
    ),
    (
        "through_mask.rs",
        "src/hashlife/scheduler/packed_parent/through_mask.rs",
    ),
    (
        "monge.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs",
    ),
    (
        "monge_four_tick.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/monge_four_tick.rs",
    ),
    (
        "faq_ai.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs",
    ),
    (
        "faq_four_tick.rs",
        "src/hashlife/scheduler/packed_parent/faq_four_tick.rs",
    ),
    (
        "closed_action.rs",
        "src/hashlife/scheduler/packed_parent/closed_action.rs",
    ),
    (
        "faq_workload.rs",
        "src/hashlife/future/runtime/workloads/faq_four_tick.rs",
    ),
    (
        "monge_workload.rs",
        "src/hashlife/future/runtime/workloads/monge_four_tick.rs",
    ),
    ("monge_cost.rs", "src/hashlife/session/monge_cost.rs"),
    ("bf_rom.rs", "src/bf/qft_board/layout/rom.rs"),
    ("faq_runtime.rs", "src/hashlife/future/runtime.rs"),
    ("layout.rs", "src/bf/qft_board/layout.rs"),
    ("otca.rs", "src/bf/qft_board/otca.rs"),
    ("advance.rs", "src/hashlife/advance.rs"),
    ("reclamation.rs", "src/probe_table/reclamation.rs"),
    ("bounded_release.rs", "src/hashlife/gc/bounded_release.rs"),
    ("transform.rs", "src/hashlife/canonical/transform.rs"),
    ("tail.rs", "src/hashlife/session/collection/tail.rs"),
    (
        "shape_reclaim.rs",
        "src/hashlife/session/collection/shape_reclaim.rs",
    ),
    ("shape_rows.rs", "src/hashlife/shape_rows.rs"),
    ("shape_trim.rs", "src/hashlife/gc/shape_trim.rs"),
    ("qft_read.rs", "src/bf/qft_read.rs"),
    ("qftasm.rs", "src/bf/qftasm.rs"),
    ("bitgrid.rs", "src/bitgrid.rs"),
    ("faq_demand.rs", "src/hashlife/session/faq_demand.rs"),
    ("spatial.rs", "src/hashlife/scheduler/discovery/spatial.rs"),
    ("task_slots.rs", "src/hashlife/scheduler/task_slots.rs"),
    ("deps.rs", "src/hashlife/scheduler/deps.rs"),
    ("discovery.rs", "src/hashlife/scheduler/discovery.rs"),
    ("slot_search.rs", "src/hashlife/arena/slot_search.rs"),
    ("arena.rs", "src/hashlife/arena.rs"),
    (
        "arena_pooled_access.rs",
        "src/hashlife/arena/pooled_access.rs",
    ),
    ("arena_storage.rs", "src/hashlife/arena/storage.rs"),
    ("arena_compaction.rs", "src/hashlife/arena/compaction.rs"),
    ("block_pool.rs", "src/hashlife/arena/block_pool.rs"),
    (
        "grid_preparation.rs",
        "src/hashlife/session/grid_preparation.rs",
    ),
    (
        "grid_preparation_build.rs",
        "src/hashlife/session/grid_preparation/build.rs",
    ),
    (
        "prepared_columns.rs",
        "src/hashlife/arena/prepared_columns.rs",
    ),
    (
        "prepared_segment.rs",
        "src/hashlife/arena/prepared_segment.rs",
    ),
    ("gc.rs", "src/hashlife/gc.rs"),
    ("root_walk.rs", "src/hashlife/gc/root_walk.rs"),
    ("shape_mark.rs", "src/hashlife/gc/shape_mark.rs"),
    ("hashlife_session.rs", "src/hashlife/session.rs"),
    (
        "session_errors.rs",
        "src/hashlife/session/session_errors.rs",
    ),
    (
        "reserved_step.rs",
        "src/hashlife/session/collection/reserved_step.rs",
    ),
    ("join_preflight.rs", "src/hashlife/node/join_preflight.rs"),
    ("mandatory.rs", "src/hashlife/memory/mandatory.rs"),
    (
        "discovery_arena.rs",
        "src/hashlife/scheduler/discovery/arena.rs",
    ),
    ("memory.rs", "src/hashlife/memory.rs"),
    ("batch_prepare.rs", "src/hashlife/memory/batch_prepare.rs"),
    (
        "mandatory_nodes.rs",
        "src/hashlife/memory/mandatory_nodes.rs",
    ),
    (
        "tail_advance.rs",
        "src/hashlife/session/collection/tail_advance.rs",
    ),
    ("cache_lifecycle.rs", "src/hashlife/cache_lifecycle.rs"),
    ("conversion.rs", "src/hashlife/session/conversion.rs"),
    ("shapes.rs", "src/hashlife/canonical/shapes.rs"),
    ("d4_store.rs", "src/hashlife/canonical/d4_store.rs"),
    ("shape_index.rs", "src/hashlife/canonical/shape_index.rs"),
    ("kernels.rs", "src/hashlife/kernels.rs"),
    ("d4_tile.rs", "src/hashlife/kernels/d4_tile.rs"),
    ("d4_intern.rs", "src/hashlife/canonical/d4_intern.rs"),
    (
        "jump_collection.rs",
        "src/hashlife/session/collection/jump_entry.rs",
    ),
    (
        "jump_error.rs",
        "src/hashlife/session/collection/advance_error.rs",
    ),
    (
        "jump_cancellation.rs",
        "src/hashlife/session/cancellation.rs",
    ),
    (
        "pressure_retry.rs",
        "src/hashlife/session/pressure_retry.rs",
    ),
    ("memory_lifetime.rs", "src/hashlife/memory/lifetime.rs"),
    (
        "transform_growth.rs",
        "src/hashlife/memory/transform_growth.rs",
    ),
    (
        "dense_extinction.rs",
        "src/hashlife/scheduler/discovery/h2_empty.rs",
    ),
    ("marked_parent.rs", "src/hashlife/session/marked_parent.rs"),
    ("planar_tick.rs", "src/hashlife/session/planar_tick.rs"),
    (
        "parent_polynomial.rs",
        "src/hashlife/session/parent_polynomial.rs",
    ),
    ("morton.rs", "src/hashlife/morton.rs"),
    ("tile_layout.rs", "src/hashlife/tile_layout.rs"),
    ("through_session.rs", "src/hashlife/session/through_seam.rs"),
    (
        "disconnected_atlas.rs",
        "src/hashlife/session/disconnected_atlas.rs",
    ),
    (
        "compact_miter.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs",
    ),
    (
        "hermite_wire.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs",
    ),
    (
        "wide_miter_source.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/wide_miter_source.rs",
    ),
    (
        "parent_empty_peer.rs",
        "src/hashlife/scheduler/packed_parent/parent_extinction/empty_peer.rs",
    ),
    (
        "parent_extinction.rs",
        "src/hashlife/scheduler/packed_parent/parent_extinction.rs",
    ),
    (
        "parent_extinction_shared_exterior.rs",
        "src/hashlife/scheduler/packed_parent/parent_extinction/shared_exterior.rs",
    ),
    (
        "correlated.rs",
        "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire/correlated.rs",
    ),
    (
        "parent_miter.rs",
        "src/hashlife/scheduler/discovery/parent_miter.rs",
    ),
    (
        "constraint_wave.rs",
        "src/hashlife/scheduler/discovery/constraint_wave.rs",
    ),
    ("step0.rs", "src/hashlife/scheduler/discovery/step0.rs"),
    (
        "periodic_source.rs",
        "src/hashlife/session/periodic_source.rs",
    ),
];

pub(super) fn run() -> Result<()> {
    let Some(mode) = std::env::var_os("ASL_ISABELLE_PROOF_MODE") else {
        return Ok(());
    };
    let mode = match mode.to_str() {
        Some("syntax") => ProofMode::Syntax,
        Some("typed") => ProofMode::Typed,
        _ => return Err("ASL_ISABELLE_PROOF_MODE must be typed or syntax".into()),
    };
    #[cfg(unix)]
    let _termination = ProofTermination::install()?;
    // Cargo runs the test from its package directory. A reused test executable
    // can carry the build-time manifest path of another worktree.
    let root = std::env::current_dir()?;
    let source_start = git_identity(&root);
    let output = match std::env::var_os("ASL_PROOF_OUTPUT") {
        Some(path) => PathBuf::from(path),
        None => {
            let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            root.join("evidence/packed-join-proof")
                .join(format!("run-{}-{nonce}", std::process::id()))
        }
    };
    if !output.is_absolute() {
        return Err("ASL_PROOF_OUTPUT must be an absolute directory".into());
    }
    fs::create_dir_all(
        output
            .parent()
            .ok_or("proof output must be below a directory")?,
    )?;
    if std::env::var_os("ASL_PROOF_OUTPUT").is_none() {
        recover_closed_runs(output.parent().ok_or("missing output parent")?)?;
    }
    fs::create_dir(&output)?;
    let mut owner = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("owner.lock"))?;
    owner.try_lock()?;
    let identity = serde_json::json!({
        "version": 1,
        "pid": std::process::id(),
        "started": process_start_token()?,
        "runNonce": SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos().to_string(),
    });
    serde_json::to_writer(&mut owner, &identity)?;
    std::io::Write::write_all(&mut owner, b"\n")?;
    owner.sync_all()?;
    let scratch = output.join("scratch");
    fs::create_dir(&scratch)?;
    eprintln!("Proof inputs and logs at {}", output.display());
    let user_home = scratch.join("isabelle-user");
    let settings = user_home.join(".isabelle/Isabelle2026/etc");
    let preparation = (|| -> Result<PathBuf> {
        let selected = stage(&root, &scratch, &mode)?;
        fs::create_dir_all(&settings)?;
        fs::write(
            settings.join("settings"),
            concat!(
                "ISABELLE_TOOL_JAVA_OPTIONS=\"-Djava.awt.headless=true -Xms256m -Xmx1g -Xss16m\"\n",
                "ML_OPTIONS=\"--minheap 500 --maxheap 4096 --enablegcsharing\"\n",
            ),
        )?;
        #[cfg(unix)]
        if lifecycle::termination_requested() {
            return Err("proof interrupted before child launch".into());
        }
        Ok(selected)
    })();
    let selected = match preparation {
        Ok(selected) => selected,
        Err(error) => {
            let failure = serde_json::json!({"version": 1, "stage": "preparation", "error": error.to_string(), "childStarted": false});
            let pending = output.join("startup-failure.pending");
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&pending)?;
            serde_json::to_writer(&mut file, &failure)?;
            file.sync_all()?;
            drop(file);
            fs::rename(pending, output.join("startup-failure.json"))?;
            sync_directory(&output)?;
            return Err(error);
        }
    };
    let isabelle = std::env::var_os("ISABELLE").map_or_else(
        || {
            let native = Path::new("/Applications/Isabelle2026.app/bin/isabelle");
            if native.is_file() {
                native.to_owned()
            } else {
                PathBuf::from("isabelle")
            }
        },
        PathBuf::from,
    );
    let mut command = Command::new(isabelle);
    command
        .current_dir(&root)
        .env("USER_HOME", user_home)
        .args([
            "build",
            "-j",
            "1",
            "-o",
            "threads=4",
            "-o",
            "quick_and_dirty=false",
            "-o",
            "skip_proofs=false",
            "-o",
            "process_output_tail=0",
            "-v",
            "-d",
        ])
        .arg(root.join("proofs"));
    command.arg("-D").arg(selected);
    let (mode_name, phase) = match mode {
        ProofMode::Syntax => ("syntax", "syntax-build"),
        ProofMode::Typed => ("typed", "typed-build"),
    };
    let invocation = format!(
        "{:?} {:?}",
        command.get_program(),
        command.get_args().collect::<Vec<_>>()
    );
    let started = Instant::now();
    let result = super::run_isabelle(
        &mut command,
        &output,
        phase,
        Duration::from_secs(300),
        16 * 1024 * 1024,
    );
    // The watchdog has joined its spool readers here, so empty regular files
    // can be removed without racing a still-open writer. Never follow links.
    remove_empty_log(&output.join(format!("{phase}.stdout")))?;
    remove_empty_log(&output.join(format!("{phase}.stderr")))?;
    let outcome = match &result {
        Ok(result) => format!("status={}\n", result.status),
        Err(error) => format!("error={error}\n"),
    };
    fs::write(
        output.join(format!("{phase}.status")),
        format!(
            "mode={mode_name}\ncommand={invocation}\nthreads=4\njobs=1\njava_max_heap_mib=1024\npoly_max_heap_mib=4096\ndeadline_seconds=300\nelapsed_ms={}\n{outcome}",
            started.elapsed().as_millis(),
        ),
    )?;
    let successful = result.as_ref().is_ok_and(|output| output.status.success());
    let donor_check = verify_live_donors(&root, &scratch.join("typed-session/sources"));
    let source_end = git_identity(&root);
    let verified = donor_check.is_ok() && source_start == source_end;
    let source_identified = source_start.0.is_some() && source_start.1.is_some();
    // A returned status confirms watchdog retirement even for a failed build.
    // Keep scratch when retirement or source identity could not be verified.
    let retired = result.is_ok() || {
        #[cfg(unix)]
        {
            matches!(
                &result,
                Err(super::process::ProcessFailure::Interrupted { .. })
            )
        }
        #[cfg(not(unix))]
        {
            false
        }
    };
    let keep = std::env::var_os("ASL_PROOF_KEEP_SCRATCH").is_some();
    let fingerprint = if retired && verified && source_identified && !keep {
        scratch_fingerprint(&scratch).ok()
    } else {
        None
    };
    let metadata = serde_json::json!({"owner":identity,"sourceCommit": source_start.0.as_deref(), "sourceTree": source_start.1.as_deref(), "sourceIdentityStable": source_identified.then_some(source_start == source_end), "donorsVerified": verified, "retirementConfirmed": retired, "keepScratch": keep, "scratchFingerprint": fingerprint});
    publish_receipt(
        &root,
        &output,
        &scratch,
        mode_name,
        &invocation,
        &outcome,
        &metadata,
    )?;
    if fingerprint.is_some() {
        fs::remove_dir_all(&scratch)?;
    }
    if !successful || !verified {
        return Err(format!(
            "Isabelle build or donor verification failed. See {}",
            output.join(format!("{phase}.stdout")).display()
        )
        .into());
    }
    Ok(())
}

fn verify_live_donors(root: &Path, sources: &Path) -> Result<()> {
    for &(name, relative) in DONORS {
        if fs::read(root.join(relative))? != fs::read(sources.join(name))? {
            return Err(format!("Rust donor changed during proof build: {relative}").into());
        }
    }
    Ok(())
}

fn stage(root: &Path, output: &Path, mode: &ProofMode) -> Result<PathBuf> {
    let proofs = root.join("proofs");
    let typed = output.join("typed-session");
    stage_import(root, &proofs, &typed)?;
    let session = match mode {
        ProofMode::Syntax => {
            "session Rust_Source_Syntax = Packed_Word +\n  theories\n    Rust_Import\n"
        }
        ProofMode::Typed => {
            let subjects = proofs.join("subjects");
            let mut pending = vec![subjects, proofs.join("packed_join/typed")];
            while let Some(directory) = pending.pop() {
                for theory in fs::read_dir(directory)? {
                    let theory = theory?;
                    let kind = theory.file_type()?;
                    if kind.is_dir() {
                        pending.push(theory.path());
                    } else if kind.is_file()
                        && theory.path().extension().is_some_and(|ext| ext == "thy")
                    {
                        let destination = typed.join(theory.file_name());
                        if destination.exists() {
                            return Err(format!(
                                "duplicate staged theory {}",
                                destination.display()
                            )
                            .into());
                        }
                        fs::copy(theory.path(), destination)?;
                    } else {
                        return Err(format!(
                            "unexpected subject proof entry {}",
                            theory.path().display()
                        )
                        .into());
                    }
                }
            }
            if !typed.join("Rust_Separator_Proof.thy").is_file() {
                return Err("missing subject proof entry theory Rust_Separator_Proof.thy".into());
            }
            let acceptance = "Rust_Separator_Acceptance.thy";
            if typed.join(acceptance).exists() {
                return Err("subject duplicates the integration acceptance theory".into());
            }
            fs::copy(
                proofs.join("integration").join(acceptance),
                typed.join(acceptance),
            )?;
            "session Typed_Rust_Import = Packed_Join +\n  theories\n    Rust_Separator_Acceptance\n"
        }
    };
    fs::write(typed.join("ROOT"), session)?;
    Ok(typed)
}
fn stage_import(root: &Path, proofs: &Path, typed: &Path) -> Result<()> {
    let sources = typed.join("sources");
    fs::create_dir_all(&sources)?;
    let mut contents = Vec::with_capacity(DONORS.len());
    let mut commands = String::new();
    for &(name, relative) in DONORS {
        let source = fs::read_to_string(root.join(relative))?;
        fs::write(sources.join(name), &source)?;
        write!(commands, "rust_file \"sources/{name}\" \"")?;
        for byte in Sha256::digest(source.as_bytes()) {
            write!(commands, "{byte:02x}")?;
        }
        commands.push_str("\"\n");
        contents.push(source);
    }
    let [
        eight_crop,
        active,
        dense,
        manifest,
        shape_handle,
        probe_table,
        separator,
        h1,
        h2,
        symmetry,
        hashlife,
        occurrence,
        adapters,
        d4_results,
        handles,
        packed_leaf,
        node,
        simd,
        builders,
        d4_flush,
        canonical,
        candidate,
        parent,
        ports,
        deep_constraint,
        glider,
        physical_seam,
        physical_workload,
        shortcut,
        monge,
        monge_four,
        faq_ai,
        faq,
        sat,
        faq_workload,
        monge_workload,
        monge_cost,
        bf_rom,
        faq_runtime,
        layout,
        otca,
        advance,
        reclamation,
        bounded_release,
        transform,
        tail,
        shape_reclaim,
        shape_rows,
        shape_trim,
        qft_read,
        qftasm,
        bitgrid,
        faq_session,
        spatial,
        slots,
        deps,
        discovery,
        slot_search,
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        block_pool,
        grid_preparation,
        grid_preparation_build,
        prepared_columns,
        prepared_segment,
        gc,
        root_walk,
        shape_mark,
        session_source,
        errors,
        stream,
        preflight,
        mandatory,
        discovery_arena,
        memory,
        batch_prepare,
        mandatory_nodes,
        owner,
        cache_lifecycle,
        conversion,
        shapes,
        d4_store,
        shape_index,
        kernels,
        d4_tile,
        d4_intern,
        jump_collection,
        jump_error,
        jump_cancellation,
        pressure_retry,
        memory_lifetime,
        transform_growth,
        dense_extinction,
        marked_parent,
        planar_tick,
        parent_polynomial,
        morton,
        tile_layout,
        through_session,
        disconnected_atlas,
        compact_miter,
        hermite_wire,
        wide_miter_source,
        parent_empty_peer,
        parent_extinction,
        parent_extinction_shared_exterior,
        correlated,
        parent_miter,
        constraint_wave,
        step0,
        periodic_source,
    ] = contents.as_slice()
    else {
        return Err("missing Rust donor".into());
    };
    let raw_arena = arena;
    let assembled_arena = rust_import::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    let arena = assembled_arena.as_str();
    rust_import::d4_packed_scalar::translate_dispatch(kernels, shapes)?;
    let mut generated = rust_import::render_theory(separator, h1, parent, tile_layout)?;
    let mut h2_definition = rust_import::h2_guard::translate(h2, morton)?;
    h2_definition.push_str(&rust_import::dense_extinction::translate(dense_extinction)?);
    let d4_definition = rust_import::d4_composition::render_composition(symmetry)?;
    let d4_codes = rust_import::d4_composition::render_codes(symmetry, hashlife)?;
    let d4_coordinates = rust_import::d4_coordinates::render_coordinates(symmetry)?;
    rust_import::d4_normalization::verify_module_links(hashlife, canonical)?;
    let d4_normalization =
        rust_import::d4_normalization::render_normalization(occurrence, symmetry)?;
    let d4_new = rust_import::d4_occurrence_new::render_new(occurrence)?;
    let d4_access = rust_import::d4_occurrence_access::render_accessors(occurrence)?;
    let d4_methods = rust_import::d4_occurrence_methods::render_methods(occurrence)?;
    let candidate_geometry = rust_import::candidate_geometry::translate(candidate)?;
    let candidate_fold = rust_import::candidate_fold::translate(candidate)?;
    let candidate_center = rust_import::candidate_center::translate(candidate)?;
    rust_import::miter_dispatch::check(compact_miter)?;
    rust_import::encoded_dispatch::verify_tail_owner(tail, root_walk)?;
    let sector_definitions = [
        rust_import::encoded_port::render_decoder(ports, parent)?,
        rust_import::encoded_port::render_glider_positions(glider, parent)?,
        rust_import::encoded_source::render(glider)?,
        rust_import::encoded_masks::render(shortcut)?,
        rust_import::encoded_shortcut_receipt::render(shortcut)?,
        rust_import::encoded_dispatch::render(parent, deep_constraint, packed_leaf)?,
        rust_import::encoded_dispatch::render_scheduler(advance, constraint_wave, gc)?,
        rust_import::encoded_dispatch::render_owned_hit(d4_results)?,
        rust_import::encoded_dispatch::render_transform_frame(transform)?,
        rust_import::encoded_dispatch::render_direct_admission(glider)?,
        rust_import::encoded_interval::translate(glider)?,
        rust_import::encoded_physical_seam::render(physical_seam, glider)?,
        rust_import::encoded_physical_workload::render(physical_workload)?,
        rust_import::encoded_session::render(through_session, bitgrid)?,
        rust_import::atlas_arithmetic::translate(disconnected_atlas)?,
        rust_import::atlas_trace::translate(disconnected_atlas)?,
        rust_import::atlas_admission::translate(disconnected_atlas)?,
        rust_import::atlas_caller::translate(disconnected_atlas)?,
        rust_import::atlas_bind::translate(disconnected_atlas)?,
        rust_import::miter_tri::translate(compact_miter)?,
        rust_import::miter_dispatch::replay_rules(compact_miter)?,
        rust_import::packet_precision::translate(hermite_wire)?,
        rust_import::packet_verifier::translate(hermite_wire)?,
        rust_import::packet_source::translate(wide_miter_source)?,
        rust_import::parent_extinction_guard::translate(parent_extinction)?,
        rust_import::parent_empty_peer::translate(parent_empty_peer, parent_extinction)?,
        rust_import::parent_extinction_geometry::translate(
            parent_extinction_shared_exterior,
            morton,
        )?,
        rust_import::packet_caller::translate(parent_miter, constraint_wave, step0, discovery)?,
        rust_import::source_reuse::translate(shape_index)?,
        rust_import::source_reuse::translate_append(shapes)?,
        rust_import::packet_recovery::translate(hermite_wire)?,
        rust_import::packet_product::translate(hermite_wire)?,
        rust_import::packet_correlated::translate(correlated)?,
        rust_import::encoded_interval::translate_nohit(glider)?,
        rust_import::encoded_interval::admission::translate_seam(glider)?,
        rust_import::encoded_interval::admission::translate_first_hit(glider)?,
        rust_import::encoded_interval::caller::translate(glider)?,
        rust_import::monge_inlets::translate(monge_four)?,
        rust_import::monge::lane_definition(monge_four)?,
        rust_import::monge::elimination_definition(monge_four)?,
        rust_import::monge::cost_definition(monge_four)?,
        rust_import::monge::witness_definition(monge_four)?,
        rust_import::monge::fallback_definition(monge_four)?,
        rust_import::monge_schedule::schedule_definition(monge)?,
        rust_import::monge_schedule::scanner_definition(monge)?,
        rust_import::monge_schedule::certificate_definition(monge)?,
        rust_import::monge_inlets::summaries(monge_four)?,
        rust_import::monge_schedule::packed_selection(monge)?,
        rust_import::faq_circuit::translate(faq)?,
        rust_import::planar_circuit::translate(planar_tick, faq)?,
        rust_import::faq_cone::translate(faq)?,
        rust_import::faq_masks::translate(faq)?,
        rust_import::faq_forward::translate(faq)?,
        rust_import::faq_observations::translate(faq)?,
        rust_import::faq_coefficient::translate(faq)?,
        rust_import::faq_trace::translate(faq)?,
        rust_import::marked_parent_ordered::update(marked_parent)?,
        rust_import::parent_polynomial::translate(parent_polynomial, marked_parent)?,
        rust_import::faq_response::translate(faq)?,
        rust_import::faq_schedule::translate(faq)?,
        rust_import::monge_session::translate(faq_session)?,
        rust_import::periodic_source::translate(periodic_source, morton)?,
        rust_import::faq_chart_world::translate(faq_session, faq_ai, faq, bitgrid)?,
        rust_import::monge_receiver::translate(faq_ai, monge)?,
        rust_import::bf_rom::translate(bf_rom)?,
        rust_import::faq_memo::translate(faq_session, faq, faq_runtime)?,
        rust_import::bf_read::translate(qft_read)?,
        rust_import::bf_ram::translate(layout, otca, qft_read)?,
        rust_import::gc_directory::translate_split(
            (
                raw_arena,
                arena_pooled_access,
                arena_storage,
                arena_compaction,
            ),
            prepared_columns,
            batch_prepare,
            manifest,
            block_pool,
        )?,
        rust_import::gc_pool_spare::translate(
            block_pool,
            grid_preparation,
            grid_preparation_build,
        )?,
        rust_import::gc_pool_init::translate(prepared_segment)?,
        rust_import::gc_pool_routes::translate(prepared_segment, arena)?,
        rust_import::gc_pool_layout::translate(prepared_segment)?,
        rust_import::gc_pool_packed::translate(arena, handles)?,
        rust_import::gc_publication::translate(hashlife, arena_storage)?,
        rust_import::gc_shape_coverage::translate(shape_mark)?,
        rust_import::gc_shape_active::translate(shape_mark)?,
        rust_import::gc_pool_epoch::translate(arena)?,
        rust_import::gc_shape_tail::translate(shape_rows, shape_trim, gc)?,
        rust_import::gc_shape_tail::translate_backing(shape_rows, memory, mandatory_nodes)?,
        rust_import::gc_batch_owner::translate(batch_prepare, memory)?,
        rust_import::gc_pages::verify_result_owners(cache_lifecycle)?,
        rust_import::gc_shape_retention::translate(shape_handle, probe_table, shape_reclaim)?,
        rust_import::gc_pages::translate(bounded_release, transform, dense, tail, shape_reclaim)?,
        rust_import::gc_pages::translate_owned(tail, root_walk)?,
        rust_import::bf_cpu::translate(qftasm)?,
        rust_import::faq_fallback::translate(faq_workload, faq_session)?,
        rust_import::monge_literal::translate(monge_workload, faq_session)?,
        rust_import::monge_session::physical_frame(monge_cost)?,
        rust_import::monge_session::retained_key(monge_cost)?,
        rust_import::sat_phases::translate(sat)?,
        rust_import::sat_scalar::translate(sat)?,
        rust_import::sat_packed::translate(sat)?,
        rust_import::sat_crop::translate(sat)?,
        rust_import::sat_caller::translate(parent)?,
        rust_import::sat_scheduler::translate(discovery)?,
        rust_import::sat_scheduler::translate_publication(d4_results, memory)?,
        rust_import::spatial_jump::translate(discovery, spatial, discovery_arena)?,
        rust_import::faq_reader::translate(node)?,
        rust_import::spatial_overlap::translate(simd, builders, d4_flush)?,
        rust_import::candidate_four_tick::translate(candidate)?,
        rust_import::gc_mark::render_gc_mark_block(arena, gc, block_pool)?,
        rust_import::gc_pages::translate_idle(active, dense)?,
        rust_import::gc_idle_poll::translate(advance, bounded_release, reclamation)?,
        rust_import::gc_walk::translate_block(root_walk, gc, arena, block_pool)?,
        rust_import::d4_shape_bytes::translate(handles)?,
        rust_import::d4_physical::translate(adapters, d4_results, symmetry)?,
        rust_import::d4_compare::translate(shapes, adapters, simd)?,
        rust_import::d4_uniform::render(
            d4_store, d4_intern, symmetry, adapters, canonical, occurrence,
        )?,
        rust_import::d4_packed_scalar::translate(d4_tile)?,
        rust_import::d4_packed_join::translate(parent, node, d4_store)?,
        rust_import::d4_corner::translate(d4_tile)?,
        rust_import::d4_morton::translate(shapes)?,
        rust_import::d4_prefix_parent::translate(hashlife)?,
        rust_import::eight_crop::translate(eight_crop)?,
        rust_import::active_answer::translate(active, dense, manifest)?,
        rust_import::d4_group_probe::translate(builders, d4_results)?,
        rust_import::d4_carrier::translate(
            discovery,
            spatial,
            discovery_arena,
            builders,
            d4_flush,
        )?,
        rust_import::d4_task_frame::translate(d4_results, d4_flush)?,
        rust_import::gc_task_slots::translate(slots, deps, discovery)?,
        rust_import::gc_pressure::translate(mandatory, discovery_arena, cache_lifecycle, memory)?,
        rust_import::gc_pressure::translate_publication(d4_results, d4_flush, memory)?,
        rust_import::gc_slot::translate(slot_search)?,
        rust_import::gc_slot::translate_window(slot_search, arena)?,
        rust_import::faq_session::translate_sample_cell(conversion)?,
        rust_import::gc_reserved::translate_block_stack(
            stream,
            memory,
            owner,
            errors,
            (arena, block_pool),
        )?,
        rust_import::gc_reserved::translate_vacancy(preflight)?,
        rust_import::gc_reserved::translate_restore(session_source)?,
        rust_import::gc_short_continuation::translate(stream, owner)?,
        rust_import::gc_backoff::translate(pressure_retry, session_source)?,
        rust_import::gc_retry_identity::translate_block(
            memory,
            mandatory_nodes,
            memory_lifetime,
            transform_growth,
            session_source,
            gc,
            (arena, block_pool, prepared_segment),
        )?,
        rust_import::gc_jump::translate(
            jump_collection,
            owner,
            jump_error,
            session_source,
            jump_cancellation,
        )?,
    ]
    .join("\n");
    let insertion = generated
        .rfind("\nend\n")
        .ok_or("generated Rust theory has no end")?;
    generated.insert_str(
        insertion,
        &format!(
            "\n{h2_definition}\n{d4_definition}\n{d4_codes}\n{d4_coordinates}\n{d4_normalization}\n{d4_new}\n{d4_access}\n{d4_methods}\n{candidate_geometry}\n{candidate_fold}\n{candidate_center}\n{sector_definitions}"
        ),
    );
    let (imports, body) = generated
        .split_once("\nbegin\n")
        .ok_or("generated Rust theory has no body")?;
    fs::copy(
        proofs.join("foundations/Rust_Source_Files.thy"),
        typed.join("Rust_Source_Files.thy"),
    )?;
    fs::write(
        typed.join("Rust_Import.thy"),
        format!("{imports} Rust_Source_Files\nbegin\n\n{commands}{body}"),
    )?;
    Ok(())
}
