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

use rust_import::proof_donors::{self, DONORS};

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
    for donor in DONORS {
        let (name, relative) = (donor.alias, donor.path);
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
    proof_donors::validate(root)?;
    let mut contents = std::collections::HashMap::new();
    let mut commands = String::new();
    for donor in DONORS {
        let (name, relative) = (donor.alias, donor.path);
        let source = fs::read_to_string(root.join(relative))?;
        if source != donor.source {
            return Err(format!("Rust donor changed since compilation: {relative}").into());
        }
        fs::write(sources.join(name), &source)?;
        write!(commands, "rust_file \"sources/{name}\" \"")?;
        for byte in Sha256::digest(source.as_bytes()) {
            write!(commands, "{byte:02x}")?;
        }
        commands.push_str("\"\n");
        if contents.insert(name, source).is_some() {
            return Err("duplicate donor alias".into());
        }
    }
    let eight_crop = contents
        .get(proof_donors::EIGHT_CROP.alias)
        .ok_or("missing Rust donor")?;
    let active = contents
        .get(proof_donors::ACTIVE.alias)
        .ok_or("missing Rust donor")?;
    let dense = contents
        .get(proof_donors::DENSE.alias)
        .ok_or("missing Rust donor")?;
    let manifest = contents
        .get(proof_donors::MANIFEST.alias)
        .ok_or("missing Rust donor")?;
    let separator = contents
        .get(proof_donors::SEPARATOR.alias)
        .ok_or("missing Rust donor")?;
    let h1 = contents
        .get(proof_donors::H1.alias)
        .ok_or("missing Rust donor")?;
    let h2 = contents
        .get(proof_donors::H2.alias)
        .ok_or("missing Rust donor")?;
    let symmetry = contents
        .get(proof_donors::SYMMETRY.alias)
        .ok_or("missing Rust donor")?;
    let hashlife = contents
        .get(proof_donors::HASHLIFE.alias)
        .ok_or("missing Rust donor")?;
    let occurrence = contents
        .get(proof_donors::OCCURRENCE.alias)
        .ok_or("missing Rust donor")?;
    let adapters = contents
        .get(proof_donors::ADAPTERS.alias)
        .ok_or("missing Rust donor")?;
    let d4_results = contents
        .get(proof_donors::D4_RESULTS.alias)
        .ok_or("missing Rust donor")?;
    let d4_snapshot = contents
        .get(proof_donors::D4_SNAPSHOT.alias)
        .ok_or("missing Rust donor")?;
    let handles = contents
        .get(proof_donors::HANDLES.alias)
        .ok_or("missing Rust donor")?;
    let packed_leaf = contents
        .get(proof_donors::PACKED_LEAF.alias)
        .ok_or("missing Rust donor")?;
    let node = contents
        .get(proof_donors::NODE.alias)
        .ok_or("missing Rust donor")?;
    let simd = contents
        .get(proof_donors::SIMD.alias)
        .ok_or("missing Rust donor")?;
    let builders = contents
        .get(proof_donors::BUILDERS.alias)
        .ok_or("missing Rust donor")?;
    let d4_flush = contents
        .get(proof_donors::D4_FLUSH.alias)
        .ok_or("missing Rust donor")?;
    let canonical = contents
        .get(proof_donors::CANONICAL.alias)
        .ok_or("missing Rust donor")?;
    let candidate = contents
        .get(proof_donors::CANDIDATE.alias)
        .ok_or("missing Rust donor")?;
    let parent = contents
        .get(proof_donors::PARENT.alias)
        .ok_or("missing Rust donor")?;
    let ports = contents
        .get(proof_donors::PORTS.alias)
        .ok_or("missing Rust donor")?;
    let deep_constraint = contents
        .get(proof_donors::DEEP_CONSTRAINT.alias)
        .ok_or("missing Rust donor")?;
    let glider = contents
        .get(proof_donors::GLIDER.alias)
        .ok_or("missing Rust donor")?;
    let physical_seam = contents
        .get(proof_donors::PHYSICAL_SEAM.alias)
        .ok_or("missing Rust donor")?;
    let physical_workload = contents
        .get(proof_donors::PHYSICAL_WORKLOAD.alias)
        .ok_or("missing Rust donor")?;
    let shortcut = contents
        .get(proof_donors::SHORTCUT.alias)
        .ok_or("missing Rust donor")?;
    let monge = contents
        .get(proof_donors::MONGE.alias)
        .ok_or("missing Rust donor")?;
    let monge_four = contents
        .get(proof_donors::MONGE_FOUR.alias)
        .ok_or("missing Rust donor")?;
    let faq_ai = contents
        .get(proof_donors::FAQ_AI.alias)
        .ok_or("missing Rust donor")?;
    let faq = contents
        .get(proof_donors::FAQ.alias)
        .ok_or("missing Rust donor")?;
    let sat = contents
        .get(proof_donors::SAT.alias)
        .ok_or("missing Rust donor")?;
    let faq_workload = contents
        .get(proof_donors::FAQ_WORKLOAD.alias)
        .ok_or("missing Rust donor")?;
    let monge_workload = contents
        .get(proof_donors::MONGE_WORKLOAD.alias)
        .ok_or("missing Rust donor")?;
    let monge_cost = contents
        .get(proof_donors::MONGE_COST.alias)
        .ok_or("missing Rust donor")?;
    let bf_rom = contents
        .get(proof_donors::BF_ROM.alias)
        .ok_or("missing Rust donor")?;
    let faq_runtime = contents
        .get(proof_donors::FAQ_RUNTIME.alias)
        .ok_or("missing Rust donor")?;
    let layout = contents
        .get(proof_donors::LAYOUT.alias)
        .ok_or("missing Rust donor")?;
    let otca = contents
        .get(proof_donors::OTCA.alias)
        .ok_or("missing Rust donor")?;
    let advance = contents
        .get(proof_donors::ADVANCE.alias)
        .ok_or("missing Rust donor")?;
    let transform = contents
        .get(proof_donors::TRANSFORM.alias)
        .ok_or("missing Rust donor")?;
    let tail = contents
        .get(proof_donors::TAIL.alias)
        .ok_or("missing Rust donor")?;
    let qft_read = contents
        .get(proof_donors::QFT_READ.alias)
        .ok_or("missing Rust donor")?;
    let qftasm = contents
        .get(proof_donors::QFTASM.alias)
        .ok_or("missing Rust donor")?;
    let bitgrid = contents
        .get(proof_donors::BITGRID.alias)
        .ok_or("missing Rust donor")?;
    let faq_session = contents
        .get(proof_donors::FAQ_SESSION.alias)
        .ok_or("missing Rust donor")?;
    let spatial = contents
        .get(proof_donors::SPATIAL.alias)
        .ok_or("missing Rust donor")?;
    let discovery = contents
        .get(proof_donors::DISCOVERY.alias)
        .ok_or("missing Rust donor")?;
    let gc = contents
        .get(proof_donors::GC.alias)
        .ok_or("missing Rust donor")?;
    let root_walk = contents
        .get(proof_donors::ROOT_WALK.alias)
        .ok_or("missing Rust donor")?;
    let discovery_arena = contents
        .get(proof_donors::DISCOVERY_ARENA.alias)
        .ok_or("missing Rust donor")?;
    let memory = contents
        .get(proof_donors::MEMORY.alias)
        .ok_or("missing Rust donor")?;
    let conversion = contents
        .get(proof_donors::CONVERSION.alias)
        .ok_or("missing Rust donor")?;
    let shapes = contents
        .get(proof_donors::SHAPES.alias)
        .ok_or("missing Rust donor")?;
    let d4_store = contents
        .get(proof_donors::D4_STORE.alias)
        .ok_or("missing Rust donor")?;
    let shape_index = contents
        .get(proof_donors::SHAPE_INDEX.alias)
        .ok_or("missing Rust donor")?;
    let kernels = contents
        .get(proof_donors::KERNELS.alias)
        .ok_or("missing Rust donor")?;
    let d4_tile = contents
        .get(proof_donors::D4_TILE.alias)
        .ok_or("missing Rust donor")?;
    let d4_intern = contents
        .get(proof_donors::D4_INTERN.alias)
        .ok_or("missing Rust donor")?;
    let dense_extinction = contents
        .get(proof_donors::DENSE_EXTINCTION.alias)
        .ok_or("missing Rust donor")?;
    let marked_parent = contents
        .get(proof_donors::MARKED_PARENT.alias)
        .ok_or("missing Rust donor")?;
    let planar_tick = contents
        .get(proof_donors::PLANAR_TICK.alias)
        .ok_or("missing Rust donor")?;
    let parent_polynomial = contents
        .get(proof_donors::PARENT_POLYNOMIAL.alias)
        .ok_or("missing Rust donor")?;
    let morton = contents
        .get(proof_donors::MORTON.alias)
        .ok_or("missing Rust donor")?;
    let tile_layout = contents
        .get(proof_donors::TILE_LAYOUT.alias)
        .ok_or("missing Rust donor")?;
    let through_session = contents
        .get(proof_donors::THROUGH_SESSION.alias)
        .ok_or("missing Rust donor")?;
    let disconnected_atlas = contents
        .get(proof_donors::DISCONNECTED_ATLAS.alias)
        .ok_or("missing Rust donor")?;
    let compact_miter = contents
        .get(proof_donors::COMPACT_MITER.alias)
        .ok_or("missing Rust donor")?;
    let hermite_wire = contents
        .get(proof_donors::HERMITE_WIRE.alias)
        .ok_or("missing Rust donor")?;
    let wide_miter_source = contents
        .get(proof_donors::WIDE_MITER_SOURCE.alias)
        .ok_or("missing Rust donor")?;
    let parent_empty_peer = contents
        .get(proof_donors::PARENT_EMPTY_PEER.alias)
        .ok_or("missing Rust donor")?;
    let parent_extinction = contents
        .get(proof_donors::PARENT_EXTINCTION.alias)
        .ok_or("missing Rust donor")?;
    let parent_extinction_shared_exterior = contents
        .get(proof_donors::PARENT_EXTINCTION_SHARED_EXTERIOR.alias)
        .ok_or("missing Rust donor")?;
    let correlated = contents
        .get(proof_donors::CORRELATED.alias)
        .ok_or("missing Rust donor")?;
    let parent_miter = contents
        .get(proof_donors::PARENT_MITER.alias)
        .ok_or("missing Rust donor")?;
    let constraint_wave = contents
        .get(proof_donors::CONSTRAINT_WAVE.alias)
        .ok_or("missing Rust donor")?;
    let step0 = contents
        .get(proof_donors::STEP0.alias)
        .ok_or("missing Rust donor")?;
    let periodic_source = contents
        .get(proof_donors::PERIODIC_SOURCE.alias)
        .ok_or("missing Rust donor")?;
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
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Directory,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PoolSpare,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::SegmentInitialization,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PoolRoutes,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PoolLayout,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PoolPacked,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Publication,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShapeCoverage,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShapeActive,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PoolEpoch,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShapeTail,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShapeBacking,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::BatchOwner,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ResultOwners,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShapeRetention,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(rust_import::gc_dispatch::Relation::Pages, &contents)?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PagesOwned,
            &contents,
        )?,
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
        rust_import::gc_dispatch::translate(rust_import::gc_dispatch::Relation::Mark, &contents)?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PagesIdle,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::IdlePoll,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(rust_import::gc_dispatch::Relation::Walk, &contents)?,
        rust_import::d4_shape_bytes::translate(handles)?,
        rust_import::d4_physical::translate(adapters, d4_results, symmetry, d4_snapshot)?,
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
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::TaskSlots,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Pressure,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::PressurePublication,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(rust_import::gc_dispatch::Relation::Slot, &contents)?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::SlotWindow,
            &contents,
        )?,
        rust_import::faq_session::translate_sample_cell(conversion)?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ReservedStack,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Vacancy,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Restore,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::ShortContinuation,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::Backoff,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(
            rust_import::gc_dispatch::Relation::RetryIdentity,
            &contents,
        )?,
        rust_import::gc_dispatch::translate(rust_import::gc_dispatch::Relation::Jump, &contents)?,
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
