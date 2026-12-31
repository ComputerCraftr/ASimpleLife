//! Typed bindings between proof importers, staged aliases, and Git-tracked donors.
use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

#[derive(Clone, Copy, Debug)]
pub struct Donor {
    pub alias: &'static str,
    pub path: &'static str,
    pub source: &'static str,
}

macro_rules! catalog {
    ($( $id:ident => ($alias:literal, $path:literal) ),+ $(,)?) => {
        $(pub const $id: Donor = Donor { alias: $alias, path: $path, source: include_str!(concat!("../../", $path)) };)+
        pub const DONORS: &[Donor] = &[$($id),+];
    };
}

catalog! {
    EIGHT_CROP => ("eight_crop.rs", "src/hashlife/scheduler/packed_parent/eight_crop.rs"),
    ACTIVE => ("active_index.rs", "src/hashlife/active_index.rs"),
    DENSE => ("dense.rs", "src/hashlife/active_index/dense.rs"),
    MANIFEST => ("Cargo.toml", "Cargo.toml"),
    SHAPE_HANDLE => ("shape_handle.rs", "src/probe_table/shape_handle.rs"),
    PROBE_TABLE => ("probe_table.rs", "src/probe_table.rs"),
    SEPARATOR => ("separator.rs", "src/hashlife/scheduler/packed_parent/separator.rs"),
    H1 => ("scalar_h1.rs", "src/hashlife/kernels/future.rs"),
    H2 => ("h2_guard.rs", "src/hashlife/canonical/h2_guard.rs"),
    SYMMETRY => ("symmetry.rs", "src/symmetry.rs"),
    HASHLIFE => ("hashlife.rs", "src/hashlife.rs"),
    OCCURRENCE => ("d4_occurrence.rs", "src/hashlife/canonical/d4_occurrence.rs"),
    ADAPTERS => ("d4_adapters.rs", "src/hashlife/canonical/d4_adapters.rs"),
    D4_RESULTS => ("d4_results.rs", "src/hashlife/canonical/results.rs"),
    D4_SNAPSHOT => ("d4_snapshot.rs", "src/hashlife/snapshot.rs"),
    HANDLES => ("handles.rs", "src/hashlife/handles.rs"),
    PACKED_LEAF => ("packed_leaf.rs", "src/hashlife/node/packed_leaf.rs"),
    NODE => ("node.rs", "src/hashlife/node.rs"),
    SIMD => ("simd.rs", "src/hashlife/simd.rs"),
    BUILDERS => ("builders.rs", "src/hashlife/simd/builders.rs"),
    D4_FLUSH => ("d4_flush.rs", "src/hashlife/scheduler/flush.rs"),
    CANONICAL => ("canonical_mod.rs", "src/hashlife/canonical/mod.rs"),
    CANDIDATE => ("separator_candidate.rs", "src/hashlife/scheduler/packed_parent/separator_candidate.rs"),
    PARENT => ("packed_parent.rs", "src/hashlife/scheduler/packed_parent.rs"),
    PORTS => ("port_transport.rs", "src/hashlife/scheduler/packed_parent/port_transport.rs"),
    DEEP_CONSTRAINT => ("deep_constraint.rs", "src/hashlife/scheduler/packed_parent/deep_constraint.rs"),
    GLIDER => ("through_glider.rs", "src/hashlife/scheduler/packed_parent/through_glider.rs"),
    PHYSICAL_SEAM => ("through_physical.rs", "src/hashlife/scheduler/packed_parent/through_glider/physical.rs"),
    PHYSICAL_WORKLOAD => ("through_workload.rs", "src/hashlife/future/runtime/workloads/through_first_hit.rs"),
    SHORTCUT => ("through_mask.rs", "src/hashlife/scheduler/packed_parent/through_mask.rs"),
    MONGE => ("monge.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs"),
    MONGE_FOUR => ("monge_four_tick.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/monge_four_tick.rs"),
    FAQ_AI => ("faq_ai.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs"),
    FAQ => ("faq_four_tick.rs", "src/hashlife/scheduler/packed_parent/faq_four_tick.rs"),
    SAT => ("closed_action.rs", "src/hashlife/scheduler/packed_parent/closed_action.rs"),
    FAQ_WORKLOAD => ("faq_workload.rs", "src/hashlife/future/runtime/workloads/faq_four_tick.rs"),
    MONGE_WORKLOAD => ("monge_workload.rs", "src/hashlife/future/runtime/workloads/monge_four_tick.rs"),
    MONGE_COST => ("monge_cost.rs", "src/hashlife/session/monge_cost.rs"),
    BF_ROM => ("bf_rom.rs", "src/bf/qft_board/layout/rom.rs"),
    FAQ_RUNTIME => ("faq_runtime.rs", "src/hashlife/future/runtime.rs"),
    LAYOUT => ("layout.rs", "src/bf/qft_board/layout.rs"),
    OTCA => ("otca.rs", "src/bf/qft_board/otca.rs"),
    ADVANCE => ("advance.rs", "src/hashlife/advance.rs"),
    RECLAMATION => ("reclamation.rs", "src/probe_table/reclamation.rs"),
    BOUNDED_RELEASE => ("bounded_release.rs", "src/hashlife/gc/bounded_release.rs"),
    TRANSFORM => ("transform.rs", "src/hashlife/canonical/transform.rs"),
    TAIL => ("tail.rs", "src/hashlife/session/collection/tail.rs"),
    SHAPE_RECLAIM => ("shape_reclaim.rs", "src/hashlife/session/collection/shape_reclaim.rs"),
    SHAPE_ROWS => ("shape_rows.rs", "src/hashlife/shape_rows.rs"),
    SHAPE_TRIM => ("shape_trim.rs", "src/hashlife/gc/shape_trim.rs"),
    QFT_READ => ("qft_read.rs", "src/bf/qft_read.rs"),
    QFTASM => ("qftasm.rs", "src/bf/qftasm.rs"),
    BITGRID => ("bitgrid.rs", "src/bitgrid.rs"),
    FAQ_SESSION => ("faq_demand.rs", "src/hashlife/session/faq_demand.rs"),
    SPATIAL => ("spatial.rs", "src/hashlife/scheduler/discovery/spatial.rs"),
    SLOTS => ("task_slots.rs", "src/hashlife/scheduler/task_slots.rs"),
    DEPS => ("deps.rs", "src/hashlife/scheduler/deps.rs"),
    DISCOVERY => ("discovery.rs", "src/hashlife/scheduler/discovery.rs"),
    SLOT_SEARCH => ("slot_search.rs", "src/hashlife/arena/slot_search.rs"),
    ARENA => ("arena.rs", "src/hashlife/arena.rs"),
    ARENA_POOLED_ACCESS => ("arena_pooled_access.rs", "src/hashlife/arena/pooled_access.rs"),
    ARENA_STORAGE => ("arena_storage.rs", "src/hashlife/arena/storage.rs"),
    ARENA_COMPACTION => ("arena_compaction.rs", "src/hashlife/arena/compaction.rs"),
    BLOCK_POOL => ("block_pool.rs", "src/hashlife/arena/block_pool.rs"),
    GRID_PREPARATION => ("grid_preparation.rs", "src/hashlife/session/grid_preparation.rs"),
    GRID_PREPARATION_BUILD => ("grid_preparation_build.rs", "src/hashlife/session/grid_preparation/build.rs"),
    PREPARED_COLUMNS => ("prepared_columns.rs", "src/hashlife/arena/prepared_columns.rs"),
    PREPARED_SEGMENT => ("prepared_segment.rs", "src/hashlife/arena/prepared_segment.rs"),
    GC => ("gc.rs", "src/hashlife/gc.rs"),
    ROOT_WALK => ("root_walk.rs", "src/hashlife/gc/root_walk.rs"),
    SHAPE_MARK => ("shape_mark.rs", "src/hashlife/gc/shape_mark.rs"),
    SESSION_SOURCE => ("hashlife_session.rs", "src/hashlife/session.rs"),
    ERRORS => ("session_errors.rs", "src/hashlife/session/session_errors.rs"),
    STREAM => ("reserved_step.rs", "src/hashlife/session/collection/reserved_step.rs"),
    PREFLIGHT => ("join_preflight.rs", "src/hashlife/node/join_preflight.rs"),
    MANDATORY => ("mandatory.rs", "src/hashlife/memory/mandatory.rs"),
    DISCOVERY_ARENA => ("discovery_arena.rs", "src/hashlife/scheduler/discovery/arena.rs"),
    MEMORY => ("memory.rs", "src/hashlife/memory.rs"),
    BATCH_PREPARE => ("batch_prepare.rs", "src/hashlife/memory/batch_prepare.rs"),
    MANDATORY_NODES => ("mandatory_nodes.rs", "src/hashlife/memory/mandatory_nodes.rs"),
    OWNER => ("tail_advance.rs", "src/hashlife/session/collection/tail_advance.rs"),
    CACHE_LIFECYCLE => ("cache_lifecycle.rs", "src/hashlife/cache_lifecycle.rs"),
    CONVERSION => ("conversion.rs", "src/hashlife/session/conversion.rs"),
    SHAPES => ("shapes.rs", "src/hashlife/canonical/shapes.rs"),
    D4_STORE => ("d4_store.rs", "src/hashlife/canonical/d4_store.rs"),
    SHAPE_INDEX => ("shape_index.rs", "src/hashlife/canonical/shape_index.rs"),
    KERNELS => ("kernels.rs", "src/hashlife/kernels.rs"),
    D4_TILE => ("d4_tile.rs", "src/hashlife/kernels/d4_tile.rs"),
    D4_INTERN => ("d4_intern.rs", "src/hashlife/canonical/d4_intern.rs"),
    JUMP_COLLECTION => ("jump_collection.rs", "src/hashlife/session/collection/jump_entry.rs"),
    JUMP_ERROR => ("jump_error.rs", "src/hashlife/session/collection/advance_error.rs"),
    JUMP_CANCELLATION => ("jump_cancellation.rs", "src/hashlife/session/cancellation.rs"),
    PRESSURE_RETRY => ("pressure_retry.rs", "src/hashlife/session/pressure_retry.rs"),
    MEMORY_LIFETIME => ("memory_lifetime.rs", "src/hashlife/memory/lifetime.rs"),
    TRANSFORM_GROWTH => ("transform_growth.rs", "src/hashlife/memory/transform_growth.rs"),
    DENSE_EXTINCTION => ("dense_extinction.rs", "src/hashlife/scheduler/discovery/h2_empty.rs"),
    MARKED_PARENT => ("marked_parent.rs", "src/hashlife/session/marked_parent.rs"),
    PLANAR_TICK => ("planar_tick.rs", "src/hashlife/session/planar_tick.rs"),
    PARENT_POLYNOMIAL => ("parent_polynomial.rs", "src/hashlife/session/parent_polynomial.rs"),
    MORTON => ("morton.rs", "src/hashlife/morton.rs"),
    TILE_LAYOUT => ("tile_layout.rs", "src/hashlife/tile_layout.rs"),
    THROUGH_SESSION => ("through_session.rs", "src/hashlife/session/through_seam.rs"),
    DISCONNECTED_ATLAS => ("disconnected_atlas.rs", "src/hashlife/session/disconnected_atlas.rs"),
    COMPACT_MITER => ("compact_miter.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs"),
    HERMITE_WIRE => ("hermite_wire.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs"),
    WIDE_MITER_SOURCE => ("wide_miter_source.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/wide_miter_source.rs"),
    PARENT_EMPTY_PEER => ("parent_empty_peer.rs", "src/hashlife/scheduler/packed_parent/parent_extinction/empty_peer.rs"),
    PARENT_EXTINCTION => ("parent_extinction.rs", "src/hashlife/scheduler/packed_parent/parent_extinction.rs"),
    PARENT_EXTINCTION_SHARED_EXTERIOR => ("parent_extinction_shared_exterior.rs", "src/hashlife/scheduler/packed_parent/parent_extinction/shared_exterior.rs"),
    CORRELATED => ("correlated.rs", "src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire/correlated.rs"),
    PARENT_MITER => ("parent_miter.rs", "src/hashlife/scheduler/discovery/parent_miter.rs"),
    CONSTRAINT_WAVE => ("constraint_wave.rs", "src/hashlife/scheduler/discovery/constraint_wave.rs"),
    STEP0 => ("step0.rs", "src/hashlife/scheduler/discovery/step0.rs"),
    PERIODIC_SOURCE => ("periodic_source.rs", "src/hashlife/session/periodic_source.rs"),
}

/// Validate declarations against the complete NUL-delimited Git index inventory.
pub fn validate_inventory(data: &[u8], donors: &[Donor]) -> Result<(), String> {
    if !data.is_empty() && !data.ends_with(&[0]) {
        return Err("truncated Git inventory".into());
    }
    let mut records = std::collections::HashMap::new();
    for record in data.split(|byte| *byte == 0).filter(|r| !r.is_empty()) {
        let tab = record
            .iter()
            .position(|byte| *byte == b'\t')
            .ok_or("malformed Git inventory")?;
        let (metadata, rest) = record.split_at(tab);
        records
            .entry(&rest[1..])
            .or_insert_with(Vec::new)
            .push(metadata);
    }
    let mut aliases = HashSet::new();
    let mut paths = HashSet::new();
    for donor in donors {
        if donor.alias.starts_with('.')
            || donor.alias.is_empty()
            || !donor
                .alias
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            || !aliases.insert(donor.alias)
            || !paths.insert(donor.path)
            || !Path::new(donor.path)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err("ambiguous or invalid donor declaration".into());
        }
        let entries = records
            .get(donor.path.as_bytes())
            .ok_or_else(|| format!("untracked donor: {}", donor.path))?;
        if entries.len() != 1 {
            return Err(format!("ambiguous index donor: {}", donor.path));
        }
        let fields: Vec<_> = entries[0].split(|b| *b == b' ').collect();
        if fields.len() != 3
            || ![b"100644".as_slice(), b"100755".as_slice()].contains(&fields[0])
            || ![40, 64].contains(&fields[1].len())
            || !fields[1].iter().all(u8::is_ascii_hexdigit)
            || fields[2] != b"0"
        {
            return Err(format!("unresolved or non-regular donor: {}", donor.path));
        }
    }
    Ok(())
}

/// Refuse donors whose index, checked-out and compiled bytes do not match HEAD.
/// Git-less source archives, uncommitted donor changes and CRLF conversion refuse.
pub fn validate(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    validate_selected(root, DONORS)
}

/// Validate tracked membership and regular-file ownership without requiring clean bytes.
pub fn validate_membership(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    validate_membership_selected(root, DONORS)
}

/// Apply the membership check to an explicit catalog.
pub fn validate_membership_selected(
    root: &Path,
    donors: &[Donor],
) -> Result<(), Box<dyn std::error::Error>> {
    membership_index(root, donors).map(|_| ())
}

/// Validate an explicit catalog using the same HEAD and source-byte policy.
pub fn validate_selected(root: &Path, donors: &[Donor]) -> Result<(), Box<dyn std::error::Error>> {
    let output = membership_index(root, donors)?;
    validate_head(root, donors, &output)
}

fn membership_index(root: &Path, donors: &[Donor]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let output = git_output(root, &["ls-files", "--stage", "-z"])?;
    validate_inventory(&output, donors)?;
    for donor in donors {
        let mut path = root.to_path_buf();
        for component in Path::new(donor.path).components() {
            path.push(component);
            if std::fs::symlink_metadata(&path)?.file_type().is_symlink() {
                return Err(format!("symlink donor: {}", donor.path).into());
            }
        }
        if !std::fs::symlink_metadata(path)?.file_type().is_file() {
            return Err(format!("non-regular donor: {}", donor.path).into());
        }
    }
    Ok(output)
}

fn git_command(root: &Path) -> Command {
    let mut command = Command::new("git");
    command.current_dir(root).env("GIT_NO_REPLACE_OBJECTS", "1");
    for key in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ] {
        command.env_remove(key);
    }
    command
}

fn git_output(root: &Path, args: &[&str]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let output = git_command(root).args(args).output()?;
    if !output.status.success() {
        return Err(format!("git failed: {args:?}").into());
    }
    Ok(output.stdout)
}

fn validate_head(
    root: &Path,
    donors: &[Donor],
    index: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::process::Stdio;
    let top = git_output(root, &["rev-parse", "--show-toplevel"])?;
    if std::fs::canonicalize(std::str::from_utf8(&top)?.trim())? != std::fs::canonicalize(root)? {
        return Err("Git root differs from donor root".into());
    }
    validate_inventory(index, donors)?;
    let head = git_output(root, &["rev-parse", "--verify", "HEAD^{commit}"])?;
    let commit = std::str::from_utf8(&head)?.trim();
    if ![40, 64].contains(&commit.len()) || !commit.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid HEAD commit".into());
    }
    let tree = git_output(root, &["ls-tree", "-rz", "--full-tree", commit])?;
    let mut tree_entries = std::collections::HashMap::new();
    for record in tree.split(|b| *b == 0).filter(|r| !r.is_empty()) {
        let tab = record
            .iter()
            .position(|b| *b == b'\t')
            .ok_or("malformed tree")?;
        let fields: Vec<_> = record[..tab].split(|b| *b == b' ').collect();
        if fields.len() != 3 {
            return Err("malformed tree entry".into());
        }
        if tree_entries
            .insert(&record[tab + 1..], (fields[0], fields[1], fields[2]))
            .is_some()
        {
            return Err("ambiguous tree entry".into());
        }
    }
    let mut index_entries = std::collections::HashMap::new();
    for record in index.split(|b| *b == 0).filter(|r| !r.is_empty()) {
        let tab = record
            .iter()
            .position(|b| *b == b'\t')
            .ok_or("malformed index")?;
        let fields: Vec<_> = record[..tab].split(|b| *b == b' ').collect();
        if fields.len() != 3 {
            return Err("malformed index entry".into());
        }
        if donors
            .iter()
            .any(|donor| donor.path.as_bytes() == &record[tab + 1..])
            && index_entries
                .insert(&record[tab + 1..], (fields[0], fields[1], fields[2]))
                .is_some()
        {
            return Err("ambiguous index entry".into());
        }
    }
    let mut objects = Vec::with_capacity(donors.len());
    for donor in donors {
        let (mode, kind, oid) = tree_entries
            .get(donor.path.as_bytes())
            .ok_or("donor absent from HEAD")?;
        let (index_mode, index_oid, stage) = index_entries
            .get(donor.path.as_bytes())
            .ok_or("donor absent from index")?;
        if *kind != b"blob" || *stage != b"0" || mode != index_mode || oid != index_oid {
            return Err(format!("donor index differs from HEAD: {}", donor.path).into());
        }
        objects.push((donor, *oid));
    }
    let mut child = git_command(root)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // Git diagnostics must not interleave with the libtest result stream.
    // Drain concurrently, keeping only a bounded prefix for errors.
    let mut diagnostics = child.stderr.take().ok_or("missing Git diagnostics")?;
    let reader = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut prefix = Vec::new();
        diagnostics.by_ref().take(4096).read_to_end(&mut prefix)?;
        std::io::copy(&mut diagnostics, &mut std::io::sink())?;
        Ok(prefix)
    });
    let mut input = child.stdin.take().ok_or("missing Git input")?;
    let mut output = BufReader::new(child.stdout.take().ok_or("missing Git output")?);
    let mut requests = Vec::new();
    for (_, oid) in &objects {
        requests.extend_from_slice(oid);
        requests.push(b'\n');
    }
    // Write the complete bounded request concurrently with reading; neither pipe
    // can block the other when a repository contains large donor blobs.
    let writer = std::thread::spawn(move || input.write_all(&requests));
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        for (donor, oid) in objects {
            let mut header = String::new();
            output.read_line(&mut header)?;
            let fields: Vec<_> = header.split_ascii_whitespace().collect();
            if fields.len() != 3 || fields[0].as_bytes() != oid || fields[1] != "blob" {
                return Err("invalid Git blob header".into());
            }
            let len: usize = fields[2].parse()?;
            if len != donor.source.len() {
                return Err(format!("donor blob length differs: {}", donor.path).into());
            }
            let mut bytes = vec![0; len];
            output.read_exact(&mut bytes)?;
            let mut terminator = [0];
            output.read_exact(&mut terminator)?;
            if terminator != *b"\n"
                || bytes != donor.source.as_bytes()
                || std::fs::read(root.join(donor.path))? != bytes
            {
                return Err(format!("donor bytes differ from HEAD: {}", donor.path).into());
            }
        }
        Ok(())
    })();
    drop(output);
    // Close the peer before joining a writer blocked on a rejected request.
    // Defer any termination error until the child and both pipes are reaped.
    let mut termination = result.is_err().then(|| child.kill());
    let written = writer.join().map_err(|_| "Git request writer panicked");
    if termination.is_none() && !matches!(&written, Ok(Ok(()))) {
        termination = Some(child.kill());
    }
    let status = child.wait();
    let prefix = reader
        .join()
        .map_err(|_| "Git diagnostic reader panicked")??;
    let status = status?;
    if let Some(Err(error)) = termination {
        return Err(format!("Git blob reader termination failed: {error} (exit {status})").into());
    }
    result?;
    written??;
    if !status.success() {
        return Err(format!(
            "Git blob read failed: {status}: {}",
            String::from_utf8_lossy(&prefix)
        )
        .into());
    }
    if git_output(root, &["rev-parse", "--verify", "HEAD^{commit}"])? != head
        || git_output(root, &["ls-files", "--stage", "-z"])? != index
    {
        return Err("Git identity changed during donor validation".into());
    }
    Ok(())
}
