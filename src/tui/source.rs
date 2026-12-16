use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Cursor, Read};
#[cfg(windows)]
use std::path::Path;

use crate::app::initial_grid;
use crate::cli::Config;
use crate::engine::SimulationSession;
use crate::hashlife::HashLifeLimits;
use crate::persistence::{
    PersistenceFormat, deserialize_life_grid_from_reader, read_format_header, read_rle,
};

use super::protocol::PreparedSource;

#[cfg(feature = "pooled-loader-scratch")]
mod bounded;
#[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
use bounded::trace_bounded;
#[cfg(feature = "pooled-loader-scratch")]
use bounded::{BoundedGridSource, GridPoll};

mod save;
pub(super) use save::{write_atomic_cancellable, write_atomic_stream};

pub(super) fn encode_session_rle(
    session: &mut SimulationSession,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<Vec<u8>, String> {
    // Only the bounded encoded file crosses into the background save worker.
    let mut bytes = Vec::new();
    if save::with_cancellable_writer(&mut bytes, cancelled, |writer| session.write_rle(writer))? {
        Ok(bytes)
    } else {
        Err("no state loaded".into())
    }
}

pub fn prepare_config_source(config: &Config) -> Result<PreparedSource, String> {
    prepare_observed(config, |_| {})
}

pub(super) fn prepare_observed(
    config: &Config,
    mut edge: impl FnMut(bool),
) -> Result<PreparedSource, String> {
    let mut prepared = prepare_initial_source(config)?;
    #[cfg(feature = "future-memory-audit")]
    prepared.session.trace_hashlife_memory("loaded");
    if let Some(target) = config.target_generation {
        advance_source_to(&mut prepared, target, &mut edge)?;
    }
    Ok(prepared)
}

fn prepare_initial_source(config: &Config) -> Result<PreparedSource, String> {
    if let Some(path) = config.load.as_deref() {
        prepare_file_with_limits(path, config.hashlife_limits)
    } else if let Some(request) = &config.qft {
        let board = crate::bf::qft_board::compile(request)?;
        prepare_hashlife_file("QFT CPU", config.hashlife_limits, |session| {
            session.load_hashlife_macrocell_reader(board.as_slice())
        })
    } else {
        prepare_grid(
            initial_grid(config)?,
            config.pattern.clone(),
            0,
            config.hashlife_limits,
        )
    }
}

fn advance_source_to(
    prepared: &mut PreparedSource,
    target: u64,
    edge: &mut impl FnMut(bool),
) -> Result<(), String> {
    let current = prepared.session.hashlife_generation();
    if target < current {
        return Err(format!(
            "target generation {target} is before loaded generation {current}"
        ));
    }
    edge(true);
    let outcome = prepared.session.advance_hashlife_root(target - current);
    edge(false);
    #[cfg(feature = "future-memory-audit")]
    prepared.session.trace_hashlife_memory("target");
    outcome.map_err(|error| format!("failed to reach target generation {target}: {error:?}"))?;
    Ok(())
}

pub fn prepare_named_source(name: &str, config: &Config) -> Result<PreparedSource, String> {
    let name = name.trim();
    let mut named_config = config.clone();
    named_config.pattern = name.to_string();
    let grid = initial_grid(&named_config)?;
    prepare_grid(grid, name.to_string(), 0, config.hashlife_limits)
}

pub fn prepare_file_source(path: &str) -> Result<PreparedSource, String> {
    prepare_file_with_limits(path, HashLifeLimits::default())
}

pub(super) fn prepare_file_with_limits(
    path: &str,
    limits: HashLifeLimits,
) -> Result<PreparedSource, String> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use nix::fcntl::OFlag;
        use std::os::unix::fs::OpenOptionsExt;

        // Open a pipe without waiting for a writer, then check the opened file.
        options.custom_flags(OFlag::O_NONBLOCK.bits());
    }
    #[cfg(windows)]
    if let Some(std::path::Component::Prefix(prefix)) = Path::new(path).components().next() {
        use std::path::Prefix;

        let device = match prefix.kind() {
            Prefix::DeviceNS(_) => true,
            Prefix::UNC(_, share) | Prefix::VerbatimUNC(_, share) | Prefix::Verbatim(share) => {
                share.as_encoded_bytes().eq_ignore_ascii_case(b"pipe")
            }
            _ => false,
        };
        if device {
            return Err(format!("source {path:?} must be a regular file"));
        }
    }
    let file = options
        .open(path)
        .map_err(|error| format!("failed to open {path:?}: {error}"))?;
    if !file
        .metadata()
        .map_err(|error| format!("failed to inspect {path:?}: {error}"))?
        .is_file()
    {
        return Err(format!("source {path:?} must be a regular file"));
    }
    prepare_file_reader(BufReader::new(file), path, limits)
}

fn prepare_file_reader(
    mut reader: impl BufRead,
    path: &str,
    limits: HashLifeLimits,
) -> Result<PreparedSource, String> {
    let (format, header) = read_format_header(&mut reader)
        .map_err(|error| format!("failed to read {path:?}: {error}"))?;
    let source = Cursor::new(header).chain(reader);
    match format {
        PersistenceFormat::HashLifeBinary => prepare_hashlife_file(path, limits, |session| {
            session.load_hashlife_binary_reader(source)
        }),
        PersistenceFormat::HashLifeSnapshot => prepare_hashlife_file(path, limits, |session| {
            session.load_hashlife_snapshot_reader(source)
        }),
        PersistenceFormat::Macrocell => prepare_hashlife_file(path, limits, |session| {
            session.load_hashlife_macrocell_reader(source)
        }),
        PersistenceFormat::LegacyLife106 | PersistenceFormat::Plaintext => {
            let grid =
                crate::legacy_life::read(source, format == PersistenceFormat::LegacyLife106)?;
            prepare_grid(grid, path.to_string(), 0, limits)
        }
        PersistenceFormat::Rle => {
            let pattern = read_rle(source).map_err(|error| error.to_string())?;
            prepare_grid(
                crate::bitgrid::BitGrid::from_cells(&pattern.cells),
                path.to_string(),
                pattern.generation,
                limits,
            )
        }
        PersistenceFormat::LifeGrid => {
            let grid =
                deserialize_life_grid_from_reader(source).map_err(|error| error.to_string())?;
            prepare_grid(grid, path.to_string(), 0, limits)
        }
    }
}

fn prepare_hashlife_file(
    path: &str,
    limits: HashLifeLimits,
    load: impl FnOnce(&mut SimulationSession) -> Result<(), crate::hashlife::HashLifeConversionError>,
) -> Result<PreparedSource, String> {
    let mut session = SimulationSession::with_hashlife_limits(limits);
    load(&mut session).map_err(|error| format!("failed to load {path:?}: {error:?}"))?;
    Ok(PreparedSource {
        session,
        label: path.to_string(),
    })
}

fn prepare_grid(
    grid: crate::bitgrid::BitGrid,
    label: String,
    generation: u64,
    limits: HashLifeLimits,
) -> Result<PreparedSource, String> {
    #[cfg(feature = "pooled-loader-scratch")]
    if generation == 0 && BoundedGridSource::can_start(&label, limits) {
        // Drop the bounded loader's stack frame before building a second
        // session. Both constructors together can exhaust the MSVC main stack.
        return match prepare_grid_bounded(grid, label, limits)? {
            GridAdmission::Ready(prepared) => Ok(*prepared),
            GridAdmission::Fallback(source) => {
                prepare_grid_exact(source.grid, source.label, 0, source.limits)
            }
        };
    }
    prepare_grid_exact(grid, label, generation, limits)
}

#[cfg(feature = "pooled-loader-scratch")]
enum GridAdmission {
    Ready(Box<PreparedSource>),
    Fallback(bounded::GridFallback),
}

// The CLI is synchronous, but each preparation step retains the same bounded
// cursor used by the bounded grid owner. A refused admission restores the
// original source and continues through the existing exact loader.
#[cfg(feature = "pooled-loader-scratch")]
#[inline(never)]
fn prepare_grid_bounded(
    grid: crate::bitgrid::BitGrid,
    label: String,
    limits: HashLifeLimits,
) -> Result<GridAdmission, String> {
    let mut source = BoundedGridSource::new(grid, label, limits)?;
    #[cfg(feature = "future-memory-audit")]
    trace_bounded("started");
    loop {
        match source.poll() {
            GridPoll::Pending => {}
            GridPoll::Ready(prepared) => return Ok(GridAdmission::Ready(prepared)),
            GridPoll::Fallback(fallback) => {
                return Ok(GridAdmission::Fallback(fallback));
            }
            GridPoll::Failed(error) => return Err(error),
        }
    }
}

fn prepare_grid_exact(
    grid: crate::bitgrid::BitGrid,
    label: String,
    generation: u64,
    limits: HashLifeLimits,
) -> Result<PreparedSource, String> {
    let mut session = SimulationSession::with_hashlife_limits(limits);
    session
        .try_load_hashlife_state_at_generation(&grid, generation)
        .map_err(|error| format!("failed to embed source in HashLife: {error:?}"))?;
    Ok(PreparedSource { session, label })
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::prepare_file_source;
    use super::{
        BufReader, Config, HashLifeLimits, initial_grid, prepare_config_source,
        prepare_file_reader, prepare_named_source,
    };
    use crate::RequiredExt;
    use std::fs::{self, File};

    #[cfg(unix)]
    #[test]
    fn open_rejects_a_pipe_without_waiting_for_a_writer() {
        use nix::sys::stat::Mode;
        use nix::unistd::mkfifo;

        let path = std::env::temp_dir().join(format!("asimplelife-pipe-{}", std::process::id()));
        let _ = fs::remove_file(&path);
        mkfifo(&path, Mode::S_IRUSR | Mode::S_IWUSR).or_invariant("test pipe");
        let name = path.to_str().or_invariant("UTF-8 test path").to_string();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(prepare_file_source(&name).err());
        });
        let result = receiver.recv_timeout(std::time::Duration::from_secs(2));
        fs::remove_file(path).or_invariant("remove test pipe");
        let error = result.or_invariant("open must not wait for a writer");
        assert!(error.is_some_and(|error| error.contains("must be a regular file")));
    }

    #[test]
    fn random_named_seed_matches_startup() {
        let config = Config {
            pattern: "random".into(),
            seed: 17,
            width: 48,
            height: 24,
            ..Config::default()
        };
        let expected = initial_grid(&config).or_invariant("random source");
        let mut prepared = prepare_named_source("random", &config).or_invariant("random seed");
        let actual = prepared
            .session
            .sample_hashlife_state_grid(crate::hashlife::GridExtractionPolicy::FullGridIfUnder {
                max_population: 100_000,
                max_chunks: 100_000,
                max_bounds_span: 100_000,
            })
            .or_invariant("sample random seed");
        assert_eq!(actual, expected);
    }

    #[test]
    fn named_source_rejects_unknown_seed_without_touching_a_session() {
        let error = prepare_named_source("not-a-life-seed", &Config::default())
            .err()
            .or_invariant("unknown seed should fail preparation");
        assert!(
            error.contains("unknown Life seed"),
            "unexpected preparation error: {error}"
        );
    }

    #[test]
    fn config_source_reaches_requested_generation_before_publication() {
        let config = Config {
            pattern: "block".to_string(),
            target_generation: Some(1_000),
            ..Config::default()
        };
        let prepared = prepare_config_source(&config).or_invariant("block should prepare");
        assert_eq!(prepared.session.hashlife_generation(), 1_000);
    }

    #[test]
    fn open_reader_keeps_the_original_file_if_the_path_is_replaced() {
        let directory = std::env::temp_dir().join(format!(
            "asimplelife-source-identity-{}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).or_invariant("fixture directory");
        let path = directory.join("source");
        let replacement = directory.join("replacement");
        fs::write(&path, b"# life-grid v1\n0 0\n").or_invariant("original source");
        fs::write(&replacement, b"not a persistence file\n").or_invariant("replacement source");
        let opened = File::open(&path).or_invariant("open original source");
        fs::rename(&replacement, &path).or_invariant("replace source path");
        let prepared =
            prepare_file_reader(BufReader::new(opened), "source", HashLifeLimits::default())
                .or_invariant("open handle should retain original source");
        assert_eq!(
            prepared.session.hashlife_population_count(),
            Some(crate::hashlife::PopulationCount::Exact(1))
        );
        fs::remove_dir_all(directory).or_invariant("cleanup");
    }

    #[test]
    fn snapshot_target_is_absolute_not_relative_to_saved_generation() {
        let mut saved =
            prepare_named_source("block", &Config::default()).or_invariant("block should prepare");
        saved
            .session
            .advance_hashlife_root(100)
            .or_invariant("saved block should advance");
        let snapshot = saved
            .session
            .export_hashlife_snapshot_owned()
            .or_invariant("snapshot should export")
            .or_invariant("prepared source should be loaded");
        let path = std::env::temp_dir().join(format!(
            "asimplelife-tui-source-{}-100.hls",
            std::process::id()
        ));
        fs::write(&path, snapshot.as_bytes()).or_invariant("snapshot fixture should write");
        let config = Config {
            load: Some(
                path.to_str()
                    .or_invariant("temporary path should be UTF-8")
                    .to_string(),
            ),
            target_generation: Some(1_000),
            ..Config::default()
        };

        let prepared = prepare_config_source(&config).or_invariant("snapshot should prepare");
        let _ = fs::remove_file(path);
        assert_eq!(prepared.session.hashlife_generation(), 1_000);
    }
}
