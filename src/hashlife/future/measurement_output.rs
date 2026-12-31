//! Local, ignored storage for opt-in future measurements.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("evidence/future-measurements")
}

pub(super) fn report_path(override_env: &str, name: &str) -> PathBuf {
    std::env::var_os(override_env)
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(name))
}

pub(super) fn write_report(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary_name = path
        .file_name()
        .ok_or_else(|| format!("invalid report path: {}", path.display()))?
        .to_os_string();
    temporary_name.push(format!(".{}.tmp", std::process::id()));
    let temporary = parent.join(temporary_name);
    fs::create_dir_all(parent).map_err(|error| {
        format!(
            "cannot create report directory {}: {error}",
            parent.display()
        )
    })?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("cannot create report {}: {error}", temporary.display()))?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let published = written.and_then(|()| publish_new_report(&temporary, path));
    if let Err(error) = &published
        && let Err(cleanup) = fs::remove_file(&temporary)
        && cleanup.kind() != std::io::ErrorKind::NotFound
    {
        return Err(format!(
            "cannot finish report {}: {error}; staging cleanup failed: {cleanup}",
            path.display()
        ));
    }
    published.map_err(|error| format!("cannot finish report {}: {error}", path.display()))
}

fn publish_new_report(temporary: &Path, path: &Path) -> std::io::Result<()> {
    // Android app policies can deny hard links even in a writable directory.
    // Rename without replacement keeps both atomic publication and no-clobber.
    #[cfg(any(target_os = "android", target_os = "linux", target_os = "macos"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        use rustix::io::Errno;

        match renameat_with(CWD, temporary, CWD, path, RenameFlags::NOREPLACE) {
            Ok(()) => return Ok(()),
            // Retain the hard-link path on filesystems without exclusive rename.
            Err(Errno::NOSYS | Errno::INVAL | Errno::OPNOTSUPP) => {}
            Err(error) => return Err(error.into()),
        }
    }
    fs::hard_link(temporary, path)?;
    fs::remove_file(temporary)
}

#[test]
fn report_publication_preserves_previous_results() -> Result<(), String> {
    use crate::test_support::compiled_c::IsolatedProcessWorkspace;

    let workspace =
        IsolatedProcessWorkspace::create(&std::env::temp_dir().join("asl-report-tests"))
            .map_err(|error| error.to_string())?;
    let directory = workspace.path.join("reports");
    let report = directory.join("report.json");
    write_report(&report, b"first")?;
    assert!(write_report(&report, b"second").is_err());
    assert_eq!(
        fs::read(&report).map_err(|error| error.to_string())?,
        b"first"
    );
    assert_eq!(
        fs::read_dir(directory)
            .map_err(|error| error.to_string())?
            .count(),
        1
    );
    workspace.finish().map_err(|error| error.to_string())
}
