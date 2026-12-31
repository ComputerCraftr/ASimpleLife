use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_TEMPORARY: AtomicU64 = AtomicU64::new(0);

struct Temporary {
    directory: PathBuf,
    snapshot: PathBuf,
}

impl Drop for Temporary {
    fn drop(&mut self) {
        for (path, result) in [
            (&self.snapshot, fs::remove_file(&self.snapshot)),
            (&self.directory, fs::remove_dir(&self.directory)),
        ] {
            if let Err(error) = result
                && error.kind() != std::io::ErrorKind::NotFound
            {
                crate::tui::report_cleanup(format_args!(
                    "cannot remove {}: {error}",
                    path.display()
                ));
            }
        }
    }
}

/// Commit a snapshot through a uniquely created file in the same directory.
#[cfg(test)]
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_atomic_stream(path, |writer| {
        writer.write_all(bytes).map_err(|error| error.to_string())
    })
}

pub(in crate::tui) fn write_atomic_stream(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<(), String>,
) -> Result<(), String> {
    write_atomic_with_sequence(
        path,
        write,
        || Ok(()),
        || NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed),
    )
}

pub(in crate::tui) fn with_cancellable_writer<T>(
    writer: &mut dyn Write,
    cancelled: &AtomicBool,
    write: impl FnOnce(&mut dyn Write) -> Result<T, String>,
) -> Result<T, String> {
    struct Checked<'a> {
        inner: &'a mut dyn Write,
        cancelled: &'a AtomicBool,
    }
    impl Write for Checked<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.cancelled.load(Ordering::Relaxed) {
                return Err(std::io::Error::other("save cancelled"));
            }
            self.inner.write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }
    write(&mut Checked {
        inner: writer,
        cancelled,
    })
}

pub(in crate::tui) fn write_atomic_cancellable(
    path: &Path,
    cancelled: &AtomicBool,
    write: impl FnOnce(&mut dyn Write) -> Result<(), String>,
) -> Result<(), String> {
    write_atomic_with_sequence(
        path,
        |writer| with_cancellable_writer(writer, cancelled, write),
        || {
            if cancelled.load(Ordering::Relaxed) {
                Err("save cancelled".into())
            } else {
                Ok(())
            }
        },
        || NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed),
    )
}

fn write_atomic_with_sequence(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<(), String>,
    check: impl Fn() -> Result<(), String>,
    mut next_sequence: impl FnMut() -> u64,
) -> Result<(), String> {
    let mut write = Some(write);
    let file_name = path
        .file_name()
        .ok_or_else(|| "save path must name a file".to_string())?;
    for _ in 0..128 {
        let sequence = next_sequence();
        let temporary_name = format!(".asimplelife-save-{}-{sequence}", std::process::id());
        if file_name
            .as_encoded_bytes()
            .eq_ignore_ascii_case(temporary_name.as_bytes())
        {
            continue;
        }
        let directory = path.with_file_name(temporary_name);
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        match builder.create(&directory) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("failed to create snapshot directory: {error}")),
        }
        let temporary = Temporary {
            snapshot: directory.join("snapshot"),
            directory,
        };
        let file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary.snapshot)
        {
            Ok(file) => file,
            Err(error) => return Err(format!("failed to create temporary snapshot: {error}")),
        };
        let mut writer = BufWriter::new(file);
        write.take().ok_or("snapshot writer already used")?(&mut writer)?;
        writer
            .flush()
            .map_err(|error| format!("failed to write temporary snapshot: {error}"))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|error| format!("failed to sync temporary snapshot: {error}"))?;
        drop(writer);
        check()?;
        fs::rename(&temporary.snapshot, path)
            .map_err(|error| format!("failed to commit snapshot: {error}"))?;
        return Ok(());
    }
    Err("failed to create a unique temporary snapshot".to_string())
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::write_atomic_with_sequence;
    use super::{NEXT_TEMPORARY, Ordering, PathBuf, fs, write_atomic, write_atomic_cancellable};
    use crate::RequiredExt;

    fn directory() -> PathBuf {
        let sequence = NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "asimplelife-save-test-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).or_invariant("test directory");
        path
    }

    #[test]
    fn cancelled_stream_write_fails_without_retrying() {
        let dir = directory();
        let path = dir.join("saved.hldb");
        fs::write(&path, b"previous").or_invariant("previous content");
        let cancelled = std::sync::atomic::AtomicBool::new(true);
        let result = write_atomic_cancellable(&path, &cancelled, |writer| {
            writer
                .write_all(b"candidate")
                .map_err(|error| error.to_string())
        });
        assert!(result.is_err());
        assert_eq!(
            fs::read(&path).or_invariant("original survives"),
            b"previous"
        );
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }

    #[test]
    fn cancelled_stream_does_not_replace_destination() {
        let dir = directory();
        let path = dir.join("saved.hldb");
        fs::write(&path, b"previous").or_invariant("previous content");
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let result = write_atomic_cancellable(&path, &cancelled, |writer| {
            writer
                .write_all(b"candidate")
                .map_err(|error| error.to_string())?;
            cancelled.store(true, Ordering::Relaxed);
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(
            fs::read(&path).or_invariant("original survives"),
            b"previous"
        );
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }

    #[test]
    fn overlapping_saves_commit_one_complete_snapshot() {
        let dir = directory();
        let path = dir.join("snapshot");
        let left = vec![b'a'; 8192];
        let right = vec![b'b'; 8192];
        std::thread::scope(|scope| {
            scope.spawn(|| write_atomic(&path, &left).or_invariant("first save"));
            scope.spawn(|| write_atomic(&path, &right).or_invariant("second save"));
        });
        let result = fs::read(&path).or_invariant("committed snapshot");
        assert!(result == left || result == right);
        assert_eq!(fs::read_dir(&dir).or_invariant("directory").count(), 1);
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }

    #[cfg(unix)]
    #[test]
    fn existing_temporary_symlink_is_never_followed() {
        use std::os::unix::fs::symlink;

        let dir = directory();
        let destination = dir.join("snapshot");
        let target = dir.join("untouched");
        fs::write(&target, b"original").or_invariant("target");
        let collision = dir.join(format!(".asimplelife-save-{}-0", std::process::id()));
        symlink(&target, &collision).or_invariant("collision symlink");
        let mut sequence = 0;
        write_atomic_with_sequence(
            &destination,
            |writer| {
                writer
                    .write_all(b"snapshot")
                    .map_err(|error| error.to_string())
            },
            || Ok(()),
            || {
                let current = sequence;
                sequence += 1;
                current
            },
        )
        .or_invariant("save after collision");
        assert_eq!(fs::read(&target).or_invariant("target"), b"original");
        assert_eq!(fs::read(&destination).or_invariant("snapshot"), b"snapshot");
        assert!(
            fs::symlink_metadata(collision)
                .or_invariant("collision")
                .file_type()
                .is_symlink()
        );
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }

    #[cfg(unix)]
    #[test]
    fn save_works_at_the_common_filename_length_limit() {
        let dir = directory();
        let destination = dir.join("a".repeat(255));
        write_atomic(&destination, b"snapshot").or_invariant("save long filename");
        assert_eq!(fs::read(destination).or_invariant("snapshot"), b"snapshot");
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }

    #[test]
    fn failed_commit_removes_temporary_file() {
        let dir = directory();
        let destination = dir.join("existing-directory");
        fs::create_dir(&destination).or_invariant("destination directory");
        assert!(write_atomic(&destination, b"snapshot").is_err());
        assert_eq!(fs::read_dir(&dir).or_invariant("directory").count(), 1);
        fs::remove_dir_all(dir).or_invariant("cleanup");
    }
}
