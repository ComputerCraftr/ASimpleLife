use super::{Duration, Sender, WorkerEvent, thread};

/// An opt-in diagnostic trace, disabled in ordinary worker execution.
pub(super) struct GcTrace {
    enabled: bool,
    announced: bool,
    release_announced: bool,
    sequence: u64,
    unthrottle_file: Option<std::path::PathBuf>,
    unthrottled: bool,
}

impl GcTrace {
    pub(super) fn new() -> Self {
        Self {
            enabled: std::env::var_os("ASL_TRACE_GC_PENDING").is_some(),
            announced: false,
            release_announced: false,
            sequence: 0,
            unthrottle_file: std::env::var_os("ASL_TRACE_GC_UNTHROTTLE_FILE").map(Into::into),
            unthrottled: false,
        }
    }

    pub(super) fn announce(
        &mut self,
        events: &Sender<WorkerEvent>,
        origin: Option<(i64, i64)>,
        dimensions: (usize, usize),
        reclaiming: bool,
        released_bytes: usize,
    ) {
        if self.enabled && reclaiming && !self.announced {
            self.sequence = self.sequence.saturating_add(1);
            let anchor = origin.map(|(x, y)| {
                (
                    i128::from(x) + (dimensions.0 / 2) as i128,
                    i128::from(y) + dimensions.1 as i128,
                )
            });
            let _ = events.send(WorkerEvent::CommandCompleted(format!(
                "GC_PENDING_{} anchor={anchor:?}",
                self.sequence
            )));
            self.announced = true;
        }
        if self.enabled && released_bytes != 0 && !self.release_announced {
            let _ = events.send(WorkerEvent::CommandCompleted(format!(
                "GC_RELEASED_{released_bytes}"
            )));
            self.release_announced = true;
            // The file-controlled trace follows one collection to release.
            // Subsequent advances can otherwise overwrite this measurement
            // with a new pending notice before the terminal even redraws.
            if self.unthrottled {
                self.enabled = false;
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.announced = false;
        self.release_announced = false;
    }

    pub(super) fn yield_once(&mut self) {
        if self
            .unthrottle_file
            .as_ref()
            .is_some_and(|path| path.exists())
        {
            self.unthrottled = true;
            self.unthrottle_file = None;
        }
        if self.enabled && !self.unthrottled {
            thread::sleep(Duration::from_millis(1));
        } else {
            thread::yield_now();
        }
    }
}
