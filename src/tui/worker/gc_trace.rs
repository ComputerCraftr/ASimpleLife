use super::*;

/// An opt-in diagnostic trace, disabled in ordinary worker execution.
pub(super) struct GcTrace {
    enabled: bool,
    announced: bool,
    release_announced: bool,
    sequence: u64,
}

impl GcTrace {
    pub(super) fn new() -> Self {
        Self {
            enabled: std::env::var_os("ASL_TRACE_GC_PENDING").is_some(),
            announced: false,
            release_announced: false,
            sequence: 0,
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
        }
    }

    pub(super) fn reset(&mut self) {
        self.announced = false;
        self.release_announced = false;
    }

    pub(super) fn yield_once(&self) {
        if self.enabled {
            thread::sleep(Duration::from_millis(1));
        } else {
            thread::yield_now();
        }
    }
}
