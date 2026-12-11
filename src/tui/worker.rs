#[cfg(test)]
use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use super::analysis::{AnalysisCoordinator, AnalysisStatus};

#[cfg(test)]
use crate::bitgrid::BitGrid;
use crate::engine::SimulationSession;
use crate::render::activity::ActiveFocus;
use crate::render::{ViewportController, ViewportMode};

use super::protocol::{
    ControlCommand, LatestValue, MAX_CONTINUOUS_QUANTUM, RenderSnapshot, SharedLatest,
    ViewportRequest, WorkerEvent, WorkerStatus, WorkerTuning,
};

const WORKER_IDLE_WAIT: Duration = Duration::from_millis(2);
const INITIAL_ADVANCE_CHUNK: u64 = 1 << 20;
const RESPONSIVE_ADVANCE_TIME: Duration = Duration::from_millis(16);

mod client;
#[cfg(feature = "resumable-gc")]
mod gc_trace;
mod presentation;
use presentation::{ObservationToken, Presentation};
#[cfg(test)]
mod navigation_tests;
use client::{CommandClient, Envelope, panic_message};

pub struct WorkerHandle {
    commands: Arc<CommandClient>,
    events: Receiver<WorkerEvent>,
    tuning: SharedLatest<WorkerTuning>,
    viewport: SharedLatest<ViewportRequest>,
    frames: SharedLatest<RenderSnapshot>,
    status: SharedLatest<WorkerStatus>,
    stop_requested: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn shutdown(mut self) -> Result<(), String> {
        self.stop_requested.store(true, Ordering::Relaxed);
        let _ = self.commands.send(ControlCommand::Shutdown);
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|panic| format!("simulation worker panicked: {}", panic_message(panic)))?;
        }
        Ok(())
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.stop_requested.store(true, Ordering::Relaxed);
        let _ = self.commands.send(ControlCommand::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct WorkerState {
    simulation: SimulationSession,
    source: String,
    source_revision: u64,
    running: bool,
    quantum: u64,
    interval: Duration,
    presentation: Presentation,
    status: String,
    analysis: AnalysisCoordinator,
    state_revision: u64,
    state_seq: u64,
    output: String,
    exact_advance: Option<(u64, Advance)>,
    save: Option<thread::JoinHandle<()>>,
}

impl WorkerState {
    fn observation(&self) -> ObservationToken {
        ObservationToken {
            source_revision: self.source_revision,
            state_revision: self.state_revision,
            generation: self.simulation.hashlife_generation(),
        }
    }

    fn save_active(&self) -> bool {
        self.save.as_ref().is_some_and(|save| !save.is_finished())
    }
}

pub fn start_worker(
    initial: super::protocol::PreparedSource,
    initial_quantum: u64,
    initial_interval_ms: u64,
) -> WorkerHandle {
    start_worker_with_analysis_limits(
        initial,
        initial_quantum,
        initial_interval_ms,
        super::analysis::AnalysisLimits::default(),
    )
}

pub(crate) fn start_worker_with_analysis_limits(
    initial: super::protocol::PreparedSource,
    initial_quantum: u64,
    initial_interval_ms: u64,
    analysis_limits: super::analysis::AnalysisLimits,
) -> WorkerHandle {
    let (command_tx, command_rx) = mpsc::channel::<Envelope>();
    let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
    let tuning = Arc::new(LatestValue::default());
    let viewport = Arc::new(LatestValue::default());
    let frames = Arc::new(LatestValue::default());
    let status = Arc::new(LatestValue::default());
    let worker_status = Arc::clone(&status);
    let pause_requested = Arc::new(AtomicBool::new(false));
    let stop_requested = Arc::new(AtomicBool::new(false));
    let worker_tuning = Arc::clone(&tuning);
    let worker_viewport = Arc::clone(&viewport);
    let worker_frames = Arc::clone(&frames);
    let command_client = Arc::new(CommandClient::new(command_tx, Arc::clone(&pause_requested)));
    let worker_client = Arc::clone(&command_client);
    let worker_stop = Arc::clone(&stop_requested);

    let thread = thread::spawn(move || {
        run_worker(
            initial,
            initial_quantum,
            initial_interval_ms,
            WorkerPorts {
                commands: command_rx,
                events: event_tx,
                tuning: worker_tuning,
                viewport: worker_viewport,
                frames: worker_frames,
                status: worker_status,
                command_client: worker_client,
                stop_requested: worker_stop,
                analysis_limits,
            },
        );
    });

    WorkerHandle {
        commands: command_client,
        events: event_rx,
        tuning,
        viewport,
        frames,
        status,
        stop_requested,
        thread: Some(thread),
    }
}

struct WorkerPorts {
    analysis_limits: super::analysis::AnalysisLimits,
    commands: Receiver<Envelope>,
    events: Sender<WorkerEvent>,
    tuning: SharedLatest<WorkerTuning>,
    viewport: SharedLatest<ViewportRequest>,
    frames: SharedLatest<RenderSnapshot>,
    status: SharedLatest<WorkerStatus>,
    command_client: Arc<CommandClient>,
    stop_requested: Arc<AtomicBool>,
}

fn run_worker(
    initial: super::protocol::PreparedSource,
    initial_quantum: u64,
    initial_interval_ms: u64,
    ports: WorkerPorts,
) {
    let WorkerPorts {
        analysis_limits,
        commands,
        events,
        tuning,
        viewport,
        frames,
        status,
        command_client,
        stop_requested,
    } = ports;
    let pause_requested = Arc::clone(&command_client.interrupt);
    let viewport_controller = match ViewportController::new(80, 20) {
        Ok(controller) => controller,
        Err(error) => {
            let _ = events.send(WorkerEvent::Error(error.to_string()));
            let _ = events.send(WorkerEvent::Stopped);
            return;
        }
    };
    let mut state = WorkerState {
        simulation: initial.session,
        source: initial.label,
        source_revision: 1,
        running: true,
        quantum: initial_quantum.clamp(1, MAX_CONTINUOUS_QUANTUM),
        interval: Duration::from_millis(initial_interval_ms.max(1)),
        presentation: Presentation::new(viewport_controller),
        status: "running".to_string(),
        analysis: AnalysisCoordinator::new(analysis_limits),
        state_revision: 1,
        state_seq: 0,
        output: String::new(),
        exact_advance: None,
        save: None,
    };
    let mut dirty = true;
    let mut last_tick = Instant::now();
    let mut continuous_advance: Option<Advance> = None;
    let mut waiting_save = None;
    #[cfg(feature = "resumable-gc")]
    let mut gc_trace = gc_trace::GcTrace::new();

    loop {
        #[cfg(feature = "resumable-gc")]
        let mut restored_viewport = false;
        #[cfg(feature = "resumable-gc")]
        if state.simulation.has_polled_advance() {
            gc_trace.announce(
                &events,
                state.presentation.viewport.origin(),
                state.presentation.viewport.dimensions(),
                state.simulation.polled_is_reclaiming(),
                state.simulation.polled_released_bytes(),
            );
            let next_viewport = viewport.take();
            if stop_requested.load(Ordering::Relaxed)
                || command_client.interrupt.load(Ordering::Relaxed)
                || next_viewport.is_some()
            {
                gc_trace.reset();
                state.simulation.cancel_polled_advance();
                if let Some(next) = next_viewport {
                    if !apply_viewport(&mut state, next) {
                        let _ = events.send(WorkerEvent::Error(state.status.clone()));
                    }
                    restored_viewport = true;
                    dirty = true;
                }
                if command_client.interrupt.load(Ordering::Relaxed) {
                    if let Some((request_id, advance)) = state.exact_advance.take() {
                        state.status = format!(
                            "interrupted after {} committed generations",
                            advance.completed
                        );
                        let _ = events.send(WorkerEvent::CommandCompleted(state.status.clone()));
                        let _ = events.send(WorkerEvent::Acknowledged { request_id });
                    }
                    continuous_advance = None;
                }
            } else {
                let Some(starting_generation) = state.simulation.polled_start_generation() else {
                    state.simulation.cancel_polled_advance();
                    continue;
                };
                if let Some((request_id, mut advance)) = state.exact_advance.take() {
                    let result = advance.step(
                        &mut state.simulation,
                        &command_client.pause,
                        &stop_requested,
                    );
                    if state.simulation.has_polled_advance() {
                        state.exact_advance = Some((request_id, advance));
                        gc_trace.yield_once();
                        continue;
                    }
                    match result {
                        Ok(false) => {
                            state.status = format!(
                                "advancing {}/{} generations",
                                advance.completed, advance.requested
                            );
                            state.exact_advance = Some((request_id, advance));
                        }
                        Ok(true) => {
                            state.status = format!(
                                "advanced {} of {} requested generation(s)",
                                advance.completed, advance.requested
                            );
                            let _ =
                                events.send(WorkerEvent::CommandCompleted(state.status.clone()));
                        }
                        Err(error) => {
                            state.status = format!("advance failed: {error}");
                            let _ = events.send(WorkerEvent::Error(error));
                        }
                    }
                    if state.exact_advance.is_none() {
                        let _ = events.send(WorkerEvent::Acknowledged { request_id });
                    }
                } else if let Some(mut advance) = continuous_advance.take() {
                    let result =
                        advance.step(&mut state.simulation, &pause_requested, &stop_requested);
                    if state.simulation.has_polled_advance() {
                        continuous_advance = Some(advance);
                        gc_trace.yield_once();
                        continue;
                    }
                    match result {
                        Ok(false) => continuous_advance = Some(advance),
                        Ok(true) => {
                            state.status = if advance.completed == advance.requested {
                                "running".to_string()
                            } else {
                                format!(
                                    "interrupted after {} committed generations",
                                    advance.completed
                                )
                            };
                            last_tick = Instant::now();
                        }
                        Err(error) => {
                            state.running = false;
                            state.status = format!("advance failed: {error}");
                            let _ = events.send(WorkerEvent::Error(error));
                            last_tick = Instant::now();
                        }
                    }
                } else {
                    state.simulation.cancel_polled_advance();
                }
                gc_trace.reset();
                // A completed owned operation may have committed generations;
                // the last published frame remains valid until this refresh.
                if state.simulation.hashlife_generation() != starting_generation {
                    let Some(revision) = state.state_revision.checked_add(1) else {
                        let _ = events.send(WorkerEvent::Error(
                            "worker revisions exhausted; no further state was committed".into(),
                        ));
                        break;
                    };
                    state.state_revision = revision;
                    state.presentation.pending = true;
                }
                dirty = true;
                restored_viewport = true;
            }
        }
        if stop_requested.load(Ordering::Relaxed) {
            break;
        }
        if state.state_seq == u64::MAX || state.state_revision == u64::MAX {
            let _ = events.send(WorkerEvent::Error(
                "worker revisions exhausted; no further state was committed".into(),
            ));
            break;
        }
        let before_generation = state.simulation.hashlife_generation();
        let before_source = state.source_revision;
        if let Some(next) = tuning.take() {
            state.quantum = next.quantum.clamp(1, MAX_CONTINUOUS_QUANTUM);
            state.interval = Duration::from_millis(next.interval_ms.max(1));
            continuous_advance = None;
            dirty = true;
        }
        #[cfg(feature = "resumable-gc")]
        let mut handled_input = restored_viewport;
        #[cfg(not(feature = "resumable-gc"))]
        let mut handled_input = false;
        if let Some(next) = viewport.take() {
            if !apply_viewport(&mut state, next) {
                let _ = events.send(WorkerEvent::Error(state.status.clone()));
            }
            dirty = true;
            handled_input = true;
        }

        // Ordered commands remain behind an exact advance until it completes
        // or is paused. Latest viewport intent can render between its slices.
        if state.exact_advance.is_none() && (waiting_save.is_none() || !state.save_active()) {
            match waiting_save.take().map_or_else(|| commands.try_recv(), Ok) {
                Ok(envelope)
                    if matches!(envelope.command, ControlCommand::Save(_))
                        && state.save_active() =>
                {
                    // Keep the save barrier in place without accumulating
                    // serialized snapshots or blocking presentation on I/O.
                    waiting_save = Some(envelope);
                    handled_input = true;
                }
                Ok(envelope) => {
                    let analysis_only = matches!(
                        envelope.command,
                        ControlCommand::Classify { .. }
                            | ControlCommand::CancelClassification
                            | ControlCommand::ConfigureAnalysis { .. }
                    );
                    let request_id = envelope.id;
                    command_client.acknowledge(request_id);
                    if handle_command(envelope, &mut state, &events, &stop_requested) {
                        break;
                    }
                    if state.exact_advance.is_none() {
                        let _ = events.send(WorkerEvent::Acknowledged { request_id });
                    }
                    handled_input = true;
                    dirty |= !analysis_only;
                }
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {}
            }
        }

        if !state.running || before_source != state.source_revision {
            continuous_advance = None;
        }
        if !handled_input && let Some((request_id, mut advance)) = state.exact_advance.take() {
            match advance.step(
                &mut state.simulation,
                &command_client.pause,
                &stop_requested,
            ) {
                Ok(false) => {
                    state.status = format!(
                        "advancing {}/{} generations",
                        advance.completed, advance.requested
                    );
                    state.exact_advance = Some((request_id, advance));
                }
                Ok(true) => {
                    state.status = format!(
                        "advanced {} of {} requested generation(s)",
                        advance.completed, advance.requested
                    );
                    let _ = events.send(WorkerEvent::CommandCompleted(state.status.clone()));
                }
                Err(error) => {
                    state.status = format!("advance failed: {error}");
                    let _ = events.send(WorkerEvent::Error(state.status.clone()));
                }
            }
            if state.exact_advance.is_none() {
                let _ = events.send(WorkerEvent::Acknowledged { request_id });
            }
            dirty = true;
        } else if !handled_input
            && state.running
            && waiting_save.is_none()
            && !pause_requested.load(Ordering::Relaxed)
            && (continuous_advance.is_some() || last_tick.elapsed() >= state.interval)
        {
            let mut advance = continuous_advance
                .take()
                .unwrap_or_else(|| Advance::new(state.quantum));
            match advance.step(&mut state.simulation, &pause_requested, &stop_requested) {
                Ok(false) => {
                    state.status = "running".to_string();
                    continuous_advance = Some(advance);
                }
                Ok(true) => {
                    state.status = if advance.completed == advance.requested {
                        "running".to_string()
                    } else {
                        format!(
                            "interrupted after {} committed generations",
                            advance.completed
                        )
                    };
                    // Interrupting a pacing quantum is not itself a run-state
                    // command. Preserve the prior state until its ordered
                    // Pause/Toggle arrives, otherwise Toggle would resume it.
                }
                Err(error) => {
                    state.running = false;
                    state.status = format!("advance failed: {error}");
                    let _ = events.send(WorkerEvent::Error(state.status.clone()));
                }
            }
            if continuous_advance.is_none() {
                last_tick = Instant::now();
            }
            dirty = true;
        }

        #[cfg(feature = "resumable-gc")]
        if state.simulation.has_polled_advance() {
            gc_trace.yield_once();
            continue;
        }
        if stop_requested.load(Ordering::Relaxed) {
            break;
        }

        if before_generation != state.simulation.hashlife_generation()
            || before_source != state.source_revision
        {
            let Some(revision) = state.state_revision.checked_add(1) else {
                let _ = events.send(WorkerEvent::Error("state revisions exhausted".into()));
                break;
            };
            state.state_revision = revision;
            state.presentation.pending = true;
        }
        let observation = state.observation();
        if state.presentation.pending
            && let Err(error) = state
                .presentation
                .prepare_sample(&mut state.simulation, observation)
        {
            state.presentation.pending = false;
            let _ = events.send(WorkerEvent::Error(error));
        }
        if state.presentation.pending && !stop_requested.load(Ordering::Relaxed) {
            let observation = state.observation();
            let base_revision = state.presentation.revision;
            let mut candidate = state.presentation.viewport.clone();
            let selection = state.presentation.focus.selection_checkpoint();
            match state.presentation.focus.refresh(
                &mut state.simulation,
                &mut candidate,
                Instant::now(),
                false,
            ) {
                Ok(changed) => {
                    if candidate.origin() != state.presentation.viewport.origin()
                        || candidate.dimensions() != state.presentation.viewport.dimensions()
                        || candidate.mode() != state.presentation.viewport.mode()
                    {
                        match state.presentation.prepare_camera(
                            candidate,
                            &mut state.simulation,
                            observation,
                            base_revision,
                        ) {
                            Ok(prepared) => {
                                let current = state.observation();
                                match state.presentation.commit_camera(prepared, current) {
                                    Ok(true) => dirty = true,
                                    Ok(false) => {
                                        state.presentation.focus.restore_selection(selection);
                                    }
                                    Err(error) => {
                                        state.presentation.focus.restore_selection(selection);
                                        let _ = events.send(WorkerEvent::Error(error));
                                    }
                                }
                            }
                            Err(error) => {
                                state.presentation.focus.restore_selection(selection);
                                let _ = events.send(WorkerEvent::Error(error));
                            }
                        }
                    } else {
                        // An automatic follow can consume resize suppression
                        // without changing the sampled camera geometry.
                        state.presentation.viewport = candidate;
                    }
                    dirty |= changed;
                }
                Err(error) => {
                    state.presentation.focus.restore_selection(selection);
                    let _ = events.send(WorkerEvent::Error(error.to_string()));
                }
            }
            state.presentation.pending = state.presentation.focus.discovery_pending();
        }
        state.analysis.poll(
            &state.simulation,
            state.source_revision,
            state.state_revision,
            &pause_requested,
        );
        while let Some(update) = state.analysis.take_update() {
            let _ = events.send(WorkerEvent::Analysis(update));
        }
        if dirty {
            let Some(sequence) = state.state_seq.checked_add(1) else {
                let _ = events.send(WorkerEvent::Error("worker state sequence exhausted".into()));
                break;
            };
            state.state_seq = sequence;
            status.replace(WorkerStatus {
                worker_state_seq: sequence,
                source_revision: state.source_revision,
                state_revision: state.state_revision,
                generation: state.simulation.hashlife_generation(),
                running: state.running,
                quantum: state.quantum,
            });
            match render_snapshot(&mut state) {
                Ok(frame) => frames.replace(frame),
                Err(error) => {
                    let _ = events.send(WorkerEvent::Error(error));
                }
            }
            dirty = false;
        }
        thread::sleep(WORKER_IDLE_WAIT);
    }
    if let Some(save) = state.save {
        let _ = save.join();
    }
    let _ = events.send(WorkerEvent::Stopped);
}

fn apply_viewport(state: &mut WorkerState, next: ViewportRequest) -> bool {
    let observation = state.observation();
    if let Err(error) = state
        .presentation
        .apply_request(next, &mut state.simulation, observation)
    {
        state.status = error;
        return false;
    }
    true
}

fn handle_command(
    envelope: Envelope,
    state: &mut WorkerState,
    events: &Sender<WorkerEvent>,
    stop_requested: &Arc<AtomicBool>,
) -> bool {
    let Envelope { id, command } = envelope;
    let begin_advance = |state: &mut WorkerState, delta| {
        state.running = false;
        state.status = format!("advancing 0/{delta} generations");
        state.exact_advance = Some((id, Advance::new(delta)));
    };
    match command {
        ControlCommand::Pause => {
            state.running = false;
            state.status = "paused".to_string();
        }
        ControlCommand::ToggleRunning => {
            state.running = !state.running;
            state.status = if state.running { "running" } else { "paused" }.into();
        }
        ControlCommand::Resume => {
            state.running = true;
            state.status = "running".to_string();
        }
        ControlCommand::StepOne => begin_advance(state, 1),
        ControlCommand::AdvanceBy(delta) => begin_advance(state, delta),
        ControlCommand::AdvanceTo(target) => {
            let current = state.simulation.hashlife_generation();
            if target < current {
                let message = format!("target {target} already passed at generation {current}");
                state.status = message.clone();
                let _ = events.send(WorkerEvent::Error(message));
            } else {
                begin_advance(state, target - current);
            }
        }
        ControlCommand::FocusNext(request) | ControlCommand::FocusPrevious(request) => {
            let previous = matches!(command, ControlCommand::FocusPrevious(_));
            // Apply ordered navigation in the latest dimensions. A newer pan,
            // recenter, or mode change takes precedence over that camera move.
            let latest = state.presentation.request;
            let superseded = request.revision < latest.revision
                && (latest.auto != request.auto || latest.recenter || latest.origin.is_some());
            if !apply_viewport(state, request) {
                let _ = events.send(WorkerEvent::Error(state.status.clone()));
                return false;
            }
            let base_revision = state.presentation.revision;
            let observation = state.observation();
            let mut candidate = state.presentation.viewport.clone();
            let selection = state.presentation.focus.selection_checkpoint();
            match state
                .presentation
                .focus
                .navigate(&mut state.simulation, &mut candidate, previous)
            {
                Ok(true) => {
                    if superseded {
                        state.presentation.focus.restore_selection(selection);
                        state.status = "active group selection was superseded".to_string();
                    } else {
                        match state.presentation.prepare_camera(
                            candidate,
                            &mut state.simulation,
                            observation,
                            base_revision,
                        ) {
                            Ok(prepared) => {
                                let current = state.observation();
                                match state.presentation.commit_camera(prepared, current) {
                                    Ok(true) => state.status = "active group selected".to_string(),
                                    Ok(false) => {
                                        state.presentation.focus.restore_selection(selection);
                                        state.status =
                                            "active group selection was superseded".to_string()
                                    }
                                    Err(error) => {
                                        state.presentation.focus.restore_selection(selection);
                                        state.status = error;
                                    }
                                }
                            }
                            Err(error) => {
                                state.presentation.focus.restore_selection(selection);
                                state.status = error;
                            }
                        }
                    }
                }
                Ok(false) => {
                    state.presentation.focus.restore_selection(selection);
                    state.status = "no next active group found".to_string();
                }
                Err(error) => {
                    state.presentation.focus.restore_selection(selection);
                    state.status = error.to_string();
                }
            }
        }
        ControlCommand::ResetAutoFocus => {
            let Some(revision) = state.presentation.revision.checked_add(1) else {
                let _ = events.send(WorkerEvent::Error("camera revisions exhausted".into()));
                return true;
            };
            state.presentation.revision = revision;
            state.presentation.focus.release_selection();
            state.presentation.pending = true;
        }
        ControlCommand::Save(path) => save_committed_snapshot(state, path, events, stop_requested),
        ControlCommand::ReplaceSource(prepared) => {
            if state.source_revision == u64::MAX {
                let _ = events.send(WorkerEvent::Error("source revisions exhausted".into()));
                return true;
            }
            state.simulation = prepared.session;
            state.presentation.invalidate_samples();
            state.source = prepared.label;
            state.source_revision += 1;
            state.presentation.focus = ActiveFocus::default();
            state.analysis.cancel(AnalysisStatus::Superseded);
            if let Ok(controller) = ViewportController::new(
                usize::from(state.presentation.request.width),
                usize::from(state.presentation.request.height),
            ) {
                let observation = state.observation();
                let base_revision = state.presentation.revision;
                match state.presentation.prepare_camera(
                    controller,
                    &mut state.simulation,
                    observation,
                    base_revision,
                ) {
                    Ok(prepared) => {
                        let current = state.observation();
                        if let Err(error) = state.presentation.commit_camera(prepared, current) {
                            let _ = events.send(WorkerEvent::Error(error));
                        }
                    }
                    Err(error) => {
                        let _ = events.send(WorkerEvent::Error(error));
                    }
                }
            }
            state.output.clear();
            state.status = "source replaced".to_string();
            let _ = events.send(WorkerEvent::SourceReplaced {
                label: state.source.clone(),
                revision: state.source_revision,
            });
        }
        ControlCommand::Classify {
            source_revision,
            scope,
        } => {
            if let Err(error) = state.analysis.request(source_revision, scope) {
                let _ = events.send(WorkerEvent::Error(error.to_string()));
            }
        }
        ControlCommand::CancelClassification => {
            state.analysis.cancel(AnalysisStatus::Cancelled);
        }
        ControlCommand::ConfigureAnalysis { max_generations } => {
            match state.analysis.configure_generations(max_generations) {
                Ok(revision) => {
                    let _ = events.send(WorkerEvent::AnalysisConfiguration(revision));
                }
                Err(error) => {
                    let _ = events.send(WorkerEvent::Error(error.to_string()));
                }
            }
        }
        ControlCommand::Shutdown => {
            stop_requested.store(true, Ordering::Relaxed);
            return true;
        }
    }
    false
}

struct Advance {
    requested: u64,
    completed: u64,
    chunk: u64,
}

impl Advance {
    fn new(requested: u64) -> Self {
        Self {
            requested,
            completed: 0,
            chunk: INITIAL_ADVANCE_CHUNK,
        }
    }

    fn step(
        &mut self,
        simulation: &mut SimulationSession,
        interrupt: &Arc<AtomicBool>,
        stop: &Arc<AtomicBool>,
    ) -> Result<bool, String> {
        if self.completed == self.requested
            || interrupt.load(Ordering::Relaxed)
            || stop.load(Ordering::Relaxed)
        {
            #[cfg(feature = "resumable-gc")]
            simulation.cancel_polled_advance();
            return Ok(true);
        }
        let delta = (self.requested - self.completed).min(self.chunk);
        let started = Instant::now();
        #[cfg(feature = "resumable-gc")]
        let result = {
            if !simulation.has_polled_advance() {
                simulation.start_polled_advance(delta, Arc::clone(interrupt), Arc::clone(stop));
            }
            let Some(result) = simulation.poll_polled_advance() else {
                return Ok(false);
            };
            result
        };
        #[cfg(not(feature = "resumable-gc"))]
        let result = simulation.advance_hashlife_root_controlled(delta, Some((interrupt, stop)));
        match result {
            Ok(stats) => {
                self.completed += stats.completed_generations;
                // Give expensive patterns shorter slices. Cheap large jumps
                // can grow instead of issuing millions of tiny requests.
                if started.elapsed() < RESPONSIVE_ADVANCE_TIME / 2 {
                    self.chunk = self.chunk.saturating_mul(2);
                } else if started.elapsed() > RESPONSIVE_ADVANCE_TIME {
                    self.chunk = self.chunk.div_ceil(2);
                }
                Ok(self.completed == self.requested)
            }
            Err(error) => {
                self.completed += error.completed_generations();
                if matches!(
                    error,
                    crate::hashlife::HashLifeAdvanceError::Cancelled { .. }
                ) {
                    return Ok(true);
                }
                Err(format!("{error:?}; committed={}", self.completed))
            }
        }
    }
}

fn save_committed_snapshot(
    state: &mut WorkerState,
    path: PathBuf,
    events: &Sender<WorkerEvent>,
    stop_requested: &Arc<AtomicBool>,
) {
    debug_assert!(!state.save_active());
    if let Some(save) = state.save.take() {
        let _ = save.join();
    }
    let generation = state.simulation.hashlife_generation();
    let macrocell = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mc"));
    let rle = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rle"));
    let legacy = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("hls"));
    if legacy {
        let _ = events.send(WorkerEvent::Error(
            "text snapshot export was removed; use a .hldb filename".into(),
        ));
        return;
    }
    if !rle {
        let result = super::source::write_atomic_cancellable(&path, stop_requested, |writer| {
            let written = if macrocell {
                state.simulation.write_hashlife_macrocell(writer)
            } else {
                state.simulation.write_hashlife_binary(writer)
            };
            if written.map_err(|error| error.to_string())? {
                Ok(())
            } else {
                Err("no loaded state".into())
            }
        });
        match result {
            Ok(()) => {
                let _ = events.send(WorkerEvent::Saved { path, generation });
            }
            Err(error) => {
                let _ = events.send(WorkerEvent::Error(format!("save failed: {error}")));
            }
        }
        return;
    }
    match super::source::encode_session_rle(&mut state.simulation, stop_requested) {
        Ok(bytes) => {
            state.status = format!("saving committed generation {generation}");
            let sender = events.clone();
            let cancelled = Arc::clone(stop_requested);
            match thread::Builder::new()
                .name("snapshot-save".to_string())
                .spawn(move || {
                    let result =
                        super::source::write_atomic_cancellable(&path, &cancelled, |writer| {
                            writer.write_all(&bytes).map_err(|error| error.to_string())
                        });
                    match result {
                        Ok(()) => {
                            let _ = sender.send(WorkerEvent::Saved { path, generation });
                        }
                        Err(error) => {
                            let _ =
                                sender.send(WorkerEvent::Error(format!("save failed: {error}")));
                        }
                    }
                }) {
                Ok(save) => state.save = Some(save),
                Err(error) => {
                    state.status = format!("cannot start snapshot save: {error}");
                    let _ = events.send(WorkerEvent::Error(state.status.clone()));
                }
            }
        }
        Err(error) => {
            state.status = format!("save failed: {error}");
            let _ = events.send(WorkerEvent::Error(state.status.clone()));
        }
    }
}

fn render_snapshot(state: &mut WorkerState) -> Result<RenderSnapshot, String> {
    let observation = state.observation();
    let generation = state.simulation.hashlife_generation();
    let population = state
        .simulation
        .hashlife_population_count()
        .map_or(0, |count| count.lower_bound());
    let sample = state
        .presentation
        .sample(&mut state.simulation, observation)?;
    if observation != state.observation() {
        return Err("viewport observation changed before frame publication".into());
    }
    // Reacquiring a group can hold the camera position. The successfully
    // sampled crop still belongs to this generation, even if it is empty.
    let (origin, grid) = (sample.origin, sample.grid);
    Ok(RenderSnapshot {
        worker_state_seq: state.state_seq,
        camera_revision: state.presentation.revision,
        viewport_revision: state.presentation.request.revision,
        source_revision: state.source_revision,
        generation,
        population,
        backend: "hashlife",
        source: state.source.clone(),
        running: state.running,
        quantum: state.quantum,
        origin,
        grid,
        status: format!(
            "{} | {}",
            state.status,
            state
                .presentation
                .focus
                .status(state.presentation.viewport.mode())
        ),
        output: state.output.clone(),
    })
}

#[cfg(all(test, feature = "resumable-gc"))]
mod gc_tests;
#[cfg(test)]
mod tests;
