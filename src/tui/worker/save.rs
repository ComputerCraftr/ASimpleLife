use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, atomic::AtomicBool, mpsc::Sender};
use std::thread;

use super::super::source::{encode_session_rle, write_atomic_cancellable};
use super::{WorkerEvent, WorkerState};

fn notify(events: &Sender<WorkerEvent>, stop: &AtomicBool, event: WorkerEvent) {
    // The UI owns the only receiver. Once it is gone, stop the worker too.
    if events.send(event).is_err() {
        stop.store(true, Ordering::Relaxed);
    }
}

fn save_event(result: Result<(), String>, path: PathBuf, generation: u64) -> WorkerEvent {
    match result {
        Ok(()) => WorkerEvent::Saved { path, generation },
        Err(error) => WorkerEvent::Error(format!("save failed: {error}")),
    }
}

pub(super) fn save_committed_snapshot(
    state: &mut WorkerState,
    path: PathBuf,
    events: &Sender<WorkerEvent>,
    stop_requested: &Arc<AtomicBool>,
) {
    debug_assert!(!state.save_active());
    if let Some(save) = state.save.take()
        && let Err(panic) = save.join()
    {
        state.status = format!("snapshot save panicked: {}", super::panic_message(panic));
        notify(
            events,
            stop_requested,
            WorkerEvent::Error(state.status.clone()),
        );
        return;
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
        notify(
            events,
            stop_requested,
            WorkerEvent::Error("text snapshot export was removed; use a .hldb filename".into()),
        );
        return;
    }
    let plaintext = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cells"));
    let life106 = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("lif"));
    if plaintext || life106 {
        let result = write_atomic_cancellable(&path, stop_requested, |writer| {
            if state.simulation.write_legacy(writer, plaintext)? {
                Ok(())
            } else {
                Err("no loaded state".into())
            }
        });
        notify(events, stop_requested, save_event(result, path, generation));
        return;
    }
    if !rle {
        let result = write_atomic_cancellable(&path, stop_requested, |writer| {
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
        notify(events, stop_requested, save_event(result, path, generation));
        return;
    }
    match encode_session_rle(&mut state.simulation, stop_requested) {
        Ok(bytes) => {
            state.status = format!("saving committed generation {generation}");
            let sender = events.clone();
            let cancelled = Arc::clone(stop_requested);
            match thread::Builder::new()
                .name("snapshot-save".to_string())
                .spawn(move || {
                    let result = write_atomic_cancellable(&path, &cancelled, |writer| {
                        writer.write_all(&bytes).map_err(|error| error.to_string())
                    });
                    notify(&sender, &cancelled, save_event(result, path, generation));
                }) {
                Ok(save) => state.save = Some(save),
                Err(error) => {
                    state.status = format!("cannot start snapshot save: {error}");
                    notify(
                        events,
                        stop_requested,
                        WorkerEvent::Error(state.status.clone()),
                    );
                }
            }
        }
        Err(error) => {
            state.status = format!("save failed: {error}");
            notify(
                events,
                stop_requested,
                WorkerEvent::Error(state.status.clone()),
            );
        }
    }
}

#[test]
fn disconnected_save_receiver_requests_worker_stop() {
    let (sender, receiver) = std::sync::mpsc::channel();
    let stop = AtomicBool::new(false);
    notify(&sender, &stop, WorkerEvent::Error("first failure".into()));
    assert!(!stop.load(Ordering::Relaxed));
    drop(receiver);
    notify(&sender, &stop, WorkerEvent::Error("second failure".into()));
    assert!(stop.load(Ordering::Relaxed));
}
