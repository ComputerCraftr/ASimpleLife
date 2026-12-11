use std::path::PathBuf;
use std::sync::{Arc, atomic::AtomicBool, mpsc::Sender};
use std::thread;

use super::super::source::{encode_session_rle, write_atomic_cancellable};
use super::{WorkerEvent, WorkerState};

pub(super) fn save_committed_snapshot(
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
