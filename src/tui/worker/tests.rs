use super::{
    Arc, AtomicBool, BitGrid, CommandClient, ControlCommand, Duration, File, Instant, LatestValue,
    MAX_CONTINUOUS_QUANTUM, SimulationSession, ViewportRequest, WORKER_IDLE_WAIT, WorkerEvent,
    WorkerHandle, fs, mpsc, start_worker, thread,
};
use crate::RequiredExt;
use crate::generators::pattern_by_name;
use crate::tui::protocol::PreparedSource;

fn submit(handle: &WorkerHandle, command: ControlCommand) {
    handle
        .submit(command)
        .or_invariant("worker must accept command");
}

fn prepared_block() -> PreparedSource {
    let mut session = SimulationSession::new();
    session
        .try_load_hashlife_state(&pattern_by_name("block").unwrap_or_else(BitGrid::empty))
        .or_invariant("test block should load into HashLife");
    PreparedSource {
        session,
        label: "block".to_string(),
    }
}

#[test]
fn large_continuous_quantum_services_viewport_requests_between_slices() {
    let handle = start_worker(prepared_block(), MAX_CONTINUOUS_QUANTUM, 1);
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(frame) = handle.next_frame()
            && (1..MAX_CONTINUOUS_QUANTUM).contains(&frame.generation)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "continuous advance withheld progress"
        );
        thread::sleep(WORKER_IDLE_WAIT);
    }
    handle.set_viewport(ViewportRequest {
        revision: 1,
        width: 30,
        height: 10,
        origin: Some((100, 200)),
        auto: false,
        recenter: false,
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(frame) = handle.next_frame()
            && frame.viewport_revision == 1
        {
            assert_eq!(frame.origin, (100, 200));
            break;
        }
        assert!(
            Instant::now() < deadline,
            "advance blocked the new viewport"
        );
        thread::sleep(WORKER_IDLE_WAIT);
    }
    handle.submit(ControlCommand::Pause).or_invariant("pause");
    handle.shutdown().or_invariant("shutdown");
}

#[test]
fn exact_advance_reports_progress_before_acknowledging_completion() {
    let handle = start_worker(prepared_block(), 1, 1_000);
    let request_id = handle
        .submit(ControlCommand::AdvanceBy(MAX_CONTINUOUS_QUANTUM))
        .or_invariant("exact advance");
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(status) = handle.next_status()
            && (1..MAX_CONTINUOUS_QUANTUM).contains(&status.generation)
        {
            assert!(!status.running);
            break;
        }
        assert!(Instant::now() < deadline, "exact advance withheld progress");
        thread::sleep(WORKER_IDLE_WAIT);
    }
    assert!(
        !handle
            .events()
            .try_iter()
            .any(|event| event == (WorkerEvent::Acknowledged { request_id }))
    );
    handle
        .submit(ControlCommand::Pause)
        .or_invariant("interrupt");
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Ok(WorkerEvent::Acknowledged {
            request_id: acknowledged,
        }) = handle.events().recv_timeout(WORKER_IDLE_WAIT)
            && acknowledged == request_id
        {
            break;
        }
        assert!(Instant::now() < deadline, "exact advance ignored pause");
    }
    handle.shutdown().or_invariant("shutdown");
}

#[test]
fn ordered_relative_commands_are_cumulative() {
    let handle = start_worker(prepared_block(), 1, 1_000);
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::AdvanceBy(10));
    submit(&handle, ControlCommand::AdvanceBy(20));
    submit(&handle, ControlCommand::Shutdown);
    let mut completed = 0;
    while let Ok(event) = handle.events.recv_timeout(Duration::from_secs(2)) {
        if matches!(event, WorkerEvent::CommandCompleted(_)) {
            completed += 1;
        }
        if event == WorkerEvent::Stopped {
            break;
        }
    }
    assert_eq!(completed, 2, "both accepted relative commands must execute");
    let frame = handle
        .frames
        .take()
        .or_invariant("worker should publish its latest committed frame");
    assert_eq!(
        frame.generation, 30,
        "relative advances must be cumulative at worker dequeue time"
    );
}

#[test]
fn absolute_target_rejects_a_generation_already_passed() {
    let handle = start_worker(prepared_block(), 1, 1_000);
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::AdvanceBy(10));
    submit(&handle, ControlCommand::AdvanceTo(5));
    submit(&handle, ControlCommand::Shutdown);

    let mut target_error = None;
    while let Ok(event) = handle.events.recv_timeout(Duration::from_secs(2)) {
        if let WorkerEvent::Error(message) = &event
            && message.contains("already passed")
        {
            target_error = Some(message.clone());
        }
        if event == WorkerEvent::Stopped {
            break;
        }
    }
    assert_eq!(
        target_error.as_deref(),
        Some("target 5 already passed at generation 10")
    );
}

#[test]
fn ordered_saves_write_each_committed_generation() {
    let handle = start_worker(prepared_block(), 1, 1_000);
    let path = std::env::temp_dir().join(format!(
        "asimplelife-worker-save-{}-4.hldb",
        std::process::id()
    ));
    if let Err(error) = fs::remove_file(&path) {
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::AdvanceBy(4));
    submit(&handle, ControlCommand::Save(path.clone()));
    submit(&handle, ControlCommand::AdvanceBy(1));
    submit(&handle, ControlCommand::Save(path.clone()));

    let mut saved_generations = Vec::new();
    while saved_generations.len() < 2 {
        let event = handle
            .events
            .recv_timeout(Duration::from_secs(2))
            .or_invariant("save worker should report completion");
        if let WorkerEvent::Saved { generation, .. } = event {
            saved_generations.push(generation);
        }
    }
    let mut restored = SimulationSession::new();
    let file = File::open(&path).or_invariant("saved snapshot should exist");
    restored
        .load_hashlife_snapshot_reader(file)
        .or_invariant("saved snapshot should load");
    fs::remove_file(path).or_invariant("remove saved snapshot");
    assert_eq!(saved_generations, [4, 5]);
    assert_eq!(restored.hashlife_generation(), 5);
}

#[test]
fn shutdown_reports_a_worker_panic() {
    let (commands, _command_rx) = mpsc::channel();
    let (_event_tx, events) = mpsc::channel();
    let handle = WorkerHandle {
        commands: Arc::new(CommandClient::new(
            commands,
            Arc::new(AtomicBool::new(false)),
        )),
        events,
        tuning: Arc::new(LatestValue::default()),
        viewport: Arc::new(LatestValue::default()),
        frames: Arc::new(LatestValue::default()),
        status: Arc::new(LatestValue::default()),
        stop_requested: Arc::new(AtomicBool::new(false)),
        thread: Some(thread::spawn(|| {
            std::panic::resume_unwind(Box::new("worker test panic"));
        })),
    };

    assert_eq!(
        handle.shutdown(),
        Err("simulation worker panicked: worker test panic".to_string()),
        "worker unwind must be visible to the UI"
    );
}

#[test]
fn rle_save_captures_committed_generation() {
    let handle = start_worker(prepared_block(), 1, 1_000);
    let path = std::env::temp_dir().join(format!(
        "asimplelife-worker-export-{}.rle",
        std::process::id()
    ));
    if let Err(error) = fs::remove_file(&path) {
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::AdvanceBy(4));
    submit(&handle, ControlCommand::Save(path.clone()));
    loop {
        let event = handle
            .events
            .recv_timeout(Duration::from_secs(2))
            .or_invariant("export worker response");
        match event {
            WorkerEvent::Saved { generation, .. } => {
                assert_eq!(generation, 4);
                break;
            }
            WorkerEvent::Error(error) => crate::invariant_failure("RLE export", &error),
            _ => {}
        }
    }
    let source = crate::tui::source::prepare_file_source(path.to_str().or_invariant("UTF-8 path"))
        .or_invariant("read exported XRLE");
    assert_eq!(source.session.hashlife_generation(), 4);
    assert_eq!(
        source.session.hashlife_population_count(),
        Some(crate::hashlife::PopulationCount::Exact(4))
    );
    fs::remove_file(path).or_invariant("remove export");
}

#[test]
fn macrocell_save_preserves_committed_source() {
    let source = std::env::temp_dir().join(format!(
        "asimplelife-macro-worker-source-{}.mc",
        std::process::id()
    ));
    let output = std::env::temp_dir().join(format!(
        "asimplelife-macro-worker-output-{}.mc",
        std::process::id()
    ));
    fs::write(
        &source,
        "[M2]\n#R B3/S23\n#G 17\n$$$......*$.......*$.....***$\n4 0 0 1 0\n",
    )
    .or_invariant("macro source");
    let prepared =
        crate::tui::source::prepare_file_source(source.to_str().or_invariant("source path"))
            .or_invariant("prepare macro source");
    let handle = start_worker(prepared, 1, 1_000);
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::Save(output.clone()));
    loop {
        let event = handle
            .events
            .recv_timeout(Duration::from_secs(2))
            .or_invariant("macro save response");
        match event {
            WorkerEvent::Saved { generation, .. } => {
                assert_eq!(generation, 17);
                break;
            }
            WorkerEvent::Error(error) => crate::invariant_failure("Macrocell save", &error),
            _ => {}
        }
    }
    let loaded =
        crate::tui::source::prepare_file_source(output.to_str().or_invariant("output path"))
            .or_invariant("reopen Macrocell");
    assert_eq!(loaded.session.hashlife_generation(), 17);
    assert_eq!(
        loaded.session.hashlife_population_count(),
        Some(crate::hashlife::PopulationCount::Exact(5))
    );
    fs::remove_file(source).or_invariant("source cleanup");
    fs::remove_file(output).or_invariant("output cleanup");
}

#[test]
fn legacy_text_source_saves_native_binary() {
    let source = std::env::temp_dir().join(format!(
        "asimplelife-legacy-worker-{}.hls",
        std::process::id()
    ));
    let output = std::env::temp_dir().join(format!(
        "asimplelife-native-worker-{}.hldb",
        std::process::id()
    ));
    fs::write(&source, "# hashlife-snapshot v1\ngeneration 17\norigin -4 4\nroot N0@0\nnodes 1\nnode 1 L@0 L@0 L@0 L@0\n").or_invariant("legacy source");
    let prepared =
        crate::tui::source::prepare_file_source(source.to_str().or_invariant("source path"))
            .or_invariant("prepare legacy source");
    let handle = start_worker(prepared, 1, 1_000);
    submit(&handle, ControlCommand::Pause);
    submit(&handle, ControlCommand::Save(output.clone()));
    loop {
        let event = handle
            .events
            .recv_timeout(Duration::from_secs(2))
            .or_invariant("native save response");
        match event {
            WorkerEvent::Saved { generation, .. } => {
                assert_eq!(generation, 17);
                break;
            }
            WorkerEvent::Error(error) => crate::invariant_failure("native save", &error),
            _ => {}
        }
    }
    let bytes = fs::read(&output).or_invariant("binary output");
    assert!(bytes.starts_with(crate::persistence::HASHLIFE_BINARY_MAGIC.as_bytes()));
    let loaded =
        crate::tui::source::prepare_file_source(output.to_str().or_invariant("output path"))
            .or_invariant("reopen native");
    assert_eq!(loaded.session.hashlife_generation(), 17);
    assert_eq!(
        loaded.session.hashlife_population_count(),
        Some(crate::hashlife::PopulationCount::Exact(4))
    );
    fs::remove_file(source).or_invariant("source cleanup");
    fs::remove_file(output).or_invariant("output cleanup");
}
