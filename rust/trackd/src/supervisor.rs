//! Shared overhead RGB-D observer supervisor loop used by `posed`, `headd`, and
//! `constellationd`.
//!
//! Each concrete daemon provides an [`ObserverAdapter`] defining its service
//! identity, bus topic, binding payload, and reply validator. The supervisor
//! owns the camera lease, overhead frame-socket subscription, calibration
//! reload-on-mtime, arm-state forwarding, worker restart policy, rolling
//! evidence writer, and fleet service-lease metrics.
use anyhow::{Result, ensure};
use clap::Parser;
use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tatbot_bus::{Envelope, Producer, service::ServiceLease, transport::Bus};
use tatbot_visiond::{CalibrationBundle, ReceivedFrameSet, capture_is_current};

use crate::{
    capture::{OVERHEAD, prepare_capture_dir, write_capture},
    evidence::RollingEvidence,
    now_unix_ns, p95, record_sample, subscribe_socket,
    worker::Worker,
};

/// Every arm's state as the ROS stack publishes it; the estimator masks out the arm.
const ARM_STATES: &str = "tatbot/arm/*/state";
const ARM_STATE_SCHEMA: &str = "tatbot.arm-state/1";
const RESTART_PAUSE: Duration = Duration::from_secs(10);

#[derive(Parser, Debug, Clone)]
pub struct SupervisorArgs {
    #[arg(long, required = true)]
    pub connect: Vec<String>,
    #[arg(long)]
    pub node: String,
    /// The overhead RGB-D owner's frame socket: the observer's one view.
    #[arg(long)]
    pub overhead_socket: PathBuf,
    #[arg(long)]
    pub calibration: PathBuf,
    /// The observer venv's interpreter and the observer script it runs.
    #[arg(long)]
    pub python: PathBuf,
    #[arg(long)]
    pub observer: PathBuf,
    /// The installed model files the observer's pinned specification names.
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Optional fiducial inventory path for marker-based observers (`constellationd`).
    #[arg(long)]
    pub fiducials: Option<PathBuf>,
    #[arg(long, default_value = "cuda")]
    pub device: String,
    /// Optional fractional crop ROI `[x0, y0, x1, y1]` in `[0, 1]` for focused observers.
    #[arg(long, num_args = 4, value_names = ["X0", "Y0", "X1", "Y1"])]
    pub roi: Option<Vec<f64>>,
    /// Scratch directory for the per-turn captures the estimator reads.
    #[arg(long)]
    pub work: PathBuf,
    /// Optional rolling JSONL recording of published envelopes; omit to write no file.
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// One estimator turn per period.
    #[arg(long, default_value_t = 200)]
    pub turn_ms: u64,
    #[arg(long, default_value_t = 1000.0)]
    pub max_age_ms: f64,
    #[arg(long, default_value_t = 67_108_864)]
    pub evidence_bytes: u64,
    #[arg(long, default_value_t = 4)]
    pub evidence_files: usize,
    #[arg(long, default_value_t = 0)]
    pub max_turns: u64,
}

/// Modality-specific contract plugged into [`run`].
pub trait ObserverAdapter {
    /// Service and lockfile name (`"posed"`, `"headd"`).
    fn service_name(&self) -> &'static str;
    /// Published bus envelope schema (`"tatbot.body-pose/2"`, `"tatbot.head-pose/1"`).
    fn schema(&self) -> &'static str;
    /// Bus topic where validated envelopes are published.
    fn topic(&self) -> &'static str;
    /// Maximum startup duration allowed for model loading before readiness.
    fn ready_timeout(&self) -> Duration;
    /// Lease metric keys for published, measured, and support count.
    fn published_metric(&self) -> &'static str;
    fn measured_metric(&self) -> &'static str;
    fn support_metric(&self) -> &'static str;
    /// Extract the per-turn support count metric from a validated payload.
    fn support_value(&self, payload: &serde_json::Value) -> f64;
    /// Build the `binding.json` payload handed to the Python worker at startup.
    fn binding(
        &self,
        args: &SupervisorArgs,
        calibration: &CalibrationBundle,
        observer_epoch: &str,
    ) -> serde_json::Value {
        let mut binding = serde_json::json!({
            "calibration": calibration,
            "robot_world": {
                "calibration_id": calibration.bundle_id,
                "frame": "world",
                "world_from_base": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
            "device": args.device,
            "observer_epoch": observer_epoch,
            "evidence_kind": "live-rgbd",
        });
        if let Some(model_dir) = &args.model_dir {
            binding["model_dir"] = serde_json::json!(model_dir);
        }
        if let Some(fiducials) = &args.fiducials {
            binding["fiducials"] = serde_json::json!(fiducials);
        }
        if let Some(roi) = &args.roi {
            binding["roi"] = serde_json::json!(roi);
        }
        binding
    }
    /// Validate a worker reply and wrap it into the bus envelope.
    fn envelope(
        &self,
        reply: &serde_json::Value,
        bundle_id: &str,
        producer: &Producer,
        seq: u64,
        set_ns: i128,
        basis: &str,
    ) -> Result<Envelope<serde_json::Value>>;
}

/// When the calibration bundle was last written, to notice an adopted one.
pub fn modified(path: &Path) -> Option<std::time::SystemTime> {
    path.metadata().ok()?.modified().ok()
}

pub fn open_output(
    path: Option<PathBuf>,
    bytes: u64,
    files: usize,
) -> Result<Option<RollingEvidence>> {
    path.map(|path| RollingEvidence::new(path, bytes, files))
        .transpose()
}

/// The newest state of each arm as one JSON array beside the capture, for the
/// estimator to read; a payload that is not an arm-state envelope is left out.
pub fn write_arm_states(
    directory: &Path,
    states: &BTreeMap<String, Vec<u8>>,
) -> Result<Option<PathBuf>> {
    let envelopes: Vec<serde_json::Value> = states
        .values()
        .filter_map(|bytes| serde_json::from_slice::<serde_json::Value>(bytes).ok())
        .filter(|envelope| envelope["schema"] == ARM_STATE_SCHEMA)
        .collect();
    if envelopes.is_empty() {
        return Ok(None);
    }
    let path = directory.join("arm-state.json");
    std::fs::write(&path, serde_json::to_vec(&envelopes)?)?;
    Ok(Some(path))
}

pub fn run(args: SupervisorArgs, adapter: &dyn ObserverAdapter) -> Result<()> {
    ensure!(
        args.turn_ms > 0 && args.max_age_ms.is_finite() && args.max_age_ms > 0.0,
        "invalid observer limits"
    );
    let service = adapter.service_name();
    let _owner = tatbot_visiond::ownership::CameraLease::acquire(
        &std::env::temp_dir().join(format!("tatbot-{service}.lock")),
    )?;
    let mut calibration = CalibrationBundle::load(&args.calibration)?;
    let mut calibration_written = modified(&args.calibration);
    std::fs::create_dir_all(&args.work)?;
    let bus = Bus::open(&args.connect).map_err(|e| anyhow::anyhow!("{e}"))?;
    let producer = Producer::this_process(args.node.clone(), service);
    let lease = ServiceLease::declare(&bus, producer.clone(), service, vec![adapter.schema().into()])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let arm_states = bus
        .latest(ARM_STATES)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let newest: Arc<Mutex<Option<ReceivedFrameSet>>> = Arc::new(Mutex::new(None));
    let incoming = newest.clone();
    let reconnects = Arc::new(Mutex::new(0_u64));
    let reconnected = reconnects.clone();
    let reader_error = subscribe_socket(
        &args.overhead_socket,
        move |set| {
            *incoming.lock().unwrap_or_else(|e| e.into_inner()) = Some(set);
        },
        move || {
            let mut count = reconnected.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
            *count
        },
    )?;
    let mut output = open_output(args.output.clone(), args.evidence_bytes, args.evidence_files)?;
    let owner = serde_json::json!({
        "role": OVERHEAD,
        "node": tatbot_bus::fleet::node_with_role(OVERHEAD),
        "via": "frame-socket",
        "observer": producer,
    });
    let mut worker: Option<Worker> = None;
    let mut turns = 0_u64;
    let mut published = 0_u64;
    let mut measured = 0_u64;
    let mut stale = 0_u64;
    let mut restarts = 0_u64;
    let mut last_age_ms = 0.0;
    let mut last_estimator_ms = 0.0;
    let mut last_support = 0.0;
    let mut latencies = VecDeque::new();
    loop {
        let turn_started = Instant::now();
        if let Some(error) = reader_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            anyhow::bail!(
                "camera owner socket {}: {error}",
                args.overhead_socket.display()
            );
        }
        let written = modified(&args.calibration);
        if written != calibration_written {
            match CalibrationBundle::load(&args.calibration) {
                Ok(bundle) => {
                    calibration = bundle;
                    calibration_written = written;
                    worker = None;
                    eprintln!("calibration changed: bundle {}", calibration.bundle_id);
                }
                Err(error) => eprintln!("calibration reload: {error:#}"),
            }
        }
        *lease.metrics.lock().unwrap() = BTreeMap::from([
            ("turns".into(), turns as f64),
            (adapter.published_metric().into(), published as f64),
            (adapter.measured_metric().into(), measured as f64),
            (adapter.support_metric().into(), last_support),
            ("stale_sets".into(), stale as f64),
            ("estimator_restarts".into(), restarts as f64),
            ("capture_age_ms".into(), last_age_ms),
            ("estimator_ms".into(), last_estimator_ms),
            ("processing_p95_ms".into(), p95(&latencies)),
            ("estimator_up".into(), f64::from(u8::from(worker.is_some()))),
            (
                "socket_reconnects".into(),
                *reconnects.lock().unwrap_or_else(|e| e.into_inner()) as f64,
            ),
            ("updated_unix_ms".into(), now_unix_ns()? as f64 / 1e6),
        ]);
        if worker.is_none() {
            let binding_path = args.work.join("binding.json");
            let epoch = format!("{}-{}", std::process::id(), now_unix_ns()?);
            let binding = adapter.binding(&args, &calibration, &epoch);
            std::fs::write(&binding_path, serde_json::to_vec(&binding)?)?;
            match Worker::start_within(
                &args.python,
                &args.observer,
                &[&binding_path],
                adapter.ready_timeout(),
            ) {
                Ok(started) => worker = Some(started),
                Err(error) => {
                    restarts += 1;
                    eprintln!("estimator start: {error:#}");
                    std::thread::sleep(RESTART_PAUSE);
                    continue;
                }
            }
        }
        let estimator = worker.as_mut().expect("estimator started above");
        let taken = newest.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(set) = taken else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        let age_ms = (now_unix_ns()? - set.timestamp_ns) as f64 / 1e6;
        last_age_ms = age_ms;
        if !capture_is_current(age_ms, args.max_age_ms) {
            stale += 1;
            continue;
        }
        let capture = prepare_capture_dir(&args.work, turns)?;
        let arms = write_arm_states(&capture, &arm_states.snapshot()).unwrap_or_else(|error| {
            eprintln!("arm state turn {turns}: {error:#}");
            None
        });
        let request = match write_capture(&capture, &set, &owner, &calibration.bundle_id) {
            Ok(path) => {
                serde_json::json!({"captures": {OVERHEAD: path}, "errors": {}, "arm_state": arms})
            }
            Err(error) => {
                serde_json::json!({"captures": {}, "errors": {OVERHEAD: format!("{error:#}")}})
            }
        };
        let estimator_started = Instant::now();
        let reply = estimator.request_within(&request, Duration::from_secs(10));
        last_estimator_ms = estimator_started.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_dir_all(&capture);
        let reply = match reply {
            Ok(reply) => reply,
            Err(error) => {
                eprintln!("estimator turn {turns}: {error:#}");
                worker = None;
                restarts += 1;
                continue;
            }
        };
        match adapter.envelope(
            &reply,
            &calibration.bundle_id,
            &producer,
            turns,
            set.timestamp_ns,
            &set.timestamp_basis,
        ) {
            Ok(message) => {
                last_support = adapter.support_value(&message.payload);
                measured += u64::from(message.payload["source"] == "measured");
                if let Some(evidence) = &mut output {
                    evidence.write_record(&serde_json::to_vec(&message)?)?;
                }
                bus.publish(adapter.topic(), &message)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                published += 1;
            }
            Err(error) => eprintln!("estimator turn {turns} refused: {error:#}"),
        }
        turns += 1;
        record_sample(
            &mut latencies,
            turn_started.elapsed().as_secs_f64() * 1000.0,
        );
        if args.max_turns > 0 && turns >= args.max_turns {
            break;
        }
        let period = Duration::from_millis(args.turn_ms);
        if let Some(rest) = period.checked_sub(turn_started.elapsed()) {
            std::thread::sleep(rest);
        }
    }
    if let Some(evidence) = &output {
        evidence.finish()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_is_optional_and_writes_no_file_when_omitted() {
        let base = [
            "posed",
            "--connect",
            "tcp/127.0.0.1:7447",
            "--node",
            "cam",
            "--overhead-socket",
            "/tmp/s",
            "--calibration",
            "/tmp/c",
            "--python",
            "/usr/bin/python3",
            "--observer",
            "/tmp/o",
            "--model-dir",
            "/tmp/m",
            "--work",
            "/tmp/w",
        ];
        let none = SupervisorArgs::try_parse_from(base).unwrap();
        assert!(
            none.output.is_none()
                && open_output(none.output, none.evidence_bytes, none.evidence_files)
                    .unwrap()
                    .is_none()
        );
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bodies.jsonl");
        let some = SupervisorArgs::try_parse_from(
            [base.as_slice(), &["--output", file.to_str().unwrap()]].concat(),
        )
        .unwrap();
        let mut out = open_output(some.output, some.evidence_bytes, some.evidence_files)
            .unwrap()
            .unwrap();
        out.write_record(br#"{"schema":"tatbot.body-pose/2"}"#)
            .unwrap();
        out.finish().unwrap();
        assert!(file.is_file());
    }

    #[test]
    fn arm_states_are_handed_over_as_one_file_and_other_payloads_left_out() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(
            write_arm_states(directory.path(), &BTreeMap::new()).unwrap(),
            None
        );
        let state = serde_json::json!({"schema": ARM_STATE_SCHEMA, "payload": {"arm": "xarm"}});
        let states = BTreeMap::from([
            (
                "tatbot/arm/xarm/state".to_owned(),
                serde_json::to_vec(&state).unwrap(),
            ),
            ("tatbot/arm/other/state".to_owned(), b"not json".to_vec()),
            (
                "tatbot/arm/odd/state".to_owned(),
                br#"{"schema":"tatbot.else/1"}"#.to_vec(),
            ),
        ]);
        let path = write_arm_states(directory.path(), &states)
            .unwrap()
            .unwrap();
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(written, serde_json::json!([state]));
    }

    #[test]
    fn binding_omits_absent_model_dir_and_forwards_fiducials() {
        struct DummyAdapter;
        impl ObserverAdapter for DummyAdapter {
            fn service_name(&self) -> &'static str {
                "dummy"
            }
            fn schema(&self) -> &'static str {
                "tatbot.dummy/1"
            }
            fn topic(&self) -> &'static str {
                "tatbot/dummy"
            }
            fn ready_timeout(&self) -> Duration {
                Duration::from_secs(1)
            }
            fn published_metric(&self) -> &'static str {
                "pub"
            }
            fn measured_metric(&self) -> &'static str {
                "meas"
            }
            fn support_metric(&self) -> &'static str {
                "sup"
            }
            fn support_value(&self, _payload: &serde_json::Value) -> f64 {
                0.0
            }
            fn envelope(
                &self,
                _reply: &serde_json::Value,
                _bundle_id: &str,
                _producer: &Producer,
                _seq: u64,
                _set_ns: i128,
                _basis: &str,
            ) -> Result<Envelope<serde_json::Value>> {
                unreachable!()
            }
        }

        let args = SupervisorArgs::try_parse_from([
            "constellationd",
            "--connect",
            "tcp/127.0.0.1:7447",
            "--node",
            "cam",
            "--overhead-socket",
            "/tmp/s",
            "--calibration",
            "/tmp/c",
            "--python",
            "/usr/bin/python3",
            "--observer",
            "/tmp/o",
            "--fiducials",
            "/tmp/fiducials.json",
            "--work",
            "/tmp/w",
        ])
        .unwrap();
        assert!(args.model_dir.is_none());
        let bundle = CalibrationBundle {
            schema_version: 1,
            bundle_id: "b1".into(),
            world_frame: "world".into(),
            cameras: BTreeMap::new(),
        };
        let binding = DummyAdapter.binding(&args, &bundle, "1-1");
        assert!(binding.get("model_dir").is_none());
        assert_eq!(binding["fiducials"], "/tmp/fiducials.json");
    }
}
