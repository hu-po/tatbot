//! Rigid-frame subscriber. This process contains no camera backend or arm driver.
use anyhow::{Result, ensure};
use clap::Parser;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tatbot_bus::{Envelope, Producer, Stamp, service::ServiceLease, transport::Bus};
use tatbot_visiond::{
    CalibrationBundle, SynchronizedFrameSet, capture_is_current,
    fiducials::{
        AprilTagDetectorFactory, DetectionRoi, EePoseEstimate, EstimatorConfig, FiducialInventory,
        RustEeTracker, TargetSpec, WristLayout,
    },
};
use trackd::{evidence, now_unix_ns, p95, subscribe_socket};

#[derive(Parser)]
struct Args {
    #[arg(long, required = true)]
    connect: Vec<String>,
    /// Camera-owner frame socket.
    #[arg(long)]
    socket: PathBuf,
    #[arg(long)]
    node: String,
    #[arg(long)]
    inventory: PathBuf,
    #[arg(long)]
    calibration: PathBuf,
    #[arg(long)]
    wrist_layout: PathBuf,
    /// Inventory target. A rigid end-effector layout on an arm's frame is that arm's tracked pose (the fleet service
    /// passes the arm's `wrist_target`); any other must be a measured rigid paper layout.
    #[arg(long)]
    target: String,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0.3)]
    reacquire_scale: f64,
    /// Reuse recent measured and fresh multiview initializers while tracking.
    #[arg(long)]
    temporal_initializers: bool,
    /// Explicit quad-search trial setting; preserves full-resolution edge refinement.
    #[arg(long)]
    quad_decimate: Option<f64>,
    #[arg(long, default_value_t = 67_108_864)]
    evidence_bytes: u64,
    #[arg(long, default_value_t = 4)]
    evidence_files: usize,
    #[arg(long, default_value_t = 20)]
    full_scan_period: u64,
    #[arg(long, default_value_t = 80)]
    roi_margin_px: usize,
    #[arg(long, default_value_t = 250.0)]
    max_age_ms: f64,
    #[arg(long, default_value_t = 0)]
    max_sets: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_args(&args)?;
    let _owner = tatbot_visiond::ownership::CameraLease::acquire(
        &std::env::temp_dir().join(format!("tatbot-trackd-{}.lock", args.target)),
    )?;
    let inventory = FiducialInventory::load(&args.inventory)?;
    let calibration = CalibrationBundle::load(&args.calibration)?;
    let layout = WristLayout::load_target(&args.wrist_layout, &inventory, &args.target, false)?;
    let detector =
        AprilTagDetectorFactory::new(&inventory, Some(&args.target), Some(args.reacquire_scale))?;
    let detector = if let Some(value) = args.quad_decimate {
        detector.with_quad_decimate(value)?
    } else {
        detector
    };
    // Stated at the layout's smallest tag; each solve is held to the limit of the smallest tag it used.
    let config = EstimatorConfig::for_tag_edge(layout.smallest_edge_m())?;
    let mut tracker = RustEeTracker::new(&calibration, &inventory, layout, config)?;
    let bus = Bus::open(&args.connect).map_err(|e| anyhow::anyhow!("{e}"))?;
    let producer = Producer::this_process(args.node, "trackd");
    let tracked_arm = tracked_arm(inventory.target(&args.target)?);
    let tracks_ee = tracked_arm.is_some();
    let (service_name, schema, topic) = if let Some(arm) = &tracked_arm {
        (
            "trackd".into(),
            "tatbot.tracking-pose/1",
            format!("tatbot/tracking/ee/{arm}"),
        )
    } else {
        (
            format!("trackd-target-{}", args.target),
            "tatbot.target-pose/1",
            format!("tatbot/tracking/target/{}", args.target),
        )
    };
    let lease = ServiceLease::declare(&bus, producer.clone(), &service_name, vec![schema.into()])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let latest = Arc::new(Mutex::new(None));
    let reconnects = Arc::new(AtomicU64::new(0));
    let incoming = latest.clone();
    let reconnected = reconnects.clone();
    let reader_error = subscribe_socket(
        &args.socket,
        move |set| {
            if let Ok(mut slot) = incoming.try_lock() {
                *slot = Some(set);
            }
        },
        move || reconnected.fetch_add(1, Ordering::Relaxed) + 1,
    )?;
    let mut output = evidence::RollingEvidence::new(
        args.output.clone(),
        args.evidence_bytes,
        args.evidence_files,
    )?;
    let mut initializer_stamp_ns = None;
    let mut processed = 0_u64;
    let mut window_started = Instant::now();
    let mut window_processed = 0_u64;
    let mut window_measured = 0_u64;
    let mut stale_sets = 0_u64;
    let mut last_age_ms = 0.0;
    let mut last_processed_unix_ms = 0.0;
    let mut last_stale_log: Option<Instant> = None;
    let mut dropped = 0_u64;
    let mut last_sequence: Option<u64> = None;
    let mut latencies = VecDeque::new();
    loop {
        if let Some(error) = reader_error.lock().unwrap().as_ref() {
            anyhow::bail!("camera owner socket {}: {error}", args.socket.display());
        }
        if window_started.elapsed() >= Duration::from_secs(1) {
            *lease.metrics.lock().unwrap() = BTreeMap::from([
                (
                    "pose_fps".into(),
                    window_processed as f64 / window_started.elapsed().as_secs_f64(),
                ),
                ("processed_sets".into(), processed as f64),
                ("dropped_sets".into(), dropped as f64),
                (
                    "socket_reconnects".into(),
                    reconnects.load(Ordering::Relaxed) as f64,
                ),
                ("processing_p95_ms".into(), p95(&latencies)),
                ("capture_age_ms".into(), last_age_ms),
                ("updated_unix_ms".into(), now_unix_ns()? as f64 / 1e6),
                ("last_processed_unix_ms".into(), last_processed_unix_ms),
                ("stale_sets".into(), stale_sets as f64),
                (
                    "measured_pose_fps".into(),
                    window_measured as f64 / window_started.elapsed().as_secs_f64(),
                ),
                ("processing_samples".into(), latencies.len() as f64),
            ]);
            window_started = Instant::now();
            window_processed = 0;
            window_measured = 0;
        }
        let Some(received) = latest.lock().unwrap().take() else {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        };
        let started = Instant::now();
        let set = SynchronizedFrameSet {
            sequence: received.sequence,
            timestamp_basis: received.timestamp_basis,
            timestamp_ns: received.timestamp_ns,
            maximum_skew_ns: received.maximum_skew_ns,
            frames: received
                .frames
                .into_iter()
                .map(|f| (f.metadata.sensor_name.clone(), f))
                .collect(),
        };
        ensure!(
            set.frames
                .values()
                .all(|f| f.metadata.calibration_id.as_deref()
                    == Some(calibration.bundle_id.as_str())),
            "capture calibration differs from tracker"
        );
        let now = now_unix_ns()?;
        let age_ms = (now - set.timestamp_ns) as f64 / 1e6;
        last_age_ms = age_ms;
        if !capture_is_current(age_ms, args.max_age_ms) {
            stale_sets += 1;
            if last_stale_log.is_none_or(|last| last.elapsed() >= Duration::from_secs(5)) {
                eprintln!(
                    "stale_frame sequence={} age_ms={age_ms} rejected_total={stale_sets}",
                    set.sequence
                );
                last_stale_log = Some(Instant::now());
            }
            continue;
        }
        let initializer_recent =
            initializer_is_recent(initializer_stamp_ns, set.timestamp_ns, args.max_age_ms);
        let selected = search_rois(
            &tracker,
            &set,
            initializer_recent,
            args.roi_margin_px,
            processed,
            args.full_scan_period,
        );
        let pose_candidates = !args.temporal_initializers || !initializer_recent;
        // An overhead RGB-D set carries the aligned depth plane next to its
        // color frame. Depth never holds a tag; keep it out of the detector
        // rather than failing the whole set.
        let undetectable = set
            .frames
            .iter()
            .filter(|(_, frame)| !tatbot_visiond::fiducials::detectable_frame(frame))
            .map(|(name, _)| name.clone())
            .collect::<BTreeSet<_>>();
        let detections = detector.detect_set_with_pose_candidates(
            &calibration,
            &set,
            &undetectable,
            &selected,
            pose_candidates,
        )?;
        let detection_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut estimate = tracker.update_constrained(
            processed,
            set.timestamp_ns,
            set.maximum_skew_ns,
            detections.detections,
            age_ms,
            detection_ms,
            started,
            if set.frames.len() < calibration.cameras.len() {
                2
            } else {
                0
            },
        );
        let measured = estimate.status == "measured";
        initializer_stamp_ns = measured.then_some(set.timestamp_ns);
        window_measured += u64::from(measured);
        estimate.input_cameras = set.frames.keys().cloned().collect();
        estimate.partial_input = Some(set.frames.len() < calibration.cameras.len());
        estimate.image_prep_latency_ms = detections.image_prep_latency_ms;
        estimate.apriltag_latency_ms = detections.apriltag_latency_ms;
        estimate.quad_detection_latency_ms = detections.quad_detection_latency_ms;
        estimate.pose_candidate_latency_ms = detections.pose_candidate_latency_ms;
        estimate.roi_camera_count = detections.roi_camera_count;
        let (payload, record) = if tracks_ee {
            let (payload, record) = ee_payload_and_record(
                &args.target,
                &detector,
                args.reacquire_scale,
                &estimate,
                measured,
                pose_candidates,
            )?;
            (payload, Some(record))
        } else {
            (target_payload(&args.target, &estimate), None)
        };
        let message = Envelope {
            schema: schema.into(),
            producer: producer.clone(),
            stamp: Stamp {
                mono_ns: 0,
                wall_ns: u64::try_from(set.timestamp_ns)?,
                basis: set.timestamp_basis,
            },
            seq: processed,
            payload,
        };
        output.write_record(&match record {
            Some(record) => serde_json::to_vec(&record)?,
            None => serde_json::to_vec(&message)?,
        })?;
        bus.publish(&topic, &message)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        last_processed_unix_ms = now as f64 / 1e6;
        processed += 1;
        window_processed += 1;
        if let Some(previous) = last_sequence.replace(set.sequence) {
            dropped += set.sequence.saturating_sub(previous + 1);
        }
        trackd::record_sample(&mut latencies, started.elapsed().as_secs_f64() * 1000.0);
        if args.max_sets > 0 && processed >= args.max_sets {
            break;
        }
    }
    output.finish()?;
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    ensure!(
        !args.target.is_empty()
            && args.target.len() <= 64
            && args
                .target
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "invalid target name"
    );
    ensure!(
        args.full_scan_period > 0 && args.max_age_ms.is_finite() && args.max_age_ms > 0.0,
        "invalid tracker limits"
    );
    Ok(())
}

fn search_rois(
    tracker: &RustEeTracker,
    set: &SynchronizedFrameSet,
    initializer_recent: bool,
    roi_margin_px: usize,
    processed: u64,
    full_scan_period: u64,
) -> BTreeMap<String, DetectionRoi> {
    let mut selected = if initializer_recent {
        tracker.predicted_rois(set, roi_margin_px)
    } else {
        BTreeMap::new()
    };
    // Stagger full searches across cameras. Lost tracking requests a full-frame search.
    let stagger = (full_scan_period / set.frames.len().max(1) as u64).max(1);
    for (index, name) in set.frames.keys().enumerate() {
        if (processed + index as u64 * stagger).is_multiple_of(full_scan_period) {
            selected.remove(name);
        }
    }
    selected
}

fn ee_payload_and_record(
    target: &str,
    detector: &AprilTagDetectorFactory,
    reacquire_scale: f64,
    estimate: &EePoseEstimate,
    measured: bool,
    pose_candidates: bool,
) -> Result<(serde_json::Value, serde_json::Value)> {
    let mut record = serde_json::to_value(estimate)?;
    record["detector_quad_decimate"] = serde_json::json!(detector.quad_decimate());
    record["detector_reacquire_quad_decimate"] =
        serde_json::json!(detector.reacquire_quad_decimate());
    record["detector_reacquire_scale"] = serde_json::json!(reacquire_scale);
    record["pose_candidates_computed"] = serde_json::json!(pose_candidates);
    let payload = serde_json::json!({
        "target": target,
        "tracking_frame": estimate.tracking_frame,
        "source": estimate.status,
        "tag_ids": estimate.used_tags,
        "inventory_hash": estimate.inventory_hash,
        "wrist_layout_hash": estimate.wrist_layout_hash,
        "confidence": if measured { 1.0 } else { 0.0 },
        "calibration_id": estimate.calibration_id,
        "pose": estimate.world_from_ee,
        "cameras": estimate.used_cameras,
        "estimate": estimate,
    });
    Ok((payload, record))
}

fn target_payload(target: &str, estimate: &EePoseEstimate) -> serde_json::Value {
    serde_json::json!({
        "target_id": target,
        "target_frame": estimate.tracking_frame,
        "source": estimate.status,
        "world_from_target": estimate.world_from_ee,
        "calibration_id": estimate.calibration_id,
        "inventory_sha256": estimate.inventory_hash,
        "layout_sha256": estimate.wrist_layout_hash,
        "translation_sigma_m": estimate.translation_sigma_mm.map(|v| v / 1000.0),
        "rotation_sigma_rad": estimate.rotation_sigma_deg.map(f64::to_radians),
        "tag_ids": estimate.used_tags,
    })
}

// A previous measured pose is only an initializer while its capture clock is
// monotonic and recent. Reacquire after gaps, even if no lost estimate was emitted.
fn initializer_is_recent(previous: Option<i128>, current: i128, max_age_ms: f64) -> bool {
    previous
        .and_then(|previous| current.checked_sub(previous))
        .is_some_and(|age| age >= 0 && age as f64 / 1e6 <= max_age_ms)
}

/// The arm whose pose a target tracks: a rigid end-effector layout's parent frame names it (`xarm/end_effector` is
/// the xArm's); None for any other target.
fn tracked_arm(spec: &TargetSpec) -> Option<String> {
    if spec.role != "rigid_ee" {
        return None;
    }
    spec.parent_frame
        .as_deref()?
        .split_once('/')
        .map(|(arm, _)| arm.to_owned())
}

#[cfg(test)]
mod tracked_arm_tests {
    use super::tracked_arm;
    use std::path::Path;
    use tatbot_visiond::fiducials::{FiducialInventory, TargetSpec};

    #[test]
    fn an_arms_wrist_targets_track_the_arm_and_anchors_do_not() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let real = repo.join("config/fiducials.json");
        if real.is_file() {
            let inventory = FiducialInventory::load(real).unwrap();
            assert_eq!(tracked_arm(inventory.target("xarm_hub").unwrap()).as_deref(), Some("xarm"));
            assert_eq!(tracked_arm(inventory.target("palette").unwrap()), None);
        } else {
            let inventory = FiducialInventory::load(repo.join("config/examples/fiducials.json")).unwrap();
            assert_eq!(tracked_arm(inventory.target("palette").unwrap()), None);
            let wrist: TargetSpec = serde_json::from_str(
                r#"{"role":"rigid_ee","ids":[1],"edge_m":0.0146,"parent_frame":"xarm/end_effector"}"#,
            )
            .unwrap();
            assert_eq!(tracked_arm(&wrist).as_deref(), Some("xarm"));
        }
    }
}

#[cfg(test)]
mod initializer_tests {
    use super::initializer_is_recent;

    #[test]
    fn requires_recent_monotonic_measured_capture() {
        assert!(!initializer_is_recent(None, 1_000_000_000, 250.0));
        assert!(initializer_is_recent(
            Some(1_000_000_000),
            1_250_000_000,
            250.0
        ));
        assert!(!initializer_is_recent(
            Some(1_000_000_000),
            1_250_000_001,
            250.0
        ));
        assert!(!initializer_is_recent(
            Some(1_000_000_000),
            999_999_999,
            250.0
        ));
        assert!(!initializer_is_recent(Some(i128::MIN), i128::MAX, 250.0));
    }
}
