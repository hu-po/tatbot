//! One fleet stencil observer on the overhead camera's node. On a fresh input
//! turn it passes the newest overhead RGB-D set to the Python estimator as a
//! digest-bound capture. For each pattern in a valid reply it publishes a
//! measured pose or a lost result with support as `tatbot.target-pose/1` on
//! `tatbot/tracking/target/<pattern_id>`. No camera backend, no arm, no motion authority:
//! a print's pose is a number a consumer compares, never a permission.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tatbot_bus::{Envelope, Producer, Stamp, service::ServiceLease, transport::Bus};
use tatbot_visiond::{CalibrationBundle, FrameRecord, ReceivedFrameSet, capture_is_current};
use trackd::{
    capture::{OVERHEAD, prepare_capture_dir, write_capture},
    evidence::RollingEvidence,
    now_unix_ns, p95, subscribe_socket,
    worker::{Worker, finite_rows},
};

/// Recent sets kept from the overhead owner socket while a turn is paced.
const RING: usize = 8;
const SCHEMA: &str = "tatbot.target-pose/1";

#[derive(Parser)]
struct Args {
    #[arg(long, required = true)]
    connect: Vec<String>,
    #[arg(long)]
    node: String,
    /// The overhead RGB-D owner's frame socket: the observer's one view.
    #[arg(long)]
    overhead_socket: PathBuf,
    #[arg(long)]
    calibration: PathBuf,
    /// Installed stencil references, one directory each holding `tracking.json`
    /// beside its `stencil.png`; rescanned by mtime every turn, idle when empty.
    #[arg(long)]
    references: PathBuf,
    /// The observer venv's interpreter and the observer script it runs.
    #[arg(long)]
    python: PathBuf,
    #[arg(long)]
    observer: PathBuf,
    /// Scratch directory for the per-turn captures the estimator reads.
    #[arg(long)]
    work: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// One estimator turn per period.
    #[arg(long, default_value_t = 1000)]
    turn_ms: u64,
    #[arg(long, default_value_t = 3000.0)]
    max_age_ms: f64,
    #[arg(long, default_value_t = 67_108_864)]
    evidence_bytes: u64,
    #[arg(long, default_value_t = 4)]
    evidence_files: usize,
    #[arg(long, default_value_t = 0)]
    max_turns: u64,
}

fn frame_stamp(frame: &FrameRecord) -> i128 {
    frame
        .metadata
        .timestamps
        .normalized_unix_ns
        .unwrap_or(frame.metadata.timestamps.host_unix_ns)
}

/// A file's identity for the input fingerprint: path, size and mtime.
fn file_fingerprint(file: &Path) -> Result<Option<String>> {
    let Some(meta) = file.metadata().ok().filter(std::fs::Metadata::is_file) else {
        return Ok(None);
    };
    let modified = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(Some(format!(
        "{}\t{}\t{modified}\n",
        file.display(),
        meta.len()
    )))
}

/// Installed references and a fingerprint that changes when any is added,
/// removed or rewritten: the manifest, its image and the tile's `tile.json`
/// by path, size and mtime. The observer's loader verifies the
/// files against the manifest; this only decides when to restart it.
fn scan_references(directory: &Path) -> Result<(Vec<PathBuf>, String)> {
    let mut installed = BTreeMap::new();
    match std::fs::read_dir(directory) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry?.path();
                let manifest = entry.join("tracking.json");
                let Some(reference) = file_fingerprint(&manifest)? else {
                    continue;
                };
                let Some(image) = file_fingerprint(&entry.join("stencil.png"))? else {
                    continue;
                };
                let tile = file_fingerprint(&entry.join("tile.json"))?.unwrap_or_default();
                installed.insert(manifest, [reference, image, tile]);
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| {
                format!(
                    "opening stencil reference directory {}",
                    directory.display()
                )
            });
        }
    }
    let mut digest = Sha256::new();
    for file in installed.values().flatten() {
        digest.update(file);
    }
    Ok((
        installed.into_keys().collect(),
        hex::encode(digest.finalize()),
    ))
}

fn hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn valid_sigma(value: &serde_json::Value) -> bool {
    value.as_f64().is_some_and(|v| v.is_finite() && v >= 0.0)
}

fn stamp_target_support(
    support: &mut serde_json::Value,
    bundle_id: &str,
    observer_epoch: &str,
) -> Result<()> {
    let stamp = |block: &mut serde_json::Value| -> Result<()> {
        let map = block
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("target without support"))?;
        map.insert("motion_authority".into(), serde_json::json!(false));
        map.insert("bundle_id".into(), serde_json::json!(bundle_id));
        map.insert("observer_epoch".into(), serde_json::json!(observer_epoch));
        Ok(())
    };
    stamp(support)?;
    if let Some(copies) = support
        .get_mut("copies")
        .and_then(serde_json::Value::as_array_mut)
    {
        for copy in copies {
            if let Some(copy_support) = copy.get_mut("support") {
                stamp(copy_support)?;
            }
        }
    }
    Ok(())
}

/// Every target the estimator reported as one `tatbot.target-pose/1`
/// envelope on its print's topic. A malformed target refuses the whole turn:
/// a consumer never sees a pose whose shape the observer did not check.
fn publications(
    reply: &serde_json::Value,
    bundle_id: &str,
    producer: &Producer,
    seq: u64,
    set: &ReceivedFrameSet,
) -> Result<Vec<(String, Envelope<serde_json::Value>)>> {
    ensure!(
        reply["inventory_sha256"].as_str().is_some_and(hex64),
        "estimator reply lacks the reference inventory digest"
    );
    let targets = reply["targets"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("estimator reply lacks targets"))?;
    let observer_epoch = reply["observer_epoch"]
        .as_str()
        .filter(|epoch| !epoch.is_empty())
        .ok_or_else(|| anyhow::anyhow!("estimator reply lacks its observer epoch"))?;
    let mut out = Vec::new();
    let mut patterns = BTreeSet::new();
    for target in targets {
        let pattern = target["pattern_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("target without a pattern id"))?;
        ensure!(
            pattern.strip_prefix("stencil-").is_some_and(hex64),
            "invalid pattern id {pattern}"
        );
        ensure!(
            patterns.insert(pattern),
            "ambiguous duplicate physical print for pattern {pattern}"
        );
        ensure!(
            target["reference_id"].as_str().is_some_and(hex64),
            "target without its reference id"
        );
        let source = target["source"].as_str().unwrap_or("");
        let pose = &target["world_from_target"];
        let (translation_sigma_m, rotation_sigma_rad) = match source {
            "measured" => {
                let translation = &target["translation_sigma_m"];
                let rotation = &target["rotation_sigma_rad"];
                ensure!(
                    finite_rows(pose, 4, 4) && valid_sigma(translation) && valid_sigma(rotation),
                    "measured target lacks a finite pose or its sigmas"
                );
                (Some(translation), Some(rotation))
            }
            "lost" => {
                ensure!(pose.is_null(), "a lost target carries no pose");
                (None, None)
            }
            _ => anyhow::bail!("target source must be measured or lost"),
        };
        let reported_ns = target["capture_ns"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("target without a capture time"))?;
        let mut support = target["support"].clone();
        stamp_target_support(&mut support, bundle_id, observer_epoch)?;
        let payload = serde_json::json!({
            "target_id": pattern, "target_frame": "world", "source": source,
            "world_from_target": pose,
            "calibration_id": bundle_id,
            "inventory_sha256": reply["inventory_sha256"], "layout_sha256": target["reference_id"],
            "translation_sigma_m": translation_sigma_m, "rotation_sigma_rad": rotation_sigma_rad,
            "tag_ids": [], "support": support,
        });
        out.push((
            format!("tatbot/tracking/target/{pattern}"),
            Envelope {
                schema: SCHEMA.into(),
                producer: producer.clone(),
                stamp: Stamp {
                    mono_ns: 0,
                    // Only a measured target has an anchor exposure. The estimator
                    // dates a loss when it replies to this set.
                    wall_ns: if source == "measured" {
                        reported_ns
                    } else {
                        u64::try_from(set.timestamp_ns)?
                    },
                    basis: set.timestamp_basis.clone(),
                },
                seq,
                payload,
            },
        ));
    }
    Ok(out)
}

#[derive(Clone, Default, Serialize)]
struct CameraDelivery {
    socket_frames: u64,
    unique_socket_frames: u64,
    repeated_socket_frames: u64,
    sequence_skips: u64,
    selected_frames: u64,
    unique_selected_frames: u64,
    last_socket_sequence: Option<u64>,
    last_socket_stamp_ns: Option<i128>,
    last_selected_stamp_ns: Option<i128>,
}

#[derive(Clone, Default, Serialize)]
struct SocketDelivery {
    socket_sets: u64,
    ring_overwrites: u64,
    reconnects: u64,
    unselected_sets: u64,
    cameras: BTreeMap<String, CameraDelivery>,
}

impl SocketDelivery {
    fn received(&mut self, set: &ReceivedFrameSet) {
        self.socket_sets += 1;
        for frame in &set.frames {
            let row = self
                .cameras
                .entry(frame.metadata.sensor_name.clone())
                .or_default();
            let stamp = frame_stamp(frame);
            row.socket_frames += 1;
            if row.last_socket_stamp_ns.is_none_or(|last| stamp > last) {
                row.unique_socket_frames += 1;
            } else {
                row.repeated_socket_frames += 1;
            }
            if let Some(last) = row.last_socket_sequence {
                row.sequence_skips += frame
                    .metadata
                    .sequence
                    .saturating_sub(last.saturating_add(1));
            }
            row.last_socket_sequence = Some(frame.metadata.sequence);
            row.last_socket_stamp_ns = Some(stamp);
        }
    }

    fn selected(&mut self, set: &ReceivedFrameSet, skipped: usize) {
        self.unselected_sets += skipped as u64;
        for frame in &set.frames {
            let row = self
                .cameras
                .entry(frame.metadata.sensor_name.clone())
                .or_default();
            let stamp = frame_stamp(frame);
            row.selected_frames += 1;
            if row.last_selected_stamp_ns.is_none_or(|last| stamp > last) {
                row.unique_selected_frames += 1;
            }
            row.last_selected_stamp_ns = Some(stamp);
        }
    }
}

#[derive(Default)]
struct OverheadRing {
    sets: VecDeque<ReceivedFrameSet>,
    delivery: SocketDelivery,
}

impl OverheadRing {
    fn push(&mut self, set: ReceivedFrameSet) {
        self.delivery.received(&set);
        if self.sets.len() == RING {
            self.sets.pop_front();
            self.delivery.ring_overwrites += 1;
        }
        self.sets.push_back(set);
    }

    fn take(&mut self) -> Option<ReceivedFrameSet> {
        let buffered = self.sets.len();
        let chosen = self.sets.drain(..).max_by_key(|set| set.timestamp_ns)?;
        self.delivery.selected(&chosen, buffered - 1);
        Some(chosen)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.turn_ms > 0 && args.max_age_ms.is_finite() && args.max_age_ms > 0.0,
        "invalid observer limits"
    );
    let _owner = tatbot_visiond::ownership::CameraLease::acquire(
        &std::env::temp_dir().join("tatbot-stencild.lock"),
    )?;
    let calibration = CalibrationBundle::load(&args.calibration)?;
    std::fs::create_dir_all(&args.work)?;
    let bus = Bus::open(&args.connect).map_err(|e| anyhow::anyhow!("{e}"))?;
    let producer = Producer::this_process(args.node.clone(), "stencild");
    let lease = ServiceLease::declare(&bus, producer.clone(), "stencild", vec![SCHEMA.into()])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let overhead = Arc::new(Mutex::new(OverheadRing::default()));
    let incoming = overhead.clone();
    let reconnected = overhead.clone();
    let reader_error = subscribe_socket(
        &args.overhead_socket,
        move |set| {
            incoming.lock().unwrap_or_else(|e| e.into_inner()).push(set);
        },
        move || {
            let mut ring = reconnected.lock().unwrap_or_else(|e| e.into_inner());
            ring.delivery.reconnects += 1;
            ring.delivery.reconnects
        },
    )?;
    let mut output = RollingEvidence::new(
        args.output.clone(),
        args.evidence_bytes,
        args.evidence_files,
    )?;
    let owner = serde_json::json!({"role": OVERHEAD, "node": tatbot_bus::fleet::node_with_role(OVERHEAD),
        "via": "frame-socket", "observer": producer});
    let mut worker: Option<Worker> = None;
    let mut fingerprint = String::new();
    let mut turns = 0_u64;
    let mut published = 0_u64;
    let mut measured = 0_u64;
    let mut stale = 0_u64;
    let mut restarts = 0_u64;
    let mut last_age_ms = 0.0;
    let mut last_publication_age_ms = 0.0;
    let mut publication_ages = VecDeque::new();
    let mut last_capture_write_ms = 0.0;
    let mut last_estimator_ms = 0.0;
    let mut last_publish_ms = 0.0;
    let mut last_observer_timings = serde_json::Value::Null;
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
        let (references, current) = scan_references(&args.references)?;
        if current != fingerprint {
            // A changed reference set restarts the estimator with the new
            // bank; an emptied one leaves the observer idle, never exited.
            worker = None;
            fingerprint = current;
            eprintln!("references changed: {} installed", references.len());
        }
        if worker.is_none() && !references.is_empty() {
            let binding = args.work.join("binding.json");
            std::fs::write(
                &binding,
                serde_json::to_vec(&serde_json::json!({
                    "references": references, "calibration": calibration,
                    "robot_world": {"calibration_id": calibration.bundle_id, "frame": "world",
                        "world_from_base": [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]]},
                    "observer_epoch": format!("{}-{}", std::process::id(), now_unix_ns()?),
                    "evidence_kind": "live-rgbd",
                }))?,
            )?;
            match Worker::start(&args.python, &args.observer, &[&binding, &args.work]) {
                Ok(started) => worker = Some(started),
                Err(error) => {
                    restarts += 1;
                    eprintln!("estimator start: {error:#}");
                }
            }
        }
        {
            *lease.metrics.lock().unwrap() = BTreeMap::from([
                ("references".into(), references.len() as f64),
                ("turns".into(), turns as f64),
                ("published_targets".into(), published as f64),
                ("measured_targets".into(), measured as f64),
                ("stale_sets".into(), stale as f64),
                ("estimator_restarts".into(), restarts as f64),
                ("capture_age_ms".into(), last_age_ms),
                ("capture_to_publication_ms".into(), last_publication_age_ms),
                (
                    "capture_to_publication_p95_ms".into(),
                    p95(&publication_ages),
                ),
                ("capture_write_ms".into(), last_capture_write_ms),
                ("estimator_ms".into(), last_estimator_ms),
                ("publish_ms".into(), last_publish_ms),
                ("processing_p95_ms".into(), p95(&latencies)),
                ("estimator_up".into(), f64::from(u8::from(worker.is_some()))),
                ("updated_unix_ms".into(), now_unix_ns()? as f64 / 1e6),
            ]);
        }
        let Some(estimator) = worker.as_mut() else {
            std::thread::sleep(Duration::from_millis(args.turn_ms));
            continue;
        };
        let taken = overhead.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(set) = taken else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        let newest = set.timestamp_ns;
        let age_ms = (now_unix_ns()? - newest) as f64 / 1e6;
        last_age_ms = age_ms;
        if !capture_is_current(age_ms, args.max_age_ms) {
            stale += 1;
            continue;
        }
        let capture_started = Instant::now();
        let capture = prepare_capture_dir(&args.work, turns)?;
        let request = match write_capture(&capture, &set, &owner, &calibration.bundle_id) {
            Ok(path) => serde_json::json!({"captures": {OVERHEAD: path}, "errors": {}}),
            Err(error) => {
                serde_json::json!({"captures": {}, "errors": {OVERHEAD: format!("{error:#}")}})
            }
        };
        last_capture_write_ms = capture_started.elapsed().as_secs_f64() * 1000.0;
        let estimator_started = Instant::now();
        let reply = estimator.request_within(&request, Duration::from_secs(30));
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
        if let Some(error) = reply.get("error").and_then(|e| e.as_str()) {
            eprintln!("estimator turn {turns}: {error}");
        } else {
            last_observer_timings = reply["timings_ms"].clone();
            match publications(&reply, &calibration.bundle_id, &producer, turns, &set) {
                Ok(messages) => {
                    let publish_started = Instant::now();
                    for (topic, message) in messages {
                        let publish_ns = now_unix_ns()?;
                        let age_ms = (publish_ns - i128::from(message.stamp.wall_ns)) as f64 / 1e6;
                        last_publication_age_ms = age_ms;
                        trackd::record_sample(&mut publication_ages, age_ms);
                        output.write_record(&serde_json::to_vec(&message)?)?;
                        bus.publish(&topic, &message)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        published += 1;
                        measured += u64::from(message.payload["source"] == "measured");
                    }
                    last_publish_ms = publish_started.elapsed().as_secs_f64() * 1000.0;
                }
                Err(error) => eprintln!("estimator turn {turns} refused: {error:#}"),
            }
        }
        turns += 1;
        trackd::record_sample(&mut latencies, turn_started.elapsed().as_secs_f64() * 1000.0);
        eprintln!(
            "turn-profile {}",
            serde_json::json!({
                "turn": turns, "capture_write_ms": last_capture_write_ms,
                "estimator_ms": last_estimator_ms, "publish_ms": last_publish_ms,
                "capture_to_publication_ms": last_publication_age_ms,
                "observer": last_observer_timings,
                "inputs": {
                    "overhead": overhead.lock().unwrap_or_else(|e| e.into_inner()).delivery.clone(),
                },
            })
        );
        if args.max_turns > 0 && turns >= args.max_turns {
            break;
        }
        // One turn per period, however fast the estimator answered.
        let period = Duration::from_millis(args.turn_ms);
        if let Some(rest) = period.checked_sub(turn_started.elapsed()) {
            std::thread::sleep(rest);
        }
    }
    output.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tatbot_visiond::{
        FrameMetadata, FrameRecord, FrameTimestamps, PixelFormat, RecordedPayload, SensorKind,
        StreamProfile, time::TimestampDomain,
    };

    fn frame(name: &str, kind: SensorKind, stamp: i128, payload: RecordedPayload) -> FrameRecord {
        let (format, stream) = match &payload {
            RecordedPayload::Depth { .. } => (PixelFormat::Z16, "depth"),
            _ => (PixelFormat::Bgr8, "color"),
        };
        FrameRecord {
            metadata: FrameMetadata {
                sensor_name: name.into(),
                sensor_kind: kind,
                sequence: 1,
                profile: StreamProfile {
                    stream: stream.into(),
                    format,
                    width: 2,
                    height: 2,
                    fps_num: 30,
                    fps_den: 1,
                },
                timestamps: FrameTimestamps {
                    source_ns: Some(stamp),
                    source_domain: TimestampDomain::HostUnix,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 1,
                    host_unix_ns: stamp,
                    normalized_unix_ns: Some(stamp),
                },
                dropped_before: 0,
                calibration_id: Some("bundle".into()),
                flags: vec![],
                attributes: Default::default(),
            },
            payload,
        }
    }

    fn video() -> RecordedPayload {
        RecordedPayload::Video {
            format: PixelFormat::Bgr8,
            width: 2,
            height: 2,
            bytes: vec![7; 12],
        }
    }

    fn set(sequence: u64, stamp: i128, frames: Vec<FrameRecord>) -> ReceivedFrameSet {
        ReceivedFrameSet {
            envelope: None,
            sequence,
            timestamp_basis: "normalized_source".into(),
            timestamp_ns: stamp,
            maximum_skew_ns: 0,
            frames,
        }
    }

    #[test]
    fn ninth_arrival_evicts_the_oldest_even_when_it_has_the_newest_exposure() {
        let mut ring = OverheadRing::default();
        for (sequence, stamp) in (1..).zip([900, 100, 200, 300, 400, 500, 600, 700, 800]) {
            ring.push(set(sequence, stamp, vec![]));
        }
        let before = serde_json::to_value(&ring.delivery).unwrap();
        assert_eq!(before["ring_overwrites"], 1);
        assert_eq!(before["unselected_sets"], 0);

        let chosen = ring.take().unwrap();
        assert_eq!((chosen.sequence, chosen.timestamp_ns), (9, 800));
        let after = serde_json::to_value(&ring.delivery).unwrap();
        assert_eq!(after["ring_overwrites"], 1);
        assert_eq!(after["unselected_sets"], 7);
        assert!(ring.take().is_none());
    }

    #[test]
    fn equal_newest_exposures_select_the_later_arrival() {
        let mut ring = OverheadRing::default();
        for (sequence, stamp) in (1..).zip([200, 200, 100]) {
            ring.push(set(sequence, stamp, vec![]));
        }
        assert_eq!(ring.take().unwrap().sequence, 2);
    }

    #[test]
    fn delivery_counts_unique_camera_exposures_and_skipped_sets() {
        let mut delivery = SocketDelivery::default();
        let mut first = set(
            1,
            100,
            vec![frame("camera1", SensorKind::RealSense, 100, video())],
        );
        first.frames[0].metadata.sequence = 10;
        let mut repeated = set(
            2,
            100,
            vec![frame("camera1", SensorKind::RealSense, 100, video())],
        );
        repeated.frames[0].metadata.sequence = 10;
        let mut next = set(
            3,
            300,
            vec![frame("camera1", SensorKind::RealSense, 300, video())],
        );
        next.frames[0].metadata.sequence = 13;
        for set in [&first, &repeated, &next] {
            delivery.received(set);
        }
        delivery.selected(&next, 2);
        let camera = &delivery.cameras["camera1"];
        assert_eq!(delivery.socket_sets, 3);
        assert_eq!(delivery.unselected_sets, 2);
        assert_eq!(camera.socket_frames, 3);
        assert_eq!(camera.unique_socket_frames, 2);
        assert_eq!(camera.repeated_socket_frames, 1);
        assert_eq!(camera.sequence_skips, 2);
        assert_eq!(camera.unique_selected_frames, 1);
    }

    fn overhead_set(sequence: u64, stamp: i128) -> ReceivedFrameSet {
        let mut color = frame(
            "overhead_depth_color",
            SensorKind::RealSense,
            stamp,
            video(),
        );
        let mut depth = frame(
            "overhead_depth_depth",
            SensorKind::RealSense,
            stamp,
            RecordedPayload::Depth {
                width: 2,
                height: 2,
                bytes: vec![0; 8],
            },
        );
        for record in [&mut color, &mut depth] {
            record
                .metadata
                .attributes
                .insert("device_serial".into(), "d555".into());
            record
                .metadata
                .attributes
                .insert("capture_epoch".into(), "e".into());
        }
        depth
            .metadata
            .attributes
            .insert("aligned_to".into(), "overhead_depth_color".into());
        depth
            .metadata
            .attributes
            .insert("depth_units_m".into(), "0.0001".into());
        set(sequence, stamp, vec![color, depth])
    }

    #[test]
    fn capture_manifest_binds_frames_exposure_window_and_payload_digests() {
        let directory = tempfile::tempdir().unwrap();
        let producer = serde_json::json!({"role": OVERHEAD});
        let mut overhead = overhead_set(3, 1_000_000_000);
        overhead.frames[1].metadata.timestamps.normalized_unix_ns = Some(1_010_000_000);
        let path = write_capture(directory.path(), &overhead, &producer, "bundle").unwrap();
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(manifest["schema"], "tatbot.session-surface/1");
        assert_eq!(manifest["kind"], "live-capture");
        assert_eq!(manifest["geometry_calibration_id"], "bundle");
        assert_eq!(
            manifest["wrist_capture_window"],
            serde_json::json!({"after_ns": 1_000_000_000_i64, "before_ns": 1_010_000_000_i64})
        );
        let entry = &manifest["frames"]["overhead_depth_color"];
        let bytes = std::fs::read(
            directory
                .path()
                .join(entry["payload_file"].as_str().unwrap()),
        )
        .unwrap();
        assert_eq!(bytes, vec![7; 12]);
        assert_eq!(entry["payload_bytes"], 12);
        assert_eq!(
            entry["sha256"],
            "8c62e33c921a684edb51ef2a4d736908a18f35ff4ff8e56862d4021b81bea2fa"
        );
        assert_eq!(entry["metadata"]["sensor_name"], "overhead_depth_color");
        // Another camera's frame and a foreign bundle are refused.
        let mut foreign = overhead_set(5, 1_000_000_000);
        foreign.frames[0].metadata.sensor_name = "camera1".into();
        assert!(write_capture(directory.path(), &foreign, &producer, "bundle").is_err());
        assert!(
            write_capture(
                directory.path(),
                &overhead_set(6, 1_000_000_000),
                &producer,
                "other"
            )
            .is_err()
        );
    }

    #[test]
    fn reinstalling_one_reference_keeps_the_others_observable() {
        let directory = tempfile::tempdir().unwrap();
        let steady = directory.path().join("steady");
        let changing = directory.path().join("changing");
        for reference in [&steady, &changing] {
            std::fs::create_dir(reference).unwrap();
            std::fs::write(reference.join("tracking.json"), b"{}").unwrap();
            std::fs::write(reference.join("stencil.png"), b"png").unwrap();
        }
        let manifest = changing.join("tracking.json");
        let staged = changing.join("staged");
        let installed = scan_references(directory.path()).unwrap();
        std::fs::rename(&manifest, &staged).unwrap();
        let withdrawn = scan_references(directory.path()).unwrap();
        assert_eq!(withdrawn.0, [steady.join("tracking.json")]);
        std::fs::rename(&staged, &manifest).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..256 {
                    std::fs::rename(&manifest, &staged).unwrap();
                    std::fs::rename(&staged, &manifest).unwrap();
                }
            });
            for _ in 0..256 {
                let observed = scan_references(directory.path()).unwrap();
                assert!(observed == installed || observed == withdrawn);
            }
        });
    }

    #[test]
    fn removing_the_reference_directory_during_a_scan_keeps_the_observer_idle() {
        let directory = tempfile::tempdir().unwrap();
        let references = directory.path().join("references");
        let idle = scan_references(&references).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..512 {
                    std::fs::create_dir(&references).unwrap();
                    std::fs::remove_dir(&references).unwrap();
                }
            });
            for _ in 0..512 {
                assert_eq!(scan_references(&references).unwrap(), idle);
            }
        });
    }

    #[test]
    fn a_manifest_passed_as_the_reference_directory_is_a_scan_error() {
        let directory = tempfile::tempdir().unwrap();
        let manifest = directory.path().join("tracking.json");
        std::fs::write(&manifest, b"{}").unwrap();

        let error = scan_references(&manifest).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::NotADirectory
        );
    }

    #[test]
    fn references_are_rescanned_by_mtime_and_none_means_idle() {
        let directory = tempfile::tempdir().unwrap();
        let (paths, idle) = scan_references(directory.path()).unwrap();
        assert!(paths.is_empty());
        assert_eq!(
            scan_references(&directory.path().join("absent")).unwrap().1,
            idle
        );
        // An incomplete install (no image beside the manifest) is not a reference.
        let seed = directory.path().join("tatbot-43");
        std::fs::create_dir(&seed).unwrap();
        std::fs::write(seed.join("tracking.json"), b"{}").unwrap();
        assert_eq!(scan_references(directory.path()).unwrap().1, idle);
        std::fs::write(seed.join("stencil.png"), b"png").unwrap();
        let (paths, installed) = scan_references(directory.path()).unwrap();
        assert_eq!(paths, vec![seed.join("tracking.json")]);
        assert_ne!(installed, idle);
        assert_eq!(scan_references(directory.path()).unwrap().1, installed);
        // A rewritten manifest (a later mtime) is a new bank.
        let later = std::time::SystemTime::now() + Duration::from_secs(5);
        std::fs::File::options()
            .write(true)
            .open(seed.join("tracking.json"))
            .unwrap()
            .set_modified(later)
            .unwrap();
        let (_, rewritten) = scan_references(directory.path()).unwrap();
        assert_ne!(rewritten, installed);
        // A tile print's layout beside the manifest is part of the bank.
        std::fs::write(seed.join("tile.json"), b"{}").unwrap();
        let (paths, tiled) = scan_references(directory.path()).unwrap();
        assert_eq!(paths, vec![seed.join("tracking.json")]);
        assert_ne!(tiled, rewritten);
        std::fs::remove_dir_all(&seed).unwrap();
        assert_eq!(scan_references(directory.path()).unwrap().1, idle);
    }

    fn observer_producer() -> Producer {
        Producer {
            node: "observer".into(),
            pid: 1,
            sha: "a".repeat(40),
            run_id: "test".into(),
        }
    }

    fn measured_reply() -> serde_json::Value {
        serde_json::json!({
            "inventory_sha256": "d".repeat(64),
            "observer_epoch": "test-epoch-1",
            "targets": [{
                "pattern_id": format!("stencil-{}", "b".repeat(64)),
                "reference_id": "e".repeat(64),
                "source": "measured",
                "world_from_target": [
                    [1.0, 0.0, 0.0, 0.1],
                    [0.0, 1.0, 0.0, 0.2],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0]
                ],
                "translation_sigma_m": 0.001,
                "rotation_sigma_rad": 0.01,
                "capture_ns": 1_000_000_000_u64,
                "support": {"anchor_camera": "overhead_depth_color", "anchors": 12}
            }]
        })
    }

    #[test]
    fn an_observation_becomes_one_target_pose_per_print_with_support_and_no_motion_authority() {
        let producer = observer_producer();
        let mut reply = measured_reply();
        reply["targets"][0]["support"]["motion_authority"] = serde_json::json!(true);
        let lost = serde_json::json!({
            "pattern_id": format!("stencil-{}", "c".repeat(64)),
            "reference_id": "f".repeat(64),
            "source": "lost",
            "world_from_target": null,
            "capture_ns": 2_000_000_000_u64,
            "support": {"anchor_camera": null, "anchors": 0, "reason": "no measured anchors"}
        });
        reply["targets"].as_array_mut().unwrap().push(lost);
        let target = &reply["targets"][0];
        let pattern = target["pattern_id"].as_str().unwrap();
        let mut capture = overhead_set(3, 990_000_000);
        capture.frames[0].metadata.timestamps.normalized_unix_ns = Some(1_000_000_000);
        capture.maximum_skew_ns = 10_000_000;
        let messages = publications(&reply, "bundle", &producer, 7, &capture).unwrap();
        assert_eq!(messages.len(), 2);
        let (topic, message) = &messages[0];
        assert_eq!(topic, &format!("tatbot/tracking/target/{pattern}"));
        assert_eq!(message.schema, SCHEMA);
        assert_eq!(message.seq, 7);
        assert_eq!(message.stamp.wall_ns, 1_000_000_000);
        let payload = &message.payload;
        assert_eq!(payload["target_id"], pattern);
        assert_eq!(payload["target_frame"], "world");
        assert_eq!(payload["source"], "measured");
        assert_eq!(payload["calibration_id"], "bundle");
        assert_eq!(payload["layout_sha256"], "e".repeat(64));
        assert_eq!(payload["inventory_sha256"], "d".repeat(64));
        assert_eq!(payload["support"]["observer_epoch"], "test-epoch-1");
        assert_eq!(payload["world_from_target"], target["world_from_target"]);
        assert_eq!(payload["translation_sigma_m"], 0.001);
        assert_eq!(payload["tag_ids"], serde_json::json!([]));
        // The estimator cannot grant what the observer never holds.
        assert_eq!(payload["support"]["motion_authority"], false);
        assert_eq!(payload["support"]["bundle_id"], "bundle");
        assert_eq!(payload["support"]["anchor_camera"], "overhead_depth_color");
        let (_, lost_message) = &messages[1];
        assert_eq!(lost_message.payload["source"], "lost");
        assert_eq!(
            lost_message.stamp.wall_ns, 990_000_000,
            "a lost print must be dated at capture even when the estimator replies later"
        );
        assert!(lost_message.payload["world_from_target"].is_null());
        assert!(lost_message.payload["translation_sigma_m"].is_null());
        // A malformed target refuses the turn: a measured print without a
        // pose, a pattern id that is not a stencil identity, a reply without
        // its inventory digest.
        let mut broken = reply.clone();
        broken["targets"][0]["world_from_target"] = serde_json::Value::Null;
        assert!(publications(&broken, "bundle", &producer, 8, &capture).is_err());
        let mut broken = reply.clone();
        broken["targets"][0]["pattern_id"] = serde_json::json!("wrist");
        assert!(publications(&broken, "bundle", &producer, 8, &capture).is_err());
        let mut broken = reply.clone();
        broken["inventory_sha256"] = serde_json::Value::Null;
        assert!(publications(&broken, "bundle", &producer, 8, &capture).is_err());
        let mut ambiguous = reply.clone();
        ambiguous["targets"]
            .as_array_mut()
            .unwrap()
            .push(reply["targets"][0].clone());
        assert!(
            publications(&ambiguous, "bundle", &producer, 8, &capture)
                .unwrap_err()
                .to_string()
                .contains("ambiguous duplicate physical print")
        );
    }

    #[test]
    fn copy_support_cannot_override_motion_authority_bundle_or_epoch() {
        let producer = observer_producer();
        let mut reply = measured_reply();
        let target = &mut reply["targets"][0];
        target["support"]["copies"] = serde_json::json!([{
            "world_from_target": target["world_from_target"],
            "translation_sigma_m": 0.002,
            "rotation_sigma_rad": 0.02,
            "support": {
                "anchor_camera": "overhead_depth_color",
                "motion_authority": true,
                "bundle_id": "foreign",
                "observer_epoch": "spoofed"
            }
        }]);
        let capture = overhead_set(3, 1_000_000_000);
        let messages = publications(&reply, "bundle", &producer, 7, &capture).unwrap();
        let copy_support = &messages[0].1.payload["support"]["copies"][0]["support"];
        assert_eq!(copy_support["motion_authority"], false);
        assert_eq!(copy_support["bundle_id"], "bundle");
        assert_eq!(copy_support["observer_epoch"], "test-epoch-1");
        let mut malformed = reply;
        malformed["targets"][0]["support"]["copies"][0]["support"] = serde_json::Value::Null;
        assert!(publications(&malformed, "bundle", &producer, 8, &capture).is_err());
    }

    #[test]
    fn capture_dir_recovers_from_leftover_turn_directory() {
        let work = tempfile::tempdir().unwrap();
        let stale = work.path().join("capture-0");
        std::fs::create_dir(&stale).unwrap();
        std::fs::write(stale.join("overhead-depth.json"), b"stale").unwrap();
        let capture = prepare_capture_dir(work.path(), 0).unwrap();
        assert_eq!(capture, stale);
        assert!(capture.is_dir());
        assert_eq!(std::fs::read_dir(&capture).unwrap().count(), 0);
    }
}
