//! Rerun bridge for synchronized Tatbot camera recordings.
//!
//! This is intentionally an adapter, not a second capture pipeline. The
//! capture contract remains authoritative; this module only turns complete
//! synchronized sets into ordered Rerun images, depth images, and metadata.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    PixelFormat, RecordedPayload, SynchronizedFrameSet,
    sync::NewestPerCamera,
    tags::WristMarkers,
};

/// One application id for the whole project: Rerun keys blueprints by
/// application id, so every producer shares the display-owned blueprint
/// (`tatbot-viewer@` `ExecStartPost`, docs/vision.md).
pub const APP_ID: &str = "tatbot";

/// The shared wall-clock timeline every producer logs on
/// (`tatbot_rerun.TIMELINE`); the blueprint's time panel follows it.
pub const TIMELINE: &str = "capture_time";

pub use crate::STANDING_RECORDING;

/// `HH:MM` of the first `YYYYMMDD[T_-]HHMMSS[Z]` stamp in a recording id, and
/// the byte range it occupies. Every minted id carries one: run ids lead with
/// it, workflow ids follow a prefix.
fn recording_stamp(recording_id: &str) -> Option<(std::ops::Range<usize>, String)> {
    let bytes = recording_id.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    (0..bytes.len()).find_map(|start| {
        if !(start..start + 8).all(digit) || !matches!(bytes.get(start + 8), Some(b'T' | b'_' | b'-')) {
            return None;
        }
        let time = start + 9;
        if !(time..time + 6).all(digit) {
            return None;
        }
        let mut end = time + 6;
        if bytes.get(end) == Some(&b'Z') {
            end += 1;
        }
        let glued_before = start > 0 && bytes[start - 1] != b'-';
        let glued_after = bytes.get(end).is_some_and(|b| *b != b'-');
        if glued_before || glued_after {
            return None;
        }
        let hhmm = format!("{}:{}", &recording_id[time..time + 2], &recording_id[time + 2..time + 4]);
        Some((start..end, hhmm))
    })
}

/// The name the viewer's source list shows for a recording, derived from its
/// id alone so every producer joining that id sends the same static value
/// (`tatbot_rerun.recording_name`). A bare run id names nothing here: the
/// session that owns it sends the session's own name. Rerun otherwise shows
/// `<unknown>`, because joining an explicit recording id disables the SDK's
/// default properties.
pub fn recording_name(recording_id: &str) -> Option<String> {
    if recording_id == STANDING_RECORDING {
        return Some("Rig preview".into());
    }
    let (prefix, time) = match recording_stamp(recording_id) {
        Some((range, _)) if range.start == 0 => return None,
        Some((range, hhmm)) => (&recording_id[..range.start - 1], Some(hhmm)),
        None => (recording_id, None),
    };
    let mut words = prefix.replace('-', " ").trim().to_owned();
    if let Some(first) = words.get(..1) {
        words.replace_range(..1, &first.to_ascii_uppercase());
    }
    if words.is_empty() {
        return None;
    }
    Some(match time {
        Some(hhmm) => format!("{words} {hhmm}"),
        None => words,
    })
}

#[derive(Debug, Serialize)]
struct SessionMetadata<'a> {
    schema_version: u32,
    workflow: &'a str,
    recording_id: Option<&'a str>,
    producer_host: String,
    producer_pid: u32,
    started_unix_ns: u128,
    source_commit: &'static str,
    urdf_path: Option<String>,
    urdf_sha256: Option<String>,
    calibration_id: Option<&'a str>,
}

#[derive(Debug)]
pub struct RerunViewer {
    recording: rerun::RecordingStream,
    /// When set, color frames are JPEG-encoded at this quality before logging
    /// (depth stays lossless), shrinking recordings ~20-50x. Encoding 5 MP
    /// frames costs real CPU, so callers put the viewer behind `RerunSink`.
    /// Offline replay and remote live capture enable it; local output may keep
    /// raw frames when fidelity matters more than size.
    jpeg_quality: Option<u8>,
    /// When set, depth planes are logged RVL-compressed (`EncodedDepthImage`:
    /// lossless, on the D555's table a seventh of the raw bytes), and render
    /// as the same cloud under their Pinhole.
    compressed_depth: bool,
    /// Camera entities whose static display orientation has been logged
    /// (`orient_camera`), so it goes out once, on the first frame.
    oriented: Mutex<HashSet<String>>,
    /// The static Pinhole last logged per fixed-camera image entity; a
    /// changed camera model or payload size logs it again.
    pinholes: Mutex<HashMap<String, PinholeModel>>,
    /// The D555's newest colour frame, as logged: the bus sends its colour
    /// and depth apart (5 Hz and 1 Hz), and the depth cloud takes its colours
    /// from the latest colour image (`depth_cloud`).
    overhead_color: Mutex<Option<crate::FrameRecord>>,
    /// The newest capture stamp and the image size per colour image entity,
    /// for its age label.
    newest: Mutex<BTreeMap<String, (i128, [u32; 2])>>,
    /// Colour image entities labelled with a placeholder until their first
    /// frame ([`Self::await_image`]).
    awaited: Mutex<BTreeMap<String, Placeholder>>,
    /// The stamp of the frame each wrist colour image entity shows now, its
    /// markers cleared from just before it ([`Self::log_markers`]).
    shown: Mutex<HashMap<String, i64>>,
    tracking_registration: Mutex<Option<TrackingPlacement>>,
    /// The hub's stream when [`Self::connect_or_save`] opened one, so its
    /// loss can be seen ([`Self::hub_lost`]).
    hub: Option<HubSink>,
}

/// The hub's gRPC sink, shared by the recording and its viewer so the viewer
/// can read the stream's state, which a `RecordingStream` does not expose.
#[derive(Clone)]
struct HubSink(Arc<rerun::sink::GrpcSink>);

impl std::fmt::Debug for HubSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HubSink({:?})", self.0.status())
    }
}

impl rerun::sink::LogSink for HubSink {
    fn send(&self, msg: rerun::log::LogMsg) {
        rerun::sink::LogSink::send(&*self.0, msg);
    }

    fn flush_blocking(
        &self,
        timeout: std::time::Duration,
    ) -> Result<(), rerun::sink::SinkFlushError> {
        rerun::sink::LogSink::flush_blocking(&*self.0, timeout)
    }

    fn default_batcher_config(&self) -> rerun::log::ChunkBatcherConfig {
        rerun::sink::LogSink::default_batcher_config(&*self.0)
    }
}

/// Where the subscriber draws trackd's, posed's, and rigid-target world-frame overlays.
#[derive(Debug, Clone)]
enum TrackingPlacement {
    /// As published: the bus's camera world, which on the demo stack is the
    /// D555 colour optical frame and so the ROS `world` (the Demo view).
    CameraWorld,
    /// Moved into the URDF root by the robot-world registration that was
    /// solved against `calibration_id`.
    RobotRoot {
        calibration_id: String,
        root_from_world: RigidTransform,
    },
}

/// A fixed camera's pinhole at the size one payload has: focal length,
/// principal point and resolution, in that payload's pixels, and `scale`, its
/// pixels over the camera's own (what readers of full frames report in).
#[derive(Debug, Clone, Copy, PartialEq)]
struct PinholeModel {
    focal: [f32; 2],
    principal: [f32; 2],
    resolution: [f32; 2],
    scale: [f32; 2],
}

/// How a camera's panes are turned in the viewer, degrees about the image
/// normal (Rerun's 2D frame is y-down, so a negative angle reads
/// counter-clockwise on screen). The D405s sit rotated on the wrist, so
/// their panes are turned back upright: RealSense 1 (`wrist_1`, the
/// session's) counter-clockwise, RealSense 2 (`wrist_2`, turned 180 degrees
/// about the wrist from 1's) clockwise. This is a static
/// in-plane `Transform3D` on the camera entity: the pixels, the recording,
/// and every hover readout stay in sensor coordinates.
fn display_rotation_deg(sensor_name: &str) -> Option<f32> {
    match sensor_name
        .rsplit_once('_')
        .map_or(sensor_name, |(device, _)| device)
    {
        "realsense1" => Some(-90.0),
        "realsense2" => Some(90.0),
        _ => None,
    }
}

/// A label's point on a camera's image, in its pixels, placed where
/// RealSense 2's turn (+90) shows `at`: RealSense 1 is turned the other way
/// (-90), so its point turns 180 deg about the image centre and its labels
/// read at the top of its pane, as 2's do, not cut at the
/// bottom (station, 2026-10-23). `rotation` is `display_rotation_deg`'s.
fn label_point(rotation: Option<f32>, [width, height]: [u32; 2], [x, y]: [f32; 2]) -> [f32; 2] {
    match rotation {
        Some(degrees) if (degrees + 90.0).abs() < 1e-3 => [width as f32 - x, height as f32 - y],
        _ => [x, y],
    }
}

/// `display_rotation_deg` of the camera an image entity (`camera_entity`'s
/// `cameras/<nn>_<device>/<stream>`) belongs to.
fn entity_rotation(image: &str) -> Option<f32> {
    let camera = image.trim_start_matches('/').strip_prefix("cameras/")?;
    let (_, device) = camera.split('/').next()?.split_once('_')?;
    display_rotation_deg(device)
}

/// The fixed overhead D555's streams, `overhead_depth_<stream>`.
fn is_overhead_camera(sensor_name: &str) -> bool {
    sensor_name.starts_with("overhead_depth_")
}

/// The D555 colour stream its depth is aligned to.
const OVERHEAD_COLOR_SENSOR: &str = "overhead_depth_color";

/// The owner's full-resolution intrinsics (`tatbot.camera-intrinsics/1`:
/// `fx fy ppx ppy width height`, in the frame's `intrinsics` attribute)
/// scaled by payload size over full size. A bus or viewer downscale updates
/// the profile and keeps the attribute, so the two together give the model.
fn scaled_pinhole(metadata: &crate::FrameMetadata) -> Option<PinholeModel> {
    let intrinsics: serde_json::Value =
        serde_json::from_str(metadata.attributes.get("intrinsics")?).ok()?;
    let number = |key: &str| intrinsics[key].as_f64().filter(|v| v.is_finite());
    let (width, height) = (number("width")?, number("height")?);
    let (fx, fy) = (number("fx")?, number("fy")?);
    if width <= 0.0 || height <= 0.0 || fx <= 0.0 || fy <= 0.0 {
        return None;
    }
    let payload = [
        f64::from(metadata.profile.width),
        f64::from(metadata.profile.height),
    ];
    let scale = [payload[0] / width, payload[1] / height];
    Some(PinholeModel {
        focal: [(fx * scale[0]) as f32, (fy * scale[1]) as f32],
        principal: [
            (number("ppx")? * scale[0]) as f32,
            (number("ppy")? * scale[1]) as f32,
        ],
        resolution: payload.map(|v| v as f32),
        scale: scale.map(|v| v as f32),
    })
}

/// An image's age as its label shows it.
fn age_text(age_ns: i128) -> String {
    // A few ms of skew between the producer's clock and this one reads 0.
    let seconds = age_ns as f64 / 1e9;
    if seconds < -1.0 {
        "age ?".into()
    } else if seconds < 10.0 {
        let seconds = seconds.max(0.0);
        format!("{seconds:.1} s old")
    } else if seconds < 120.0 {
        format!("{seconds:.0} s old")
    } else {
        format!("{:.0} min old", seconds / 60.0)
    }
}

/// An awaited image's label and the size, pixels, its first frame will have.
type Placeholder = (String, [u32; 2]);

/// Not applicable yet: the demo status colours' grey.
const PLACEHOLDER_GREY: [u8; 3] = [127, 140, 141];

/// Green while live, amber once a frame is a few seconds behind, red when
/// the camera has stopped sending.
fn age_color(age_ns: i128) -> [u8; 3] {
    if age_ns < 2_000_000_000 {
        [90, 220, 90]
    } else if age_ns < 30_000_000_000 {
        [240, 190, 40]
    } else {
        [235, 80, 70]
    }
}

/// A wrist D405's streams, `realsense<n>_<stream>`: the only cameras whose
/// owner sends the tags it found.
fn is_wrist_camera(sensor_name: &str) -> bool {
    sensor_name.starts_with("realsense")
}

/// A marker's colour: green kept by an accepted fit, amber kept by a fit
/// that was not accepted, red read and left out (`age_color`'s three).
fn marker_color(fit: bool, accepted: bool) -> [u8; 3] {
    match (fit, accepted) {
        (true, true) => [90, 220, 90],
        (true, false) => [240, 190, 40],
        _ => [235, 80, 70],
    }
}

/// The tracker overlays drawn on the overhead D555's colour at
/// `<image>/fiducials/<group>` ([`RerunViewer::log_tracking`]: the
/// wrist target's tags, `ee/<target>`; [`RerunViewer::log_target`]: a print's
/// markers, `print/<pattern>`; [`RerunViewer::log_body`]: the body observer's
/// 2D skeleton, `body/<body_id>`; [`RerunViewer::log_head`]: the head
/// observer's 2D landmarks, `head/<head_id>`; [`RerunViewer::log_constellation`]:
/// the constellation tracker's fiducial stickers, `constellation/<view>`;
/// [`RerunViewer::log_scene_tags`]: a scene target's — palette, rinse holder or
/// xArm hub or tool module — `<target>`, read by the cockpit itself). The wrist targets', scene
/// anchors' and constellation's few tags are labelled with their ids alone (a
/// target's name beside each overlapped its neighbour's on the cube's adjacent
/// faces, station 2026-11-09); a print's markers are too many and too small in
/// that pane to label.
const OVERHEAD_FIDUCIALS: &str = "fiducials";
/// The wrist target's tags the pose was solved from, and those read beside them.
const EE_TAG_USED: [u8; 3] = [80, 200, 255];
const EE_TAG_READ: [u8; 3] = [150, 150, 150];
/// A print's markers, in its outline's colour ([`RerunViewer::log_target`]).
const PRINT_MARKER: [u8; 3] = [255, 200, 0];
/// A scene target's tags: the palette's, the rinse holder's and the xArm
/// hub's and tool module's ([`RerunViewer::log_scene_tags`]).
#[cfg(feature = "fiducials")]
const SCENE_TAG: [u8; 3] = [120, 230, 140];

/// One marker's outline, in pixels of the image it is drawn on.
struct Quad {
    corners: [[f32; 2]; 4],
    color: [u8; 3],
    label: Option<String>,
}

impl Quad {
    /// A reader's corners (pixel centres at integers) in an image `scale`
    /// times the reader's, whose pixel centres Rerun puts at halves.
    fn scaled(corners: [[f32; 2]; 4], scale: [f32; 2], color: [u8; 3], label: Option<String>) -> Self {
        let corners = corners.map(|[u, v]| [(u + 0.5) * scale[0], (v + 0.5) * scale[1]]);
        Self { corners, color, label }
    }

    fn centre(&self) -> [f32; 2] {
        let [x, y] = self.corners.iter().fold([0.0, 0.0], |[x, y], [u, v]| [x + u, y + v]);
        [x / 4.0, y / 4.0]
    }
}

/// `n` corners, `[u, v]` each, from a JSON array of pairs (a reader's
/// pixels); None when it is not one.
fn json_corners(value: &serde_json::Value) -> Option<Vec<[f32; 2]>> {
    value
        .as_array()?
        .iter()
        .map(|pair| match pair.as_array()?.as_slice() {
            [u, v] => Some([u.as_f64()? as f32, v.as_f64()? as f32]),
            _ => None,
        })
        .collect()
}

/// The wrist target's tags a tracking pose's overhead colour detections read
/// (`estimate.detections.overhead_depth_color`: corners in the camera's own
/// pixels), those it was solved from (`tag_ids`) in [`EE_TAG_USED`].
fn ee_tag_quads(value: &serde_json::Value, scale: [f32; 2]) -> Vec<Quad> {
    let used: HashSet<u64> = value["tag_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_u64)
        .collect();
    let solved = value["cameras"]
        .as_array()
        .is_some_and(|cameras| cameras.iter().any(|c| c == OVERHEAD_COLOR_SENSOR));
    value["estimate"]["detections"][OVERHEAD_COLOR_SENSOR]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|detection| {
            let id = detection["tag_id"].as_u64()?;
            let corners: [[f32; 2]; 4] = json_corners(&detection["corners_px"])?.try_into().ok()?;
            let color = if solved && used.contains(&id) { EE_TAG_USED } else { EE_TAG_READ };
            Some(Quad::scaled(corners, scale, color, Some(id.to_string())))
        })
        .collect()
}

/// A measured print's markers the overhead colour kept
/// (`support.anchor_pixels`, four corners a marker in `support.markers.ids`'
/// order, the camera's own pixels); none for another anchor camera, a lost
/// print or a sample without them.
fn print_marker_quads(value: &serde_json::Value, scale: [f32; 2]) -> Vec<Quad> {
    let support = &value["support"];
    if value["source"] != "measured" || support["anchor_camera"] != OVERHEAD_COLOR_SENSOR {
        return Vec::new();
    }
    let ids = support["markers"]["ids"].as_array().map_or(0, Vec::len);
    match json_corners(&support["anchor_pixels"]) {
        Some(pixels) if pixels.len() == 4 * ids => pixels
            .chunks_exact(4)
            .map(|c| Quad::scaled([c[0], c[1], c[2], c[3]], scale, PRINT_MARKER, None))
            .collect(),
        _ => Vec::new(),
    }
}

/// The line naming a wrist frame's markers under the image's age label.
fn markers_text(read: &WristMarkers) -> String {
    let used = read.markers.iter().filter(|m| m.fit).count();
    let all = read.markers.len();
    match (used, read.accepted) {
        (0, _) => format!("{}: {all} markers, none used", read.reading),
        (_, true) => format!("{}: {used} of {all} markers used", read.reading),
        (_, false) => format!("{}: {used} of {all} markers, fit rejected", read.reading),
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RerunSinkStats {
    pub submitted: u64,
    pub logged: u64,
    pub dropped_replaced: u64,
    pub errors: u64,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RrdSanitizeStats {
    pub kept_messages: u64,
    pub dropped_blueprint_messages: u64,
}

/// Rewrite a standalone RRD into one fleet recording while discarding every
/// blueprint store and activation. The fixed application blueprint is owned by
/// the display server; importing an artifact may only add recording data.
pub fn sanitize_rrd_for_fleet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    recording_id: &str,
) -> Result<RrdSanitizeStats> {
    anyhow::ensure!(
        !recording_id.is_empty()
            && recording_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte)),
        "recording id contains unsupported characters"
    );
    let input = input.as_ref();
    let output = output.as_ref();
    anyhow::ensure!(input != output, "RRD input and output must differ");
    let reader = BufReader::new(
        fs::File::open(input).with_context(|| format!("opening RRD {}", input.display()))?,
    );
    let messages = re_log_encoding::DecoderApp::decode_eager(reader)
        .with_context(|| format!("decoding RRD {}", input.display()))?;
    let writer = BufWriter::new(
        fs::File::create(output)
            .with_context(|| format!("creating sanitized RRD {}", output.display()))?,
    );
    let mut encoder = re_log_encoding::Encoder::new_eager(
        re_log_encoding::CrateVersion::LOCAL,
        re_log_encoding::EncodingOptions::PROTOBUF_COMPRESSED,
        writer,
    )?;
    let application_id = re_log_types::ApplicationId::from(APP_ID);
    let rewrite = |store_id: re_log_types::StoreId| {
        store_id
            .with_application_id(application_id.clone())
            .with_recording_id(recording_id.to_owned())
    };
    let mut stats = RrdSanitizeStats {
        kept_messages: 0,
        dropped_blueprint_messages: 0,
    };
    for message in messages {
        let message = match message? {
            rerun::log::LogMsg::BlueprintActivationCommand(_) => {
                stats.dropped_blueprint_messages += 1;
                continue;
            }
            rerun::log::LogMsg::SetStoreInfo(mut info) => {
                if info.info.store_id.is_blueprint() {
                    stats.dropped_blueprint_messages += 1;
                    continue;
                }
                info.info.store_id = rewrite(info.info.store_id);
                rerun::log::LogMsg::SetStoreInfo(info)
            }
            rerun::log::LogMsg::ArrowMsg(store_id, message) => {
                if store_id.is_blueprint() {
                    stats.dropped_blueprint_messages += 1;
                    continue;
                }
                rerun::log::LogMsg::ArrowMsg(rewrite(store_id), message)
            }
        };
        encoder.append(&message)?;
        stats.kept_messages += 1;
    }
    encoder.finish()?;
    encoder.flush_blocking()?;
    Ok(stats)
}

#[derive(Debug, Default)]
struct LatestFrameState {
    pending: NewestPerCamera,
    closed: bool,
    stats: RerunSinkStats,
}

impl LatestFrameState {
    fn submit(&mut self, set: Arc<SynchronizedFrameSet>) {
        self.stats.submitted = self.stats.submitted.saturating_add(1);
        if self.pending.put(set).is_some() {
            self.stats.dropped_replaced = self.stats.dropped_replaced.saturating_add(1);
        }
    }
}

/// Best-effort visualization sink. Submission only holds a short mutex and
/// replaces stale pending data; serialization, JPEG work, and network I/O run
/// on a dedicated thread and can never backpressure authoritative capture.
pub struct RerunSink {
    state: Arc<(Mutex<LatestFrameState>, Condvar)>,
    worker: Option<JoinHandle<Result<RerunSinkStats>>>,
}

impl RerunSink {
    pub fn new(viewer: RerunViewer) -> Self {
        let state = Arc::new((Mutex::new(LatestFrameState::default()), Condvar::new()));
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || -> Result<RerunSinkStats> {
            loop {
                let set = {
                    let (lock, wake) = &*worker_state;
                    let mut current = lock.lock().unwrap_or_else(|error| error.into_inner());
                    while current.pending.is_empty() && !current.closed {
                        current = wake
                            .wait(current)
                            .unwrap_or_else(|error| error.into_inner());
                    }
                    match current.pending.take() {
                        Some(set) => set,
                        None if current.closed => break,
                        None => continue,
                    }
                };
                let result = viewer.log_set(&set);
                let (lock, _) = &*worker_state;
                let mut current = lock.lock().unwrap_or_else(|error| error.into_inner());
                match result {
                    Ok(()) => current.stats.logged = current.stats.logged.saturating_add(1),
                    Err(error) => {
                        current.stats.errors = current.stats.errors.saturating_add(1);
                        current.stats.last_error = Some(error.to_string());
                    }
                }
            }
            viewer.finish()?;
            let (lock, _) = &*worker_state;
            let stats = lock
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .stats
                .clone();
            Ok(stats)
        });
        Self {
            state,
            worker: Some(worker),
        }
    }

    pub fn submit(&self, set: Arc<SynchronizedFrameSet>) {
        let (lock, wake) = &*self.state;
        let mut current = lock.lock().unwrap_or_else(|error| error.into_inner());
        current.submit(set);
        wake.notify_one();
    }

    pub fn finish(mut self) -> Result<RerunSinkStats> {
        self.close();
        self.join()
    }

    fn close(&self) {
        let (lock, wake) = &*self.state;
        lock.lock()
            .unwrap_or_else(|error| error.into_inner())
            .closed = true;
        wake.notify_one();
    }

    fn join(&mut self) -> Result<RerunSinkStats> {
        self.worker
            .take()
            .expect("Rerun sink worker exists")
            .join()
            .map_err(|_| anyhow!("Rerun sink worker panicked"))?
    }
}

impl Drop for RerunSink {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.close();
            // The worker can still be flushing to disk or the hub.
            if !thread::panicking() {
                let _ = self.join();
            }
        }
    }
}

impl RerunViewer {
    /// Add a producer to an existing recording without another blueprint or sink.
    pub fn from_recording(recording: rerun::RecordingStream) -> Self {
        Self {
            recording,
            jpeg_quality: None,
            compressed_depth: false,
            oriented: Mutex::new(HashSet::new()),
            pinholes: Mutex::new(HashMap::new()),
            overhead_color: Mutex::new(None),
            newest: Mutex::new(BTreeMap::new()),
            awaited: Mutex::new(BTreeMap::new()),
            shown: Mutex::new(HashMap::new()),
            tracking_registration: Mutex::new(None),
            hub: None,
        }
    }

    /// Whether the hub dropped this viewer's stream (a hub restart does).
    /// Rerun 0.36's gRPC client never redials, and every later log is
    /// discarded without an error. A hub not up yet (connecting) is not lost.
    pub fn hub_lost(&self) -> bool {
        self.hub.as_ref().is_some_and(|hub| {
            matches!(hub.0.status(), rerun::sink::GrpcSinkConnectionState::Disconnected(_))
        })
    }

    /// Bind the subscriber's world-frame poses to the same measured URDF root.
    pub fn bind_tracking_registration(&self, path: &Path) -> Result<()> {
        let (pose, id) = root_from_world_transform(path)?;
        let id = id
            .filter(|id| !id.is_empty())
            .context("tracking registration has no calibration_id")?;
        *self.tracking_registration.lock().unwrap() = Some(TrackingPlacement::RobotRoot {
            calibration_id: id,
            root_from_world: pose,
        });
        Ok(())
    }

    /// Draw the subscriber's world-frame poses as published, at identity in
    /// the bus's camera world: the frame the Demo view and the ROS bridge
    /// share. No robot-world registration is involved.
    pub fn place_tracking_in_camera_world(&self) {
        *self.tracking_registration.lock().unwrap() = Some(TrackingPlacement::CameraWorld);
    }

    /// One entity per tracked target: axes at `world/tracking/<target>`,
    /// status at `world/tracking/status/<target>`, and overhead detections on
    /// the D555 colour image.
    pub fn log_tracking(&self, stamp_ns: u64, value: &serde_json::Value) -> Result<()> {
        let (axes_entity, status) = tracking_entities(value)?;
        let group = format!("ee/{}", value["target"].as_str().unwrap_or_default());
        self.log_overhead_fiducials(&group, stamp_ns, |scale| ee_tag_quads(value, scale))?;
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        self.recording.log(
            status.as_str(),
            &rerun::TextDocument::new(serde_json::to_string_pretty(value)?),
        )?;
        if value["pose"].is_null() {
            self.recording
                .log(axes_entity.as_str(), &rerun::Clear::recursive())?;
            return Ok(());
        }
        let pose = match registered_pose(
            value,
            "pose",
            self.tracking_registration.lock().unwrap().as_ref(),
        ) {
            Ok(pose) => pose,
            Err(error) => {
                self.recording
                    .log(axes_entity.as_str(), &rerun::Clear::recursive())?;
                self.recording.log(
                    status.as_str(),
                    &rerun::TextDocument::new(format!("Tracking geometry unavailable: {error}")),
                )?;
                return Ok(());
            }
        };
        let origin = pose.translation.map(|value| value as f32);
        let axes = (0..3)
            .map(|axis| {
                vec![
                    origin,
                    std::array::from_fn(|row| {
                        origin[row] + pose.rotation[row][axis] as f32 * 0.03
                    }),
                ]
            })
            .collect::<Vec<_>>();
        self.recording.log(
            axes_entity.as_str(),
            &rerun::LineStrips3D::new(axes).with_colors([[255, 0, 0], [0, 255, 0], [0, 0, 255]]),
        )?;
        Ok(())
    }

    /// A scene target's tags (`detections`, the cockpit's own reading of the
    /// overhead colour frame stamped `stamp_ns`, corners in the camera's own
    /// pixels) outlined on that image at `fiducials/<target>`, each labelled
    /// with its tag id and, for a removable tool, its module. None read clears them.
    #[cfg(feature = "fiducials")]
    pub fn log_scene_tags(
        &self,
        target: &str,
        tool_module: bool,
        stamp_ns: u64,
        detections: &[crate::fiducials::FiducialDetection],
    ) -> Result<()> {
        self.log_overhead_fiducials(target, stamp_ns, |scale| {
            detections
                .iter()
                .map(|d| {
                    let corners = d.corners_px.map(|[u, v]| [u as f32, v as f32]);
                    let label = if tool_module { format!("{target} #{}", d.tag_id) } else { d.tag_id.to_string() };
                    Quad::scaled(corners, scale, SCENE_TAG, Some(label))
                })
                .collect()
        })
    }

    /// One entity per rigid target published on `tatbot/tracking/target/*`:
    /// the target outline (the sample's `support.corners_m`, else axes at its
    /// pose) at `world/tracking/target/<target_id>`, in the URDF root or the
    /// camera world (`TrackingPlacement`), the sample beside it. A lost target
    /// clears its outline and keeps its status.
    pub fn log_target(&self, stamp_ns: u64, value: &serde_json::Value) -> Result<()> {
        let (outline_entity, status) = target_entities(value)?;
        let group = format!("print/{}", value["target_id"].as_str().unwrap_or_default());
        self.log_overhead_fiducials(&group, stamp_ns, |scale| print_marker_quads(value, scale))?;
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        self.recording.log(
            status.as_str(),
            &rerun::TextDocument::new(serde_json::to_string_pretty(value)?),
        )?;
        if value["source"] != "measured" || value["world_from_target"].is_null() {
            self.recording
                .log(outline_entity.as_str(), &rerun::Clear::recursive())?;
            return Ok(());
        }
        let placement = self.tracking_registration.lock().unwrap().clone();
        let outline = registered_pose(value, "world_from_target", placement.as_ref())
            .and_then(|pose| target_outline(value, placement.as_ref(), pose));
        match outline {
            Ok(strip) => {
                self.recording.log(
                    outline_entity.as_str(),
                    &rerun::LineStrips3D::new([strip]).with_colors([[255, 200, 0]]),
                )?;
            }
            Err(error) => {
                self.recording
                    .log(outline_entity.as_str(), &rerun::Clear::recursive())?;
                self.recording.log(
                    status.as_str(),
                    &rerun::TextDocument::new(format!("Target geometry unavailable: {error}")),
                )?;
            }
        }
        Ok(())
    }

    /// The body observer's skeleton: the joints the depth confirmed and the
    /// bones between two of them, at `world/tracking/body/<body_id>` in the
    /// URDF root or the camera world (`TrackingPlacement`) and on the overhead
    /// colour image at `<image>/fiducials/body/<body_id>`, a summary beside
    /// them. A joint the model only guessed is not drawn. A lost body clears
    /// both and keeps its summary.
    pub fn log_body(&self, stamp_ns: u64, value: &serde_json::Value) -> Result<()> {
        let (entity, status, group) = body_entities(value)?;
        let (_, image) = camera_entity(OVERHEAD_COLOR_SENSOR);
        let overlay = format!("{image}/{OVERHEAD_FIDUCIALS}/{group}");
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        let log_status = |message: String| {
            self.recording.log(status.as_str(), &rerun::TextDocument::new(message))
        };
        let clear = |path: &str| self.recording.log(path, &rerun::Clear::recursive());
        if value["source"] != "measured" {
            clear(&entity)?;
            clear(&overlay)?;
            log_status(body_summary(value))?;
            return Ok(());
        }
        let skeleton = match BodySkeleton::from_json(value) {
            Ok(skeleton) => skeleton,
            Err(error) => {
                clear(&entity)?;
                clear(&overlay)?;
                log_status(format!("Invalid body sample: {error}"))?;
                return Err(error);
            }
        };
        let (bones, seen) = (skeleton.seen_bones(), skeleton.seen_joints());
        // Nothing before the image's first frame gives the overlay its scale.
        let scale = self
            .pinholes
            .lock()
            .unwrap()
            .get(&image)
            .map(|model| model.scale);
        if let Some(scale) = scale {
            let pixels: Vec<[f32; 2]> = skeleton
                .pixels
                .iter()
                .map(|[u, v]| [(u + 0.5) * scale[0], (v + 0.5) * scale[1]])
                .collect();
            self.recording.log(
                format!("{overlay}/bones"),
                &rerun::LineStrips2D::new(bones.iter().map(|&(a, b)| vec![pixels[a], pixels[b]]))
                    .with_colors([BODY_SEEN])
                    .with_radii([rerun::Radius::new_ui_points(1.5)]),
            )?;
            self.recording.log(
                format!("{overlay}/joints"),
                &rerun::Points2D::new(seen.iter().map(|&joint| pixels[joint]))
                    .with_colors([BODY_SEEN])
                    .with_radii([rerun::Radius::new_ui_points(2.5)]),
            )?;
        }
        let placement = self.tracking_registration.lock().unwrap().clone();
        let viewer_from_world = match viewer_from_world(value, placement.as_ref()) {
            Ok(transform) => transform,
            Err(error) => {
                clear(&entity)?;
                log_status(format!("Body geometry unavailable: {error}"))?;
                return Ok(());
            }
        };
        let points: Vec<[f32; 3]> = skeleton
            .joints
            .iter()
            .map(|joint| viewer_from_world.transform_point(*joint).map(|v| v as f32))
            .collect();
        self.recording.log(
            format!("{entity}/bones"),
            &rerun::LineStrips3D::new(bones.iter().map(|&(a, b)| vec![points[a], points[b]]))
                .with_colors([BODY_SEEN])
                .with_radii([rerun::Radius::new_ui_points(2.0)]),
        )?;
        self.recording.log(
            format!("{entity}/joints"),
            &rerun::Points3D::new(seen.iter().map(|&joint| points[joint]))
                .with_colors([BODY_SEEN])
                .with_radii([rerun::Radius::new_ui_points(3.0)]),
        )?;
        log_status(body_summary(value))?;
        Ok(())
    }

    /// Log a head-pose observer sample (`tatbot.head-pose/1`): 3D anatomical
    /// axes and depth-confirmed facial landmarks at `world/tracking/head/<id>`,
    /// 2D landmark dots on the overhead colour image, and a status summary.
    pub fn log_head(&self, stamp_ns: u64, value: &serde_json::Value) -> Result<()> {
        let (entity, status, group) = head_entities(value)?;
        let (_, image) = camera_entity(OVERHEAD_COLOR_SENSOR);
        let overlay = format!("{image}/{OVERHEAD_FIDUCIALS}/{group}");
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        let log_status = |message: String| {
            self.recording
                .log(status.as_str(), &rerun::TextDocument::new(message))
        };
        let clear = |path: &str| self.recording.log(path, &rerun::Clear::recursive());
        if value["source"] != "measured" {
            clear(&entity)?;
            clear(&overlay)?;
            log_status(head_summary(value))?;
            return Ok(());
        }
        let pose = match serde_json::from_value::<[[f64; 4]; 4]>(value["world_from_head"].clone()) {
            Ok(m) if m.iter().flatten().all(|v| v.is_finite()) => m,
            _ => {
                clear(&entity)?;
                clear(&overlay)?;
                log_status("Invalid head sample: world_from_head not a finite 4x4 matrix".into())?;
                anyhow::bail!("head world_from_head is not a finite 4x4 matrix");
            }
        };
        let pixels: Vec<[f32; 2]> =
            serde_json::from_value(value["pixels"].clone()).unwrap_or_default();
        let scale = self
            .pinholes
            .lock()
            .unwrap()
            .get(&image)
            .map(|model| model.scale);
        if let Some(scale) = scale
            && !pixels.is_empty()
        {
            let scaled: Vec<[f32; 2]> = pixels
                .iter()
                .map(|[u, v]| [(u + 0.5) * scale[0], (v + 0.5) * scale[1]])
                .collect();
            self.recording.log(
                format!("{overlay}/landmarks"),
                &rerun::Points2D::new(scaled)
                    .with_colors([HEAD_SEEN])
                    .with_radii([rerun::Radius::new_ui_points(2.5)]),
            )?;
        }
        let placement = self.tracking_registration.lock().unwrap().clone();
        let viewer_from_world = match viewer_from_world(value, placement.as_ref()) {
            Ok(transform) => transform,
            Err(error) => {
                clear(&entity)?;
                log_status(format!("Head geometry unavailable: {error}"))?;
                return Ok(());
            }
        };
        let origin_w = [pose[0][3], pose[1][3], pose[2][3]];
        let origin_v = viewer_from_world.transform_point(origin_w);
        let axis_len = 0.08_f64;
        let origins = [[origin_v[0] as f32, origin_v[1] as f32, origin_v[2] as f32]; 3];
        let mut vectors = [[0.0_f32; 3]; 3];
        for col in 0..3 {
            let tip_w = [
                origin_w[0] + pose[0][col] * axis_len,
                origin_w[1] + pose[1][col] * axis_len,
                origin_w[2] + pose[2][col] * axis_len,
            ];
            let tip_v = viewer_from_world.transform_point(tip_w);
            vectors[col] = [
                (tip_v[0] - origin_v[0]) as f32,
                (tip_v[1] - origin_v[1]) as f32,
                (tip_v[2] - origin_v[2]) as f32,
            ];
        }
        self.recording.log(
            format!("{entity}/axes"),
            &rerun::Arrows3D::from_vectors(vectors)
                .with_origins(origins)
                .with_colors([[240, 80, 80], [80, 220, 120], [80, 140, 240]]),
        )?;
        let landmarks: Vec<[f64; 3]> =
            serde_json::from_value(value["landmarks_3d_m"].clone()).unwrap_or_default();
        if !landmarks.is_empty() {
            let pts: Vec<[f32; 3]> = landmarks
                .iter()
                .map(|p| viewer_from_world.transform_point(*p).map(|v| v as f32))
                .collect();
            self.recording.log(
                format!("{entity}/landmarks"),
                &rerun::Points3D::new(pts)
                    .with_colors([HEAD_SEEN])
                    .with_radii([rerun::Radius::new_ui_points(3.0)]),
            )?;
        }
        log_status(head_summary(value))?;
        Ok(())
    }

    /// Log a constellation tracker sample (`tatbot.overhead-corners/1`): 2D
    /// sticker outlines and IDs on the overhead colour image, 3D sticker quads
    /// and IDs at `world/tracking/constellation/<view>`, and a status summary.
    pub fn log_constellation(&self, stamp_ns: u64, value: &serde_json::Value) -> Result<()> {
        let (entity, status, group) = constellation_entities(value)?;
        self.log_overhead_fiducials(&group, stamp_ns, |scale| {
            constellation_pixel_quads(value, scale)
        })?;
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        let log_status = |message: String| {
            self.recording
                .log(status.as_str(), &rerun::TextDocument::new(message))
        };
        let clear = |path: &str| self.recording.log(path, &rerun::Clear::recursive());
        if value["source"] != "measured" {
            clear(&entity)?;
            log_status(constellation_summary(value))?;
            return Ok(());
        }
        let placement = self.tracking_registration.lock().unwrap().clone();
        let viewer_from_world = match viewer_from_world(value, placement.as_ref()) {
            Ok(transform) => transform,
            Err(error) => {
                clear(&entity)?;
                log_status(format!("Constellation geometry unavailable: {error}"))?;
                return Ok(());
            }
        };
        let mut entries: Vec<(u64, &String, &serde_json::Value)> = value["corners_world"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(id, corners)| Some((id.parse::<u64>().ok()?, id, corners)))
            .collect();
        entries.sort_by_key(|(num, _, _)| *num);
        let mut strips: Vec<[[f32; 3]; 5]> = Vec::with_capacity(entries.len());
        let mut centres: Vec<[f32; 3]> = Vec::with_capacity(entries.len());
        let mut labels: Vec<String> = Vec::with_capacity(entries.len());
        for (_, id, corners_val) in entries {
            let Ok(corners) = serde_json::from_value::<[[f64; 3]; 4]>(corners_val.clone()) else {
                continue;
            };
            if !corners.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let pts = corners.map(|p| viewer_from_world.transform_point(p).map(|v| v as f32));
            let centre = [
                (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4.0,
                (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4.0,
                (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4.0,
            ];
            strips.push([pts[0], pts[1], pts[2], pts[3], pts[0]]);
            centres.push(centre);
            labels.push(id.clone());
        }
        if strips.is_empty() {
            clear(&entity)?;
        } else {
            self.recording.log(
                format!("{entity}/stickers"),
                &rerun::LineStrips3D::new(strips)
                    .with_colors([CONSTELLATION_MARKER])
                    .with_radii([rerun::Radius::new_ui_points(1.5)]),
            )?;
            self.recording.log(
                format!("{entity}/id"),
                &rerun::Points3D::new(centres)
                    .with_labels(labels)
                    .with_show_labels(true)
                    .with_colors([CONSTELLATION_MARKER])
                    .with_radii([rerun::Radius::new_ui_points(2.0)]),
            )?;
        }
        log_status(constellation_summary(value))?;
        Ok(())
    }

    pub fn save(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let recording = rerun::RecordingStreamBuilder::new(APP_ID)
            .recording_name("Tatbot")
            .save(path)
            .with_context(|| format!("creating Rerun recording {}", path.display()))?;
        viewer_blueprint().send(&recording)?;
        Ok(Self::from_recording(recording))
    }

    pub fn spawn() -> Result<Self> {
        let recording = rerun::RecordingStreamBuilder::new(APP_ID)
            .recording_name("Tatbot")
            .spawn()
            .context("starting the Rerun Viewer; install the `rerun` executable or use --output")?;
        viewer_blueprint().send(&recording)?;
        Ok(Self::from_recording(recording))
    }

    /// Join a recording in a Rerun viewer listening elsewhere without
    /// replacing its blueprint. Shared live producers use this entry point.
    pub fn connect(url: &str, recording_id: Option<&str>) -> Result<Self> {
        Self::connect_inner(url, recording_id, false)
    }

    /// Install the one fixed, display-owned blueprint in a Rerun viewer.
    /// Fleet producers must use [`Self::connect`] instead.
    pub fn connect_with_blueprint(url: &str, recording_id: Option<&str>) -> Result<Self> {
        Self::connect_inner(url, recording_id, true)
    }

    fn connect_inner(
        url: &str,
        recording_id: Option<&str>,
        install_blueprint: bool,
    ) -> Result<Self> {
        let mut builder = rerun::RecordingStreamBuilder::new(APP_ID).recording_name("Tatbot");
        // A shared recording id lets another producer — such as the ROS
        // `tatbot_rerun` bridge or host load monitors — log into this same
        // recording, so its geometry overlays the live camera stream instead
        // of opening beside it.
        if let Some(id) = recording_id {
            builder = builder.recording_id(id);
        }
        let recording = builder
            .connect_grpc_opts(url)
            .with_context(|| format!("connecting to Rerun viewer at {url}"))?;
        if install_blueprint {
            viewer_blueprint().send(&recording)?;
        }
        // `recording_id` above switched the SDK's default properties off, so
        // the shared name is sent explicitly; a bare run id is the session's.
        if let Some(name) = recording_id.and_then(recording_name) {
            recording.send_recording_name(name)?;
        }
        Ok(Self::from_recording(recording))
    }

    /// The cockpit's sinks: the hub's gRPC proxy, an `.rrd` file, or both.
    /// A file alone embeds the fixed blueprint so it opens standalone; a
    /// stream that reaches the hub never sends one (the rerun-server owns it).
    /// Every sink batches as the hub's stream does (an 8 ms tick, where a
    /// file alone would take 200 ms): the cockpit logs an image at most
    /// every tick of its own (20 ms), so each image row is a chunk alone,
    /// and a file capture holds the chunks the hub streams on.
    pub fn connect_or_save(
        url: Option<&str>,
        output: Option<&Path>,
        recording_id: Option<&str>,
    ) -> Result<Self> {
        let mut builder = rerun::RecordingStreamBuilder::new(APP_ID)
            .recording_name("Tatbot")
            .batcher_config(rerun::log::ChunkBatcherConfig::LOW_LATENCY);
        if let Some(id) = recording_id {
            builder = builder.recording_id(id);
        }
        let (recording, hub) = match (url, output) {
            (None, Some(path)) => {
                let recording = builder
                    .save(path)
                    .with_context(|| format!("creating Rerun recording {}", path.display()))?;
                viewer_blueprint().send(&recording)?;
                (recording, None)
            }
            (Some(url), output) => {
                let rerun::external::re_uri::RedapUri::Proxy(uri) = url
                    .parse()
                    .with_context(|| format!("parsing Rerun viewer URL {url}"))?
                else {
                    anyhow::bail!("{url} is not a Rerun gRPC proxy URL");
                };
                let hub = HubSink(Arc::new(rerun::sink::GrpcSink::new(uri)));
                let mut sink: Box<dyn rerun::sink::LogSink> = Box::new(hub.clone());
                if let Some(path) = output {
                    let file = rerun::sink::FileSink::new(path)
                        .with_context(|| format!("creating Rerun recording {}", path.display()))?;
                    sink = Box::new(rerun::sink::MultiSink::new(vec![sink, Box::new(file)]));
                }
                // What `connect_grpc_opts` / `set_sinks` build, with this sink;
                // `set_sink` instead would flush a hub not up yet and break it.
                let (enabled, info, properties, batcher, hooks, _) = builder.into_args();
                let recording = if enabled {
                    rerun::RecordingStream::new(info, properties, batcher, hooks, sink)
                        .with_context(|| format!("connecting to Rerun viewer at {url}"))?
                } else {
                    rerun::RecordingStream::disabled()
                };
                (recording, Some(hub))
            }
            (None, None) => anyhow::bail!("the viewer needs --connect, --output or both"),
        };
        if let Some(name) = recording_id.and_then(recording_name) {
            recording.send_recording_name(name)?;
        }
        Ok(Self { hub, ..Self::from_recording(recording) })
    }

    pub fn log_session_metadata(
        &self,
        workflow: &str,
        recording_id: Option<&str>,
        urdf_path: Option<&Path>,
        calibration_id: Option<&str>,
    ) -> Result<()> {
        let urdf_sha256 = urdf_path.map(sha256_file).transpose()?;
        let metadata = SessionMetadata {
            schema_version: 1,
            workflow,
            recording_id,
            producer_host: std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".into()),
            producer_pid: std::process::id(),
            started_unix_ns: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            source_commit: env!("TATBOT_BUILD_GIT_SHA"),
            urdf_path: urdf_path.map(|path| path.display().to_string()),
            urdf_sha256,
            calibration_id,
        };
        self.recording.log_static(
            format!("session/producers/{}", entity_component(workflow)),
            &rerun::TextLog::new(serde_json::to_string_pretty(&metadata)?),
        )?;
        Ok(())
    }

    pub fn log_status(&self, message: impl Into<String>) -> Result<()> {
        self.recording
            .log("session/status", &rerun::TextLog::new(message.into()))?;
        Ok(())
    }

    /// Give a static review the timeline selected by the shared blueprint.
    /// This is a display event, never a camera exposure or a joint sample.
    pub fn log_static_review_timestamp(&self) -> Result<()> {
        let now_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(now_ns)?);
        let result = self.log_status("Static calibration review; no live joint or camera samples.");
        self.recording.reset_time();
        result
    }

    pub fn set_jpeg_quality(&mut self, quality: Option<u8>) {
        self.jpeg_quality = quality;
    }

    /// Log depth planes RVL-compressed from now on ([`Self::compressed_depth`]).
    pub fn set_compressed_depth(&mut self, compressed: bool) {
        self.compressed_depth = compressed;
    }

    /// Log static reconstruction products and an optional URDF visual model.
    ///
    /// The reconstruction directory is expected to contain the existing
    /// Tatbot dataset layout: `pointclouds/*.ply` and, optionally,
    /// `metadata/vggt_frustums.json`. URDF meshes are expanded into individual
    /// Rerun assets because Rerun does not render URDF XML directly.
    pub fn log_scene(
        &self,
        reconstruction_dir: Option<&Path>,
        urdf_path: Option<&Path>,
    ) -> Result<()> {
        if reconstruction_dir.is_none() && urdf_path.is_none() {
            return Ok(());
        }

        self.recording
            .log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
        if let Some(directory) = reconstruction_dir {
            self.log_reconstruction(directory)?;
        }
        if let Some(path) = urdf_path {
            self.log_urdf(path)?;
        }
        Ok(())
    }

    pub fn log_calibration_status(&self, message: impl Into<String>) -> Result<()> {
        self.recording.log_static(
            "world/calibration/status",
            &rerun::TextDocument::new(message.into()),
        )?;
        Ok(())
    }

    /// Log calibrated camera frustums into the 3D scene: one Pinhole plus a
    /// `world_from_camera` transform per calibrated camera, grouped under a
    /// calibration frame.
    ///
    /// Placement of that frame against the robot, best first:
    /// 1. `robot_world`: a robot-world registration JSON — the
    ///    MEASURED world-from-URDF-root (legacy key `world_from_base`).
    /// 2. URDF + explicit fixed anchor: diagnostic placement only. The movable
    ///    palette tag is not a robot link and cannot anchor camera calibration.
    /// 3. Neither: the calibration world frame sits at the origin.
    pub fn log_calibration(
        &self,
        bundle: &crate::CalibrationBundle,
        urdf_path: Option<&Path>,
        anchor_link: Option<&str>,
        robot_world: Option<&Path>,
    ) -> Result<()> {
        self.recording
            .log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
        let base = "world/calibration";
        let mut robot = None;
        if let Some(path) = robot_world {
            let (measured, solved_against) = root_from_world_transform(path)?;
            // The bundle's world frame is re-derived by every sweep, so an
            // alignment solved against a different bundle places the frustums
            // somewhere plausible and wrong. Refuse a known mismatch; a solve
            // that names no bundle predates the publish gate and can only be
            // flagged.
            match solved_against.as_deref() {
                Some(id) if id == bundle.bundle_id => {}
                Some(id) => anyhow::bail!(
                    "robot-world alignment {} was solved against calibration {id}, not the bundle \
                     being placed ({}); supply a robot-world registration solved against the current bundle",
                    path.display(),
                    bundle.bundle_id
                ),
                None => eprintln!(
                    "WARNING: robot-world alignment {} names no calibration_id, so it cannot be \
                     matched to bundle {} — frustum placement against the robot is UNVERIFIED",
                    path.display(),
                    bundle.bundle_id
                ),
            }
            // The solver FK already includes each arm mounting joint.
            // Its inverse places calibration world directly in the URDF root.
            self.recording
                .log_static(base, &rerun_transform(measured, [1.0, 1.0, 1.0]))?;
        } else if let (Some(path), Some(anchor)) = (urdf_path, anchor_link) {
            let loaded = urdf_rs::read_file(path)
                .with_context(|| format!("reading URDF {}", path.display()))?;
            if !loaded.links.iter().any(|link| link.name == anchor) {
                anyhow::bail!(
                    "calibration anchor {anchor:?} is not a robot link; the palette is movable, supply --robot-world"
                );
            }
            let joints = joints_by_child(&loaded);
            let anchor_pose = resolve_link_pose(
                anchor,
                &joints,
                &mut HashMap::new(),
                &mut Vec::new(),
            )?;
            self.recording
                .log_static(base, &rerun_transform(anchor_pose, [1.0, 1.0, 1.0]))?;
            robot = Some(loaded);
        }
        self.recording.log_static(
            format!("{base}/axes").as_str(),
            &rerun::Arrows3D::from_vectors([
                [0.05_f32, 0.0, 0.0],
                [0.0, 0.05, 0.0],
                [0.0, 0.0, 0.05],
            ])
            .with_colors([
                rerun::Color::from_rgb(240, 80, 80),
                rerun::Color::from_rgb(80, 240, 80),
                rerun::Color::from_rgb(80, 80, 240),
            ]),
        )?;
        let robot = match robot {
            Some(loaded) => Some(loaded),
            None => urdf_path.map(urdf_rs::read_file).transpose()?,
        };
        let camera_bodies = robot
            .as_ref()
            .map(fixed_camera_bodies)
            .transpose()?
            .unwrap_or_default();
        for (name, camera) in &bundle.cameras {
            let entity = format!("{base}/cameras/{}", entity_component(name));
            let intrinsics = &camera.intrinsics;
            let pinhole = rerun::Pinhole::from_focal_length_and_resolution(
                [intrinsics.fx as f32, intrinsics.fy as f32],
                [intrinsics.width as f32, intrinsics.height as f32],
            )
            .with_principal_point([intrinsics.cx as f32, intrinsics.cy as f32])
            .with_camera_xyz(rerun::components::ViewCoordinates::RDF)
            .with_image_plane_distance(0.15);
            self.recording.log_static(entity.as_str(), &pinhole)?;
            let rotation = camera.world_from_camera.rotation;
            let pose = RigidTransform {
                rotation: [
                    [rotation[0], rotation[1], rotation[2]],
                    [rotation[3], rotation[4], rotation[5]],
                    [rotation[6], rotation[7], rotation[8]],
                ],
                translation: camera.world_from_camera.translation_m,
            };
            self.recording
                .log_static(entity.as_str(), &rerun_transform(pose, [1.0, 1.0, 1.0]))?;
            if let (Some(robot), Some(path), Some(body_from_optical)) =
                (&robot, urdf_path, camera_bodies.get(name))
            {
                let link = robot.links.iter().find(|link| &link.name == name).unwrap();
                let body_pose = pose.multiply(body_from_optical.inverse());
                for (index, visual) in link.visual.iter().enumerate() {
                    self.log_visual(
                        robot,
                        path,
                        visual,
                        &format!(
                            "{base}/camera_models/{}/visual_{index}",
                            entity_component(name)
                        ),
                        body_pose.multiply(pose_transform(&visual.origin)),
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn log_set(&self, set: &SynchronizedFrameSet) -> Result<()> {
        let jpegs = self.encode_set(set)?;
        self.log_set_encoded(set, &jpegs)
    }

    /// Log many sets, JPEG-encoding every color frame of the whole batch in
    /// one parallel pass — a single set has too few frames to keep a many-core
    /// machine busy; a batch keeps every core busy.
    pub fn log_sets(&self, sets: &[SynchronizedFrameSet]) -> Result<()> {
        use rayon::prelude::*;
        let encoded = sets
            .par_iter()
            .map(|set| self.encode_set(set))
            .collect::<Result<Vec<_>>>()?;
        for (set, jpegs) in sets.iter().zip(&encoded) {
            self.log_set_encoded(set, jpegs)?;
        }
        Ok(())
    }

    /// JPEG-encode the set's color frames (in parallel) when JPEG output is
    /// enabled; a 5 MP frame costs ~100 ms single-threaded.
    fn encode_set<'a>(&self, set: &'a SynchronizedFrameSet) -> Result<HashMap<&'a str, Vec<u8>>> {
        let Some(quality) = self.jpeg_quality else {
            return Ok(HashMap::new());
        };
        use rayon::prelude::*;
        set.frames
            .iter()
            .filter_map(|(name, frame)| match &frame.payload {
                RecordedPayload::Video {
                    format,
                    width,
                    height,
                    bytes,
                } => Some((name.as_str(), (*format, *width, *height, bytes))),
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(name, (format, width, height, bytes))| {
                crate::frame_ops::encode_jpeg(format, width, height, bytes, quality)
                    .map(|jpeg| (name, jpeg))
            })
            .collect::<Result<_>>()
    }

    fn log_set_encoded(
        &self,
        set: &SynchronizedFrameSet,
        jpegs: &HashMap<&str, Vec<u8>>,
    ) -> Result<()> {
        self.recording
            .set_time_sequence("frame", i64::try_from(set.sequence).unwrap_or(i64::MAX));
        if let Ok(timestamp_ns) = i64::try_from(set.timestamp_ns) {
            self.recording
                .set_timestamp_nanos_since_epoch(TIMELINE, timestamp_ns);
        }
        for (sensor_name, frame) in &set.frames {
            let (entity, image_entity) = camera_entity(sensor_name);
            self.orient_camera(sensor_name, &entity)?;
            self.log_pinhole(sensor_name, &image_entity, &frame.metadata)?;
            if sensor_name == OVERHEAD_COLOR_SENSOR {
                *self.overhead_color.lock().unwrap() = Some(frame.clone());
            }
            if is_wrist_camera(sensor_name)
                && sensor_name.ends_with("_color")
                && let Ok(timestamp_ns) = i64::try_from(set.timestamp_ns)
            {
                // A reading's markers belong to the frame they were read in
                // (log_markers, at its stamp, or this one's when they come
                // after it): hidden from just before this one.
                self.recording
                    .set_timestamp_nanos_since_epoch(TIMELINE, timestamp_ns.saturating_sub(1));
                self.recording.log(
                    format!("{image_entity}/markers").as_str(),
                    &rerun::Clear::recursive(),
                )?;
                let mut shown = self.shown.lock().unwrap();
                let at = shown.entry(image_entity.clone()).or_insert(timestamp_ns);
                *at = (*at).max(timestamp_ns);
                self.recording
                    .set_timestamp_nanos_since_epoch(TIMELINE, timestamp_ns);
            }
            if sensor_name.ends_with("_color") {
                let stamp = frame
                    .metadata
                    .timestamps
                    .normalized_unix_ns
                    .unwrap_or(set.timestamp_ns);
                let size = [frame.metadata.profile.width, frame.metadata.profile.height];
                let mut newest = self.newest.lock().unwrap();
                let seen = newest.entry(image_entity.clone()).or_insert((stamp, size));
                *seen = (seen.0.max(stamp), size);
            }
            match &frame.payload {
                RecordedPayload::Video {
                    format,
                    width,
                    height,
                    bytes,
                } => {
                    if let Some(jpeg) = jpegs.get(sensor_name.as_str()) {
                        self.recording.log(
                            image_entity.as_str(),
                            &rerun::EncodedImage::from_file_contents(jpeg.clone()),
                        )?;
                    } else {
                        let resolution = [*width, *height];
                        let image = match format {
                            PixelFormat::Bgr8 => rerun::Image::from_elements(
                                bytes,
                                resolution,
                                rerun::ColorModel::BGR,
                            ),
                            PixelFormat::Rgb8 => rerun::Image::from_elements(
                                bytes,
                                resolution,
                                rerun::ColorModel::RGB,
                            ),
                            PixelFormat::Y8 => rerun::Image::from_l8(bytes.clone(), resolution),
                            PixelFormat::Yuyv => rerun::Image::from_pixel_format(
                                resolution,
                                rerun::PixelFormat::YUY2,
                                bytes.clone(),
                            ),
                            other => {
                                return Err(anyhow!(
                                    "Rerun image adapter does not support {:?} for {}",
                                    other,
                                    sensor_name
                                ));
                            }
                        };
                        self.recording.log(image_entity.as_str(), &image)?;
                    }
                }
                RecordedPayload::Depth {
                    width,
                    height,
                    bytes,
                } => {
                    let meter = depth_meter(&frame.metadata.attributes);
                    if is_overhead_camera(sensor_name) {
                        self.log_depth_cloud(set, &entity, frame, (*width, *height, bytes), meter)?;
                    }
                    if self.compressed_depth {
                        let depth = rerun::EncodedDepthImage::new(crate::frame_ops::rvl_depth(
                            *width, *height, bytes,
                        ))
                        .with_media_type(rerun::components::MediaType::rvl())
                        .with_meter(meter);
                        self.recording.log(image_entity.as_str(), &depth)?;
                    } else {
                        let depth = rerun::DepthImage::from_gray16(bytes.clone(), [*width, *height])
                            .with_meter(meter);
                        self.recording.log(image_entity.as_str(), &depth)?;
                    }
                }
                RecordedPayload::Encoded {
                    format: PixelFormat::Jpeg,
                    bytes,
                } => {
                    self.recording.log(
                        image_entity.as_str(),
                        &rerun::EncodedImage::from_file_contents(bytes.clone()),
                    )?;
                }
                RecordedPayload::Encoded { format, .. } => {
                    return Err(anyhow!(
                        "Rerun needs decoded pixels; {} contains encoded {:?}",
                        sensor_name,
                        format
                    ));
                }
            }

            let metadata = serde_json::to_string(&frame.metadata)?;
            self.recording.log(
                format!("diagnostics/{sensor_name}/metadata"),
                &rerun::TextLog::new(metadata),
            )?;
        }
        Ok(())
    }

    /// The D555's depth as an RGB-coloured cloud in rows `<camera>/cloud/<band>`, in its
    /// colour optical frame (the camera entity sits at identity in camera
    /// world), coloured from the newest colour frame: this set's, else the
    /// last one logged. The 3D scene shows this cloud instead of the
    /// colormapped one Rerun draws from the depth image under its Pinhole;
    /// the depth pane keeps that image (`depth_cloud`).
    fn log_depth_cloud(
        &self,
        set: &SynchronizedFrameSet,
        camera: &str,
        frame: &crate::FrameRecord,
        depth: (u32, u32, &[u8]),
        meter: f32,
    ) -> Result<()> {
        use crate::depth_cloud::{BAND_POINTS, BANDS, CloudSource, ColorRaster, MAX_POINTS, back_project};
        let Some(model) = scaled_pinhole(&frame.metadata) else {
            return Ok(());
        };
        let color = match set.frames.get(OVERHEAD_COLOR_SENSOR) {
            Some(companion) => ColorRaster::from_frame(companion),
            None => self
                .overhead_color
                .lock()
                .unwrap()
                .as_ref()
                .and_then(ColorRaster::from_frame),
        };
        let cloud = back_project(
            depth,
            meter,
            model.focal,
            model.principal,
            color.as_ref(),
            CloudSource::Overhead,
            MAX_POINTS,
        );
        for band in 0..BANDS {
            let rows = (band * BAND_POINTS).min(cloud.positions.len())
                ..((band + 1) * BAND_POINTS).min(cloud.positions.len());
            self.recording.log(
                format!("{camera}/cloud/{band}").as_str(),
                &rerun::Points3D::new(cloud.positions[rows.clone()].iter().copied())
                    .with_colors(
                        cloud.colors[rows.clone()]
                            .iter()
                            .map(|&[r, g, b]| rerun::Color::from_rgb(r, g, b)),
                    )
                    .with_radii([cloud.radius_m(rows)]),
            )?;
        }
        Ok(())
    }

    /// Log the camera's display orientation once: a wrist camera's in-plane
    /// rotation (`display_rotation_deg`), or the overhead D555's view
    /// coordinates. The D555 entity sits at identity, so its frame is the
    /// camera world (the ROS `world`, RDF: z into the table). "X right, Y
    /// back, Z down" makes a view rooted there take the camera's -z as up;
    /// the Demo 3D view is rooted at the bridge's level arm-base frame
    /// instead, because the camera looks down at a slant.
    fn orient_camera(&self, sensor_name: &str, entity: &str) -> Result<()> {
        let degrees = display_rotation_deg(sensor_name);
        let overhead = is_overhead_camera(sensor_name);
        if degrees.is_none() && !overhead {
            return Ok(());
        }
        let mut oriented = self
            .oriented
            .lock()
            .map_err(|_| anyhow!("camera orientation state poisoned"))?;
        if !oriented.insert(entity.to_owned()) {
            return Ok(());
        }
        if let Some(degrees) = degrees {
            self.recording.log_static(
                entity,
                &rerun::Transform3D::from_rotation(rerun::RotationAxisAngle::new(
                    [0.0, 0.0, 1.0],
                    rerun::Angle::from_degrees(degrees),
                )),
            )?;
        }
        if overhead {
            self.recording
                .log_static(entity, &rerun::ViewCoordinates::RIGHT_HAND_Z_DOWN())?;
            // Child frame under the color Pinhole so the Demo tab's vertical D555
            // pane rotates the image, age label and fiducials in-plane without
            // disturbing Telemetry/Calibration (rooted at `/color`) or the 3D scene.
            self.recording.log_static(
                format!("{entity}/color/upright"),
                &rerun::Transform3D::from_rotation(rerun::RotationAxisAngle::new(
                    [0.0, 0.0, 1.0],
                    rerun::Angle::from_degrees(-DEMO_D555_ROTATION_DEG),
                )),
            )?;
        }
        Ok(())
    }

    /// A static Pinhole on a fixed camera's image entity from the owner's
    /// full-resolution intrinsics scaled to this payload, so the depth image
    /// becomes a cloud in camera world and both 2D panes keep pixel units.
    /// Logged again only when the model or the payload size changes.
    fn log_pinhole(
        &self,
        sensor_name: &str,
        image_entity: &str,
        metadata: &crate::FrameMetadata,
    ) -> Result<()> {
        if !is_overhead_camera(sensor_name) {
            return Ok(());
        }
        let Some(model) = scaled_pinhole(metadata) else {
            return Ok(());
        };
        let mut pinholes = self.pinholes.lock().unwrap();
        if pinholes.get(image_entity) == Some(&model) {
            return Ok(());
        }
        let pinhole =
            rerun::Pinhole::from_focal_length_and_resolution(model.focal, model.resolution)
                .with_principal_point(model.principal)
                .with_camera_xyz(rerun::components::ViewCoordinates::RDF)
                .with_image_plane_distance(0.1);
        self.recording.log_static(image_entity, &pinhole)?;
        // The 3D scene leaves the depth image out (it draws the RGB cloud
        // instead), so the depth's frustum goes out again on its own entity.
        if let Some((camera, "depth")) = image_entity.rsplit_once('/') {
            self.recording
                .log_static(format!("{camera}/frustum").as_str(), &pinhole)?;
        }
        pinholes.insert(image_entity.to_owned(), model);
        Ok(())
    }

    /// Label sensor `sensor_name`'s colour image with `placeholder` in
    /// [`Self::log_ages`] until a frame of it has come, when the label is
    /// cleared and the age label takes its place. `frame` is the size,
    /// pixels, that frame will be logged at: the placeholder outlines it, and
    /// the camera is turned now as its frames will be, so the pane frames the
    /// placeholder as it will the image (a wrist pane upright, 9:16).
    ///
    /// At `now_ns` the age label is cleared and a black frame covers the
    /// image: an earlier process's last frame stays in the standing
    /// recording, under an age label frozen when that process stopped, and
    /// this one cannot tell what a viewer still holds (it never reads the hub
    /// back, and the hub drops its oldest rows at its memory limit). Rerun
    /// 0.36 still draws an `EncodedImage` past a `Clear`, so the frame is
    /// covered, at the size and with the encoder of the frames to come.
    pub fn await_image(
        &self,
        sensor_name: &str,
        placeholder: &str,
        frame: [u32; 2],
        now_ns: i128,
    ) -> Result<()> {
        let (camera, image) = camera_entity(sensor_name);
        self.orient_camera(sensor_name, &camera)?;
        self.clear(&[&format!("{image}/age")], now_ns)?;
        self.recording
            .log(format!("{image}/markers").as_str(), &rerun::Clear::recursive())?;
        let [width, height] = frame;
        let black = vec![0; width as usize * height as usize * 3];
        let blank = crate::frame_ops::encode_jpeg(PixelFormat::Rgb8, width, height, &black, 70)?;
        self.recording
            .log(image.as_str(), &rerun::EncodedImage::from_file_contents(blank))?;
        self.awaited
            .lock()
            .unwrap()
            .insert(image, (placeholder.to_owned(), frame));
        Ok(())
    }

    /// Clear `entities` now (`Clear::flat`, on the wall-clock timeline): what
    /// an earlier producer logged there is no longer drawn, except an
    /// `EncodedImage` in Rerun 0.36 ([`Self::await_image`]). Static rows
    /// (a Pinhole) are untouched.
    pub fn clear(&self, entities: &[&str], now_ns: i128) -> Result<()> {
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(now_ns)?);
        for entity in entities {
            self.recording.log(*entity, &rerun::Clear::flat())?;
        }
        Ok(())
    }

    /// The awaited images a frame has now come for (no longer awaited), and
    /// the ones still waiting with their placeholders.
    fn take_awaited(
        &self,
        newest: &BTreeMap<String, (i128, [u32; 2])>,
    ) -> (Vec<String>, Vec<(String, Placeholder)>) {
        let mut awaited = self.awaited.lock().unwrap();
        let arrived: Vec<String> = awaited
            .keys()
            .filter(|entity| newest.contains_key(*entity))
            .cloned()
            .collect();
        for entity in &arrived {
            awaited.remove(entity);
        }
        let waiting = awaited
            .iter()
            .map(|(e, t)| (e.clone(), t.clone()))
            .collect();
        (arrived, waiting)
    }

    /// An awaited image's placeholder, `<image>/waiting`: a grey outline of
    /// the frame to come, so the pane frames it as it would the image, and
    /// the label at its centre.
    fn log_waiting(&self, entity: &str, text: &str, frame: [u32; 2]) -> Result<()> {
        let path = format!("{entity}/waiting");
        let [width, height] = frame.map(|v| v as f32);
        self.recording.log(
            path.as_str(),
            &rerun::Boxes2D::from_mins_and_sizes([[0.0, 0.0]], [[width, height]])
                .with_colors([PLACEHOLDER_GREY]),
        )?;
        self.recording.log(
            path.as_str(),
            &rerun::Points2D::new([[width / 2.0, height / 2.0]])
                .with_radii([rerun::Radius::new_ui_points(3.0)])
                .with_colors([PLACEHOLDER_GREY])
                .with_labels([text])
                .with_show_labels(true),
        )?;
        Ok(())
    }

    /// Draw a wrist reading's markers on the frame they were read in,
    /// `<image>/markers`: each marker's outline in [`marker_color`], its id
    /// at its centre (`markers/id`) and a line naming the reading
    /// (`markers/reading`), centred across the upright pane a little below
    /// the age label, so its width is not cut. Logged at the frame's stamp in the
    /// pixels the cockpit logs that camera's frames at (or its placeholder
    /// outlines); its next frame clears them ([`Self::log_set`]). Markers that
    /// come after the next frame go on the frame shown, at its stamp: under a
    /// clear already logged they never showed live, and a stroke's readings
    /// come every 0.5 s and take ~0.4 s to fit (2026-10-24). Nothing before a
    /// frame or placeholder of that camera gives the size.
    pub fn log_markers(&self, read: &WristMarkers) -> Result<()> {
        let (_, image) = camera_entity(&read.sensor);
        let newest = self.newest.lock().unwrap().get(&image).map(|(_, size)| *size);
        let shown = newest.or_else(|| self.awaited.lock().unwrap().get(&image).map(|(_, f)| *f));
        let Some([width, height]) = shown else {
            return Ok(());
        };
        anyhow::ensure!(
            read.size.iter().all(|&v| v > 0),
            "markers of a {}x{} frame",
            read.size[0],
            read.size[1]
        );
        let scale = [
            width as f32 / read.size[0] as f32,
            height as f32 / read.size[1] as f32,
        ];
        let quads: Vec<Quad> = read
            .markers
            .iter()
            .map(|m| Quad::scaled(m.corners_px, scale, marker_color(m.fit, read.accepted), Some(m.id.to_string())))
            .collect();
        let entity = format!("{image}/markers");
        let at = self.shown.lock().unwrap().get(&image).map_or(read.frame_ns, |&shown| shown.max(read.frame_ns));
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, at);
        self.log_quads(&entity, &quads, 1.5)?;
        let used = read.markers.iter().any(|m| m.fit);
        self.recording.log(
            format!("{entity}/reading").as_str(),
            &rerun::Points2D::new([label_point(
                display_rotation_deg(&read.sensor),
                [width, height],
                [width as f32 * 0.18, height as f32 * 0.5],
            )])
                .with_radii([rerun::Radius::new_ui_points(3.0)])
                .with_colors([marker_color(used, read.accepted)])
                .with_labels([markers_text(read)])
                .with_show_labels(true),
        )?;
        Ok(())
    }

    /// Outlines of `quads` at `entity`, `radius` UI points wide, and the
    /// labelled ones' labels at their centres (`<entity>/id`), at the
    /// recording's current time.
    fn log_quads(&self, entity: &str, quads: &[Quad], radius: f32) -> Result<()> {
        self.recording.log(
            entity,
            &rerun::LineStrips2D::new(quads.iter().map(|q| {
                let [a, b, c, d] = q.corners;
                vec![a, b, c, d, a]
            }))
            .with_colors(quads.iter().map(|q| q.color))
            .with_radii([rerun::Radius::new_ui_points(radius)]),
        )?;
        let labelled: Vec<&Quad> = quads.iter().filter(|q| q.label.is_some()).collect();
        let id = format!("{entity}/id");
        if labelled.is_empty() {
            self.recording.log(id.as_str(), &rerun::Clear::flat())?;
            return Ok(());
        }
        self.recording.log(
            id.as_str(),
            &rerun::Points2D::new(labelled.iter().map(|q| q.centre()))
                .with_radii([rerun::Radius::new_ui_points(1.0)])
                .with_colors(labelled.iter().map(|q| q.color))
                .with_labels(labelled.iter().map(|q| q.label.clone().unwrap_or_default()))
                .with_show_labels(true),
        )?;
        Ok(())
    }

    /// A tracker's fiducials on the overhead D555's colour image, at the
    /// stamp of the frame they were read in: `quads` (built in the camera's
    /// own pixels times the logged image's `scale`) at
    /// `<image>/fiducials/<group>`, replacing that group's last; none read
    /// clears them. Nothing before the image's first frame gives the scale.
    fn log_overhead_fiducials(
        &self,
        group: &str,
        stamp_ns: u64,
        quads: impl FnOnce([f32; 2]) -> Vec<Quad>,
    ) -> Result<()> {
        let (_, image) = camera_entity(OVERHEAD_COLOR_SENSOR);
        let Some(scale) = self.pinholes.lock().unwrap().get(&image).map(|model| model.scale) else {
            return Ok(());
        };
        let quads = quads(scale);
        let entity = format!("{image}/{OVERHEAD_FIDUCIALS}/{group}");
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(stamp_ns)?);
        if quads.is_empty() {
            self.recording.log(entity.as_str(), &rerun::Clear::recursive())?;
            return Ok(());
        }
        self.log_quads(&entity, &quads, 1.0)
    }

    /// Re-log every colour image's age label, `<image>/age`: a point inside
    /// the image's top-left corner, in its pixels (far enough in that the
    /// centred label is not cut by the pane's edge), labelled with how long
    /// ago the newest frame seen for it was captured. An awaited image with
    /// no frame yet shows its placeholder instead ([`Self::log_waiting`]).
    pub fn log_ages(&self, now_ns: i128) -> Result<()> {
        let newest = self.newest.lock().unwrap().clone();
        let (arrived, waiting) = self.take_awaited(&newest);
        if newest.is_empty() && waiting.is_empty() {
            return Ok(());
        }
        self.recording.reset_time();
        self.recording
            .set_timestamp_nanos_since_epoch(TIMELINE, i64::try_from(now_ns)?);
        for entity in arrived {
            self.recording
                .log(format!("{entity}/waiting"), &rerun::Clear::flat())?;
        }
        for (entity, (text, frame)) in waiting {
            self.log_waiting(&entity, &text, frame)?;
        }
        for (entity, (stamp, [width, height])) in newest {
            let age_ns = now_ns - stamp;
            let at = label_point(
                entity_rotation(&entity),
                [width, height],
                [width as f32 * 0.12, height as f32 * 0.08],
            );
            self.recording.log(
                format!("{entity}/age"),
                &rerun::Points2D::new([at])
                    .with_radii([rerun::Radius::new_ui_points(3.0)])
                    .with_colors([age_color(age_ns)])
                    .with_labels([age_text(age_ns)])
                    .with_show_labels(true),
            )?;
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        self.recording
            .flush_blocking()
            .context("flushing Rerun recording")?;
        Ok(())
    }

    fn log_reconstruction(&self, directory: &Path) -> Result<()> {
        if !directory.is_dir() {
            anyhow::bail!(
                "reconstruction directory does not exist: {}",
                directory.display()
            );
        }

        let pointcloud_dir = directory.join("pointclouds");
        let mut pointclouds = fs::read_dir(&pointcloud_dir)
            .with_context(|| format!("reading {}", pointcloud_dir.display()))?
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("ply"))
            })
            .collect::<Vec<_>>();
        pointclouds.sort();
        for path in pointclouds {
            let points = rerun::Points3D::from_file_path(&path).with_context(|| {
                format!("loading reconstruction point cloud {}", path.display())
            })?;
            let entity = format!(
                "reconstruction/pointclouds/{}",
                entity_component(
                    path.file_stem()
                        .and_then(|name| name.to_str())
                        .unwrap_or("cloud")
                )
            );
            self.recording.log_static(entity, &points)?;
        }

        let frustums_path = directory.join("metadata/vggt_frustums.json");
        if frustums_path.is_file() {
            let frustums: Vec<FrustumRecord> = serde_json::from_slice(
                &fs::read(&frustums_path)
                    .with_context(|| format!("reading {}", frustums_path.display()))?,
            )
            .with_context(|| format!("parsing {}", frustums_path.display()))?;
            for frustum in frustums {
                let path = format!("reconstruction/cameras/{}", entity_component(&frustum.name));
                let intrinsic = frustum
                    .intrinsic_3x3
                    .map(|row| row.map(|value| value as f32));
                let camera_pose = camera_from_world_pose(frustum.extrinsic_3x4);
                self.recording
                    .log_static(path.as_str(), &rerun::Pinhole::new(intrinsic))?;
                self.recording.log_static(
                    path.as_str(),
                    &rerun_transform(camera_pose, [1.0, 1.0, 1.0]),
                )?;
            }
        }
        Ok(())
    }

    /// Log one visual, preserving its URDF origin, scale and material.
    fn log_visual(
        &self,
        robot: &urdf_rs::Robot,
        urdf_path: &Path,
        visual: &urdf_rs::Visual,
        entity: &str,
        visual_pose: RigidTransform,
    ) -> Result<bool> {
        let color = visual_color(robot, visual);
        match &visual.geometry {
            urdf_rs::Geometry::Mesh {
                filename,
                scale: mesh_scale,
            } => {
                let mesh_path = resolve_mesh_path(urdf_path, filename)?;
                let asset = rerun::Asset3D::from_file_path(&mesh_path)
                    .with_context(|| format!("loading URDF mesh {}", mesh_path.display()))?
                    .with_albedo_factor(color);
                let scale = mesh_scale
                    .map(|value| [value[0] as f32, value[1] as f32, value[2] as f32])
                    .unwrap_or([1.0, 1.0, 1.0]);
                self.recording
                    .log_static(entity, &rerun_transform(visual_pose, scale))?;
                self.recording.log_static(entity, &asset)?;
            }
            urdf_rs::Geometry::Box { size } => {
                let mesh = box_mesh(*size, color);
                self.recording
                    .log_static(entity, &rerun_transform(visual_pose, [1.0, 1.0, 1.0]))?;
                self.recording.log_static(entity, &mesh)?;
            }
            urdf_rs::Geometry::Cylinder { radius, length } => {
                let mesh = cylinder_mesh(*radius, *length, color);
                self.recording
                    .log_static(entity, &rerun_transform(visual_pose, [1.0, 1.0, 1.0]))?;
                self.recording.log_static(entity, &mesh)?;
            }
            urdf_rs::Geometry::Sphere { .. } | urdf_rs::Geometry::Capsule { .. } => {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Log the URDF's static visual assets with all joints held at zero.
    fn log_urdf(&self, urdf_path: &Path) -> Result<()> {
        // A standing recording survives producer restarts. Clear retired links
        // before replacing the whole model, including removed fiducial visuals.
        self.recording
            .log_static("robot/links", &rerun::Clear::recursive())?;
        if !urdf_path.is_file() {
            anyhow::bail!("URDF file does not exist: {}", urdf_path.display());
        }
        let robot = urdf_rs::read_file(urdf_path)
            .with_context(|| format!("reading URDF {}", urdf_path.display()))?;
        let joints = joints_by_child(&robot);
        let mut link_poses = HashMap::new();
        let mut skipped = Vec::new();

        let camera_bodies = fixed_camera_bodies(&robot)?;
        for link in &robot.links {
            if camera_bodies.contains_key(&link.name) {
                continue;
            }
            let link_pose = resolve_link_pose(
                &link.name,
                &joints,
                &mut link_poses,
                &mut Vec::new(),
            )?;
            for (visual_index, visual) in link.visual.iter().enumerate() {
                let visual_origin = pose_transform(&visual.origin);
                let visual_pose = link_pose.multiply(visual_origin);
                let entity = format!(
                    "robot/links/{}/visual_{visual_index}",
                    entity_component(&link.name)
                );
                if !self.log_visual(&robot, urdf_path, visual, &entity, visual_pose)? {
                    skipped.push(format!(
                        "{} visual {}: unsupported primitive geometry",
                        link.name, visual_index
                    ));
                }
            }
        }

        if !skipped.is_empty() {
            self.recording.log_static(
                "diagnostics/urdf/skipped",
                &rerun::TextLog::new(skipped.join("\n")),
            )?;
        }
        Ok(())
    }
}

fn joints_by_child(robot: &urdf_rs::Robot) -> HashMap<&str, &urdf_rs::Joint> {
    robot
        .joints
        .iter()
        .map(|joint| (joint.child.link.as_str(), joint))
        .collect()
}

// Fixed cameras and supports are not mounted on any movable joint.
// Following ancestry also catches camera links attached to an arm.
fn link_has_movable_joint(link: &str, joints: &HashMap<&str, &urdf_rs::Joint>) -> bool {
    let mut seen = HashSet::new();
    let mut current = link;
    while seen.insert(current) {
        let Some(joint) = joints.get(current) else {
            break;
        };
        if joint.joint_type != urdf_rs::JointType::Fixed {
            return true;
        }
        current = joint.parent.link.as_str();
    }
    false
}

#[derive(Debug, Deserialize)]
struct FrustumRecord {
    name: String,
    extrinsic_3x4: [[f64; 4]; 3],
    intrinsic_3x3: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Debug)]
struct RigidTransform {
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
}

impl RigidTransform {
    const IDENTITY: Self = Self {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0, 0.0, 0.0],
    };

    fn inverse(self) -> Self {
        let rotation = std::array::from_fn(|i| std::array::from_fn(|j| self.rotation[j][i]));
        let translation = std::array::from_fn(|i| {
            -(0..3)
                .map(|j| rotation[i][j] * self.translation[j])
                .sum::<f64>()
        });
        Self {
            rotation,
            translation,
        }
    }

    fn transform_point(self, point: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|row| {
            self.translation[row]
                + self.rotation[row]
                    .iter()
                    .zip(point)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        })
    }

    fn multiply(self, other: Self) -> Self {
        let mut rotation = [[0.0; 3]; 3];
        for (row, output_row) in rotation.iter_mut().enumerate() {
            for (column, output) in output_row.iter_mut().enumerate() {
                *output = (0..3)
                    .map(|index| self.rotation[row][index] * other.rotation[index][column])
                    .sum();
            }
        }
        Self {
            rotation,
            translation: self.transform_point(other.translation),
        }
    }
}

fn pose_transform(pose: &urdf_rs::Pose) -> RigidTransform {
    let [roll, pitch, yaw] = pose.rpy.0;
    let (sr, cr) = roll.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    RigidTransform {
        rotation: [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        translation: pose.xyz.0,
    }
}

/// Resolve a link's static pose in the URDF root with all joints at zero.
fn resolve_link_pose(
    link_name: &str,
    joints_by_child: &HashMap<&str, &urdf_rs::Joint>,
    cache: &mut HashMap<String, RigidTransform>,
    visiting: &mut Vec<String>,
) -> Result<RigidTransform> {
    if let Some(pose) = cache.get(link_name) {
        return Ok(*pose);
    }
    if visiting.iter().any(|name| name == link_name) {
        anyhow::bail!("cycle while resolving URDF link {link_name}");
    }
    visiting.push(link_name.to_owned());
    let pose = if let Some(joint) = joints_by_child.get(link_name) {
        let parent = resolve_link_pose(&joint.parent.link, joints_by_child, cache, visiting)?;
        parent.multiply(pose_transform(&joint.origin))
    } else {
        RigidTransform::IDENTITY
    };
    visiting.pop();
    cache.insert(link_name.to_owned(), pose);
    Ok(pose)
}

fn camera_from_world_pose(extrinsic: [[f64; 4]; 3]) -> RigidTransform {
    RigidTransform {
        rotation: std::array::from_fn(|row| std::array::from_fn(|col| extrinsic[row][col])),
        translation: std::array::from_fn(|row| extrinsic[row][3]),
    }
    .inverse()
}

/// Read a robot-world JSON and return the transform that places
/// the calibration world frame in the URDF-root scene: the inverse of the
/// solved Z = world_from_root (serialized as `world_from_base`), together
/// with the `calibration_id` the solve was made against (None on a file that
/// predates that field).
fn root_from_world_transform(path: &Path) -> Result<(RigidTransform, Option<String>)> {
    let value: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let pose = rigid_from_json(&value["world_from_base"])?;
    let calibration_id = value
        .get("calibration_id")
        .and_then(|id| id.as_str())
        .map(str::to_owned);
    Ok((pose.inverse(), calibration_id))
}

/// The viewer entities a tracking pose lands on, keyed by its target: the
/// axes at `world/tracking/<target>`, the status beside them.
fn tracking_entities(value: &serde_json::Value) -> Result<(String, String)> {
    let target = value["target"]
        .as_str()
        .filter(|t| {
            !t.is_empty()
                && t.len() <= 64
                && t.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        })
        .context("tracking pose names no target")?;
    Ok((
        format!("world/tracking/{target}"),
        format!("world/tracking/status/{target}"),
    ))
}

/// The viewer entities a rigid target's pose lands on: the outline at
/// `world/tracking/target/<target_id>`, the sample beside it.
fn target_entities(value: &serde_json::Value) -> Result<(String, String)> {
    let target = value["target_id"]
        .as_str()
        .filter(|t| {
            !t.is_empty()
                && t.len() <= 72
                && t.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        })
        .context("target pose names no print")?;
    Ok((
        format!("world/tracking/target/{target}"),
        format!("world/tracking/target/status/{target}"),
    ))
}

/// The colour of a body's joints and bones that the depth confirmed.
const BODY_SEEN: [u8; 3] = [0, 220, 120];
/// The colour of a head observer's depth-confirmed facial landmarks.
const HEAD_SEEN: [u8; 3] = [80, 200, 255];
/// The colour of a constellation tracker's fiducial stickers (warm amber/gold).
const CONSTELLATION_MARKER: [u8; 3] = [255, 190, 40];

fn constellation_entities(value: &serde_json::Value) -> Result<(String, String, String)> {
    let view = value["view_id"].as_str().unwrap_or("overhead");
    if view.is_empty()
        || view.len() > 32
        || !view
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        anyhow::bail!("constellation sample names an invalid view");
    }
    Ok((
        format!("world/tracking/constellation/{view}"),
        format!("world/tracking/status/constellation-{view}"),
        format!("constellation/{view}"),
    ))
}

fn constellation_summary(value: &serde_json::Value) -> String {
    let fields = [
        "source",
        "reason",
        "marker_count",
        "on_arm_count",
        "sigma_m",
        "camera",
    ];
    let summary: serde_json::Map<String, serde_json::Value> = fields
        .iter()
        .filter(|field| !value[**field].is_null())
        .map(|field| ((*field).to_owned(), value[*field].clone()))
        .collect();
    serde_json::to_string_pretty(&summary).unwrap_or_default()
}

fn constellation_pixel_quads(value: &serde_json::Value, scale: [f32; 2]) -> Vec<Quad> {
    if value["source"] != "measured" {
        return Vec::new();
    }
    let Some(pixels) = value["pixels"].as_object() else {
        return Vec::new();
    };
    let mut entries: Vec<(u64, &String, &serde_json::Value)> = pixels
        .iter()
        .filter_map(|(id, corners)| Some((id.parse::<u64>().ok()?, id, corners)))
        .collect();
    entries.sort_by_key(|(num, _, _)| *num);
    entries
        .into_iter()
        .filter_map(|(_, id, corners)| {
            let pts: [[f32; 2]; 4] = json_corners(corners)?.try_into().ok()?;
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                return None;
            }
            Some(Quad::scaled(pts, scale, CONSTELLATION_MARKER, Some(id.clone())))
        })
        .collect()
}

fn head_entities(value: &serde_json::Value) -> Result<(String, String, String)> {
    let head = value["head_id"]
        .as_str()
        .filter(|h| {
            !h.is_empty()
                && h.len() <= 32
                && h.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        })
        .context("head pose names no head")?;
    Ok((
        format!("world/tracking/head/{head}"),
        format!("world/tracking/status/head-{head}"),
        format!("head/{head}"),
    ))
}

fn head_summary(value: &serde_json::Value) -> String {
    let fields = [
        "source",
        "reason",
        "landmark_count",
        "on_arm_count",
        "fit_rms_m",
        "translation_sigma_m",
        "model",
        "camera",
    ];
    let summary: serde_json::Map<String, serde_json::Value> = fields
        .iter()
        .filter(|field| !value[**field].is_null())
        .map(|field| ((*field).to_owned(), value[*field].clone()))
        .collect();
    serde_json::to_string_pretty(&summary).unwrap_or_default()
}

/// The viewer entities a body lands on: the skeleton at
/// `world/tracking/body/<body_id>`, its summary among the statuses, and its
/// group on the overhead colour image.
fn body_entities(value: &serde_json::Value) -> Result<(String, String, String)> {
    let body = value["body_id"]
        .as_str()
        .filter(|b| {
            !b.is_empty()
                && b.len() <= 32
                && b.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        })
        .context("body pose names no body")?;
    Ok((
        format!("world/tracking/body/{body}"),
        format!("world/tracking/status/body-{body}"),
        format!("body/{body}"),
    ))
}

/// What a body sample says of itself, without its joint arrays.
fn body_summary(value: &serde_json::Value) -> String {
    let fields = ["source", "reason", "visible_count", "scale", "skeleton", "model", "camera"];
    let summary: serde_json::Map<String, serde_json::Value> = fields
        .iter()
        .filter(|field| !value[**field].is_null())
        .map(|field| ((*field).to_owned(), value[*field].clone()))
        .collect();
    serde_json::to_string_pretty(&summary).unwrap_or_default()
}

/// A measured body sample's joints in the bus's calibration world, their
/// pixels in the overhead colour image, which of them the depth confirmed,
/// and each joint's parent (-1 for none).
struct BodySkeleton {
    joints: Vec<[f64; 3]>,
    pixels: Vec<[f32; 2]>,
    visible: Vec<bool>,
    parents: Vec<i64>,
}

impl BodySkeleton {
    fn from_json(value: &serde_json::Value) -> Result<Self> {
        let skeleton = Self {
            joints: serde_json::from_value(value["joints_m"].clone())
                .context("body joints are not 3-vectors")?,
            pixels: serde_json::from_value(value["pixels"].clone())
                .context("body pixels are not pairs")?,
            visible: serde_json::from_value(value["visible"].clone())
                .context("body visibility is not a list of flags")?,
            parents: serde_json::from_value(value["parents"].clone())
                .context("body parents are not indices")?,
        };
        let count = skeleton.joints.len();
        anyhow::ensure!(
            skeleton.pixels.len() == count
                && skeleton.visible.len() == count
                && skeleton.parents.len() == count
                && skeleton.joints.iter().flatten().all(|v| v.is_finite())
                && skeleton.pixels.iter().flatten().all(|v| v.is_finite())
                && skeleton
                    .parents
                    .iter()
                    .all(|parent| (-1..count as i64).contains(parent)),
            "body skeleton arrays disagree"
        );
        Ok(skeleton)
    }

    fn seen_joints(&self) -> Vec<usize> {
        (0..self.joints.len())
            .filter(|&joint| self.visible[joint])
            .collect()
    }

    /// Each (parent, joint) whose two ends the depth both confirmed.
    fn seen_bones(&self) -> Vec<(usize, usize)> {
        self.seen_joints()
            .into_iter()
            .filter_map(|joint| {
                let parent = usize::try_from(self.parents[joint]).ok()?;
                self.visible[parent].then_some((parent, joint))
            })
            .collect()
    }
}

/// The viewer frame's pose of the bus's calibration (camera) world: identity
/// in camera-world placement, else the robot-world registration of the same
/// bundle that the sample names.
fn viewer_from_world(
    value: &serde_json::Value,
    placement: Option<&TrackingPlacement>,
) -> Result<RigidTransform> {
    match placement.context("no robot-world registration supplied")? {
        TrackingPlacement::CameraWorld => Ok(RigidTransform::IDENTITY),
        TrackingPlacement::RobotRoot {
            calibration_id,
            root_from_world,
        } => {
            anyhow::ensure!(
                value["calibration_id"].as_str() == Some(calibration_id.as_str()),
                "tracking calibration ID differs from robot-world registration"
            );
            Ok(*root_from_world)
        }
    }
}

/// A bus pose in the calibration world, placed in the viewer's frame.
fn registered_pose(
    value: &serde_json::Value,
    field: &str,
    placement: Option<&TrackingPlacement>,
) -> Result<RigidTransform> {
    let viewer_from_world = viewer_from_world(value, placement)?;
    Ok(viewer_from_world.multiply(rigid_from_json(&value[field])?))
}

/// The closed page outline in the viewer's frame from the observer's
/// world-frame corners; axes at the placed pose when the sample carries none.
fn target_outline(
    value: &serde_json::Value,
    placement: Option<&TrackingPlacement>,
    pose: RigidTransform,
) -> Result<Vec<[f32; 3]>> {
    let corners = &value["support"]["corners_m"];
    if corners.is_null() {
        let origin = pose.translation.map(|v| v as f32);
        let mut axes = vec![origin];
        for axis in 0..3 {
            axes.push(std::array::from_fn(|row| {
                origin[row] + pose.rotation[row][axis] as f32 * 0.03
            }));
            axes.push(origin);
        }
        return Ok(axes);
    }
    let corners: Vec<[f64; 3]> =
        serde_json::from_value(corners.clone()).context("support corners are not 3-vectors")?;
    anyhow::ensure!(
        corners.len() >= 3 && corners.iter().flatten().all(|v| v.is_finite()),
        "support corners do not outline a page"
    );
    let viewer_from_world = viewer_from_world(value, placement)?;
    let mut strip: Vec<[f32; 3]> = corners
        .iter()
        .map(|corner| viewer_from_world.transform_point(*corner).map(|v| v as f32))
        .collect();
    strip.push(strip[0]);
    Ok(strip)
}

fn rigid_from_json(value: &serde_json::Value) -> Result<RigidTransform> {
    let matrix: [[f64; 4]; 4] =
        serde_json::from_value(value.clone()).context("expected rigid 4x4 transform")?;
    anyhow::ensure!(
        matrix.iter().flatten().all(|v| v.is_finite()),
        "nonfinite transform"
    );
    anyhow::ensure!(
        (0..4).all(|i| (matrix[3][i] - if i == 3 { 1.0 } else { 0.0 }).abs() < 1e-6),
        "invalid affine row"
    );
    let rotation: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| matrix[r][c]));
    for i in 0..3 {
        for j in 0..3 {
            let dot = (0..3).map(|k| rotation[k][i] * rotation[k][j]).sum::<f64>();
            anyhow::ensure!(
                (dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-6,
                "nonorthonormal rotation"
            );
        }
    }
    let [a, b, c] = rotation;
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    anyhow::ensure!((det - 1.0).abs() < 1e-6, "rotation reflection");
    Ok(RigidTransform {
        rotation,
        translation: std::array::from_fn(|i| matrix[i][3]),
    })
}

/// Only fixed external cameras are relocated. Wrist cameras remain articulated.
fn fixed_camera_bodies(robot: &urdf_rs::Robot) -> Result<HashMap<String, RigidTransform>> {
    let joints = joints_by_child(robot);
    let mut poses = HashMap::new();
    let mut result = HashMap::new();
    for link in &robot.links {
        let optical = format!("{}_optical_frame", link.name);
        if link.visual.is_empty()
            || !robot.links.iter().any(|l| l.name == optical)
            || link_has_movable_joint(&optical, &joints)
        {
            continue;
        }
        let body = resolve_link_pose(&link.name, &joints, &mut poses, &mut Vec::new())?;
        let optical = resolve_link_pose(&optical, &joints, &mut poses, &mut Vec::new())?;
        result.insert(link.name.clone(), body.inverse().multiply(optical));
    }
    Ok(result)
}

fn rerun_transform(transform: RigidTransform, scale: [f32; 3]) -> rerun::Transform3D {
    rerun::Transform3D::from_translation_rotation_scale(
        transform.translation.map(|value| value as f32),
        rerun::datatypes::Quaternion::from_wxyz(rotation_to_quaternion(transform.rotation)),
        scale,
    )
}

fn rotation_to_quaternion(rotation: [[f64; 3]; 3]) -> [f32; 4] {
    let trace = rotation[0][0] + rotation[1][1] + rotation[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            0.25 * s,
            (rotation[2][1] - rotation[1][2]) / s,
            (rotation[0][2] - rotation[2][0]) / s,
            (rotation[1][0] - rotation[0][1]) / s,
        )
    } else if rotation[0][0] > rotation[1][1] && rotation[0][0] > rotation[2][2] {
        let s = (1.0 + rotation[0][0] - rotation[1][1] - rotation[2][2]).sqrt() * 2.0;
        (
            (rotation[2][1] - rotation[1][2]) / s,
            0.25 * s,
            (rotation[0][1] + rotation[1][0]) / s,
            (rotation[0][2] + rotation[2][0]) / s,
        )
    } else if rotation[1][1] > rotation[2][2] {
        let s = (1.0 + rotation[1][1] - rotation[0][0] - rotation[2][2]).sqrt() * 2.0;
        (
            (rotation[0][2] - rotation[2][0]) / s,
            (rotation[0][1] + rotation[1][0]) / s,
            0.25 * s,
            (rotation[1][2] + rotation[2][1]) / s,
        )
    } else {
        let s = (1.0 + rotation[2][2] - rotation[0][0] - rotation[1][1]).sqrt() * 2.0;
        (
            (rotation[1][0] - rotation[0][1]) / s,
            (rotation[0][2] + rotation[2][0]) / s,
            (rotation[1][2] + rotation[2][1]) / s,
            0.25 * s,
        )
    };
    [w as f32, x as f32, y as f32, z as f32]
}

fn resolve_mesh_path(urdf_path: &Path, filename: &str) -> Result<PathBuf> {
    if filename.starts_with("package://") {
        anyhow::bail!("package:// URDF mesh paths are not supported: {filename}");
    }
    let path = filename.strip_prefix("file://").unwrap_or(filename);
    let path = Path::new(path);
    Ok(if path.is_absolute() {
        path.to_owned()
    } else {
        urdf_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(path)
    })
}

fn entity_component(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn visual_color(robot: &urdf_rs::Robot, visual: &urdf_rs::Visual) -> [u8; 4] {
    let rgba = visual
        .material
        .as_ref()
        .and_then(|material| material.color.as_ref())
        .or_else(|| {
            visual.material.as_ref().and_then(|material| {
                robot
                    .materials
                    .iter()
                    .find(|candidate| candidate.name == material.name)
                    .and_then(|candidate| candidate.color.as_ref())
            })
        })
        .map(|color| color.rgba.0);
    rgba.map(|color| color.map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8))
        .unwrap_or([180, 180, 180, 255])
}

fn box_mesh(size: urdf_rs::Vec3, color: [u8; 4]) -> rerun::Mesh3D {
    let [x, y, z] = size.0.map(|value| (value / 2.0) as f32);
    let vertices = vec![
        [-x, -y, -z],
        [x, -y, -z],
        [x, y, -z],
        [-x, y, -z],
        [-x, -y, z],
        [x, -y, z],
        [x, y, z],
        [-x, y, z],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    rerun::Mesh3D::new(vertices.clone())
        .with_triangle_indices(triangles)
        .with_vertex_colors(std::iter::repeat_n(color, vertices.len()))
}

fn cylinder_mesh(radius: f64, length: f64, color: [u8; 4]) -> rerun::Mesh3D {
    let segments = 24_u32;
    let half_length = length as f32 / 2.0;
    let radius = radius as f32;
    let mut vertices = Vec::with_capacity((segments as usize) * 2 + 2);
    for z in [-half_length, half_length] {
        for index in 0..segments {
            let angle = std::f32::consts::TAU * index as f32 / segments as f32;
            vertices.push([radius * angle.cos(), radius * angle.sin(), z]);
        }
    }
    let bottom_center = vertices.len() as u32;
    vertices.push([0.0, 0.0, -half_length]);
    let top_center = vertices.len() as u32;
    vertices.push([0.0, 0.0, half_length]);
    let mut triangles = Vec::with_capacity((segments as usize) * 4);
    for index in 0..segments {
        let next = (index + 1) % segments;
        triangles.push([index, next, segments + index]);
        triangles.push([next, segments + next, segments + index]);
        triangles.push([bottom_center, next, index]);
        triangles.push([top_center, segments + index, segments + next]);
    }
    rerun::Mesh3D::new(vertices.clone())
        .with_triangle_indices(triangles)
        .with_vertex_colors(std::iter::repeat_n(color, vertices.len()))
}

fn camera_entity(sensor_name: &str) -> (String, String) {
    if let Some((device, stream)) = sensor_name.rsplit_once('_') {
        if device == "overhead_depth" {
            let entity = "cameras/08_overhead_depth".to_owned();
            return (entity.clone(), format!("{entity}/{stream}"));
        }
        if let Some(number) = device
            .strip_prefix("realsense")
            .and_then(|value| value.parse::<u32>().ok())
        {
            let entity = format!("cameras/{:02}_realsense{number}", 5 + number);
            return (entity.clone(), format!("{entity}/{stream}"));
        }
    }

    let entity = format!("cameras/99_{sensor_name}");
    (entity.clone(), format!("{entity}/image"))
}

/// Rerun's `meter` is "raw units per metre". The D405 reports Z16 in
/// 0.1 mm (`depth_units_m = 0.0001`, so 10000), most other D4xx in 1 mm; the
/// RealSense backend records the sensor's actual option as
/// `depth_units_m`. Frames without it (pre-2026-08-30 evidence) keep the old
/// 1 mm assumption, which is 10x too far for a D405.
fn depth_meter(attributes: &BTreeMap<String, String>) -> f32 {
    crate::frame_ops::depth_units_m(attributes)
        .map(|units| (1.0 / units) as f32)
        .filter(|meter| meter.is_finite() && *meter > 0.0)
        .unwrap_or(1000.0)
}

/// Fixed above the operator side (+y), in the arm base frame, metres.
/// Frame the stepped table, the arm, the Hero elbow and the top of the
/// LED panel together. Keep in sync with tatbot_contracts.ros_scene.DEMO_VIEW
/// so the cap labels use the viewer's projection as the cloud grows.
const DEMO_EYE: [f32; 3] = [0.45, 0.84, 0.62];
const DEMO_LOOK_AT: [f32; 3] = [0.35, 0.02, 0.12];
const _: () = assert!(DEMO_EYE[2] > DEMO_LOOK_AT[2], "the Demo eye looks down");

/// The bridge's status board canvas (`draw/ros/status_board`, x right, y
/// down), shown whole and never re-zoomed: its units are the station
/// pane's pixels at 860 wide.
const STATUS_BOARD_BOUNDS: ([f64; 2], [f64; 2]) = ([0.0, 860.0], [0.0, 150.0]);

/// The wrist D405s' colour images in the Demo tab, each pane's title and
/// sensor (`camera_entity` places its image), by device number: D405-1
/// (vision.toml `wrist_1`) and D405-2 (`wrist_2`; 2026-10-23: "D405-1 and
/// D405-2, not upper/lower wrist"). A title is short: a 270 px pane's
/// bar shows ten characters beside its buttons. Their owner streams them all
/// the time; the cockpit labels an empty pane until a frame comes.
pub const DEMO_WRISTS: [(&str, &str); 2] = [
    ("D405-1", "realsense1_color"),
    ("D405-2", "realsense2_color"),
];

/// The station's Demo page in its own pixels (an 860x1920 portrait screen,
/// 2026-10-18): 1808 high between the viewer's tab bar and its collapsed
/// time panel, each view under a 34 px title bar, 2 px between tiles. The
/// Demo tab's shares are these pixels, so each camera pane takes the shape
/// of its image.
const STATION_PAGE: [f32; 2] = [860.0, 1808.0];
const STATION_TITLE_BAR: f32 = 34.0;
const STATION_GAP: f32 = 2.0;
/// Both colour images' width over height as the cockpit logs them (640x360).
/// The wrists' are turned a quarter on screen (`display_rotation_deg`): 9:16.
const DEMO_IMAGE_ASPECT: f32 = 16.0 / 9.0;
/// The cockpit's wrist frame, pixels (frame_bus `VIEWER_COLOR_MAX`).
const DEMO_WRIST_FRAME: [f64; 2] = [640.0, 360.0];
/// The Demo panes' sizes on the station, pixels: the status board's 150 px
/// canvas under its title bar, three equal upright 9:16 cameras across the
/// full 860 px width (D405-1, D405-2, D555 RGB), and a horizontal Design pane
/// beside TEMP at 270 px tall. The 3D scene takes the rest.
const DEMO_STATUS_ROW: f32 = 188.0;
const DEMO_DESIGN_WIDTH: f32 = 480.0;
const DEMO_LANDSCAPE_HEIGHT: f32 = 270.0;
/// In-plane display rotation (degrees clockwise) for the Demo tab's vertical
/// D555 RGB pane (`orient_camera` logs its inverse on `DEMO_D555_UPRIGHT_ORIGIN`).
const DEMO_D555_ROTATION_DEG: f32 = 90.0;
const DEMO_D555_UPRIGHT_ORIGIN: &str = "/cameras/08_overhead_depth/color/upright";

fn bounds_for_rotation(degrees: f32, [width, height]: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
    let corners = [[0.0, 0.0], [width, 0.0], [0.0, height], [width, height]]
        .map(|[x, y]| [x * cos - y * sin, x * sin + y * cos]);
    let range = |axis: usize| {
        let values = corners.map(|corner| corner[axis].round());
        [
            values.iter().copied().fold(f64::INFINITY, f64::min),
            values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ]
    };
    (range(0), range(1))
}

/// A wrist pane's bounds: the cockpit's wrist frame turned by its camera's
/// `display_rotation_deg` about the image origin (a quarter clockwise is
/// (x, y) -> (-y, x)). Left to Rerun, the pane's fit kept the union of all
/// it had shown and drew the frame small in one corner of its pane
/// (station, 2026-10-21).
fn upright_bounds(sensor_name: &str, frame: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    bounds_for_rotation(display_rotation_deg(sensor_name).unwrap_or(0.0), frame)
}
/// The TEMP pane's sources, each a `system/<entity>/` of
/// `scripts/lib/tatbot_sysmon.py`: the palette Pi (read by the station),
/// the station, the ros node and the arm it drives. Their legends (the
/// fleet map's `platform`) and colours are logged with the series.
const DEMO_HOSTS: [&str; 4] = ["estop-relay", "station", "ros", "robot"];
/// How much history the TEMP pane shows, up to the time cursor.
const DEMO_WINDOW_S: i64 = 600;

/// A view property row the Rust 0.36 builders cannot write
/// (`View::add_property` is crate-private): an archetype at
/// `<view blueprint path>/<archetype name>`, as the SDK's own setters log it.
type ViewProperty = (rerun::EntityPath, Vec<rerun::SerializedComponentBatch>);

/// `view` as a container child, with `archetype` queued as its property.
fn with_property(
    view: impl Into<rerun::blueprint::ContainerLike>,
    name: &str,
    archetype: &dyn rerun::AsComponents,
    properties: &mut Vec<ViewProperty>,
) -> rerun::blueprint::ContainerLike {
    let view = view.into();
    if let rerun::blueprint::ContainerLike::View(inner) = &view {
        let path = inner.blueprint_path().join(&rerun::EntityPath::from(name));
        properties.push((path, archetype.as_serialized_batches()));
    }
    view
}

fn rig_scene_view(name: &str) -> rerun::blueprint::Spatial3DView {
    rerun::blueprint::Spatial3DView::new(name)
        .with_origin("/draw/ros/level")
        .with_contents([
            "/cameras/08_overhead_depth/**",
            "- /cameras/08_overhead_depth/color/**",
            "- /cameras/08_overhead_depth/depth/**",
            "/draw/ros/**",
            "- /draw/ros/design/**",
            "- /draw/ros/status",
            "- /draw/ros/status_board/**",
            "- /draw/ros/events",
            "/world/tracking/**",
            "- /world/tracking/status/**",
            "- /world/tracking/target/status/**",
        ])
}

fn rig_scene_eye() -> rerun::external::re_sdk_types::blueprint::archetypes::EyeControls3D {
    rerun::external::re_sdk_types::blueprint::archetypes::EyeControls3D::new()
        .with_position(DEMO_EYE)
        .with_look_target(DEMO_LOOK_AT)
        .with_eye_up([0.0, 0.0, 1.0])
}

/// The Demo tab, laid out top to bottom for the station's 860x1920
/// portrait window: the status board, the 3D scene in camera world, the
/// three upright camera panes side by side (D405-1, D405-2 and vertical
/// D555 RGB), then the horizontal Design map beside temperatures (rpi,
/// spark, thor, robot). Rust 0.36 cannot select the active tab, so it is
/// the first one.
fn demo_tab(properties: &mut Vec<ViewProperty>) -> rerun::blueprint::ContainerLike {
    use rerun::blueprint::{Horizontal, Spatial2DView, TimeSeriesView, Vertical};
    use rerun::external::re_sdk_types::blueprint::archetypes::{
        PlotLegend, TimeAxis, VisualBounds2D,
    };
    use rerun::external::re_sdk_types::blueprint::components::{Corner2D, TimeRange};
    use rerun::external::re_sdk_types::datatypes::{
        Range2D, TimeInt, TimeRange as TimeRangeData, TimeRangeBoundary,
    };
    // The origin is the bridge's `draw/ros/level`: the arm base's frame
    // (z up, the table's normal) in camera world, so the table is level on
    // screen however far the D555 is tilted (38 degrees on the rig; the
    // camera's own -z is up only for a camera looking straight down). The
    // cloud and `/world/tracking` reach it through its inverse. The colour
    // image plane is left out: hung at its image-plane distance it only
    // hides the scene. So is the depth image, whose colormapped cloud the
    // RGB one (`cloud/<band>`, `depth_cloud`) replaces; its frustum stays.
    let scene = rig_scene_view("Scene");
    let eye = rig_scene_eye();
    let (x_range, y_range) = STATUS_BOARD_BOUNDS;
    let bounds = VisualBounds2D::new(Range2D {
        x_range: x_range.into(),
        y_range: y_range.into(),
    });
    let status = Spatial2DView::new("Status")
        .with_origin("/draw/ros/status_board")
        .with_contents(["$origin/**"]);
    let [width, height] = STATION_PAGE;
    let cam_count = (DEMO_WRISTS.len() + 1) as f32;
    let cam_width = (width - (cam_count - 1.0) * STATION_GAP) / cam_count;
    let portrait_row = STATION_TITLE_BAR + cam_width * DEMO_IMAGE_ASPECT;
    let landscape_row = STATION_TITLE_BAR + DEMO_LANDSCAPE_HEIGHT;
    let scene_row = height - 3.0 * STATION_GAP - DEMO_STATUS_ROW - portrait_row - landscape_row;
    let mut portrait = Vec::with_capacity(DEMO_WRISTS.len() + 1);
    let mut shares = Vec::with_capacity(DEMO_WRISTS.len() + 1);
    for (title, sensor) in DEMO_WRISTS {
        let (x_range, y_range) = upright_bounds(sensor, DEMO_WRIST_FRAME);
        let bounds = VisualBounds2D::new(Range2D {
            x_range: x_range.into(),
            y_range: y_range.into(),
        });
        // Origin `/` keeps the wrist camera's static display rotation.
        let image = camera_entity(sensor).1;
        let view = Spatial2DView::new(title).with_contents([format!("/{image}/**")]);
        portrait.push(with_property(view, "VisualBounds2D", &bounds, properties));
        shares.push(cam_width);
    }
    let (d555_x, d555_y) = bounds_for_rotation(DEMO_D555_ROTATION_DEG, DEMO_WRIST_FRAME);
    let d555_bounds = VisualBounds2D::new(Range2D {
        x_range: d555_x.into(),
        y_range: d555_y.into(),
    });
    let d555 = Spatial2DView::new("D555 RGB")
        .with_origin(DEMO_D555_UPRIGHT_ORIGIN)
        .with_contents(["/cameras/08_overhead_depth/color/**"]);
    portrait.push(with_property(d555, "VisualBounds2D", &d555_bounds, properties));
    shares.push(cam_width);
    let portrait = Horizontal::new(portrait).with_column_shares(shares);
    // Horizontal Design map beside TEMP (with its legend visible so all four
    // sources — rpi, spark, thor, robot — are keyed), showing the last
    // DEMO_WINDOW_S up to the time cursor.
    let window = TimeAxis::new().with_view_range(TimeRange(TimeRangeData {
        start: TimeRangeBoundary::CursorRelative(TimeInt(-DEMO_WINDOW_S * 1_000_000_000)),
        end: TimeRangeBoundary::AT_CURSOR,
    }));
    let temp_series = DEMO_HOSTS.map(|host| format!("/system/{host}/temp_c"));
    let temp = TimeSeriesView::new("TEMP").with_contents(temp_series);
    let key = PlotLegend::new()
        .with_corner(Corner2D::LeftTop)
        .with_visible(true);
    let temp = with_property(temp, "PlotLegend", &key, properties);
    let temp = with_property(temp, "TimeAxis", &window, properties);
    // Fitted to the design's frame, not the whole print, so the design sits centred.
    let design = Spatial2DView::new("Design")
        .with_origin("/draw/ros/design")
        .with_contents(["$origin/**", "- $origin/page/**"])
        .into();
    let landscape = Horizontal::new(vec![design, temp])
        .with_column_shares([DEMO_DESIGN_WIDTH, width - STATION_GAP - DEMO_DESIGN_WIDTH]);
    Vertical::new(vec![
        with_property(status, "VisualBounds2D", &bounds, properties),
        with_property(scene, "EyeControls3D", &eye, properties),
        portrait.into(),
        landscape.into(),
    ])
    .with_name("Draw")
    .with_row_shares([DEMO_STATUS_ROW, scene_row, portrait_row, landscape_row])
    .into()
}

/// What makes a received blueprint the active and default one.
type Activation = re_log_types::BlueprintActivationCommand;

/// The fleet's one blueprint: the layout, and the view properties logged
/// beside it into the same blueprint store.
pub struct FleetBlueprint {
    blueprint: rerun::blueprint::Blueprint,
    properties: Vec<ViewProperty>,
}

impl FleetBlueprint {
    /// What `Blueprint::send` sends, with the property rows ahead of the
    /// activation: a viewer activates a blueprint once, as received by
    /// then. `Blueprint::to_log_msgs` is crate-private, so its messages are
    /// taken from a send into memory.
    pub fn messages(&self) -> Result<(Vec<rerun::log::LogMsg>, Activation)> {
        use rerun::log::LogMsg;
        let (capture, storage) = rerun::RecordingStreamBuilder::new(APP_ID).memory()?;
        self.blueprint
            .send(&capture, rerun::blueprint::BlueprintActivation::default())?;
        let mut messages = storage.take();
        let activation = messages
            .iter()
            .find_map(|message| match message {
                LogMsg::BlueprintActivationCommand(command) => Some(command.clone()),
                _ => None,
            })
            .context("the blueprint send carried no activation")?;
        // The capture stream's own store info and properties are not the blueprint's.
        messages.retain(|message| {
            !matches!(message, LogMsg::BlueprintActivationCommand(_))
                && *message.store_id() == activation.blueprint_id
        });
        let (rows, storage) = rerun::RecordingStreamBuilder::new(APP_ID)
            .recording_id(activation.blueprint_id.recording_id().clone())
            .blueprint()
            .memory()?;
        rows.set_time_sequence("blueprint", 0);
        for (path, batches) in &self.properties {
            rows.log_serialized_batches(path.clone(), false, batches.iter().cloned())?;
        }
        messages.extend(
            storage
                .take()
                .into_iter()
                .filter(|message| matches!(message, LogMsg::ArrowMsg(..))),
        );
        Ok((messages, activation))
    }

    /// Install it through `recording`, the way a builder's `with_blueprint` does.
    pub fn send(&self, recording: &rerun::RecordingStream) -> Result<()> {
        let (messages, activation) = self.messages()?;
        recording.send_blueprint(messages, activation);
        Ok(())
    }

    /// Write it alone to `path` (an `.rbl` to open beside a recorded `.rrd`).
    pub fn save(&self, path: &Path) -> Result<()> {
        let (messages, activation) = self.messages()?;
        let file = rerun::sink::FileSink::new(path)
            .with_context(|| format!("creating blueprint file {}", path.display()))?;
        for message in messages {
            file.send(message);
        }
        file.send(activation.into());
        file.flush_blocking(std::time::Duration::from_secs(10))
            .with_context(|| format!("writing blueprint file {}", path.display()))?;
        Ok(())
    }
}

pub fn viewer_blueprint() -> FleetBlueprint {
    use rerun::blueprint::{
        Blueprint, Grid, Horizontal, Spatial2DView, Tabs, TextDocumentView,
        TextLogView, TimeSeriesView, Vertical,
    };
    use rerun::external::re_sdk_types::blueprint::archetypes::TimeAxis;
    use rerun::external::re_sdk_types::blueprint::components::TimeRange;
    use rerun::external::re_sdk_types::datatypes::{
        TimeInt, TimeRange as TimeRangeData, TimeRangeBoundary,
    };

    fn view(
        name: &str,
        entities: impl IntoIterator<Item = impl Into<String>>,
    ) -> rerun::blueprint::ContainerLike {
        Spatial2DView::new(name).with_contents(entities).into()
    }
    // An image under a Pinhole is shown in its own pixels only from a view
    // rooted at that pinhole; from `/` it would be hung in 3D at its image
    // plane and drawn in metres.
    fn pinhole_view(name: &str, entity: &str) -> rerun::blueprint::ContainerLike {
        Spatial2DView::new(name)
            .with_origin(entity)
            .with_contents([entity])
            .into()
    }
    // The overhead colour with the fiducials the trackers read on it.
    let overhead_rgb = || -> rerun::blueprint::ContainerLike {
        let entity = "/cameras/08_overhead_depth/color";
        Spatial2DView::new("Overhead RGB")
            .with_origin(entity)
            .with_contents([entity.to_owned(), format!("{entity}/{OVERHEAD_FIDUCIALS}/**")])
            .into()
    };
    // Each wrist camera, by device number, beside its role's dataset views
    // (vision.toml: RealSense 1 is wrist_1, RealSense 2 wrist_2).
    let telemetry: rerun::blueprint::ContainerLike = Grid::new(vec![
        view(
            "D405-1 RGB",
            [
                "cameras/06_realsense1/color",
                "observation.wrist_1/**",
                "observation.images.wrist_1/**",
            ],
        ),
        view(
            "D405-1 depth",
            [
                "cameras/06_realsense1/depth",
                "observation.images.wrist_1_depth/**",
            ],
        ),
        view(
            "D405-2 RGB",
            [
                "cameras/07_realsense2/color",
                "observation.wrist_2/**",
                "observation.images.wrist_2/**",
            ],
        ),
        view(
            "D405-2 depth",
            [
                "cameras/07_realsense2/depth",
                "observation.images.wrist_2_depth/**",
            ],
        ),
        overhead_rgb(),
        pinhole_view("Overhead depth", "/cameras/08_overhead_depth/depth"),
        view(
            "Ultrasound",
            ["/draw/ros/ultrasound_picture", "/ultrasound/picture"],
        ),
        TimeSeriesView::new("Ultrasound contact")
            .with_contents(["/draw/ros/ultrasound_contact"])
            .into(),
    ])
    .with_name("Telemetry")
    .with_grid_columns(4)
    .into();

    let mut properties = Vec::new();
    let window = TimeAxis::new().with_view_range(TimeRange(TimeRangeData {
        start: TimeRangeBoundary::CursorRelative(TimeInt(-DEMO_WINDOW_S * 1_000_000_000)),
        end: TimeRangeBoundary::AT_CURSOR,
    }));
    let ultrasound: rerun::blueprint::ContainerLike = Horizontal::new(vec![
        Vertical::new(vec![
            view(
                "B-mode",
                ["/draw/ros/ultrasound_picture", "/ultrasound/picture"],
            ),
            with_property(
                TimeSeriesView::new("Contact").with_contents(["/draw/ros/ultrasound_contact"]),
                "TimeAxis",
                &window,
                &mut properties,
            ),
        ])
        .with_row_shares([3.0, 1.0])
        .into(),
        Vertical::new(vec![
            with_property(
                rig_scene_view("Ultrasound 3D"),
                "EyeControls3D",
                &rig_scene_eye(),
                &mut properties,
            ),
            Horizontal::new(vec![
                view("Raw lines", ["/ultrasound/lines"]),
                Vertical::new(vec![
                    TextDocumentView::new("Settings")
                        .with_contents(["/ultrasound/settings"])
                        .into(),
                    TextLogView::new("Status")
                        .with_contents(["/ultrasound/status/**"])
                        .into(),
                ])
                .into(),
            ])
            .into(),
        ])
        .with_row_shares([2.5, 1.5])
        .into(),
    ])
    .with_name("Ultrasound")
    .with_column_shares([1.2, 1.5])
    .into();
    let root = Tabs::new(vec![demo_tab(&mut properties), telemetry, ultrasound]);
    FleetBlueprint {
        blueprint: finish(Blueprint::new(root)),
        properties,
    }
}

/// The shared viewer chrome: the blueprint and selection panels are hidden
/// and the time panel keeps just its transport strip, following the shared
/// wall-clock timeline. The top-bar buttons still toggle them on a window.
fn finish(blueprint: rerun::blueprint::Blueprint) -> rerun::blueprint::Blueprint {
    use rerun::blueprint::{
        BlueprintPanel, SelectionPanel, TimePanel,
        components::{PanelState, PlayState},
    };
    blueprint
        .with_auto_layout(false)
        .with_auto_views(false)
        .with_blueprint_panel(BlueprintPanel::from_state(PanelState::Hidden))
        .with_selection_panel(SelectionPanel::from_state(PanelState::Hidden))
        .with_time_panel(
            TimePanel::new()
                .with_state(PanelState::Collapsed)
                .with_timeline(TIMELINE)
                .with_play_state(PlayState::Following),
        )
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {} for hash", path.display()))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hub_that_drops_the_stream_is_lost_and_one_not_up_yet_is_not() {
        use std::io::Read;
        use std::net::TcpListener;
        use std::time::{Duration, Instant};
        let proxy = |listener: &TcpListener| {
            format!("rerun+http://{}/proxy", listener.local_addr().unwrap())
        };
        let absent = proxy(&TcpListener::bind("127.0.0.1:0").unwrap());
        let waiting = RerunViewer::connect_or_save(Some(&absent), None, None).unwrap();
        // A stand-in hub: it takes the stream's request, then goes away.
        let hub = TcpListener::bind("127.0.0.1:0").unwrap();
        let viewer = RerunViewer::connect_or_save(Some(&proxy(&hub)), None, None).unwrap();
        viewer.log_status("before the hub goes").unwrap();
        hub.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut socket = loop {
            match hub.accept() {
                Ok((socket, _)) => break socket,
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("the viewer never dialled the hub: {error}"),
            }
        };
        socket.set_nonblocking(false).unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        // HTTP/2: a 24-byte preface, then 9-byte frame headers; a HEADERS
        // frame (type 1) is the stream's request, sent once it is connected.
        let (mut bytes, mut at) = (Vec::new(), 24);
        while !(bytes.len() >= at + 9 && bytes[at + 3] == 1) {
            if bytes.len() >= at + 9 {
                let length = bytes[at..at + 3].iter().fold(0, |n, &b| n << 8 | usize::from(b));
                at += 9 + length;
                continue;
            }
            let mut chunk = [0; 4096];
            let read = socket.read(&mut chunk).expect("the viewer sent its request");
            assert!(read > 0, "the viewer closed the stream first");
            bytes.extend_from_slice(&chunk[..read]);
        }
        assert!(!viewer.hub_lost(), "a connected stream is not lost");
        drop((socket, hub));
        while !viewer.hub_lost() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(viewer.hub_lost(), "the dropped stream reads as lost");
        assert!(!waiting.hub_lost(), "a hub not up yet is still being dialled");
        let dir = tempfile::tempdir().unwrap();
        let file = RerunViewer::connect_or_save(None, Some(&dir.path().join("a.rrd")), None);
        assert!(!file.unwrap().hub_lost(), "a file alone has no hub to lose");
    }
}
