//! Binary Zenoh frame sets: bounded JSON envelope + JPEG color / exact Z16.
//! Only camera owners call publish. Consumers never instantiate a backend.
use crate::sync::NewestPerCamera;
use crate::tags::{WRIST_GROUP, WristMarker, WristMarkers};
use crate::transport::{MAX_FRAMES, MAX_PAYLOAD_BYTES};
use crate::{FrameRecord, PixelFormat, RecordedPayload, SynchronizedFrameSet};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
#[cfg(feature = "rerun")]
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use tatbot_bus::{Envelope, Producer, Stamp};

/// Camera owners publish packed pixels. Local socket consumers see the same
/// raw planes before JPEG encoding, so check both paths against the profile.
fn validate_raw_plane(frame: &FrameRecord) -> Result<()> {
    frame.validate().map_err(anyhow::Error::msg)?;
    let (width, height, format, channels) = match &frame.payload {
        RecordedPayload::Video {
            width,
            height,
            format,
            ..
        } => {
            let channels = match format {
                PixelFormat::Rgb8 | PixelFormat::Bgr8 => 3,
                PixelFormat::Y8 => 1,
                PixelFormat::Yuyv => {
                    ensure!(*width % 2 == 0, "YUYV width must be even");
                    2
                }
                _ => anyhow::bail!("only decoded RGB/BGR/YUYV/Y8 can be published"),
            };
            (*width, *height, *format, channels)
        }
        RecordedPayload::Depth { width, height, .. } => (*width, *height, PixelFormat::Z16, 2),
        RecordedPayload::Encoded { .. } => {
            anyhow::bail!("camera owner must decode before Zenoh publication")
        }
    };
    let profile = &frame.metadata.profile;
    ensure!(
        (width, height, format) == (profile.width, profile.height, profile.format),
        "frame dimensions or format differ from metadata"
    );
    let size = frame.payload.bytes().len();
    ensure!(
        u128::from(width) * u128::from(height) * channels == size as u128 && size <= MAX_PAYLOAD_BYTES,
        "pixel count differs from payload or exceeds limit"
    );
    Ok(())
}

/// Only decoded video needs a new payload. A full-resolution depth plane
/// stays borrowed until the transport copies it into the outgoing packet.
fn bus_frame(frame: &FrameRecord) -> Result<Cow<'_, FrameRecord>> {
    validate_raw_plane(frame)?;
    let RecordedPayload::Video {
        format,
        width,
        height,
        bytes,
    } = &frame.payload
    else {
        return Ok(Cow::Borrowed(frame));
    };
    let mut metadata = frame.metadata.clone();
    if *format == PixelFormat::Yuyv {
        metadata.profile.format = PixelFormat::Rgb8;
        metadata
            .attributes
            .insert("bus_source_format".into(), "yuyv".into());
        metadata
            .attributes
            .insert("stride_bytes".into(), (width * 3).to_string());
        metadata
            .attributes
            .insert("bits_per_pixel".into(), "24".into());
    }
    let payload = RecordedPayload::Encoded {
        format: PixelFormat::Jpeg,
        bytes: crate::frame_ops::encode_jpeg(*format, *width, *height, bytes, 95)?,
    };
    Ok(Cow::Owned(FrameRecord { metadata, payload }))
}

pub fn encode(set: &SynchronizedFrameSet, producer: &Producer) -> Result<Vec<u8>> {
    encode_frames(set, producer, set.frames.values())
}

fn encode_frames<'a>(
    set: &SynchronizedFrameSet,
    producer: &Producer,
    frames: impl ExactSizeIterator<Item = &'a FrameRecord>,
) -> Result<Vec<u8>> {
    ensure!(
        (1..=MAX_FRAMES).contains(&frames.len()),
        "frame count limit"
    );
    let mut compressed = std::collections::BTreeMap::new();
    let mut total = 0_usize;
    for frame in frames {
        let encoded = bus_frame(frame)?;
        total = total
            .checked_add(encoded.payload.bytes().len())
            .ok_or_else(|| anyhow::anyhow!("payload overflow"))?;
        ensure!(total <= MAX_PAYLOAD_BYTES, "frame set exceeds limit");
        ensure!(
            compressed
                .insert(&frame.metadata.sensor_name, encoded)
                .is_none(),
            "duplicate camera in frame set"
        );
    }
    let payload = serde_json::json!({"wire_version": 1});
    let envelope = Envelope {
        schema: "tatbot.frame-set/1".into(),
        producer: producer.clone(),
        stamp: Stamp {
            mono_ns: 0,
            wall_ns: u64::try_from(set.timestamp_ns)?,
            basis: set.timestamp_basis.clone(),
        },
        seq: set.sequence,
        payload,
    };
    crate::transport::encode_frame_records(
        set,
        compressed.values().map(|frame| frame.as_ref()),
        Some(serde_json::to_value(envelope)?),
    )
}

/// The tags the owner found in a wrist camera's frame, as the viewer and the
/// kiosk draw them; None when there is nothing to draw. The owner fits no
/// sheet to them, so it reports each as kept.
fn wrist_markers(set: &SynchronizedFrameSet) -> Option<WristMarkers> {
    let (sensor, metadata, tags) = set.frames.iter().find_map(|(sensor, frame)| {
        Some((sensor, &frame.metadata, crate::tags::tags_of(&frame.metadata)?))
    })?;
    let tenth = |v: f64| (v * 10.0).round() as f32 / 10.0;
    (!tags.is_empty()).then(|| WristMarkers {
        sensor: sensor.clone(),
        frame_ns: i64::try_from(set.timestamp_ns).unwrap_or_default(),
        size: [metadata.profile.width, metadata.profile.height],
        reading: "live view".into(),
        accepted: true,
        markers: tags
            .iter()
            .map(|tag| WristMarker {
                id: tag.id as u32,
                corners_px: tag.px.map(|corner| corner.map(tenth)),
                fit: true,
            })
            .collect(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<(Producer, SynchronizedFrameSet)> {
    let h = crate::transport::decode_frame_set(bytes)?;
    let envelope = bus_envelope(
        h.envelope
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing bus provenance"))?,
        h.sequence,
    )?;
    Ok((envelope.producer, decoded_set(h, false)?))
}

fn bus_envelope(value: serde_json::Value, sequence: u64) -> Result<Envelope<serde_json::Value>> {
    let envelope: Envelope<serde_json::Value> = serde_json::from_value(value)?;
    ensure!(
        envelope.schema == "tatbot.frame-set/1"
            && envelope.seq == sequence
            && envelope.payload["wire_version"] == 1,
        "frame schema or sequence mismatch"
    );
    Ok(envelope)
}

/// A frame set as the viewer shows it: every frame checked as strictly as a
/// consumer's, the owner's JPEG bytes kept rather than expanded to raw RGB.
/// The bus envelope is checked when present; display needs no provenance
/// beyond the frame metadata.
#[cfg(feature = "rerun")]
fn decode_view(bytes: &[u8]) -> Result<SynchronizedFrameSet> {
    let h = crate::transport::decode_frame_set(bytes)?;
    if let Some(envelope) = h.envelope.clone() {
        bus_envelope(envelope, h.sequence)?;
    }
    decoded_set(h, true)
}

fn decoded_set(
    h: crate::transport::ReceivedFrameSet,
    retain_jpeg: bool,
) -> Result<SynchronizedFrameSet> {
    ensure!(!h.frames.is_empty(), "empty frame set");
    let mut frames = std::collections::BTreeMap::new();
    let mut decoded_bytes = 0_u64;
    for mut d in h.frames {
        let width = d.metadata.profile.width;
        let height = d.metadata.profile.height;
        ensure!(
            u128::from(width) * u128::from(height) * 3 <= MAX_PAYLOAD_BYTES as u128,
            "decoded dimensions limit"
        );
        let decoded_channels: u64 = if matches!(d.payload, RecordedPayload::Depth { .. }) {
            2
        } else if d.metadata.profile.format == PixelFormat::Y8 {
            1
        } else {
            3
        };
        decoded_bytes += u64::from(width) * u64::from(height) * decoded_channels;
        ensure!(
            decoded_bytes <= MAX_PAYLOAD_BYTES as u64,
            "decoded frame set exceeds limit"
        );
        let payload = match d.payload {
            RecordedPayload::Encoded {
                format: PixelFormat::Jpeg,
                bytes,
            } => {
                ensure!(
                    matches!(
                        d.metadata.profile.format,
                        PixelFormat::Rgb8 | PixelFormat::Bgr8 | PixelFormat::Y8
                    ),
                    "JPEG metadata format invalid"
                );
                if retain_jpeg {
                    let dimensions = image::ImageReader::with_format(
                        std::io::Cursor::new(&bytes),
                        image::ImageFormat::Jpeg,
                    )
                    .into_dimensions()?;
                    ensure!(
                        dimensions == (width, height),
                        "encoded JPEG dimensions differ"
                    );
                    RecordedPayload::Encoded {
                        format: PixelFormat::Jpeg,
                        bytes,
                    }
                } else {
                    let (format, raw) = crate::frame_ops::decode_jpeg(
                        &bytes,
                        (width, height),
                        MAX_PAYLOAD_BYTES as u64,
                        d.metadata.profile.format,
                    )?;
                    d.metadata.profile.format = format;
                    RecordedPayload::Video {
                        format,
                        width,
                        height,
                        bytes: raw,
                    }
                }
            }
            RecordedPayload::Depth {
                width: encoded_width,
                height: encoded_height,
                bytes,
            } => {
                ensure!(
                    (encoded_width, encoded_height) == (width, height),
                    "depth dimensions differ"
                );
                ensure!(
                    d.metadata.profile.format == PixelFormat::Z16,
                    "depth metadata format invalid"
                );
                ensure!(
                    u128::from(width) * u128::from(height) * 2 == bytes.len() as u128,
                    "depth byte count"
                );
                RecordedPayload::Depth {
                    width,
                    height,
                    bytes,
                }
            }
            _ => anyhow::bail!("unknown frame codec"),
        };
        let name = d.metadata.sensor_name.clone();
        let frame = FrameRecord {
            metadata: d.metadata,
            payload,
        };
        frame.validate().map_err(anyhow::Error::msg)?;
        ensure!(
            frames.insert(name, frame).is_none(),
            "duplicate camera in frame set"
        );
    }
    Ok(SynchronizedFrameSet {
        sequence: h.sequence,
        timestamp_basis: h.timestamp_basis,
        timestamp_ns: h.timestamp_ns,
        maximum_skew_ns: h.maximum_skew_ns,
        frames,
    })
}

/// One latest-value slot a camera between capture and JPEG/network work. A
/// slow bus replaces queued input, never creates an unbounded capture backlog.
pub struct FramePublisher {
    dropped: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pending: std::sync::Arc<std::sync::Mutex<NewestPerCamera>>,
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    worker: Option<std::thread::JoinHandle<()>>,
    latest: FrameHistory,
    history_capacity: usize,
    _capture_query: zenoh::query::Queryable<()>,
    _lease: tatbot_bus::service::ServiceLease,
    /// The owner's own recovery records ride its capture topic; see
    /// `CaptureHealth`. Sequenced apart from the frame sets.
    health: HealthChannel,
}
struct HealthChannel {
    session: zenoh::Session,
    producer: Producer,
    group: String,
    seq: std::sync::atomic::AtomicU64,
    started: std::time::Instant,
}
type FrameHistory = std::sync::Arc<
    std::sync::Mutex<std::collections::VecDeque<std::sync::Arc<SynchronizedFrameSet>>>,
>;

fn retain_history(
    history: &FrameHistory,
    set: std::sync::Arc<SynchronizedFrameSet>,
    capacity: usize,
) {
    let mut history = history.lock().unwrap();
    if history.len() >= capacity {
        history.pop_front();
    }
    history.push_back(set);
    while history.len() > 1
        && history
            .iter()
            .flat_map(|set| set.frames.values())
            .map(|frame| frame.payload.bytes().len())
            .sum::<usize>()
            > MAX_PAYLOAD_BYTES
    {
        history.pop_front();
    }
}

fn capture_topic(group: &str, node: &str) -> String {
    // Wrist USB ownership may span hosts. Address each D405 query to its owner.
    if group == WRIST_GROUP {
        format!("tatbot/vision/{group}/capture/{node}")
    } else {
        format!("tatbot/vision/{group}/capture")
    }
}

fn host_wall_ns() -> Result<u64> {
    Ok(u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos(),
    )?)
}

pub const CAPTURE_HEALTH_SCHEMA: &str = "tatbot.capture-health/1";

/// A capture owner's own recovery, published on the capture topic its
/// consumers already address so whoever waits on that owner learns why its
/// frames paused and what the owner did about it. The one `event` today is
/// `reset`. After a timeout the worker reports whether it issued the hardware
/// reset or why the attempt failed in `outcome`. `last_error` is the newest
/// error the worker saw before the attempt. `empty_results` counts consecutive
/// waits that carried no frameset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CaptureHealth {
    pub event: String,
    pub group: String,
    pub sensor: String,
    pub serial: String,
    pub reason: String,
    pub last_error: Option<String>,
    pub empty_results: u64,
    pub outcome: String,
}

fn health_record(
    group: &str,
    producer: &Producer,
    seq: u64,
    mono_ns: u64,
    payload: CaptureHealth,
) -> (String, Envelope<CaptureHealth>) {
    let wall_ns = host_wall_ns().unwrap_or(0);
    (
        capture_topic(group, &producer.node),
        Envelope {
            schema: CAPTURE_HEALTH_SCHEMA.into(),
            producer: producer.clone(),
            stamp: Stamp {
                mono_ns,
                wall_ns,
                basis: "host".into(),
            },
            seq,
            payload,
        },
    )
}

struct PublishWindow {
    started: std::time::Instant,
    published: u64,
    // Sets skipped whole because nothing was subscribed. Reported so an idle
    // publisher is visibly idle rather than indistinguishable from a stalled one.
    gated: u64,
    durations_ms: std::collections::VecDeque<f64>,
}

impl PublishWindow {
    fn new() -> Self {
        Self {
            started: std::time::Instant::now(),
            published: 0,
            gated: 0,
            durations_ms: std::collections::VecDeque::new(),
        }
    }

    fn record(&mut self, sent: usize, started: std::time::Instant) {
        // A set that reached no subscriber is not a publication. Counting it
        // would report a healthy put rate and a fast encode while the gate was
        // skipping every camera.
        if sent > 0 {
            self.published += 1;
            self.durations_ms
                .push_back(started.elapsed().as_secs_f64() * 1000.0);
            if self.durations_ms.len() > 100 {
                self.durations_ms.pop_front();
            }
        } else {
            self.gated += 1;
        }
    }

    fn flush_if_due(
        &mut self,
        metrics: &std::sync::Mutex<std::collections::BTreeMap<String, f64>>,
        dropped: &std::sync::atomic::AtomicU64,
    ) {
        if self.started.elapsed().as_secs() < 1 {
            return;
        }
        let mut sorted = self.durations_ms.iter().copied().collect::<Vec<_>>();
        sorted.sort_by(f64::total_cmp);
        *metrics.lock().unwrap() = std::collections::BTreeMap::from([
            (
                "put_fps_window".into(),
                self.published as f64 / self.started.elapsed().as_secs_f64(),
            ),
            (
                "dropped_before_encode".into(),
                dropped.load(std::sync::atomic::Ordering::Relaxed) as f64,
            ),
            (
                "gated_fps_window".into(),
                self.gated as f64 / self.started.elapsed().as_secs_f64(),
            ),
            (
                "encode_put_p95_ms".into(),
                // The history is empty until the first successful publication.
                sorted
                    .get((sorted.len().max(1) - 1) * 95 / 100)
                    .copied()
                    .unwrap_or(0.0),
            ),
        ]);
        self.started = std::time::Instant::now();
        self.published = 0;
        self.gated = 0;
    }
}

/// How often each camera is sent. The overhead's readers follow it; a wrist
/// camera's bus pictures are a display, and its raw depth is 1.8 MB a frame.
const OVERHEAD_PERIOD: std::time::Duration = std::time::Duration::from_millis(200);
const WRIST_PERIOD: std::time::Duration = std::time::Duration::from_millis(500);

/// One declared publisher per key, kept for the worker's life so its matching
/// status can be consulted before any work.
type Publishers = std::collections::HashMap<String, zenoh::pubsub::Publisher<'static>>;

struct PublishWorker {
    bus: tatbot_bus::transport::Bus,
    producer: Producer,
    prefix: String,
    reply_topic: String,
    wrist: bool,
    dropped: std::sync::Arc<std::sync::atomic::AtomicU64>,
    metrics: std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, f64>>>,
    pending: std::sync::Arc<std::sync::Mutex<NewestPerCamera>>,
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    latest: FrameHistory,
    capture_requests: std::sync::mpsc::Receiver<zenoh::query::Query>,
}

impl PublishWorker {
    fn run(self) {
        let mut stats = PublishWindow::new();
        let mut publishers = Publishers::new();
        let mut last_put = None::<std::time::Instant>;
        let mut last_wrist = std::collections::BTreeMap::<String, std::time::Instant>::new();
        while !self.stopped.load(std::sync::atomic::Ordering::Acquire) {
            if let Ok(query) = self.capture_requests.try_recv() {
                self.answer_capture_query(query);
            }
            if !self.wrist && last_put.is_some_and(|last| last.elapsed() < OVERHEAD_PERIOD) {
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            }
            let Some(set) = self.pending.lock().unwrap().take() else {
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            };
            let started = std::time::Instant::now();
            last_put = Some(started);
            let sent = if self.wrist {
                let Some(camera) = set.frames.keys().find_map(|name| name.strip_suffix("_color")) else {
                    continue;
                };
                if last_wrist.get(camera).is_some_and(|last| last.elapsed() < WRIST_PERIOD) {
                    continue;
                }
                last_wrist.insert(camera.to_owned(), started);
                self.publish_wrist(&set, camera, &mut publishers)
            } else {
                self.publish_streams(&set, &mut publishers)
            };
            match sent {
                Ok(sent) => stats.record(sent, started),
                Err(e) => {
                    *self.error.lock().unwrap() = Some(e.to_string());
                    break;
                }
            }
            stats.flush_if_due(&self.metrics, &self.dropped);
        }
    }

    fn answer_capture_query(&self, query: zenoh::query::Query) {
        use zenoh::Wait;
        let window = query
            .payload()
            .map(|payload| CaptureWindow::parse(&payload.to_bytes(), !self.wrist))
            .transpose();
        let selected = window.and_then(|window| {
            let history = self.latest.lock().unwrap();
            select_capture(&history, window.as_ref())
        });
        // JPEG encoding must not hold up the camera owner's history writer.
        let result = selected.and_then(|set| encode(&set, &self.producer));
        match result {
            Ok(bytes) => {
                let _ = query.reply(self.reply_topic.clone(), bytes).wait();
            }
            Err(error) => {
                let _ = query.reply_err(error.to_string()).wait();
            }
        }
    }

    /// The overhead camera's colour and depth, each on its own key.
    fn publish_streams(&self, set: &SynchronizedFrameSet, publishers: &mut Publishers) -> Result<usize> {
        let mut sent = 0;
        for (name, frame) in &set.frames {
            let key = format!("{}/{name}", self.prefix);
            sent += self.put(publishers, key, || encode_frames(set, &self.producer, std::iter::once(frame)))?;
        }
        Ok(sent)
    }

    /// A wrist camera's colour and depth as one set on its own key, and the
    /// tags found in that picture on `<key>/markers`.
    fn publish_wrist(
        &self,
        set: &SynchronizedFrameSet,
        camera: &str,
        publishers: &mut Publishers,
    ) -> Result<usize> {
        let key = format!("{}/{camera}", self.prefix);
        let mut sent = self.put(publishers, key.clone(), || encode(set, &self.producer))?;
        if let Some(markers) = wrist_markers(set) {
            sent += self.put(publishers, format!("{key}/markers"), || {
                Ok(serde_json::to_vec(&Envelope {
                    schema: WRIST_MARKERS_SCHEMA.into(),
                    producer: self.producer.clone(),
                    stamp: Stamp {
                        mono_ns: 0,
                        wall_ns: u64::try_from(set.timestamp_ns)?,
                        basis: set.timestamp_basis.clone(),
                    },
                    seq: set.sequence,
                    payload: markers,
                })?)
            })?;
        }
        Ok(sent)
    }

    /// Publish on `key` if somebody listens there, and say how many messages
    /// went. Encoding is the expensive half of publication, and the router
    /// discards the result when nothing is subscribed: skip the work rather
    /// than the delivery.
    fn put(
        &self,
        publishers: &mut Publishers,
        key: String,
        message: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<usize> {
        use zenoh::Wait;
        if !publishers.contains_key(&key) {
            // The wrist pictures share a link with the arm's own traffic.
            let priority = if self.wrist {
                zenoh::qos::Priority::DataLow
            } else {
                zenoh::qos::Priority::Data
            };
            let declared = self
                .bus
                .session
                .declare_publisher(key.clone())
                .congestion_control(zenoh::qos::CongestionControl::Drop)
                .priority(priority)
                .express(self.wrist)
                .wait()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            publishers.insert(key.clone(), declared);
        }
        let publisher = &publishers[&key];
        if !publisher
            .matching_status()
            .wait()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .matching()
        {
            return Ok(0);
        }
        publisher
            .put(message()?)
            .wait()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(1)
    }
}

impl FramePublisher {
    pub fn open(connect: &[String], producer: Producer, group: &str) -> Result<Self> {
        use zenoh::Wait;
        ensure!(
            [WRIST_GROUP, "overhead-depth"].contains(&group),
            "unknown camera group"
        );
        let bus =
            tatbot_bus::transport::Bus::open(connect).map_err(|e| anyhow::anyhow!("{e}"))?;
        let lease = tatbot_bus::service::ServiceLease::declare(
            &bus,
            producer.clone(),
            &format!("visiond-{group}"),
            vec!["tatbot.frame-set/1".into()],
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let dropped = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let pending = std::sync::Arc::new(std::sync::Mutex::new(NewestPerCamera::default()));
        let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let error = std::sync::Arc::new(std::sync::Mutex::new(None));
        let wrist = group == WRIST_GROUP;
        let latest: FrameHistory = std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::VecDeque::new(),
        ));
        let (requests, capture_requests) = std::sync::mpsc::sync_channel::<zenoh::query::Query>(1);
        let capture_topic = capture_topic(group, &producer.node);
        let publish_worker = PublishWorker {
            bus,
            producer,
            prefix: format!("tatbot/vision/{group}"),
            reply_topic: capture_topic,
            wrist,
            dropped: dropped.clone(),
            metrics: lease.metrics.clone(),
            pending: pending.clone(),
            stopped: stopped.clone(),
            error: error.clone(),
            latest: latest.clone(),
            capture_requests,
        };
        let health = HealthChannel {
            session: publish_worker.bus.session.clone(),
            producer: publish_worker.producer.clone(),
            group: group.to_string(),
            seq: std::sync::atomic::AtomicU64::new(0),
            started: std::time::Instant::now(),
        };
        let capture_query = publish_worker
            .bus
            .session
            .declare_queryable(publish_worker.reply_topic.clone())
            .callback(move |query| {
                if let Err(
                    std::sync::mpsc::TrySendError::Full(query)
                    | std::sync::mpsc::TrySendError::Disconnected(query),
                ) = requests.try_send(query)
                {
                    let _ = query.reply_err("capture busy or offline").wait();
                }
            })
            .wait()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let worker = std::thread::spawn(move || publish_worker.run());
        Ok(Self {
            dropped,
            pending,
            stopped,
            error,
            worker: Some(worker),
            latest,
            history_capacity: if wrist { 1 } else { 64 },
            _capture_query: capture_query,
            _lease: lease,
            health,
        })
    }
    /// Publish one recovery record on this owner's capture topic. Never
    /// gated on a subscriber: the record is the journal of what the owner did.
    pub fn publish_health(&self, payload: CaptureHealth) -> Result<()> {
        use zenoh::Wait;
        let seq = self
            .health
            .seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (key, envelope) = health_record(
            &self.health.group,
            &self.health.producer,
            seq,
            self.health.started.elapsed().as_nanos() as u64,
            payload,
        );
        self.health
            .session
            .put(key, serde_json::to_vec(&envelope)?)
            .wait()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    pub fn submit_shared(&self, set: std::sync::Arc<SynchronizedFrameSet>) -> Result<()> {
        if let Some(error) = self.error.lock().unwrap().as_ref() {
            anyhow::bail!("frame publisher: {error}");
        }
        retain_history(&self.latest, set.clone(), self.history_capacity);
        let replaced = self.pending.lock().unwrap().put(set);
        if replaced.is_some() {
            self.dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }
}
impl Drop for FramePublisher {
    fn drop(&mut self) {
        self.stopped
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(feature = "rerun")]
#[derive(Clone, Copy)]
pub struct ViewBusScene<'a> {
    pub urdf: Option<&'a std::path::Path>,
    pub calibration: Option<&'a std::path::Path>,
    pub robot_world: Option<&'a std::path::Path>,
}

#[cfg(feature = "rerun")]
fn file_fingerprint(path: &std::path::Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => hex::encode(Sha256::digest(bytes)),
        Err(error) => format!("error:{:?}", error.kind()),
    }
}

#[cfg(feature = "rerun")]
fn refresh_calibration(
    viewer: &crate::RerunViewer,
    urdf: Option<&std::path::Path>,
    calibration_path: &std::path::Path,
    robot_world: &std::path::Path,
    previous: &mut Option<String>,
) -> Result<()> {
    let fingerprint = format!(
        "{}:{}",
        file_fingerprint(calibration_path),
        file_fingerprint(robot_world)
    );
    if previous.as_deref() == Some(&fingerprint) {
        return Ok(());
    }
    *previous = Some(fingerprint);
    let status = match (|| -> Result<String> {
        let bundle = crate::CalibrationBundle::load(calibration_path)?;
        viewer.log_calibration(&bundle, urdf, None, Some(robot_world))?;
        viewer.bind_tracking_registration(robot_world)?;
        Ok(format!(
            "Calibrated camera frustums: {} cameras from bundle {}",
            bundle.cameras.len(),
            bundle.bundle_id
        ))
    })() {
        Ok(status) => status,
        Err(error) => format!(
            "Calibrated camera frustums unavailable: {error:#}. Any previously displayed geometry is stale."
        ),
    };
    viewer.log_calibration_status(status)
}

/// Where the cockpit sends what it shows and how it places it.
#[cfg(feature = "rerun")]
#[derive(Clone, Copy)]
pub struct ViewBusOutput<'a> {
    /// The hub's gRPC proxy; may be absent when `output` is given.
    pub connect: Option<&'a str>,
    /// An `.rrd` file sink for an offline capture, beside or instead of the hub.
    pub output: Option<&'a std::path::Path>,
    pub recording_id: &'a str,
    /// Maximum display rate per camera or tracking pose key, in Hz.
    pub max_fps: f64,
    /// Each camera stream's own rate beneath that cap.
    pub rates: CockpitRates,
    /// 0 runs until `stop` is raised.
    pub duration_seconds: u64,
    /// trackd's, posed's, and rigid-target world-frame overlays at identity in the bus's camera world.
    pub camera_world: bool,
    /// The D555 depth shown reaches this far, metres; 0 shows all of it.
    pub overhead_depth_max_m: f64,
    /// A fiducial inventory whose scene targets (`SCENE_ROLES`: the world
    /// anchors and the wrist targets) the cockpit reads in the overhead
    /// colour itself (`SceneTags`; a `fiducials` build).
    pub fiducials: Option<&'a std::path::Path>,
}

/// How far the cockpit shows the D555's depth by default, metres. On the
/// rig (2026-10-18 capture) the table and everything on it read 0.38-0.79 m
/// and everything beyond it (furniture, then the floor) 0.94-4.9 m; without the
/// clip the floor is most of the cloud and the Demo scene's bounds.
pub const OVERHEAD_DEPTH_MAX_M: f64 = 0.85;

/// A Demo wrist pane's label until its first frame, on short lines: each
/// upright pane is 270 px wide on the station, and a label is not wrapped.
#[cfg(feature = "rerun")]
const WRIST_PLACEHOLDER: &str = "wrist D405: no frame yet";

/// The overhead D555's two streams on the bus.
#[cfg(feature = "rerun")]
const OVERHEAD_COLOR_KEY: &str = "tatbot/vision/overhead-depth/overhead_depth_color";
#[cfg(feature = "rerun")]
const OVERHEAD_DEPTH_KEY: &str = "tatbot/vision/overhead-depth/overhead_depth_depth";
/// The wrist cameras' frame sets, `tatbot/vision/d405/<camera>`.
#[cfg(feature = "rerun")]
const WRIST_KEY_PREFIX: &str = "tatbot/vision/d405/";
/// The tags their owner found in each, `tatbot/vision/d405/<camera>/markers`:
/// one level below the frame sets, so `tatbot/vision/*/*` never takes them.
#[cfg(feature = "rerun")]
const WRIST_MARKERS_KEYS: &str = "tatbot/vision/d405/*/markers";
const WRIST_MARKERS_SCHEMA: &str = "tatbot.wrist-markers/1";
/// The markers messages kept between two cockpit ticks, newest last.
#[cfg(feature = "rerun")]
const WRIST_MARKERS_QUEUE: usize = 16;

/// The most one logged image's encoded bytes may be: with its row's own
/// framing the chunk stays within 64 KiB, about 0.5 ms at 1 Gbps. The hub
/// streams every chunk on to the station, on the link that also carries the
/// arm controller's traffic, and a big chunk holds it for its whole time on
/// the wire. On 2026-10-18 the owner's q95 colour, passed through, ran ~470 KB
/// a chunk and the 640x360 depth ~155 KB (after the stream's LZ4), and the
/// controller manager overran ~50 times a minute while the station was
/// connected.
#[cfg(feature = "rerun")]
const VIEWER_ROW_BYTES: usize = 60 * 1024;
/// Target colour bounds for `fit_color`. A 1280x720 D555 frame typically
/// fits at 640x360 (~52 KB on the rig's table). The row byte limit can
/// require a smaller image.
#[cfg(feature = "rerun")]
const VIEWER_COLOR_MAX: (u32, u32) = (640, 360);
#[cfg(feature = "rerun")]
const VIEWER_JPEG_QUALITY: u8 = 70;
/// Every depth plane the cockpit shows fits this; the D555's aligned
/// 1280x720 becomes 320x180, ~17 KB of RVL once clipped to the table.
#[cfg(feature = "rerun")]
const VIEWER_DEPTH_MAX: (u32, u32) = (320, 180);
/// How often the cockpit wakes to take what is due.
#[cfg(feature = "rerun")]
const VIEWER_TICK: std::time::Duration = std::time::Duration::from_millis(20);
/// What the cockpit's earlier releases logged that this one logs otherwise
/// or not at all, cleared when it starts so the standing recording stops
/// drawing it: the D555's depth as a raw `DepthImage` (now RVL; the old
/// archetype's last row would still be drawn beside the new cloud) and each
/// wrist camera's depth (the bridge draws the wrist clouds, placed by tf).
#[cfg(feature = "rerun")]
const RETIRED_ROWS: [&str; 3] = [
    "cameras/08_overhead_depth/depth",
    "cameras/07_realsense2/depth",
    "cameras/06_realsense1/depth",
];

/// The inventory roles whose targets' tags the cockpit reads in the overhead
/// colour itself ([`SceneTags`]): the world anchors (the palette's base-seat
/// tag and the rinse holder's, which a station fix reads only before a dip)
/// and the wrist and removable tool modules (even when trackd is idle or has no
/// solved pose). The module label names the holder. No pose is solved
/// from them.
#[cfg(all(feature = "rerun", feature = "fiducials"))]
const SCENE_ROLES: [&str; 3] = ["world_anchor", "rigid_ee", "tool_module"];

/// The inventory's targets in [`SCENE_ROLES`], by name.
#[cfg(all(feature = "rerun", feature = "fiducials"))]
fn scene_targets(inventory: &std::path::Path) -> Result<Vec<String>> {
    let inventory = crate::fiducials::FiducialInventory::load(inventory)?;
    Ok(inventory
        .targets
        .into_iter()
        .filter(|(_, spec)| SCENE_ROLES.contains(&spec.role.as_str()))
        .map(|(name, _)| name)
        .collect())
}

/// The cockpit's own reading of a scene target's tags in the overhead
/// colour ([`SCENE_ROLES`]), at most once every `PERIOD`, on the full
/// frame its owner sent: the 640x360 the cockpit logs puts a 46 mm tag
/// ~20 px wide. Drawn by `RerunViewer::log_scene_tags`.
#[cfg(all(feature = "rerun", feature = "fiducials"))]
pub struct SceneTags {
    target: String,
    tool_module: bool,
    detector: crate::fiducials::AprilTagDetector,
    gate: RateGate,
}

#[cfg(all(feature = "rerun", feature = "fiducials"))]
impl SceneTags {
    pub const PERIOD: std::time::Duration = std::time::Duration::from_secs(1);

    pub fn new(inventory: &std::path::Path, target: &str) -> Result<Self> {
        let inventory = crate::fiducials::FiducialInventory::load(inventory)?;
        Ok(Self {
            target: target.to_owned(),
            tool_module: inventory.target(target)?.role == "tool_module",
            detector: crate::fiducials::AprilTagDetector::new(&inventory, Some(target), None)?,
            gate: RateGate::new(Self::PERIOD),
        })
    }

    /// Read the target's tags in an overhead colour sample (`bytes`, a frame
    /// set on the bus) when one is due, and outline them on its image.
    fn read(&mut self, viewer: &crate::RerunViewer, bytes: &[u8], now: std::time::Instant) -> Result<()> {
        if !self.gate.admit(now) {
            return Ok(());
        }
        let set = decode_view(bytes)?;
        let Some((camera, frame)) = set.frames.values().find_map(rgb_frame) else {
            return Ok(());
        };
        let detections = self.detector.detect_frame(&camera, &frame)?;
        viewer.log_scene_tags(&self.target, self.tool_module, u64::try_from(set.timestamp_ns)?, &detections)
    }
}

/// A JPEG colour frame decoded to RGB at its own size, with a camera model
/// from its `intrinsics` attribute (the detector's corners need none, its
/// pose candidates the focal lengths); None for any other frame.
#[cfg(all(feature = "rerun", feature = "fiducials"))]
fn rgb_frame(frame: &FrameRecord) -> Option<(crate::CameraCalibration, FrameRecord)> {
    let RecordedPayload::Encoded { format: PixelFormat::Jpeg, bytes } = &frame.payload else {
        return None;
    };
    let rgb = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).ok()?.to_rgb8();
    let (width, height) = rgb.dimensions();
    let optics: serde_json::Value = serde_json::from_str(frame.metadata.attributes.get("intrinsics")?).ok()?;
    let number = |key: &str| optics[key].as_f64().filter(|v| v.is_finite());
    let (opt_width, opt_height) = (number("width")?, number("height")?);
    let (fx, fy) = (number("fx")?, number("fy")?);
    if width == 0 || height == 0 || opt_width <= 0.0 || opt_height <= 0.0 || fx <= 0.0 || fy <= 0.0 {
        return None;
    }
    let profile = crate::StreamProfile { width, height, format: PixelFormat::Rgb8, ..frame.metadata.profile.clone() };
    let (scale_x, scale_y) = (f64::from(width) / opt_width, f64::from(height) / opt_height);
    let camera = crate::CameraCalibration {
        sensor_name: frame.metadata.sensor_name.clone(),
        profile: profile.clone(),
        intrinsics: crate::Intrinsics {
            width,
            height,
            fx: fx * scale_x,
            fy: fy * scale_y,
            cx: number("ppx")? * scale_x,
            cy: number("ppy")? * scale_y,
        },
        distortion: crate::DistortionModel { model: "none".into(), coefficients: Vec::new() },
        world_from_camera: crate::Pose { rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.], translation_m: [0.; 3] },
        depth_to_color: None,
        metadata: Default::default(),
    };
    let mut metadata = frame.metadata.clone();
    metadata.profile = profile;
    let payload = RecordedPayload::Video { format: PixelFormat::Rgb8, width, height, bytes: rgb.into_raw() };
    Some((camera, FrameRecord { metadata, payload }))
}

/// The cockpit's display rate per camera stream, Hz, each beneath the
/// overall `--max-fps`. At the defaults the cockpit streams ~0.4 MB/s
/// (the D555's RGB cloud ~0.1 of it), ~0.5 with the wrist cameras.
#[cfg(feature = "rerun")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CockpitRates {
    /// The D555's colour.
    pub overhead_color_hz: f64,
    /// The D555's depth, the Demo scene's cloud.
    pub overhead_depth_hz: f64,
    /// Each wrist camera's colour.
    pub wrist_hz: f64,
}

#[cfg(feature = "rerun")]
impl CockpitRates {
    pub const DEFAULT: Self = Self {
        overhead_color_hz: 5.0,
        overhead_depth_hz: 1.0,
        wrist_hz: 2.0,
    };
}

/// Target interval for a camera key, using the lower of its stream rate and
/// the display cap. `RateGate` allows for arrival jitter.
#[cfg(feature = "rerun")]
fn preview_interval(key: &str, rates: &CockpitRates, max_fps: f64) -> std::time::Duration {
    let hz = match key {
        OVERHEAD_COLOR_KEY => rates.overhead_color_hz,
        OVERHEAD_DEPTH_KEY => rates.overhead_depth_hz,
        _ if key.starts_with(WRIST_KEY_PREFIX) => rates.wrist_hz,
        _ => f64::INFINITY,
    };
    std::time::Duration::from_secs_f64(1.0 / hz.min(max_fps))
}

/// A per-key rate limit that tolerates jitter. Each take schedules the next
/// one an interval after the previous due time, and a sample up to a quarter
/// interval early still counts, so a 5 Hz owner read at 5 Hz is not halved
/// by a frame that lands a millisecond early, while the long-run rate never
/// exceeds the cap. After a pause the schedule restarts from now: no burst.
#[cfg(feature = "rerun")]
#[derive(Debug)]
struct RateGate {
    interval: std::time::Duration,
    next: Option<std::time::Instant>,
}

#[cfg(feature = "rerun")]
impl RateGate {
    fn new(interval: std::time::Duration) -> Self {
        Self {
            interval,
            next: None,
        }
    }

    fn admit(&mut self, now: std::time::Instant) -> bool {
        let slack = self.interval / 4;
        if self.next.is_some_and(|next| now + slack < next) {
            return false;
        }
        let scheduled = self.next.unwrap_or(now) + self.interval;
        self.next = Some(scheduled.max(now + self.interval - slack));
        true
    }
}

/// The latest-sample slots of one subscription, drained by key as each
/// key's gate admits it. A sample that is not yet due stays and is replaced
/// by a newer one, so what is logged is always the newest.
#[cfg(feature = "rerun")]
#[derive(Debug, Default)]
struct Feed {
    gates: std::collections::HashMap<String, RateGate>,
}

#[cfg(feature = "rerun")]
impl Feed {
    fn take_due<T>(
        &mut self,
        slots: &std::sync::Mutex<std::collections::BTreeMap<String, T>>,
        interval: impl Fn(&str) -> std::time::Duration,
        now: std::time::Instant,
    ) -> Vec<(String, T)> {
        let mut slots = slots.lock().unwrap_or_else(|error| error.into_inner());
        let due: Vec<String> = slots
            .keys()
            .filter(|key| {
                self.gates
                    .entry((*key).clone())
                    .or_insert_with(|| RateGate::new(interval(key.as_str())))
                    .admit(now)
            })
            .cloned()
            .collect();
        due.into_iter()
            .filter_map(|key| slots.remove(&key).map(|sample| (key, sample)))
            .collect()
    }
}

/// Due camera samples, logged one a tick: the D555 sends its colour and
/// depth at the same moment, and two rows sent back to back would hold the
/// hub's link for both. A sample waiting its turn is replaced by a newer one
/// of its key, so what is logged is still the newest.
#[cfg(feature = "rerun")]
#[derive(Debug)]
struct Paced<T> {
    queue: std::collections::VecDeque<(String, T)>,
}

#[cfg(feature = "rerun")]
impl<T> Default for Paced<T> {
    fn default() -> Self {
        Self {
            queue: Default::default(),
        }
    }
}

#[cfg(feature = "rerun")]
impl<T> Paced<T> {
    fn extend(&mut self, due: impl IntoIterator<Item = (String, T)>) {
        for (key, sample) in due {
            match self.queue.iter_mut().find(|(queued, _)| *queued == key) {
                Some(slot) => slot.1 = sample,
                None => self.queue.push_back((key, sample)),
            }
        }
    }

    fn next(&mut self) -> Option<(String, T)> {
        self.queue.pop_front()
    }
}

/// Samples the cockpit could not show: a decode error, a schema mismatch or
/// a failed log. Each is counted and skipped; stderr hears of them at most
/// every ten seconds, with the newest reason.
#[cfg(feature = "rerun")]
#[derive(Debug, Default)]
struct SkipLog {
    pending: u64,
    total: u64,
    last: Option<String>,
    reported: Option<std::time::Instant>,
}

#[cfg(feature = "rerun")]
impl SkipLog {
    const EVERY: std::time::Duration = std::time::Duration::from_secs(10);

    fn note(&mut self, key: &str, error: &anyhow::Error) {
        self.pending += 1;
        self.total += 1;
        self.last = Some(format!("{key}: {error:#}"));
    }

    /// The line to print now, if any: always when `force`, otherwise once
    /// per `EVERY` while something was skipped.
    fn report(&mut self, now: std::time::Instant, force: bool) -> Option<String> {
        let quiet = self
            .reported
            .is_some_and(|at| now.saturating_duration_since(at) < Self::EVERY);
        if self.pending == 0 || (quiet && !force) {
            return None;
        }
        let line = format!(
            "cockpit: skipped {} sample(s) ({} in all); last {}",
            self.pending,
            self.total,
            self.last.as_deref().unwrap_or("?")
        );
        self.pending = 0;
        self.reported = Some(now);
        Some(line)
    }
}

/// Decode one camera sample of bus `key` and log it as the cockpit shows it,
/// each image row within `VIEWER_ROW_BYTES`: colour as `fit_color` makes it,
/// the D555's depth as `fit_depth` does (cut beyond `max_range_m`, when
/// given; the viewer was told to log it RVL-compressed). Any other depth, a
/// wrist camera's, is left out: the bridge draws the wrist cloud.
#[cfg(feature = "rerun")]
fn log_frame_sample(
    viewer: &crate::RerunViewer,
    key: &str,
    bytes: &[u8],
    max_range_m: Option<f64>,
) -> Result<()> {
    let mut set = decode_view(bytes)?;
    let shows_depth = key == OVERHEAD_DEPTH_KEY;
    set.frames
        .retain(|_, frame| shows_depth || !matches!(frame.payload, RecordedPayload::Depth { .. }));
    for frame in set.frames.values_mut() {
        *frame = match frame.payload {
            RecordedPayload::Depth { .. } => fit_depth(frame, max_range_m),
            _ => fit_color(frame)?,
        };
    }
    if set.frames.is_empty() {
        return Ok(());
    }
    viewer.log_set(&set)
}

/// A colour image as the cockpit logs it: the owner's JPEG as it is when it
/// already fills `VIEWER_COLOR_MAX` (one side on it, the other within it)
/// and fits `VIEWER_ROW_BYTES`; otherwise decoded, averaged down (`shrink`)
/// or interpolated up to fill `VIEWER_COLOR_MAX`, and re-encoded at
/// `VIEWER_JPEG_QUALITY`, at lower qualities, then at half the size, until
/// it fits. Its profile takes the logged size, so the Pinhole scaled from it
/// matches. The viewer only ever receives JPEG colour (`decode_view`).
#[cfg(feature = "rerun")]
fn fit_color(frame: &FrameRecord) -> Result<FrameRecord> {
    let RecordedPayload::Encoded {
        format: PixelFormat::Jpeg,
        bytes,
    } = &frame.payload
    else {
        return Ok(frame.clone());
    };
    let (width, height) = (frame.metadata.profile.width, frame.metadata.profile.height);
    let (max_width, max_height) = VIEWER_COLOR_MAX;
    let scale = (f64::from(max_width) / f64::from(width)).min(f64::from(max_height) / f64::from(height));
    let mut size = [width, height].map(|v| ((f64::from(v) * scale).round() as u32).max(1));
    if size == [width, height] && bytes.len() <= VIEWER_ROW_BYTES {
        return Ok(frame.clone());
    }
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)?;
    loop {
        let small = if size[0] > width {
            image.resize_exact(size[0], size[1], image::imageops::FilterType::Triangle)
        } else {
            shrink(&image, size)
        };
        for quality in [VIEWER_JPEG_QUALITY, VIEWER_JPEG_QUALITY - 15, VIEWER_JPEG_QUALITY - 30] {
            let mut jpeg = Vec::new();
            small.write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut jpeg, quality,
            ))?;
            if jpeg.len() <= VIEWER_ROW_BYTES || size == [1, 1] {
                let mut fitted = frame.clone();
                fitted.payload = RecordedPayload::Encoded {
                    format: PixelFormat::Jpeg,
                    bytes: jpeg,
                };
                let purpose = "viewer_preview";
                let scale = f64::from(size[0]) / f64::from(width);
                crate::frame_ops::note_scaled(&mut fitted, width, height, size[0], size[1], scale, purpose);
                let attributes = &mut fitted.metadata.attributes;
                attributes.insert(format!("{purpose}_resize_filter"), "box".into());
                attributes.insert(format!("{purpose}_jpeg_quality"), quality.to_string());
                return Ok(fitted);
            }
        }
        size = size.map(|v| (v / 2).max(1));
    }
}

/// `image` averaged down to `size`: block means of k x k pixels when k
/// divides it evenly (the 1280x720 colour to 640x360 takes ~2 ms in a
/// release build, where `thumbnail_exact` takes ~9), else `thumbnail_exact`.
#[cfg(feature = "rerun")]
fn shrink(image: &image::DynamicImage, [width, height]: [u32; 2]) -> image::DynamicImage {
    let k = image.width() / width;
    let (channels, raw) = match image {
        image::DynamicImage::ImageRgb8(rgb) => (3, rgb.as_raw()),
        image::DynamicImage::ImageLuma8(luma) => (1, luma.as_raw()),
        _ => return image.thumbnail_exact(width, height),
    };
    if k < 2 || image.width() != k * width || image.height() != k * height {
        return image.thumbnail_exact(width, height);
    }
    let (k, stride) = (k as usize, image.width() as usize * channels);
    let area = (k * k) as u32;
    let mut out = Vec::with_capacity(width as usize * height as usize * channels);
    for y in 0..height as usize {
        for x in 0..width as usize {
            for channel in 0..channels {
                let mut sum = 0_u32;
                for row in y * k..(y + 1) * k {
                    let start = row * stride + x * k * channels + channel;
                    let block = &raw[start..=start + (k - 1) * channels];
                    sum += block.iter().step_by(channels).map(|&v| u32::from(v)).sum::<u32>();
                }
                out.push(((sum + area / 2) / area) as u8);
            }
        }
    }
    let shrunk = match channels {
        3 => image::RgbImage::from_raw(width, height, out).map(image::DynamicImage::ImageRgb8),
        _ => image::GrayImage::from_raw(width, height, out).map(image::DynamicImage::ImageLuma8),
    };
    shrunk.expect("a buffer of exactly width x height x channels")
}

/// A depth plane as the cockpit logs it: decimated to fit `VIEWER_DEPTH_MAX`
/// by the nearest valid range in each block (`decimate_depth_valid_min`),
/// cut beyond `max_range_m` when given, and decimated by twice the block
/// again until its RVL fits `VIEWER_ROW_BYTES`; only a plane of noise needs
/// that, the D555's table is ~17 KB at 320x180.
#[cfg(feature = "rerun")]
fn fit_depth(frame: &FrameRecord, max_range_m: Option<f64>) -> FrameRecord {
    let (mut max_width, mut max_height) = VIEWER_DEPTH_MAX;
    loop {
        let mut fitted =
            crate::frame_ops::decimate_depth_valid_min(frame, max_width, max_height, "viewer_preview")
                .unwrap_or_else(|| frame.clone());
        if let Some(max_m) = max_range_m {
            crate::frame_ops::clip_depth_beyond(&mut fitted, max_m, "viewer_preview");
        }
        let RecordedPayload::Depth {
            width,
            height,
            bytes,
        } = &fitted.payload
        else {
            return fitted;
        };
        let smallest = max_width == 1 && max_height == 1;
        if smallest || crate::frame_ops::rvl_depth(*width, *height, bytes).len() <= VIEWER_ROW_BYTES {
            return fitted;
        }
        (max_width, max_height) = ((max_width / 2).max(1), (max_height / 2).max(1));
    }
}

/// Decode one wrist frame's markers (`WRIST_MARKERS_SCHEMA`) for the viewer.
#[cfg(feature = "rerun")]
fn decode_markers(bytes: &[u8]) -> Result<WristMarkers> {
    let value = tatbot_bus::transport::decode::<WristMarkers>(bytes, WRIST_MARKERS_SCHEMA)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(value.payload)
}

/// Decode one pose envelope of `schema` and hand it to `log`.
#[cfg(feature = "rerun")]
fn log_pose_sample(
    viewer: &crate::RerunViewer,
    bytes: &[u8],
    schemas: &[&str],
    log: fn(&crate::RerunViewer, u64, &serde_json::Value) -> Result<()>,
) -> Result<()> {
    let value = tatbot_bus::transport::decode_any::<serde_json::Value>(bytes, schemas)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    log(viewer, value.stamp.wall_ns, &value.payload)
}

#[cfg(feature = "rerun")]
type Slots = std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, zenoh::sample::Sample>>>;

#[cfg(feature = "rerun")]
fn open_cockpit_viewer(
    out: &ViewBusOutput<'_>,
    scene: &ViewBusScene<'_>,
    calibration_fingerprint: &mut Option<String>,
) -> Result<crate::RerunViewer> {
    let mut viewer =
        crate::RerunViewer::connect_or_save(out.connect, out.output, Some(out.recording_id))?;
    viewer.set_compressed_depth(true);
    viewer.log_session_metadata("camera_bus", Some(out.recording_id), scene.urdf, None)?;
    viewer.log_scene(None, scene.urdf)?;
    ensure!(
        scene.calibration.is_none() || scene.robot_world.is_some(),
        "camera calibration preview requires robot-world registration"
    );
    if out.camera_world {
        viewer.place_tracking_in_camera_world();
    } else if let (Some(calibration), Some(robot_world)) = (scene.calibration, scene.robot_world) {
        refresh_calibration(
            &viewer,
            scene.urdf,
            calibration,
            robot_world,
            calibration_fingerprint,
        )?;
    } else if let Some(path) = scene.robot_world {
        viewer.bind_tracking_registration(path)?;
    }
    viewer.log_status("camera bus subscriber; no camera clients")?;
    viewer.clear(&RETIRED_ROWS, host_wall_ns().map_or(0, i128::from))?;
    let (width, height) = VIEWER_COLOR_MAX;
    for (_, sensor) in crate::rerun_viewer::DEMO_WRISTS {
        viewer.await_image(
            sensor,
            WRIST_PLACEHOLDER,
            [width, height],
            host_wall_ns().map_or(0, i128::from),
        )?;
    }
    Ok(viewer)
}

#[cfg(feature = "rerun")]
fn log_due_poses(
    viewer: &crate::RerunViewer,
    due: Vec<(String, zenoh::sample::Sample)>,
    topic_prefix: &str,
    schemas: &[&str],
    log: fn(&crate::RerunViewer, u64, &serde_json::Value) -> Result<()>,
    skipped: &mut SkipLog,
) {
    for (name, sample) in due {
        let bytes = sample.payload().to_bytes();
        if let Err(error) = log_pose_sample(viewer, &bytes, schemas, log) {
            skipped.note(&format!("{topic_prefix}/{name}"), &error);
        }
    }
}

#[cfg(feature = "rerun")]
pub fn view_bus(
    connect: &[String],
    out: ViewBusOutput<'_>,
    scene: ViewBusScene<'_>,
    stop: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    use zenoh::Wait;
    ensure!(
        out.max_fps.is_finite() && out.max_fps > 0.0 && out.max_fps <= 5.0,
        "subscriber viewer cap must be in (0,5] Hz"
    );
    ensure!(
        out.overhead_depth_max_m.is_finite() && out.overhead_depth_max_m >= 0.0,
        "the overhead depth range must be a distance in metres, or 0 for all of it"
    );
    let overhead_clip = (out.overhead_depth_max_m > 0.0).then_some(out.overhead_depth_max_m);
    #[cfg(feature = "fiducials")]
    let mut scene_tags = match out.fiducials {
        Some(path) => scene_targets(path)?.iter().map(|target| SceneTags::new(path, target)).collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    #[cfg(not(feature = "fiducials"))]
    ensure!(out.fiducials.is_none(), "--fiducials needs a build with the fiducials feature");
    let rates = out.rates;
    ensure!(
        [rates.overhead_color_hz, rates.overhead_depth_hz, rates.wrist_hz]
            .iter()
            .all(|hz| hz.is_finite() && *hz > 0.0),
        "every cockpit stream rate must be a positive rate in Hz"
    );
    ensure!(
        !out.camera_world || (scene.robot_world.is_none() && scene.calibration.is_none()),
        "camera-world overlays take no robot-world registration or calibration"
    );
    let bus = tatbot_bus::transport::Bus::open(connect).map_err(|e| anyhow::anyhow!("{e}"))?;
    let latest: Slots = Default::default();
    let incoming = latest.clone();
    let _frames = bus
        .session
        .declare_subscriber("tatbot/vision/*/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if (key.starts_with("tatbot/vision/d405/realsense")
                || key.starts_with("tatbot/vision/overhead-depth/overhead_depth"))
                && let Ok(mut slot) = incoming.try_lock()
                && (slot.contains_key(key) || slot.len() < 16)
            {
                slot.insert(key.to_owned(), sample);
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // End-effector tracking, the latest sample per arm topic (the xArm alone).
    let tracking: Slots = Default::default();
    let input = tracking.clone();
    let _poses = bus
        .session
        .declare_subscriber("tatbot/tracking/ee/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if let Some(arm) = ee_tracking_arm(key)
                && let Ok(mut slot) = input.try_lock()
            {
                slot.insert(arm.to_owned(), sample);
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // Every rigid target published on tatbot/tracking/target/*, the latest sample per target.
    let targets: Slots = Default::default();
    let prints = targets.clone();
    let beyond = std::sync::Mutex::new(std::collections::BTreeSet::<String>::new());
    let _targets = bus
        .session
        .declare_subscriber("tatbot/tracking/target/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if let Some(pattern) = target_pattern(key)
                && let Ok(mut slot) = prints.try_lock()
            {
                if print_slot_free(slot.len(), slot.contains_key(pattern)) {
                    slot.insert(pattern.to_owned(), sample);
                } else if beyond.lock().unwrap().insert(pattern.to_owned()) {
                    eprintln!(
                        "viewer: print {pattern} is beyond the {VIEWER_PRINTS} outlined prints and is not followed"
                    );
                }
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // The body observer's skeleton, the latest sample per observed body.
    let bodies: Slots = Default::default();
    let seen_bodies = bodies.clone();
    let _bodies = bus
        .session
        .declare_subscriber("tatbot/tracking/body/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if let Some(body) = body_name(key)
                && let Ok(mut slot) = seen_bodies.try_lock()
            {
                slot.insert(body.to_owned(), sample);
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // The head-pose observer's anatomical frame and landmarks, latest per observed view.
    let heads: Slots = Default::default();
    let seen_heads = heads.clone();
    let _heads = bus
        .session
        .declare_subscriber("tatbot/tracking/head/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if let Some(head) = head_name(key)
                && let Ok(mut slot) = seen_heads.try_lock()
            {
                slot.insert(head.to_owned(), sample);
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // The constellation tracker's fiducial sticker corners, latest per observed view.
    let constellations: Slots = Default::default();
    let seen_constellations = constellations.clone();
    let _constellations = bus
        .session
        .declare_subscriber("tatbot/tracking/constellation/*")
        .callback(move |sample| {
            let key = sample.key_expr().as_str();
            if let Some(view) = constellation_name(key)
                && let Ok(mut slot) = seen_constellations.try_lock()
            {
                slot.insert(view.to_owned(), sample);
            }
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // Keep the newest wrist marker messages in arrival order between ticks.
    let marks = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
    let read = marks.clone();
    let _marks = bus
        .session
        .declare_subscriber(WRIST_MARKERS_KEYS)
        .callback(move |sample: zenoh::sample::Sample| {
            // held only while the loop drains it: a reading is not dropped for that
            let mut queue = read.lock().unwrap_or_else(|error| error.into_inner());
            if queue.len() == WRIST_MARKERS_QUEUE {
                queue.pop_front();
            }
            queue.push_back(sample);
        })
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut calibration_fingerprint = None;
    let viewer = open_cockpit_viewer(&out, &scene, &mut calibration_fingerprint)?;
    let started = std::time::Instant::now();
    let cap = out.max_fps;
    let (mut frames, mut poses, mut prints) = (Feed::default(), Feed::default(), Feed::default());
    let mut skeletons = Feed::default();
    let mut head_poses = Feed::default();
    let mut constellation_poses = Feed::default();
    let mut paced = Paced::default();
    let mut skipped = SkipLog::default();
    let mut ages_logged = started;
    let mut scene_checked = started;
    let hub_lost = loop {
        let now = std::time::Instant::now();
        paced.extend(frames.take_due(&latest, |key| preview_interval(key, &rates, cap), now));
        if let Some((key, sample)) = paced.next() {
            let clip = overhead_clip.filter(|_| key == OVERHEAD_DEPTH_KEY);
            let bytes = sample.payload().to_bytes();
            if let Err(error) = log_frame_sample(&viewer, &key, &bytes, clip) {
                skipped.note(&key, &error);
            }
            #[cfg(feature = "fiducials")]
            for tags in scene_tags.iter_mut().filter(|_| key == OVERHEAD_COLOR_KEY) {
                if let Err(error) = tags.read(&viewer, &bytes, now) {
                    skipped.note(&format!("{}'s tags", tags.target), &error);
                }
            }
        }
        let interval = |_: &str| std::time::Duration::from_secs_f64(1.0 / cap);
        log_due_poses(
            &viewer,
            poses.take_due(&tracking, interval, now),
            "tatbot/tracking/ee",
            &["tatbot.tracking-pose/1"],
            crate::RerunViewer::log_tracking,
            &mut skipped,
        );
        log_due_poses(
            &viewer,
            prints.take_due(&targets, interval, now),
            "tatbot/tracking/target",
            &["tatbot.target-pose/1"],
            crate::RerunViewer::log_target,
            &mut skipped,
        );
        log_due_poses(
            &viewer,
            skeletons.take_due(&bodies, interval, now),
            "tatbot/tracking/body",
            &["tatbot.body-pose/1", "tatbot.body-pose/2"],
            crate::RerunViewer::log_body,
            &mut skipped,
        );
        log_due_poses(
            &viewer,
            head_poses.take_due(&heads, interval, now),
            "tatbot/tracking/head",
            &["tatbot.head-pose/1"],
            crate::RerunViewer::log_head,
            &mut skipped,
        );
        log_due_poses(
            &viewer,
            constellation_poses.take_due(&constellations, interval, now),
            "tatbot/tracking/constellation",
            &["tatbot.overhead-corners/1"],
            crate::RerunViewer::log_constellation,
            &mut skipped,
        );
        let read: Vec<_> = marks
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .drain(..)
            .collect();
        for sample in read {
            let logged = decode_markers(&sample.payload().to_bytes())
                .and_then(|markers| viewer.log_markers(&markers));
            if let Err(error) = logged {
                skipped.note(sample.key_expr().as_str(), &error);
            }
        }
        if now.duration_since(ages_logged) >= std::time::Duration::from_secs(1) {
            if let Err(error) = viewer.log_ages(host_wall_ns().map_or(0, i128::from)) {
                skipped.note("age labels", &error);
            }
            ages_logged = now;
        }
        if now.duration_since(scene_checked) >= std::time::Duration::from_secs(2) {
            if let (Some(calibration), Some(robot_world)) =
                (scene.calibration, scene.robot_world)
                && let Err(error) = refresh_calibration(
                    &viewer,
                    scene.urdf,
                    calibration,
                    robot_world,
                    &mut calibration_fingerprint,
                )
            {
                skipped.note("calibration", &error);
            }
            scene_checked = now;
        }
        if let Some(line) = skipped.report(now, false) {
            eprintln!("{line}");
        }
        // A hub restart drops the stream for good (no redial in Rerun 0.36):
        // exit, so systemd's restart sends every static row to the new hub.
        if viewer.hub_lost() {
            break true;
        }
        let expired =
            out.duration_seconds > 0 && started.elapsed().as_secs() >= out.duration_seconds;
        if expired || stop.load(std::sync::atomic::Ordering::Acquire) {
            break false;
        }
        std::thread::sleep(VIEWER_TICK);
    };
    if let Some(line) = skipped.report(std::time::Instant::now(), true) {
        eprintln!("{line}");
    }
    // A hub that went away cannot be flushed to; the file sink still closes
    // when the stream drops. A failed last flush is not the caller's failure,
    // a hub that dropped the stream is: the exit lets `Restart=` redial.
    if let Err(error) = viewer.finish() {
        eprintln!("cockpit: final flush incomplete: {error:#}");
    }
    ensure!(!hub_lost, "cockpit: the viewer hub dropped the stream; a restart reconnects");
    Ok(())
}

/// The arm an end-effector tracking key names: `tatbot/tracking/ee/<arm>`,
/// the xArm's alone.
#[cfg(feature = "rerun")]
fn ee_tracking_arm(key: &str) -> Option<&str> {
    let arm = key.strip_prefix("tatbot/tracking/ee/")?;
    (arm == "xarm").then_some(arm)
}

/// The body a body key names: `tatbot/tracking/body/<view>`, one topic per
/// observing view. Only the overhead's is followed.
#[cfg(feature = "rerun")]
fn body_name(key: &str) -> Option<&str> {
    let body = key.strip_prefix("tatbot/tracking/body/")?;
    (body == "overhead").then_some(body)
}

/// The head a head-pose key names: `tatbot/tracking/head/<view>`, one topic per
/// observing view. Only the overhead's is followed.
#[cfg(feature = "rerun")]
fn head_name(key: &str) -> Option<&str> {
    let head = key.strip_prefix("tatbot/tracking/head/")?;
    (head == "overhead").then_some(head)
}

/// The view a constellation key names: `tatbot/tracking/constellation/<view>`,
/// one topic per observing view. Only the overhead's is followed.
#[cfg(feature = "rerun")]
fn constellation_name(key: &str) -> Option<&str> {
    let view = key.strip_prefix("tatbot/tracking/constellation/")?;
    (view == "overhead").then_some(view)
}

/// The viewer outlines at most this many prints at once.
#[cfg(feature = "rerun")]
const VIEWER_PRINTS: usize = 16;

/// Whether a print target takes a slot: an outlined print always, a new one
/// while a slot is free. A print beyond the bound is named once on stderr,
/// never dropped in silence.
#[cfg(feature = "rerun")]
fn print_slot_free(followed: usize, outlined: bool) -> bool {
    outlined || followed < VIEWER_PRINTS
}

/// The target a key names: `tatbot/tracking/target/<target_id>`, one
/// topic per visible rigid target (a tag target keeps its own short id on
/// the same prefix).
#[cfg(feature = "rerun")]
fn target_pattern(key: &str) -> Option<&str> {
    let pattern = key.strip_prefix("tatbot/tracking/target/")?;
    (!pattern.is_empty()
        && pattern.len() <= 72
        && pattern
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'))
    .then_some(pattern)
}

/// Scan requests require a recent, explicitly aligned depth/color pair.
fn validate_capture(set: &SynchronizedFrameSet) -> Result<()> {
    let now = i128::from(host_wall_ns()?);
    ensure!(
        crate::capture_is_current((now - set.timestamp_ns) as f64 / 1e6, 250.0),
        "RGBD capture is stale or from the future"
    );
    validate_capture_geometry(set)
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureWindow {
    pub after_ns: i128,
    pub before_ns: i128,
}

impl CaptureWindow {
    fn parse(bytes: &[u8], overhead: bool) -> Result<Self> {
        if overhead {
            ensure!(bytes.len() <= 1024, "overhead capture query exceeds budget");
            // Overhead queries report malformed JSON before window-field errors.
            let _: serde_json::Value = serde_json::from_slice(bytes)?;
        } else {
            ensure!(bytes.len() <= 1024, "capture window exceeds budget");
        }
        Ok(serde_json::from_slice(bytes)?)
    }
}

fn select_capture(
    history: &std::collections::VecDeque<std::sync::Arc<SynchronizedFrameSet>>,
    window: Option<&CaptureWindow>,
) -> Result<std::sync::Arc<SynchronizedFrameSet>> {
    let Some(window) = window else {
        let set = history
            .back()
            .ok_or_else(|| anyhow::anyhow!("no RGBD capture available"))?
            .clone();
        validate_capture(&set)?;
        return Ok(set);
    };
    let now = i128::from(host_wall_ns()?);
    ensure!(
        window.after_ns > 0
            && window.after_ns <= window.before_ns
            && window.before_ns <= now
            && now - window.after_ns <= 3_000_000_000,
        "invalid or expired capture window"
    );
    let middle = window.after_ns + (window.before_ns - window.after_ns) / 2;
    let set = history
        .iter()
        .filter(|set| {
            set.frames.values().all(|frame| {
                frame
                    .metadata
                    .timestamps
                    .normalized_unix_ns
                    .is_some_and(|stamp| (window.after_ns..=window.before_ns).contains(&stamp))
            })
        })
        .min_by_key(|set| set.timestamp_ns.abs_diff(middle))
        .ok_or_else(|| anyhow::anyhow!("no complete RGBD pair in requested exposure window"))?
        .clone();
    validate_capture_geometry(&set)?;
    Ok(set)
}

/// Check a borrowed raw RGB-D pair from the camera owner or its local socket.
pub fn validate_capture_pair(depth: &FrameRecord, color: &FrameRecord) -> Result<()> {
    ensure!(
        matches!(depth.payload, RecordedPayload::Depth { .. })
            && matches!(color.payload, RecordedPayload::Video { .. })
            && depth.metadata.sensor_name != color.metadata.sensor_name
            && depth.metadata.attributes.get("aligned_to") == Some(&color.metadata.sensor_name),
        "depth is not aligned to a retained color frame"
    );
    validate_raw_plane(depth)?;
    validate_raw_plane(color)?;
    let d = &depth.metadata.profile;
    let c = &color.metadata.profile;
    ensure!(
        (d.width, d.height) == (c.width, c.height),
        "aligned dimensions differ"
    );
    let attribute = |name| depth.metadata.attributes.get(name) == color.metadata.attributes.get(name);
    ensure!(
        depth.metadata.sequence == color.metadata.sequence
            && attribute("device_serial")
            && attribute("capture_epoch"),
        "aligned RGBD identity differs"
    );
    ensure!(
        crate::frame_ops::depth_units_m(&depth.metadata.attributes).is_some(),
        "metric depth units missing"
    );
    Ok(())
}

pub fn validate_capture_geometry(set: &SynchronizedFrameSet) -> Result<()> {
    let mut depths = 0;
    for frame in set.frames.values() {
        if matches!(frame.payload, RecordedPayload::Depth { .. }) {
            let color = frame
                .metadata
                .attributes
                .get("aligned_to")
                .and_then(|name| set.frames.get(name))
                .ok_or_else(|| anyhow::anyhow!("depth is not aligned to a retained color frame"))?;
            validate_capture_pair(frame, color)?;
            depths += 1;
        }
    }
    ensure!(depths > 0, "capture contains no depth");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameMetadata;

    fn fixture() -> (Producer, SynchronizedFrameSet) {
        let metadata = FrameMetadata {
            sensor_name: "color".into(),
            sensor_kind: crate::SensorKind::RealSense,
            sequence: 1,
            profile: crate::StreamProfile {
                stream: "color".into(),
                width: 2,
                height: 2,
                fps_num: 20,
                fps_den: 1,
                format: PixelFormat::Bgr8,
            },
            timestamps: crate::FrameTimestamps {
                source_ns: Some(1),
                source_domain: crate::TimestampDomain::CameraNtp,
                rtp_timestamp: None,
                pipeline_pts_ns: None,
                pipeline_dts_ns: None,
                host_monotonic_ns: 2,
                host_unix_ns: 3,
                normalized_unix_ns: Some(3),
            },
            dropped_before: 0,
            calibration_id: Some("test-calibration".into()),
            flags: Vec::new(),
            attributes: Default::default(),
        };
        let color = FrameRecord {
            metadata: metadata.clone(),
            payload: RecordedPayload::Video {
                format: PixelFormat::Bgr8,
                width: 2,
                height: 2,
                bytes: [20, 30, 40].repeat(4),
            },
        };
        let mut depth = metadata;
        depth.sensor_name = "depth".into();
        depth.profile.stream = "depth".into();
        depth.profile.format = PixelFormat::Z16;
        let depth = FrameRecord {
            metadata: depth,
            payload: RecordedPayload::Depth {
                width: 2,
                height: 2,
                bytes: vec![0, 1, 2, 3, 4, 5, 6, 7],
            },
        };
        (
            Producer {
                node: "mock".into(),
                pid: 1,
                sha: "test".into(),
                run_id: "test".into(),
            },
            SynchronizedFrameSet {
                sequence: 1,
                timestamp_basis: "normalized".into(),
                timestamp_ns: 3,
                maximum_skew_ns: 0,
                frames: std::collections::BTreeMap::from([
                    ("color".into(), color),
                    ("depth".into(), depth),
                ]),
            },
        )
    }

    #[test]
    fn overhead_queries_reply_from_retained_history() {
        use zenoh::Wait;

        let (producer, mut set) = fixture();
        let publisher = FramePublisher::open(&[], producer.clone(), "overhead-depth").unwrap();
        let topic = capture_topic("overhead-depth", &producer.node);
        let query = |payload: Option<Vec<u8>>| {
            let get = publisher.health.session.get(topic.as_str());
            let get = match payload {
                Some(bytes) => get.payload(bytes),
                None => get,
            };
            get.wait()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
                .unwrap()
        };
        let depth = set.frames.get_mut("depth").unwrap();
        depth.metadata.attributes.extend([
            ("aligned_to".into(), "color".into()),
            ("depth_units_m".into(), "0.001".into()),
        ]);
        let mut submit = |stamp| {
            set.sequence += 1;
            set.timestamp_ns = stamp;
            for frame in set.frames.values_mut() {
                frame.metadata.timestamps.normalized_unix_ns = Some(stamp);
            }
            publisher
                .submit_shared(std::sync::Arc::new(set.clone()))
                .unwrap();
            encode(&set, &producer).unwrap()
        };
        let older = i128::from(host_wall_ns().unwrap()) - 1_000_000_000;
        let first = submit(older);
        let latest = submit(i128::from(host_wall_ns().unwrap()));
        let reply = query(None);
        assert_eq!(
            reply.result().unwrap().payload().to_bytes().as_ref(),
            latest.as_slice()
        );

        let error = query(Some(vec![b' '; 1025]));
        assert_eq!(
            error.result().unwrap_err().payload().to_bytes().as_ref(),
            b"overhead capture query exceeds budget"
        );
        let malformed = br#"{"extra":}"#;
        let syntax_error = serde_json::from_slice::<serde_json::Value>(malformed).unwrap_err();
        let reply = query(Some(malformed.to_vec()));
        assert_eq!(
            reply.result().unwrap_err().payload().to_bytes().as_ref(),
            syntax_error.to_string().as_bytes()
        );
        let window = CaptureWindow {
            after_ns: older,
            before_ns: older,
        };
        let reply = query(Some(serde_json::to_vec(&window).unwrap()));
        assert_eq!(
            reply.result().unwrap().payload().to_bytes().as_ref(),
            first.as_slice()
        );
    }

    /// The wrist cameras' whole way out, with a fake camera in front: what the
    /// arm's software reads on the socket (a saved format) and what the viewer
    /// and the kiosk read on the bus. One camera sees three stickers, the other
    /// none, and then goes silent.
    #[cfg(feature = "fiducials")]
    #[test]
    fn each_wrist_camera_sends_its_own_sets_with_their_tags() {
        use std::io::Read;
        use zenoh::Wait;

        let picture = image::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/tests/fixtures/fiducials/mixed.png"),
        )
        .unwrap()
        .to_luma8();
        let (width, height) = picture.dimensions();
        let yuyv = |luma: &[u8]| luma.iter().flat_map(|y| [*y, 128]).collect::<Vec<u8>>();
        let depth: Vec<u8> = (0..width * height).flat_map(|i| (i as u16).to_le_bytes()).collect();
        let mut finder = crate::tags::TagFinder::new().unwrap();
        let mut exposure = |camera: &str, luma: &[u8], number: u64| {
            let stamp = 1_800_000_000_123_456_789 + i128::from(number) * 200_000_000;
            let frames = ["color", "depth"].map(|stream| {
                let (_, set) = fixture();
                let mut frame = set.frames[stream].clone();
                let color = stream == "color";
                frame.metadata.sensor_name = format!("{camera}_{stream}");
                frame.metadata.sequence = number;
                frame.metadata.profile.format = if color { PixelFormat::Yuyv } else { PixelFormat::Z16 };
                (frame.metadata.profile.width, frame.metadata.profile.height) = (width, height);
                frame.metadata.timestamps.normalized_unix_ns = Some(stamp);
                frame.payload = if color {
                    RecordedPayload::Video { format: PixelFormat::Yuyv, width, height, bytes: yuyv(luma) }
                } else {
                    RecordedPayload::Depth { width, height, bytes: depth.clone() }
                };
                frame
            });
            let mut set = SynchronizedFrameSet::of_exposure(frames.into()).unwrap();
            finder.search(&mut set).unwrap();
            std::sync::Arc::new(set)
        };
        let grey = vec![128; (width * height) as usize];

        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("wrist.sock");
        let mut sink = crate::UnixFramePublisher::bind(&path).unwrap().into_sink().unwrap();
        let mut reader = std::os::unix::net::UnixStream::connect(&path).unwrap();
        reader.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        // The owner takes readers in just before it sends.
        std::thread::sleep(std::time::Duration::from_millis(50));

        let (producer, _) = fixture();
        let bus = FramePublisher::open(&[], producer, WRIST_GROUP).unwrap();
        let listen = |key: &str| bus.health.session.declare_subscriber(key).wait().unwrap();
        let sets = listen("tatbot/vision/d405/*");
        let markers = listen("tatbot/vision/d405/*/markers");

        // Both cameras deliver in the same instant, then only the first.
        let sent = [
            exposure("realsense1", &picture, 0),
            exposure("realsense2", &grey, 0),
            exposure("realsense1", &picture, 1),
        ];
        for set in &sent[..2] {
            sink.submit(set.clone()).unwrap();
            bus.submit_shared(set.clone()).unwrap();
        }
        let mut read = |set: &SynchronizedFrameSet, camera: &str| {
            let mut length = [0; 4];
            reader.read_exact(&mut length).unwrap();
            let mut header = vec![0; u32::from_be_bytes(length) as usize];
            reader.read_exact(&mut header).unwrap();
            let header: serde_json::Value = serde_json::from_slice(&header).unwrap();
            assert_eq!(
                (&header["magic"], &header["version"], &header["sequence"], &header["maximum_skew_ns"]),
                (&"tatbot-vision-frame-set".into(), &1.into(), &set.sequence.into(), &0.into())
            );
            assert_eq!(header["frames"].as_array().unwrap().len(), 2);
            let size = u64::from(width * height * 2);
            for (frame, name, payload) in [
                (0, "color", serde_json::json!({"Video": {"format": "yuyv", "width": width, "height": height, "bytes": size}})),
                (1, "depth", serde_json::json!({"Depth": {"width": width, "height": height, "bytes": size}})),
            ] {
                assert_eq!(header["frames"][frame]["metadata"]["sensor_name"], format!("{camera}_{name}"));
                assert_eq!(header["frames"][frame]["payload"], payload);
            }
            for frame in set.frames.values() {
                let mut bytes = vec![0; size as usize];
                reader.read_exact(&mut bytes).unwrap();
                let (RecordedPayload::Video { bytes: raw, .. } | RecordedPayload::Depth { bytes: raw, .. }) = &frame.payload else {
                    panic!("neither colour nor depth");
                };
                assert!(bytes == *raw, "{camera} pixels changed on the way");
            }
            header["frames"][0]["metadata"]["attributes"]["tags"].as_str().unwrap().to_owned()
        };
        let text = read(&sent[0], "realsense1");
        assert!(text.starts_with(r#"[{"id":3,"hamming":0,"margin":"#), "{text}");
        let tags: Vec<crate::tags::Tag> = serde_json::from_str(&text).unwrap();
        assert_eq!(tags.iter().map(|tag| tag.id).collect::<Vec<_>>(), [3, 5, 11]);
        for tag in &tags {
            let [tl, tr, br, bl] = tag.px;
            assert!(tl[0] < tr[0] && tl[1] < bl[1] && br[0] > bl[0] && br[1] > tr[1], "{tag:?}");
        }
        assert_eq!(read(&sent[1], "realsense2"), "[]", "looked, found none");
        sink.submit(sent[2].clone()).unwrap();
        assert_eq!(read(&sent[2], "realsense1"), text, "one silent camera holds nothing up");

        let wait = std::time::Duration::from_secs(5);
        for (set, camera) in sent.iter().zip(["realsense1", "realsense2"]) {
            let message = sets.recv_timeout(wait).unwrap().expect("a set");
            assert_eq!(message.key_expr().as_str(), format!("tatbot/vision/d405/{camera}"));
            let (_, shown) = decode(&message.payload().to_bytes()).unwrap();
            assert_eq!(shown.timestamp_ns, set.timestamp_ns);
            assert_eq!(shown.frames[&format!("{camera}_depth")].payload, set.frames[&format!("{camera}_depth")].payload);
        }
        let message = markers.recv_timeout(wait).unwrap().expect("markers");
        assert_eq!(message.key_expr().as_str(), "tatbot/vision/d405/realsense1/markers");
        let message: serde_json::Value = serde_json::from_slice(&message.payload().to_bytes()).unwrap();
        assert_eq!(message["schema"], WRIST_MARKERS_SCHEMA);
        let shown: WristMarkers = serde_json::from_value(message["payload"].clone()).unwrap();
        assert_eq!((shown.sensor.as_str(), shown.size), ("realsense1_color", [width, height]));
        assert_eq!(i128::from(shown.frame_ns), sent[0].timestamp_ns);
        assert!(shown.accepted && shown.markers.iter().all(|marker| marker.fit));
        assert_eq!(shown.markers.iter().map(|marker| marker.id).collect::<Vec<_>>(), [3, 5, 11]);
        assert!(markers.try_recv().unwrap().is_none(), "a camera that sees no sticker sends no markers");
    }
}
