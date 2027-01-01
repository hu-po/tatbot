//! Intel RealSense capture backend.

use std::{collections::BTreeMap, ffi::CString, time::Duration};

use anyhow::{Context as _, Result, anyhow};
use realsense_rust::{
    base::Rs2Roi,
    config::Config as RsConfig,
    context::Context as RsContext,
    frame::{ColorFrame, CompositeFrame, DepthFrame, ImageFrame},
    kind::{
        Rs2CameraInfo, Rs2Format, Rs2FrameMetadata, Rs2Option, Rs2OptionRange, Rs2StreamKind,
        Rs2TimestampDomain,
    },
    pipeline::{ActivePipeline, InactivePipeline},
    prelude::FrameEx,
    processing_blocks::align::Align,
    sensor::Sensor,
};

use crate::{
    FrameMetadata, FrameRecord, FrameTimestamps, PixelFormat, RecordedPayload, SensorKind,
    StreamProfile,
    config::{RealSenseConfig, RealSenseTransport, SensorControls, realsense_fps},
    health::{HealthSnapshot, SensorHealth},
    sync::{ClockOffsetEstimator, SteadyStamp},
    time::{MonotonicClock, TimestampDomain},
};

#[derive(Debug)]
pub struct RealsenseCapture {
    _lease: crate::ownership::CameraLease,
    align: Align,
    alignment_calibration: Option<serde_json::Value>,
    context: Option<RsContext>,
    pipeline: Option<ActivePipeline>,
    config: RealSenseConfig,
    clock: MonotonicClock,
    clock_offset: ClockOffsetEstimator,
    steady: SteadyStamp,
    health: SensorHealth,
    /// Recording sequence is process-local and strictly increasing. Device
    /// frame numbers can repeat after DDS alignment and remain in attributes.
    record_sequence: u64,
    capture_epoch: String,
    /// Per sensor, what was asked of it and what it took.
    sensor_options: Vec<serde_json::Value>,
    effective_options: String,
    firmware: String,
    /// The USB the camera linked at, as librealsense names it ("3.2", "2.1").
    /// None on the network.
    usb_type: Option<String>,
    /// Metres per raw Z16 unit: taken from `config.depth_units_m` when set,
    /// else read once from the depth sensor's `DepthUnits` option or the first
    /// depth frame. The D405 reports 0.0001 (0.1 mm), unlike the 0.001 of most
    /// D4xx; every consumer of the recorded depth needs this to be metric, so
    /// it rides in the frame attributes as `depth_units_m`.
    depth_units_m: Option<f32>,
    /// DDS can repeat a complete frameset with the same device timestamp.
    /// Suppress it before evidence, synchronization, and bus publication.
    last_color_timestamp_ns: Option<i128>,
    last_depth_timestamp_ns: Option<i128>,
}

impl RealsenseCapture {
    pub fn new(config: RealSenseConfig) -> Result<Self> {
        let color_fps = realsense_fps(&config.color).map_err(anyhow::Error::msg)?;
        let depth_fps = realsense_fps(&config.depth).map_err(anyhow::Error::msg)?;
        let lease = crate::ownership::CameraLease::camera(&format!("realsense:{}", config.serial))?;
        let align =
            Align::new(Rs2StreamKind::Color, 1).context("creating depth-to-color alignment")?;
        let context = open_context(&config)?;
        let inactive =
            InactivePipeline::try_from(&context).context("creating librealsense pipeline")?;
        let serial =
            CString::new(config.serial.clone()).context("RealSense serial contains NUL")?;
        let mut stream_config = RsConfig::new();
        stream_config
            .enable_device_from_serial(serial.as_c_str())
            .context("selecting RealSense device by serial")?;
        stream_config
            .enable_stream(
                Rs2StreamKind::Color,
                None,
                config.color.width as usize,
                config.color.height as usize,
                to_rs_format(config.color.format)?,
                color_fps,
            )
            .context("enabling RealSense color stream")?;
        stream_config
            .enable_stream(
                Rs2StreamKind::Depth,
                None,
                config.depth.width as usize,
                config.depth.height as usize,
                to_rs_format(config.depth.format)?,
                depth_fps,
            )
            .context("enabling RealSense depth stream")?;
        // Auto-exposure and auto-gain limits take effect on the next streaming session
        // in librealsense firmware and become read-only once the raw sensor is open,
        // so apply them once before start and only read them back after start.
        let mut prestart_outcomes = BTreeMap::new();
        let mut prestart_resolve_failed = false;
        let needs_prestart = config.depth_controls.auto_gain_limit.is_some()
            || config.depth_controls.auto_exposure_limit_us.is_some()
            || config.color_controls.auto_gain_limit.is_some()
            || config.color_controls.auto_exposure_limit_us.is_some();
        if needs_prestart {
            if let Some(resolved) = inactive.resolve(&stream_config) {
                for mut sensor in resolved.device().sensors() {
                    let streams = sensor.stream_profiles();
                    let is_depth = streams.iter().any(|p| p.kind() == Rs2StreamKind::Depth);
                    let is_color = streams.iter().any(|p| p.kind() == Rs2StreamKind::Color);
                    if !is_depth && !is_color {
                        continue;
                    }
                    let controls = if is_depth {
                        &config.depth_controls
                    } else {
                        &config.color_controls
                    };
                    let mut target = RealSenseSensor {
                        sensor: &mut sensor,
                        is_depth,
                        is_color,
                    };
                    let outcome =
                        apply_prestart_sensor_controls(&config.name, &mut target, controls);
                    prestart_outcomes.insert((is_depth, is_color), outcome);
                }
            } else {
                tracing::warn!(
                    sensor = %config.name,
                    "pre-start pipeline profile could not be resolved; skipping pre-start auto-exposure limits"
                );
                prestart_resolve_failed = true;
            }
        }
        let mut pipeline = inactive
            .start(Some(stream_config))
            .context("starting RealSense pipeline")?;
        let mut preset_set = config.visual_preset.is_none();
        let mut laser_set = config.laser_power.is_none();
        let mut depth_units_m = config.depth_units_m;
        let firmware = pipeline
            .profile()
            .device()
            .info(Rs2CameraInfo::FirmwareVersion)
            .map(|v| v.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unavailable".into());
        let usb_type = pipeline
            .profile()
            .device()
            .info(Rs2CameraInfo::UsbTypeDescriptor)
            .map(|v| v.to_string_lossy().into_owned());
        if let Some(usb) = usb_type.as_deref().filter(|usb| usb.starts_with('2')) {
            tracing::warn!(
                sensor = %config.name,
                serial = %config.serial,
                "the camera links at USB {usb}, not USB 3: its pictures come later. Turn or swap its USB plug, or try another cable or port"
            );
        }
        let needs_roi = config.depth_controls.auto_exposure_roi.is_some()
            || config.color_controls.auto_exposure_roi.is_some();
        let first_wait_err = if needs_roi {
            // Wait for the first frameset before issuing hwmon ROI commands (librealsense #8004).
            match pipeline.wait(Some(Duration::from_secs(2))) {
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(
                        sensor = %config.name,
                        %err,
                        "first frameset wait before auto_exposure_roi failed; continuing without ROI"
                    );
                    Some(err.to_string())
                }
            }
        } else {
            None
        };
        let mut options = Vec::new();
        let sensors = pipeline.profile().device().sensors();
        for mut sensor in sensors {
            depth_units_m = depth_units_m.or_else(|| {
                sensor
                    .get_option(Rs2Option::DepthUnits)
                    .filter(|value| value.is_finite() && *value > 0.0)
            });
            if let Some(value) = config.visual_preset
                && sensor.get_option(Rs2Option::VisualPreset).is_some()
            {
                sensor
                    .set_option(Rs2Option::VisualPreset, value)
                    .context("setting RealSense visual preset")?;
                preset_set = true;
            }
            if let Some(value) = config.laser_power
                && sensor.get_option(Rs2Option::LaserPower).is_some()
            {
                sensor
                    .set_option(Rs2Option::LaserPower, value)
                    .context("setting RealSense laser power")?;
                laser_set = true;
            }
            let streams = sensor.stream_profiles();
            let is_depth = streams.iter().any(|p| p.kind() == Rs2StreamKind::Depth);
            let is_color = streams.iter().any(|p| p.kind() == Rs2StreamKind::Color);
            if !is_depth && !is_color {
                continue;
            }
            let mut target = RealSenseSensor {
                sensor: &mut sensor,
                is_depth,
                is_color,
            };
            let controls = if is_depth {
                &config.depth_controls
            } else {
                &config.color_controls
            };
            let skipped_outcome = if prestart_resolve_failed
                && !prestart_outcomes.contains_key(&(is_depth, is_color))
            {
                Some(SensorPrestartOutcomes::skipped_for(
                    controls,
                    "pre-start pipeline profile could not be resolved",
                ))
            } else {
                None
            };
            let entry = apply_poststart_sensor_controls(
                &config,
                &mut target,
                prestart_outcomes
                    .get(&(is_depth, is_color))
                    .or(skipped_outcome.as_ref()),
                first_wait_err.as_deref(),
                &mut || {
                    pipeline
                        .wait(Some(Duration::from_secs(2)))
                        .map(|_| ())
                        .map_err(|err| err.to_string())
                },
            )?;
            options.push(entry);
        }
        anyhow::ensure!(preset_set, "RealSense visual preset is unsupported");
        anyhow::ensure!(laser_set, "RealSense laser power is unsupported");
        Ok(Self {
            _lease: lease,
            align,
            alignment_calibration: None,
            health: SensorHealth::new(config.name.clone()),
            record_sequence: 0,
            capture_epoch: format!(
                "{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos()
            ),
            effective_options: serde_json::json!({"requested":config,"sensors":options})
                .to_string(),
            sensor_options: options,
            firmware,
            usb_type,
            context: Some(context),
            pipeline: Some(pipeline),
            config,
            clock: MonotonicClock::default(),
            clock_offset: ClockOffsetEstimator::new(128).map_err(anyhow::Error::msg)?,
            steady: SteadyStamp::default(),
            depth_units_m,
            last_color_timestamp_ns: None,
            last_depth_timestamp_ns: None,
        })
    }

    /// Measure the exposure in another region while the camera goes on
    /// streaming. After an error the camera has to be opened again.
    pub fn move_exposure_region(&mut self, region: [f64; 4]) -> Result<()> {
        let pipeline = self
            .pipeline
            .as_mut()
            .ok_or_else(|| anyhow!("RealSense pipeline is stopped"))?;
        self.config.depth_controls.auto_exposure_roi = Some(region);
        let sensors = pipeline.profile().device().sensors();
        for mut sensor in sensors {
            let streams = sensor.stream_profiles();
            if !streams.iter().any(|p| p.kind() == Rs2StreamKind::Depth) {
                continue;
            }
            let mut target = RealSenseSensor {
                sensor: &mut sensor,
                is_depth: true,
                is_color: streams.iter().any(|p| p.kind() == Rs2StreamKind::Color),
            };
            let set = set_exposure_region(&self.config, &mut target, region, None, &mut || {
                pipeline
                    .wait(Some(Duration::from_secs(2)))
                    .map(|_| ())
                    .map_err(|err| err.to_string())
            })?;
            if let Some(error) = set.get("error") {
                return Err(anyhow!("exposure region not moved: {error}"));
            }
            for options in &mut self.sensor_options {
                if options["depth"] == true {
                    options["options"]["auto_exposure_roi"] = set.clone();
                }
            }
        }
        self.effective_options =
            serde_json::json!({"requested":self.config,"sensors":self.sensor_options}).to_string();
        Ok(())
    }

    /// Wait for one librealsense frameset and return separate color/depth
    /// records with verified exposure times and current alignment calibration.
    pub fn next_frames(&mut self, timeout: Duration) -> Result<Option<Vec<FrameRecord>>> {
        let pipeline = self
            .pipeline
            .as_mut()
            .ok_or_else(|| anyhow!("RealSense pipeline is stopped"))?;
        let composite = match pipeline.wait(Some(timeout)) {
            Ok(composite) => composite,
            Err(error) if error.to_string().contains("Timed out") => return Ok(None),
            Err(error) => return Err(anyhow!(error).context("waiting for RealSense frames")),
        };
        // The SDK caches aligned profiles and SIMD projection tables by stream
        // identity, while device calibration can change on the same profile.
        // Recreate the processing block before using changed camera models.
        let calibration = alignment_calibration(&composite)?;
        if self
            .alignment_calibration
            .as_ref()
            .is_some_and(|old| *old != calibration)
        {
            self.align = Align::new(Rs2StreamKind::Color, 1)
                .context("refreshing changed RealSense alignment calibration")?;
        }
        self.alignment_calibration = Some(calibration.clone());
        self.align
            .queue(composite)
            .context("aligning depth to color")?;
        let composite = self
            .align
            .wait(timeout)
            .context("waiting for aligned RGBD")?;
        let mut records = self.records_from_composite(composite)?;
        if let Some(records) = &records
            && !aligned_records_match(records, &calibration)
        {
            tracing::debug!(
                sensor = %self.config.name,
                calibration_color = %calibration["color"],
                record_intrinsics = ?records
                    .iter()
                    .map(|record| record.metadata.attributes.get("intrinsics").cloned())
                    .collect::<Vec<_>>(),
                "frameset withheld: aligned records do not carry the alignment calibration's colour model"
            );
            // A calibration update can race processing. Drop this exposure and
            // force a fresh alignment block for the next one; never relabel it.
            self.align = Align::new(Rs2StreamKind::Color, 1)
                .context("resetting inconsistent RealSense alignment")?;
            self.alignment_calibration = None;
            return Ok(None);
        }
        if let Some(records) = &mut records {
            retain_alignment_calibration(records, &calibration);
        }
        Ok(records)
    }

    pub fn health(&self) -> HealthSnapshot {
        self.health.snapshot()
    }

    pub fn stop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            let _inactive = pipeline.stop();
        }
        self.context.take();
    }

    fn records_from_composite(
        &mut self,
        composite: CompositeFrame,
    ) -> Result<Option<Vec<FrameRecord>>> {
        let color = composite.frames_of_type::<ColorFrame>().into_iter().next();
        let depth = composite.frames_of_type::<DepthFrame>().into_iter().next();
        let Some(color) = color else {
            return Err(anyhow!("RealSense frameset had no color frame"));
        };
        let Some(depth) = depth else {
            return Err(anyhow!("RealSense frameset had no depth frame"));
        };
        let color_timestamp_ns = (color.timestamp() * 1_000_000.0).round() as i128;
        let depth_timestamp_ns = (depth.timestamp() * 1_000_000.0).round() as i128;
        // A librealsense composite can contain adjacent exposures. Its identity
        // alone cannot prove RGB-D correspondence, and the two stream counters
        // need not share an origin. Compare source times before accepting either
        // timestamp so a later, correctly paired composite can still be used.
        if color.timestamp_domain() != depth.timestamp_domain()
            || !exposures_match(
                color_timestamp_ns,
                depth_timestamp_ns,
                color.stream_profile().framerate(),
                depth.stream_profile().framerate(),
            )
        {
            tracing::debug!(
                sensor = %self.config.name,
                color_ns = color_timestamp_ns,
                depth_ns = depth_timestamp_ns,
                "frameset withheld: colour and depth exposures are not one pair"
            );
            return Ok(None);
        }
        if !timestamp_advances(self.last_color_timestamp_ns, color_timestamp_ns)
            || !timestamp_advances(self.last_depth_timestamp_ns, depth_timestamp_ns)
        {
            tracing::debug!(
                sensor = %self.config.name,
                color_ns = color_timestamp_ns,
                depth_ns = depth_timestamp_ns,
                "frameset withheld: timestamps did not advance"
            );
            return Ok(None);
        }
        self.last_color_timestamp_ns = Some(color_timestamp_ns);
        self.last_depth_timestamp_ns = Some(depth_timestamp_ns);
        if self.depth_units_m.is_none() {
            self.depth_units_m = depth
                .depth_units()
                .ok()
                .filter(|u| u.is_finite() && *u > 0.0);
        }
        let clock_sample = self.clock.now();
        let device_sequence = color.frame_number();
        self.health
            .frame_received(device_sequence, clock_sample.monotonic_ns);
        if let Some((lost, of)) = self.health.losing() {
            tracing::warn!(
                sensor = %self.config.name,
                serial = %self.config.serial,
                usb = self.usb_type.as_deref().unwrap_or("none"),
                "the camera lost {lost} of its last {of} pictures before they got here: look at its cable, plug and port"
            );
        }
        let sequence = self.record_sequence;
        self.record_sequence = self.record_sequence.saturating_add(1);
        let dropped_before = self.health.snapshot().frames_dropped;
        let color_record = self.image_record(
            &color,
            format!("{}_color", self.config.name),
            sequence,
            clock_sample,
            dropped_before,
            false,
        )?;
        let depth_record = self.image_record(
            &depth,
            format!("{}_depth", self.config.name),
            sequence,
            clock_sample,
            dropped_before,
            true,
        )?;
        Ok(Some(vec![color_record, depth_record]))
    }

    fn image_record<K>(
        &mut self,
        frame: &ImageFrame<K>,
        sensor_name: String,
        sequence: u64,
        clock_sample: crate::time::ClockSample,
        dropped_before: u64,
        depth: bool,
    ) -> Result<FrameRecord> {
        let timestamp_ns = (frame.timestamp() * 1_000_000.0).round() as i128;
        let source_domain = match frame.timestamp_domain() {
            Rs2TimestampDomain::GlobalTime => TimestampDomain::RealSenseGlobal,
            Rs2TimestampDomain::HardwareClock => TimestampDomain::RealSenseHardware,
            Rs2TimestampDomain::SystemTime => TimestampDomain::HostUnix,
        };
        let normalized_unix_ns = match source_domain {
            // The camera's own count that librealsense dated the picture from.
            TimestampDomain::RealSenseGlobal => Some(
                frame
                    .metadata(Rs2FrameMetadata::FrameTimestamp)
                    .or_else(|| frame.metadata(Rs2FrameMetadata::SensorTimestamp))
                    .map_or(timestamp_ns, |us| self.steady.date(us as u32, timestamp_ns)),
            ),
            TimestampDomain::HostUnix => Some(timestamp_ns),
            TimestampDomain::RealSenseHardware => {
                self.clock_offset
                    .observe(clock_sample.unix_ns, timestamp_ns);
                self.clock_offset
                    .assessment()
                    .median_offset_ns
                    .map(|offset| timestamp_ns.saturating_add(offset))
            }
            _ => None,
        };
        let actual_format = PixelFormat::from_rs_format(frame.stream_profile().format())?;
        let configured = if depth {
            &self.config.depth
        } else {
            &self.config.color
        };
        let profile = StreamProfile {
            stream: configured.stream.clone(),
            width: frame.width() as u32,
            height: frame.height() as u32,
            fps_num: frame.stream_profile().framerate().max(0) as u32,
            fps_den: 1,
            format: actual_format,
        };
        let mut flags = vec![format!(
            "timestamp_domain={}",
            frame.timestamp_domain().as_str()
        )];
        if source_domain == TimestampDomain::RealSenseHardware {
            flags.push("hardware_clock_host_normalized".to_string());
        }
        if !profile.same_geometry_and_rate(configured) || profile.format != configured.format {
            flags.push("active_profile_differs_from_config".to_string());
        }
        let mut attributes = BTreeMap::from([
            (
                "device_timestamp_ms".to_string(),
                frame.timestamp().to_string(),
            ),
            ("frame_number".to_string(), frame.frame_number().to_string()),
            ("stride_bytes".to_string(), frame.stride().to_string()),
            (
                "bits_per_pixel".to_string(),
                frame.bits_per_pixel().to_string(),
            ),
        ]);
        // Read the active (including depth-to-color alignment) profile, never
        // substitute nominal intrinsics from a registry or another stream.
        let intrinsics = video_intrinsics(frame.stream_profile())?;
        anyhow::ensure!(
            intrinsics["width"] == profile.width && intrinsics["height"] == profile.height,
            "active RealSense intrinsics differ from image dimensions"
        );
        attributes.insert("device_serial".into(), self.config.serial.clone());
        if let Some(arm) = &self.config.arm {
            attributes.insert("physical_arm".into(), arm.clone());
        }
        if let Some(role) = &self.config.owner_role {
            attributes.insert("capture_owner_role".into(), role.clone());
        }
        if let Some(frame) = &self.config.optical_frame {
            attributes.insert("ros_frame".into(), frame.clone());
        }
        attributes.insert("capture_epoch".into(), self.capture_epoch.clone());
        attributes.insert(
            "effective_sensor_options".into(),
            self.effective_options.clone(),
        );
        attributes.insert("device_firmware".into(), self.firmware.clone());
        if let Some(usb) = &self.usb_type {
            attributes.insert("usb_type".into(), usb.clone());
        }
        attributes.insert(
            "clock_offset_assessment".into(),
            serde_json::to_string(&self.clock_offset.assessment())?,
        );
        attributes.insert("clock_absolute_accuracy_verified".into(), "false".into());
        attributes.insert("intrinsics".into(), intrinsics.to_string());
        add_frame_metadata(&mut attributes, frame);
        if depth {
            attributes.insert("aligned_to".into(), format!("{}_color", self.config.name));
            match self.depth_units_m {
                Some(units) => {
                    attributes.insert("depth_units_m".to_string(), units.to_string());
                }
                None => flags.push("depth_units_unknown".to_string()),
            }
        }
        let bytes = copy_image_data(frame);
        let payload = if depth {
            RecordedPayload::Depth {
                width: profile.width,
                height: profile.height,
                bytes,
            }
        } else {
            RecordedPayload::Video {
                format: actual_format,
                width: profile.width,
                height: profile.height,
                bytes,
            }
        };
        let record = FrameRecord {
            metadata: FrameMetadata {
                sensor_name,
                sensor_kind: SensorKind::RealSense,
                sequence,
                profile,
                timestamps: FrameTimestamps {
                    source_ns: Some(timestamp_ns),
                    source_domain,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: clock_sample.monotonic_ns,
                    host_unix_ns: clock_sample.unix_ns,
                    normalized_unix_ns,
                },
                dropped_before,
                calibration_id: None,
                flags: std::mem::take(&mut flags),
                attributes,
            },
            payload,
        };
        record.validate().map_err(anyhow::Error::msg)?;
        Ok(record)
    }
}

impl Drop for RealsenseCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Issue a hardware reset to the configured serial using its USB or DDS context.
/// The caller first drops the capture pipeline and its lease. If the context
/// cannot find the serial, return an error naming the missing device.
pub fn hardware_reset(camera: &RealSenseConfig) -> Result<()> {
    let serial = camera.serial.as_str();
    let context = open_context(camera).context("opening the context for the reset")?;
    let device = context
        .query_devices(std::collections::HashSet::new())
        .into_iter()
        .find(|device| {
            device
                .info(Rs2CameraInfo::SerialNumber)
                .is_some_and(|value| value.to_bytes() == serial.as_bytes())
        })
        .ok_or_else(|| anyhow!("RealSense {serial} is not enumerated on this host"))?;
    device.hardware_reset();
    Ok(())
}

/// RS2_PRODUCT_LINE_SW_ONLY | RS2_PRODUCT_LINE_ANY: software devices only,
/// which leaves out the USB backend, so a DDS owner never enumerates, creates
/// or opens a USB camera another owner streams from.
const DDS_ONLY_DEVICE_MASK: u32 = 0x1ff;

/// The camera's own kind of context: the SDK default for USB; for DDS,
/// discovery on and bound to the owner's camera-LAN address, USB left out.
fn open_context(camera: &RealSenseConfig) -> Result<RsContext> {
    match camera.transport {
        RealSenseTransport::Usb => RsContext::new().context("creating librealsense context"),
        RealSenseTransport::Dds => RsContext::with_settings(&dds_context_settings(camera)?)
            .context("creating librealsense DDS context (is this librealsense built with DDS?)"),
    }
}

fn dds_context_settings(camera: &RealSenseConfig) -> Result<String> {
    let address = camera.dds_address.ok_or_else(|| {
        anyhow!("{} is a DDS camera with no owner address to bind", camera.name)
    })?;
    // The participant only answers on, and only announces, this address:
    // with every interface in play, discovery can reply over the wrong route.
    Ok(serde_json::json!({
        "dds": {
            "enabled": true,
            "domain": 0,
            "participant": "tatbot-visiond",
            "udp": {"whitelist": [address.to_string()]},
        },
        "device-mask": DDS_ONLY_DEVICE_MASK,
    })
    .to_string())
}

fn to_rs_format(format: PixelFormat) -> Result<Rs2Format> {
    match format {
        PixelFormat::Yuyv => Ok(Rs2Format::Yuyv),
        PixelFormat::Rgb8 => Ok(Rs2Format::Rgb8),
        PixelFormat::Bgr8 => Ok(Rs2Format::Bgr8),
        PixelFormat::Z16 => Ok(Rs2Format::Z16),
        other => Err(anyhow!("unsupported RealSense requested format {other:?}")),
    }
}

fn alignment_calibration(composite: &CompositeFrame) -> Result<serde_json::Value> {
    let color = composite
        .frames_of_type::<ColorFrame>()
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("RealSense frameset had no color frame"))?;
    let depth = composite
        .frames_of_type::<DepthFrame>()
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("RealSense frameset had no depth frame"))?;
    let cp = color.stream_profile();
    let dp = depth.stream_profile();
    let extrinsics = dp
        .extrinsics(cp)
        .context("reading depth-to-color extrinsics")?;
    anyhow::ensure!(
        extrinsics
            .rotation()
            .iter()
            .chain(extrinsics.translation().iter())
            .all(|v| v.is_finite()),
        "invalid depth-to-color extrinsics"
    );
    Ok(serde_json::json!({
        "schema":"tatbot.realsense-native-alignment/1",
        "transform":"color_from_native_depth", "rotation_layout":"column_major",
        "translation_units":"metres", "aligned_depth_value_axis":"native_depth_z",
        "color": video_intrinsics(cp)?, "depth": video_intrinsics(dp)?,
        "color_id": cp.unique_id(), "depth_id": dp.unique_id(),
        "color_fps": cp.framerate(), "depth_fps": dp.framerate(),
        "rotation": extrinsics.rotation(), "translation": extrinsics.translation(),
    }))
}

fn video_intrinsics(
    profile: &realsense_rust::stream_profile::StreamProfile,
) -> Result<serde_json::Value> {
    let intrinsics = profile
        .intrinsics()
        .context("reading active RealSense video intrinsics")?;
    let distortion = intrinsics.distortion();
    anyhow::ensure!(
        intrinsics.width() > 0
            && intrinsics.height() > 0
            && intrinsics.fx() > 0.0
            && intrinsics.fy() > 0.0
            && [
                intrinsics.fx(),
                intrinsics.fy(),
                intrinsics.ppx(),
                intrinsics.ppy()
            ]
            .iter()
            .chain(distortion.coeffs.iter())
            .all(|v| v.is_finite()),
        "invalid active RealSense intrinsics"
    );
    Ok(serde_json::json!({
        "schema":"tatbot.camera-intrinsics/1",
        "width":intrinsics.width(), "height":intrinsics.height(),
        "fx":intrinsics.fx(), "fy":intrinsics.fy(),
        "ppx":intrinsics.ppx(), "ppy":intrinsics.ppy(),
        "distortion_model":format!("{:?}", distortion.model),
        "distortion_coefficients":distortion.coeffs,
    }))
}

fn aligned_records_match(records: &[FrameRecord], calibration: &serde_json::Value) -> bool {
    records.len() == 2
        && records.iter().all(|record| {
            record
                .metadata
                .attributes
                .get("intrinsics")
                .and_then(|value| serde_json::from_str::<serde_json::Value>(value).ok())
                .is_some_and(|intrinsics| intrinsics_equal(&intrinsics, &calibration["color"]))
        })
}

/// The same camera model, compared as numbers rather than as JSON values.
///
/// A record's intrinsics travel as text and come back through the JSON
/// parser; the calibration's are the values the SDK reported. Without
/// serde_json's exact float parsing the two can differ by one ULP, and value
/// equality would withhold every frameset a D405 produces. Dimensions
/// and the model name must be identical; the floats agree to a relative
/// 1e-9, far below any calibration change the check exists to catch.
fn intrinsics_equal(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    let same = |key: &str| a.get(key) == b.get(key);
    let exact = |key: &str| a.get(key).is_some() && same(key);
    let close = |x: &serde_json::Value, y: &serde_json::Value| match (x.as_f64(), y.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-30),
        _ => false,
    };
    let coefficients = |value: &serde_json::Value| {
        value
            .get("distortion_coefficients")
            .and_then(serde_json::Value::as_array)
            .cloned()
    };
    same("schema")
        && exact("width")
        && exact("height")
        && same("distortion_model")
        && ["fx", "fy", "ppx", "ppy"]
            .iter()
            .all(|key| match (a.get(key), b.get(key)) {
                (Some(x), Some(y)) => close(x, y),
                _ => false,
            })
        && match (coefficients(a), coefficients(b)) {
            (Some(x), Some(y)) => x.len() == y.len() && x.iter().zip(&y).all(|(x, y)| close(x, y)),
            _ => false,
        }
}

fn retain_alignment_calibration(records: &mut [FrameRecord], calibration: &serde_json::Value) {
    // SDK alignment copies raw Z16 values into the color pixel grid; they
    // still measure native depth Z. Retain the actual pre-alignment transform
    // for explicit geometry interpretation without changing captured pixels.
    let encoded = calibration.to_string();
    for record in records {
        record
            .metadata
            .attributes
            .insert("alignment_calibration".into(), encoded.clone());
    }
}

impl PixelFormat {
    fn from_rs_format(format: Rs2Format) -> Result<Self> {
        match format {
            Rs2Format::Yuyv => Ok(Self::Yuyv),
            Rs2Format::Rgb8 => Ok(Self::Rgb8),
            Rs2Format::Bgr8 => Ok(Self::Bgr8),
            Rs2Format::Z16 => Ok(Self::Z16),
            other => Err(anyhow!("unsupported active RealSense format {other:?}")),
        }
    }
}

fn copy_image_data<K>(frame: &ImageFrame<K>) -> Vec<u8> {
    unsafe {
        let data = std::ptr::from_ref(frame.get_data()) as *const u8;
        std::slice::from_raw_parts(data, frame.get_data_size()).to_vec()
    }
}

fn add_frame_metadata<K>(attributes: &mut BTreeMap<String, String>, frame: &ImageFrame<K>) {
    for (name, key) in [
        ("sensor_timestamp_us", Rs2FrameMetadata::SensorTimestamp),
        ("frame_timestamp_us", Rs2FrameMetadata::FrameTimestamp),
        ("actual_exposure_us", Rs2FrameMetadata::ActualExposure),
        ("gain_level", Rs2FrameMetadata::GainLevel),
        ("exposure_roi_left", Rs2FrameMetadata::ExposureRoiLeft),
        ("exposure_roi_right", Rs2FrameMetadata::ExposureRoiRight),
        ("exposure_roi_top", Rs2FrameMetadata::ExposureRoiTop),
        ("exposure_roi_bottom", Rs2FrameMetadata::ExposureRoiBottom),
        ("actual_fps", Rs2FrameMetadata::ActualFps),
        ("backend_timestamp_us", Rs2FrameMetadata::BackendTimestamp),
        ("time_of_arrival_us", Rs2FrameMetadata::TimeOfArrival),
    ] {
        if let Some(value) = frame.metadata(key) {
            attributes.insert(name.to_string(), value.to_string());
        }
    }
}

/// Convert normalized `[min_x, min_y, max_x, max_y]` in `[0, 1]` into inclusive
/// pixel bounds for `rs2_set_region_of_interest`,
/// using half-away-from-zero rounding (`floor(x * dim + 0.5)`) in `f64`.
fn roi_pixels_from_normalized(frac: [f64; 4], width: u32, height: u32) -> Result<Rs2Roi> {
    let [x0, y0, x1, y1] = frac;
    anyhow::ensure!(
        width >= 2 && height >= 2,
        "auto_exposure_roi requires frame dimensions >= 2x2, got {width}x{height}"
    );
    anyhow::ensure!(
        frac.iter().all(|v| v.is_finite())
            && 0.0 <= x0
            && x0 < x1
            && x1 <= 1.0
            && 0.0 <= y0
            && y0 < y1
            && y1 <= 1.0,
        "invalid normalized auto_exposure_roi {frac:?}"
    );
    let w = i32::try_from(width).context("ROI width exceeds i32")?;
    let h = i32::try_from(height).context("ROI height exceeds i32")?;
    let min_x = ((x0 * f64::from(w) + 0.5).floor() as i32).clamp(0, w - 2);
    let max_x = (((x1 * f64::from(w) + 0.5).floor() as i32) - 1).clamp(min_x + 1, w - 1);
    let min_y = ((y0 * f64::from(h) + 0.5).floor() as i32).clamp(0, h - 2);
    let max_y = (((y1 * f64::from(h) + 0.5).floor() as i32) - 1).clamp(min_y + 1, h - 1);
    Ok(Rs2Roi {
        min_x,
        min_y,
        max_x,
        max_y,
    })
}

fn clamp_and_quantize(value: f32, range: &Rs2OptionRange) -> f32 {
    if !range.min.is_finite() || !range.max.is_finite() || range.min > range.max {
        return value;
    }
    let clamped = value.clamp(range.min, range.max);
    if range.step.is_finite() && range.step > 0.0 {
        let steps = ((f64::from(clamped) - f64::from(range.min)) / f64::from(range.step) + 0.5)
            .floor();
        let quantized = f64::from(range.min) + steps * f64::from(range.step);
        (quantized as f32).clamp(range.min, range.max)
    } else {
        clamped
    }
}

trait SensorControlTarget {
    fn is_depth(&self) -> bool;
    fn is_color(&self) -> bool;
    fn get_option(&self, option: Rs2Option) -> Option<f32>;
    fn get_option_range(&self, option: Rs2Option) -> Option<Rs2OptionRange>;
    fn set_option(&mut self, option: Rs2Option, value: f32) -> std::result::Result<(), String>;
    fn set_region_of_interest(&mut self, roi: Rs2Roi) -> std::result::Result<(), String>;
    fn get_region_of_interest(&self) -> Option<Rs2Roi>;
}

struct RealSenseSensor<'a> {
    sensor: &'a mut Sensor,
    is_depth: bool,
    is_color: bool,
}

impl SensorControlTarget for RealSenseSensor<'_> {
    fn is_depth(&self) -> bool {
        self.is_depth
    }

    fn is_color(&self) -> bool {
        self.is_color
    }

    fn get_option(&self, option: Rs2Option) -> Option<f32> {
        self.sensor.get_option(option)
    }

    fn get_option_range(&self, option: Rs2Option) -> Option<Rs2OptionRange> {
        self.sensor.get_option_range(option)
    }

    fn set_option(&mut self, option: Rs2Option, value: f32) -> std::result::Result<(), String> {
        self.sensor
            .set_option(option, value)
            .map_err(|err| err.to_string())
    }

    fn set_region_of_interest(&mut self, roi: Rs2Roi) -> std::result::Result<(), String> {
        self.sensor
            .set_region_of_interest(roi)
            .map_err(|err| err.to_string())
    }

    fn get_region_of_interest(&self) -> Option<Rs2Roi> {
        self.sensor.get_region_of_interest()
    }
}

#[derive(Debug, Default, Clone)]
struct PrestartLimitOutcome {
    applied: Option<f32>,
    toggle_applied: Option<f32>,
    status: &'static str,
    toggle_status: &'static str,
    error: Option<String>,
}

impl PrestartLimitOutcome {
    fn skipped(reason: impl Into<String>) -> Self {
        Self {
            applied: None,
            toggle_applied: None,
            status: "skipped",
            toggle_status: "skipped",
            error: Some(reason.into()),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SensorPrestartOutcomes {
    auto_gain_limit: Option<PrestartLimitOutcome>,
    auto_exposure_limit_us: Option<PrestartLimitOutcome>,
}

impl SensorPrestartOutcomes {
    fn skipped_for(controls: &SensorControls, reason: &str) -> Self {
        Self {
            auto_gain_limit: controls
                .auto_gain_limit
                .map(|_| PrestartLimitOutcome::skipped(reason)),
            auto_exposure_limit_us: controls
                .auto_exposure_limit_us
                .map(|_| PrestartLimitOutcome::skipped(reason)),
        }
    }
}

fn apply_prestart_limit(
    camera_name: &str,
    sensor: &mut dyn SensorControlTarget,
    toggle_name: &str,
    toggle: Rs2Option,
    name: &str,
    option: Rs2Option,
    value: f32,
) -> PrestartLimitOutcome {
    let Some(range) = sensor.get_option_range(option) else {
        tracing::warn!(
            sensor = %camera_name,
            option = name,
            requested = value,
            "pre-start auto-exposure limit option unsupported"
        );
        return PrestartLimitOutcome {
            applied: None,
            toggle_applied: None,
            status: "unsupported",
            toggle_status: "skipped",
            error: Some(format!("unsupported {name}")),
        };
    };
    let target = clamp_and_quantize(value, &range);
    let mut toggle_applied = None;
    let mut toggle_status = "unsupported";
    let mut toggle_err = None;
    if sensor.get_option_range(toggle).is_some() {
        match sensor.set_option(toggle, 1.0) {
            Ok(()) => {
                toggle_applied = Some(1.0);
                toggle_status = "applied";
            }
            Err(err) => {
                tracing::warn!(
                    sensor = %camera_name,
                    option = toggle_name,
                    %err,
                    "pre-start limit toggle failed"
                );
                toggle_status = "error";
                toggle_err = Some(format!("{toggle_name}: {err}"));
            }
        }
    }
    match sensor.set_option(option, target) {
        Ok(()) => {
            let applied = sensor.get_option(option).unwrap_or(target);
            PrestartLimitOutcome {
                applied: Some(applied),
                toggle_applied,
                status: if toggle_err.is_some() {
                    "partial"
                } else {
                    "applied"
                },
                toggle_status,
                error: toggle_err,
            }
        }
        Err(err) => {
            tracing::warn!(
                sensor = %camera_name,
                option = name,
                value = target,
                %err,
                "pre-start auto-exposure limit failed"
            );
            PrestartLimitOutcome {
                applied: None,
                toggle_applied,
                status: "error",
                toggle_status,
                error: Some(match toggle_err {
                    Some(te) => format!("{te}; {name}: {err}"),
                    None => err,
                }),
            }
        }
    }
}

fn apply_prestart_sensor_controls(
    camera_name: &str,
    sensor: &mut dyn SensorControlTarget,
    controls: &SensorControls,
) -> SensorPrestartOutcomes {
    let mut outcomes = SensorPrestartOutcomes::default();
    if controls.auto_gain_limit.is_none() && controls.auto_exposure_limit_us.is_none() {
        return outcomes;
    }
    if controls.auto_exposure != Some(false)
        && sensor
            .get_option_range(Rs2Option::EnableAutoExposure)
            .is_some()
        && let Err(err) = sensor.set_option(Rs2Option::EnableAutoExposure, 1.0)
    {
        tracing::warn!(
            sensor = %camera_name,
            %err,
            "pre-start enable_auto_exposure failed"
        );
    }
    if let Some(value) = controls.auto_gain_limit {
        outcomes.auto_gain_limit = Some(apply_prestart_limit(
            camera_name,
            sensor,
            "auto_gain_limit_toggle",
            Rs2Option::AutoGainLimitToggle,
            "auto_gain_limit",
            Rs2Option::AutoGainLimit,
            value,
        ));
    }
    if let Some(value) = controls.auto_exposure_limit_us {
        outcomes.auto_exposure_limit_us = Some(apply_prestart_limit(
            camera_name,
            sensor,
            "auto_exposure_limit_toggle",
            Rs2Option::AutoExposureLimitToggle,
            "auto_exposure_limit_us",
            Rs2Option::AutoExposureLimit,
            value,
        ));
    }
    outcomes
}

fn record_readonly_limit_option(
    values: &mut serde_json::Map<String, serde_json::Value>,
    sensor: &dyn SensorControlTarget,
    name: &str,
    option: Rs2Option,
    requested: Option<f32>,
    outcome: Option<&PrestartLimitOutcome>,
    is_toggle: bool,
) {
    let range = sensor.get_option_range(option);
    if range.is_none() && outcome.is_none() && requested.is_none() {
        return;
    }
    let mut obj = serde_json::Map::new();
    obj.insert("requested".into(), serde_json::json!(requested));
    obj.insert(
        "effective".into(),
        serde_json::json!(sensor.get_option(option)),
    );
    if let Some(range) = range {
        obj.insert("min".into(), serde_json::json!(range.min));
        obj.insert("max".into(), serde_json::json!(range.max));
        obj.insert("step".into(), serde_json::json!(range.step));
    }
    if let Some(outcome) = outcome {
        let (applied, status) = if is_toggle {
            (outcome.toggle_applied, outcome.toggle_status)
        } else {
            (outcome.applied, outcome.status)
        };
        obj.insert("prestart_applied".into(), serde_json::json!(applied));
        obj.insert("prestart_status".into(), serde_json::json!(status));
        if let Some(err) = &outcome.error {
            obj.insert("prestart_error".into(), serde_json::json!(err));
        }
    } else if requested.is_some() {
        obj.insert("prestart_applied".into(), serde_json::Value::Null);
        obj.insert("prestart_status".into(), serde_json::json!("skipped"));
        obj.insert(
            "prestart_error".into(),
            serde_json::json!("pre-start controls did not run"),
        );
    }
    values.insert(name.into(), serde_json::Value::Object(obj));
}

fn apply_poststart_sensor_controls(
    config: &RealSenseConfig,
    sensor: &mut dyn SensorControlTarget,
    prestart: Option<&SensorPrestartOutcomes>,
    first_wait_err: Option<&str>,
    wait_retry: &mut dyn FnMut() -> std::result::Result<(), String>,
) -> Result<serde_json::Value> {
    let is_depth = sensor.is_depth();
    let is_color = sensor.is_color();
    if is_depth && is_color && config.color_controls != Default::default() {
        anyhow::ensure!(
            config.depth_controls == config.color_controls,
            "shared RGB/depth sensor cannot use different exposure controls"
        );
    }
    let controls = if is_depth {
        &config.depth_controls
    } else {
        &config.color_controls
    };
    let has_auto_controls = controls.auto_exposure_roi.is_some()
        || controls.auto_gain_limit.is_some()
        || controls.auto_exposure_limit_us.is_some();
    let mut values = serde_json::Map::new();

    // When auto limits or ROI are configured without an explicit auto_exposure flag,
    // ensure auto-exposure is enabled so a previously manual sensor does not stay manual.
    if controls.auto_exposure.is_none()
        && has_auto_controls
        && sensor
            .get_option_range(Rs2Option::EnableAutoExposure)
            .is_some()
        && let Err(err) = sensor.set_option(Rs2Option::EnableAutoExposure, 1.0)
    {
        tracing::warn!(
            sensor = %config.name,
            %err,
            "post-start enable_auto_exposure failed"
        );
    }

    for (name, option, requested) in [
        (
            "auto_exposure",
            Rs2Option::EnableAutoExposure,
            controls.auto_exposure.map(|v| if v { 1.0 } else { 0.0 }),
        ),
        ("exposure_us", Rs2Option::Exposure, controls.exposure_us),
        ("gain", Rs2Option::Gain, controls.gain),
    ] {
        if let Some(value) = requested {
            let range = sensor
                .get_option_range(option)
                .ok_or_else(|| anyhow!("unsupported {name}"))?;
            anyhow::ensure!(
                (range.min..=range.max).contains(&value),
                "{name} outside device range"
            );
            sensor
                .set_option(option, value)
                .map_err(|err| anyhow!("setting {name}: {err}"))?;
            let actual = sensor
                .get_option(option)
                .ok_or_else(|| anyhow!("missing {name} readback"))?;
            anyhow::ensure!(
                (actual - value).abs() <= range.step.max(1e-4),
                "{name} readback differs"
            );
        }
        if let Some(range) = sensor.get_option_range(option) {
            values.insert(
                name.into(),
                serde_json::json!({
                    "requested": requested,
                    "effective": sensor.get_option(option),
                    "min": range.min,
                    "max": range.max,
                    "step": range.step,
                }),
            );
        }
    }

    // Pre-start-only gain/exposure limits and toggles are read-only once streaming starts:
    // never write them post-start; record readback and pre-start outcome for diagnostics.
    let gain_outcome = prestart.and_then(|p| p.auto_gain_limit.as_ref());
    let exp_outcome = prestart.and_then(|p| p.auto_exposure_limit_us.as_ref());
    record_readonly_limit_option(
        &mut values,
        sensor,
        "auto_gain_limit_toggle",
        Rs2Option::AutoGainLimitToggle,
        controls.auto_gain_limit.map(|_| 1.0),
        gain_outcome,
        true,
    );
    record_readonly_limit_option(
        &mut values,
        sensor,
        "auto_gain_limit",
        Rs2Option::AutoGainLimit,
        controls.auto_gain_limit,
        gain_outcome,
        false,
    );
    record_readonly_limit_option(
        &mut values,
        sensor,
        "auto_exposure_limit_toggle",
        Rs2Option::AutoExposureLimitToggle,
        controls.auto_exposure_limit_us.map(|_| 1.0),
        exp_outcome,
        true,
    );
    record_readonly_limit_option(
        &mut values,
        sensor,
        "auto_exposure_limit_us",
        Rs2Option::AutoExposureLimit,
        controls.auto_exposure_limit_us,
        exp_outcome,
        false,
    );

    for (name, option) in [
        ("global_time_enabled", Rs2Option::GlobalTimeEnabled),
        ("visual_preset", Rs2Option::VisualPreset),
        ("laser_power", Rs2Option::LaserPower),
    ] {
        if let Some(range) = sensor.get_option_range(option) {
            values.insert(
                name.into(),
                serde_json::json!({
                    "requested": Option::<f32>::None,
                    "effective": sensor.get_option(option),
                    "min": range.min,
                    "max": range.max,
                    "step": range.step,
                }),
            );
        }
    }

    if let Some(region) = controls.auto_exposure_roi {
        values.insert(
            "auto_exposure_roi".into(),
            set_exposure_region(config, sensor, region, first_wait_err, wait_retry)?,
        );
    }

    Ok(serde_json::json!({
        "depth": is_depth,
        "color": is_color,
        "options": values,
    }))
}

/// Tell a streaming sensor where to measure its exposure, and what it took. One
/// that refuses goes on as it was, with the reason under `error`.
fn set_exposure_region(
    config: &RealSenseConfig,
    sensor: &mut dyn SensorControlTarget,
    region: [f64; 4],
    first_wait_err: Option<&str>,
    wait_retry: &mut dyn FnMut() -> std::result::Result<(), String>,
) -> Result<serde_json::Value> {
    let profile = if sensor.is_depth() {
        &config.depth
    } else {
        &config.color
    };
    let roi = roi_pixels_from_normalized(region, profile.width, profile.height)?;
    let requested_roi = [roi.min_x, roi.min_y, roi.max_x, roi.max_y];
    let mut roi_error: Option<String> = None;
    if let Some(wait_err) = first_wait_err {
        roi_error = Some(format!("first frameset wait failed: {wait_err}"));
    } else if let Err(first_err) = sensor.set_region_of_interest(roi.clone()) {
        match wait_retry() {
            Ok(()) => {
                if let Err(second_err) = sensor.set_region_of_interest(roi) {
                    tracing::warn!(
                        sensor = %config.name,
                        ?requested_roi,
                        first_err = %first_err,
                        second_err = %second_err,
                        "auto_exposure_roi rejected after retry; continuing with existing metering"
                    );
                    roi_error = Some(format!(
                        "after retry: {second_err} (first: {first_err})"
                    ));
                }
            }
            Err(wait_err) => {
                tracing::warn!(
                    sensor = %config.name,
                    ?requested_roi,
                    first_err = %first_err,
                    wait_err = %wait_err,
                    "frameset wait before auto_exposure_roi retry failed; continuing with existing metering"
                );
                roi_error = Some(format!(
                    "first attempt: {first_err}; retry frameset wait failed: {wait_err}"
                ));
            }
        }
    }
    let mut roi_json = serde_json::Map::new();
    roi_json.insert("requested".into(), serde_json::json!(requested_roi));
    if let Some(err) = roi_error {
        roi_json.insert("effective".into(), serde_json::Value::Null);
        roi_json.insert("status".into(), serde_json::json!("unavailable"));
        roi_json.insert("error".into(), serde_json::json!(err));
    } else {
        let effective = sensor
            .get_region_of_interest()
            .map(|r| [r.min_x, r.min_y, r.max_x, r.max_y]);
        let status = if effective.is_some() {
            "applied"
        } else {
            "unconfirmed"
        };
        roi_json.insert("effective".into(), serde_json::json!(effective));
        roi_json.insert("status".into(), serde_json::json!(status));
    }
    Ok(serde_json::Value::Object(roi_json))
}

fn timestamp_advances(previous: Option<i128>, current: i128) -> bool {
    previous.is_none_or(|previous| current > previous)
}

/// A pair must be closer than half the faster stream's period. A full-period
/// offset is an adjacent exposure, even when the group tolerance admits it.
fn exposures_match(color_ns: i128, depth_ns: i128, color_fps: i32, depth_fps: i32) -> bool {
    if color_fps <= 0 || depth_fps <= 0 {
        return false;
    }
    let half_period_ns = 1_000_000_000 / (2 * color_fps.max(depth_fps) as u128);
    color_ns.abs_diff(depth_ns) < half_period_ns
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibration_record(intrinsics: &serde_json::Value) -> FrameRecord {
        FrameRecord {
            metadata: FrameMetadata {
                sensor_name: "fixture_color".into(),
                sensor_kind: SensorKind::RealSense,
                sequence: 1,
                profile: StreamProfile {
                    stream: "color".into(),
                    width: 640,
                    height: 360,
                    fps_num: 30,
                    fps_den: 1,
                    format: PixelFormat::Bgr8,
                },
                timestamps: FrameTimestamps {
                    source_ns: Some(1),
                    source_domain: TimestampDomain::RealSenseHardware,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 1,
                    host_unix_ns: 1,
                    normalized_unix_ns: Some(1),
                },
                dropped_before: 0,
                calibration_id: None,
                flags: vec![],
                attributes: BTreeMap::from([("intrinsics".into(), intrinsics.to_string())]),
            },
            payload: RecordedPayload::Video {
                format: PixelFormat::Bgr8,
                width: 640,
                height: 360,
                bytes: vec![],
            },
        }
    }

    #[test]
    fn a_record_parsed_back_from_text_still_matches_its_calibration() {
        // The deployed owner is built alone (`cargo build -p`), so it cannot
        // rely on another crate's serde_json features for exact float parsing:
        // an intrinsics value one ULP off must still be the same camera model.
        let color = serde_json::json!({"schema":"tatbot.camera-intrinsics/1","width":640,"height":480,
            "fx":391.6629333496094,"fy":391.2059631347656,"ppx":326.2788391113281,"ppy":238.8282470703125,
            "distortion_model":"BrownConradyInverse",
            "distortion_coefficients":[-0.05274029076099396,0.0588311143219471,-0.00002708945976337418,0.00041671955841593444,-0.019236048683524132]});
        let calibration = serde_json::json!({"color":color});
        let mut nudged = color.clone();
        nudged["fx"] = serde_json::json!(391.6629333496094_f64 + f64::EPSILON * 512.0);
        let records = vec![calibration_record(&color), calibration_record(&nudged)];
        assert!(aligned_records_match(&records, &calibration));
        let mut other_size = color.clone();
        other_size["width"] = serde_json::json!(1280);
        assert!(!aligned_records_match(
            &[calibration_record(&color), calibration_record(&other_size)],
            &calibration
        ));
        let mut other_model = color.clone();
        other_model["distortion_coefficients"] = serde_json::json!([0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(!aligned_records_match(
            &[calibration_record(&color), calibration_record(&other_model)],
            &calibration
        ));
        assert!(!aligned_records_match(
            &[calibration_record(&color)],
            &calibration
        ));
    }

    #[test]
    fn source_exposure_times_reject_adjacent_sdk_rgbd_frames() {
        // Recorded relative source-time deltas, independent of counter origins.
        assert!(exposures_match(304_000, 0, 30, 30));
        assert!(exposures_match(36_000, 0, 30, 30));
        assert!(!exposures_match(33_369_000, 0, 30, 30));
        assert!(!exposures_match(0, 33_297_000, 30, 30));
        assert!(!exposures_match(16_666_666, 0, 30, 30));
        assert!(!exposures_match(20_000_000, 0, 15, 30));
        assert!(exposures_match(20_000_000, 0, 15, 15));
        assert!(!exposures_match(0, 0, 0, 30));
        assert!(!exposures_match(i128::MIN, i128::MAX, 30, 30));
    }
}
