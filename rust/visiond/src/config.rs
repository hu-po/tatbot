use std::{collections::HashSet, net::IpAddr, path::Path};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::{PixelFormat, StreamProfile};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub schema_version: u32,
    #[serde(default)]
    pub session: SessionConfig,
    pub sync: SyncConfig,
    pub cameras: CamerasConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfig {
    #[serde(default = "default_record_root")]
    pub record_root: String,
    #[serde(default = "default_queue_capacity")]
    pub queue_capacity: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            record_root: default_record_root(),
            queue_capacity: default_queue_capacity(),
        }
    }
}

fn default_record_root() -> String {
    "/tmp/tatbot-vision-recordings".to_string()
}

fn default_queue_capacity() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncConfig {
    #[serde(default = "default_max_pairwise_skew_ms")]
    pub max_pairwise_skew_ms: f64,
}

fn default_max_pairwise_skew_ms() -> f64 {
    20.0
}

// A registry may describe one camera, many, or none, without code changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CamerasConfig {
    #[serde(default)]
    pub realsense: Vec<RealSenseConfig>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorControls {
    pub auto_exposure: Option<bool>,
    pub exposure_us: Option<f32>,
    pub gain: Option<f32>,
    #[serde(default)]
    pub auto_exposure_limit_us: Option<f32>,
    #[serde(default)]
    pub auto_gain_limit: Option<f32>,
    #[serde(default)]
    pub auto_exposure_roi: Option<[f64; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealSenseConfig {
    pub name: String,
    pub serial: String,
    /// Stable physical use (for example `wrist_1` or `surface_overhead`).
    #[serde(default)]
    pub role: String,
    /// Capture/publication group. `--group` selects one, and every fleet owner
    /// captures exactly one; without it a bench capture takes every group.
    #[serde(default)]
    pub group: String,
    /// Physical mounting arm. Omitted
    /// means unassigned; capture is possible but arm-specific consumers refuse.
    #[serde(default)]
    pub arm: Option<String>,
    /// Fleet role owning this device's USB capture, resolved by the launcher.
    #[serde(default)]
    pub owner_role: Option<String>,
    /// Optional device-side depth controls. State them for a fixed installation
    /// after measuring the actual scene; omitted values leave device defaults.
    #[serde(default)]
    pub visual_preset: Option<f32>,
    #[serde(default)]
    pub laser_power: Option<f32>,
    /// Optional measured metres per Z16 unit for transports that do not expose
    /// librealsense's depth-scale option (the D555 DDS transport currently
    /// does not). Omit when the backend can obtain it from the device.
    #[serde(default)]
    pub depth_units_m: Option<f32>,
    /// How librealsense reaches the device. Omitted means USB.
    #[serde(default)]
    pub transport: RealSenseTransport,
    /// The owner's local address a DDS camera's discovery is bound to. The
    /// launcher supplies it (`--dds-address`); the manifest never does.
    #[serde(skip)]
    pub dds_address: Option<IpAddr>,
    #[serde(default)]
    pub depth_controls: SensorControls,
    #[serde(default)]
    pub color_controls: SensorControls,
    pub color: StreamProfile,
    pub depth: StreamProfile,
}

/// How librealsense reaches a RealSense device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RealSenseTransport {
    /// USB, found by the SDK's default device enumeration (the wrist D405s).
    #[default]
    Usb,
    /// Ethernet, found by DDS discovery (the D555). Needs a librealsense built
    /// with DDS and an owner address to bind discovery to.
    Dds,
}

impl VisionConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading vision config {}", path.display()))?;
        let mut config: Self = toml::from_str(&text)
            .with_context(|| format!("parsing vision config {}", path.display()))?;
        // Precedence contract: env beats file config.
        if let Ok(root) = std::env::var("TATBOT_VISIOND_RECORD_ROOT") {
            if !root.is_empty() {
                config.session.record_root = root;
            }
        }
        config.validate().map_err(anyhow::Error::msg)?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err(format!(
                "unsupported vision config schema {}",
                self.schema_version
            ));
        }
        if self.session.queue_capacity == 0 {
            return Err("session.queue_capacity must be positive".into());
        }
        if !(0.0..=1000.0).contains(&self.sync.max_pairwise_skew_ms)
            || self.sync.max_pairwise_skew_ms == 0.0
        {
            return Err("sync.max_pairwise_skew_ms must be positive and <= 1000".into());
        }

        let mut names = HashSet::new();
        let mut serials = HashSet::new();
        for camera in &self.cameras.realsense {
            validate_name(&camera.name)?;
            if !names.insert(camera.name.clone()) {
                return Err(format!("duplicate camera name {}", camera.name));
            }
            if camera.serial.trim().is_empty() {
                return Err(format!("{} serial must not be empty", camera.name));
            }
            if !serials.insert(&camera.serial) {
                return Err(format!("duplicate RealSense serial {}", camera.serial));
            }
            if camera.arm.as_deref().is_some_and(|arm| {
                arm.len() > 64
                    || !arm.bytes().next().is_some_and(|c| c.is_ascii_alphabetic())
                    || !arm
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
            }) {
                return Err(format!("{} has an invalid arm ID", camera.name));
            }
            if let Some(role) = &camera.owner_role {
                validate_name(role)?;
            }
            if !camera.role.is_empty() {
                validate_name(&camera.role)?;
            }
            if !camera.group.is_empty() {
                validate_name(&camera.group)?;
            }
            camera.validate_device_settings()?;
            camera.validate_streams()?;
        }
        Ok(())
    }

    /// Validate the complete selection before replacing the camera list. A
    /// misspelled, duplicate or cross-group request never falls back to all.
    pub fn select_realsense(
        &mut self,
        group: Option<&str>,
        sensors: &[String],
    ) -> Result<(), String> {
        let candidates: Vec<_> = self
            .cameras
            .realsense
            .iter()
            .filter(|camera| group.is_none_or(|group| camera.group == group))
            .collect();
        let mut requested = HashSet::new();
        for sensor in sensors {
            if !requested.insert(sensor) {
                return Err(format!("duplicate RealSense selection {sensor}"));
            }
            if !candidates.iter().any(|camera| camera.name == *sensor) {
                return Err(format!(
                    "RealSense {sensor} is absent from the selected capture group"
                ));
            }
        }
        let selected: Vec<_> = candidates
            .into_iter()
            .filter(|camera| sensors.is_empty() || requested.contains(&camera.name))
            .cloned()
            .collect();
        if selected.is_empty() {
            return Err("capture-realsense-all selected no RealSense cameras".into());
        }
        self.cameras.realsense = selected;
        Ok(())
    }

    /// Give every selected DDS camera the owner's camera-LAN address. A DDS
    /// camera without one, or an address with no DDS camera to bind, refuses:
    /// discovery on every interface can answer on the wrong route.
    pub fn bind_dds_address(&mut self, address: Option<IpAddr>) -> Result<(), String> {
        let dds = |camera: &&mut RealSenseConfig| camera.transport == RealSenseTransport::Dds;
        let mut bound = 0;
        for camera in self.cameras.realsense.iter_mut().filter(|camera| dds(camera)) {
            let Some(address) = address else {
                return Err(format!(
                    "{} is a DDS camera: state this host's camera-LAN address with --dds-address",
                    camera.name
                ));
            };
            camera.dds_address = Some(address);
            bound += 1;
        }
        if bound == 0 && address.is_some() {
            return Err("--dds-address given but no DDS camera is selected".into());
        }
        Ok(())
    }

    pub fn sensor_names(&self) -> impl Iterator<Item = &str> {
        self.cameras
            .realsense
            .iter()
            .map(|camera| camera.name.as_str())
    }
}

impl RealSenseConfig {
    fn validate_device_settings(&self) -> Result<(), String> {
        for (name, value) in [
            ("visual_preset", self.visual_preset),
            ("laser_power", self.laser_power),
            ("depth_units_m", self.depth_units_m),
        ] {
            if value.is_some_and(|value| !value.is_finite()) {
                return Err(format!("{} {name} must be finite", self.name));
            }
        }
        if self.depth_units_m.is_some_and(|value| value <= 0.0) {
            return Err(format!("{} depth_units_m must be positive", self.name));
        }
        for controls in [&self.depth_controls, &self.color_controls] {
            let has_auto_controls = controls.auto_gain_limit.is_some()
                || controls.auto_exposure_limit_us.is_some()
                || controls.auto_exposure_roi.is_some();
            let valid_exposure = controls.exposure_us.is_none_or(|us| {
                us.is_finite() && us > 0.0 && controls.auto_exposure == Some(false)
            });
            let valid_gain = controls.gain.is_none_or(|gain| {
                gain.is_finite()
                    && gain >= 0.0
                    && controls.auto_exposure != Some(true)
                    && !has_auto_controls
            });
            let valid_ae_limit = controls.auto_exposure_limit_us.is_none_or(|us| {
                us.is_finite() && us > 0.0 && controls.auto_exposure != Some(false)
            });
            let valid_gain_limit = controls.auto_gain_limit.is_none_or(|gain| {
                gain.is_finite()
                    && (16.0..=248.0).contains(&gain)
                    && controls.auto_exposure != Some(false)
            });
            let valid_roi = controls.auto_exposure_roi.is_none_or(|[x0, y0, x1, y1]| {
                [x0, y0, x1, y1].iter().all(|v| v.is_finite())
                    && 0.0 <= x0
                    && x0 < x1
                    && x1 <= 1.0
                    && 0.0 <= y0
                    && y0 < y1
                    && y1 <= 1.0
                    && controls.auto_exposure != Some(false)
            });
            if !valid_exposure
                || !valid_gain
                || !valid_ae_limit
                || !valid_gain_limit
                || !valid_roi
            {
                return Err(format!(
                    "{} invalid sensor controls; manual exposure requires auto_exposure=false, manual gain cannot pair with auto_exposure=true or auto limits/ROI, and auto limits/ROI require auto_exposure!=false",
                    self.name
                ));
            }
        }
        Ok(())
    }

    fn validate_streams(&self) -> Result<(), String> {
        if self.color.stream != "color" || self.depth.stream != "depth" {
            return Err(format!("{} must define color and depth streams", self.name));
        }
        realsense_fps(&self.color)?;
        realsense_fps(&self.depth)?;
        if !matches!(
            self.color.format,
            PixelFormat::Yuyv | PixelFormat::Rgb8 | PixelFormat::Bgr8
        ) {
            return Err(format!(
                "{} cannot capture {:?} color (expected YUYV, RGB8 or BGR8)",
                self.name, self.color.format
            ));
        }
        if self.depth.format != PixelFormat::Z16 {
            return Err(format!("{} depth must be Z16", self.name));
        }
        Ok(())
    }
}

pub(crate) fn realsense_fps(profile: &StreamProfile) -> Result<usize, String> {
    profile.validate()?;
    if profile.fps_num % profile.fps_den != 0 {
        return Err(format!(
            "RealSense {} stream requires whole FPS, got {}/{}",
            profile.stream, profile.fps_num, profile.fps_den
        ));
    }
    Ok((profile.fps_num / profile.fps_den) as usize)
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err("camera name must not be empty".into());
    }
    if name.chars().any(|character| {
        !(character.is_ascii_alphanumeric() || character == '_' || character == '-')
    }) {
        return Err(format!("invalid camera name {name}"));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    /// False, with a note, in a checkout that omits the deployment's `rel`
    /// (the public export): a test that reads it returns early there.
    pub(crate) fn deployed(rel: &str) -> bool {
        let present = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel).is_file();
        if !present {
            eprintln!("skipped: needs the deployment's {rel}");
        }
        present
    }

    // The public example registry loads, and the registry flexes to one
    // camera or none without code changes.
    #[test]
    fn example_registry_loads_and_validates() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.example.toml");
        let config = VisionConfig::load(path).expect("example config must load");
        assert!(!config.cameras.realsense.is_empty());
    }

    #[test]
    fn rejects_color_formats_the_realsense_backend_cannot_request() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.example.toml");
        let mut config = VisionConfig::load(path).unwrap();
        for format in [PixelFormat::H264, PixelFormat::Jpeg, PixelFormat::Y8] {
            config.cameras.realsense[0].color.format = format;
            assert!(config.validate().is_err(), "accepted {format:?} for capture");
        }
    }

    #[test]
    fn realsense_stream_rates_must_be_exact_whole_frames_per_second() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.example.toml");
        let mut config = VisionConfig::load(path).unwrap();
        config.cameras.realsense[0].color.fps_num = 60;
        config.cameras.realsense[0].color.fps_den = 2;
        config.validate().unwrap();

        config.cameras.realsense[0].depth.fps_num = 30_000;
        config.cameras.realsense[0].depth.fps_den = 1001;
        assert!(config.validate().is_err(), "depth would request 29 FPS");
        config.cameras.realsense[0].depth.fps_num = 30;
        config.cameras.realsense[0].depth.fps_den = 1;
        config.cameras.realsense[0].color.fps_num = 1;
        assert!(config.validate().is_err(), "color would request 0 FPS");
    }

    #[test]
    fn registry_accepts_one_camera_or_none() {
        let empty: VisionConfig =
            toml::from_str("schema_version = 1\n[sync]\n[cameras]\n").expect("empty registry parses");
        empty.validate().expect("empty registry validates");
        assert_eq!(empty.sensor_names().count(), 0);
        let toml = r#"
            schema_version = 1
            [sync]
            [[cameras.realsense]]
            name = "solo"
            serial = "000000000001"
            [cameras.realsense.color]
            stream = "color"
            width = 640
            height = 480
            fps_num = 30
            fps_den = 1
            format = "rgb8"
            [cameras.realsense.depth]
            stream = "depth"
            width = 640
            height = 480
            fps_num = 30
            fps_den = 1
            format = "z16"
        "#;
        let config: VisionConfig = toml::from_str(toml).expect("one-camera registry parses");
        config.validate().expect("one-camera registry validates");
        assert_eq!(config.sensor_names().collect::<Vec<_>>(), ["solo"]);
    }

    #[test]
    fn deployed_overhead_depth_profile_states_measured_controls() {
        if !deployed("config/vision.toml") {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.toml");
        let config = VisionConfig::load(path).expect("deployed config must load");
        let camera = config
            .cameras
            .realsense
            .iter()
            .find(|camera| camera.group == "overhead-depth")
            .expect("fixed overhead group");
        assert_eq!(camera.role, "surface_overhead");
        assert_eq!((camera.color.width, camera.color.height), (1280, 720));
        assert_eq!((camera.depth.width, camera.depth.height), (640, 360));
        assert_eq!(camera.visual_preset, Some(0.0));
        assert_eq!(camera.laser_power, Some(150.0));
        assert_eq!(camera.depth_units_m, Some(0.001));
        assert_eq!(camera.transport, RealSenseTransport::Dds);
    }

    #[test]
    fn dds_cameras_bind_only_to_a_stated_owner_address() {
        if !deployed("config/vision.toml") {
            return;
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.toml");
        let source = VisionConfig::load(path).unwrap();
        let address: IpAddr = "192.0.2.52".parse().unwrap();

        let mut overhead = source.clone();
        overhead.select_realsense(Some("overhead-depth"), &[]).unwrap();
        let refused = overhead.clone().bind_dds_address(None).unwrap_err();
        assert!(refused.contains("--dds-address"), "{refused}");
        overhead.bind_dds_address(Some(address)).unwrap();
        assert!(
            overhead
                .cameras
                .realsense
                .iter()
                .all(|camera| camera.dds_address == Some(address))
        );

        let mut wrists = source.clone();
        wrists.select_realsense(Some("d405"), &[]).unwrap();
        assert!(
            wrists
                .cameras
                .realsense
                .iter()
                .all(|camera| camera.transport == RealSenseTransport::Usb)
        );
        assert!(wrists.clone().bind_dds_address(Some(address)).is_err());
        wrists.bind_dds_address(None).unwrap();
        assert!(
            wrists
                .cameras
                .realsense
                .iter()
                .all(|camera| camera.dds_address.is_none())
        );
    }

    #[test]
    fn owner_selection_is_exact_and_keeps_physical_metadata() {
        if !deployed("config/vision.toml") {
            return;
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.toml");
        let source = VisionConfig::load(path).unwrap();
        // Both D405s ride camera modules on the xArm's hub since 2026-12-18.
        let wrist = |role: &str| {
            source
                .cameras
                .realsense
                .iter()
                .find(|c| c.role == role)
                .unwrap()
        };
        let (two, one) = (wrist("wrist_2"), wrist("wrist_1"));
        assert_ne!(two.serial, one.serial);
        for camera in [two, one] {
            let mut config = source.clone();
            config
                .select_realsense(Some("d405"), std::slice::from_ref(&camera.name))
                .unwrap();
            assert_eq!(config.cameras.realsense.len(), 1);
            assert_eq!(config.cameras.realsense[0].serial, camera.serial);
            assert_eq!(config.cameras.realsense[0].arm, camera.arm);
            assert_eq!(config.cameras.realsense[0].owner_role, camera.owner_role);
        }
        for (group, selection) in [
            ("d405", vec!["missing".into()]),
            ("overhead-depth", vec![one.name.clone()]),
            ("d405", vec![one.name.clone(), one.name.clone()]),
            ("missing", vec![]),
        ] {
            let mut config = source.clone();
            assert!(config.select_realsense(Some(group), &selection).is_err());
            assert_eq!(
                config.cameras.realsense.len(),
                source.cameras.realsense.len()
            );
        }
        let mut config = source;
        config.select_realsense(Some("d405"), &[]).unwrap();
        assert_eq!(config.cameras.realsense.len(), 2);
    }

    #[test]
    fn physical_identity_and_device_aliases_are_validated() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.example.toml");
        let mut config = VisionConfig::load(path).unwrap();
        config.cameras.realsense[0].arm = Some("third_arm".into());
        assert!(config.validate().is_ok());
        config.cameras.realsense[0].arm = Some("../other".into());
        assert!(config.validate().is_err());
        config.cameras.realsense[0].arm = None;
        assert!(config.validate().is_ok());
        let mut alias = config.cameras.realsense[0].clone();
        alias.name = "duplicate-device".into();
        config.cameras.realsense.push(alias);
        assert!(
            config
                .validate()
                .unwrap_err()
                .contains("duplicate RealSense serial")
        );
    }
    #[test]
    fn manual_sensor_controls_require_explicit_exposure_mode() {
        if !deployed("config/vision.toml") {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.toml");
        let mut config = VisionConfig::load(path).unwrap();
        config.cameras.realsense[0].depth_controls.exposure_us = Some(1000.0);
        assert!(config.validate().is_err());
        config.cameras.realsense[0].depth_controls.auto_exposure = Some(false);
        config.cameras.realsense[0].depth_controls.auto_gain_limit = None;
        config.cameras.realsense[0].depth_controls.auto_exposure_roi = None;
        assert!(config.validate().is_ok());
        config.cameras.realsense[0].depth_controls.gain = Some(f32::NAN);
        assert!(config.validate().is_err());
    }

    #[test]
    fn auto_exposure_roi_and_limits_are_validated_and_deployed_for_wrist_d405s() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.example.toml");
        let base = VisionConfig::load(path).unwrap();

        let mut ok = base.clone();
        ok.cameras.realsense[0].depth_controls = SensorControls {
            auto_exposure: Some(true),
            auto_gain_limit: Some(48.0),
            auto_exposure_limit_us: Some(20_000.0),
            auto_exposure_roi: Some([0.35, 0.20, 0.55, 0.75]),
            ..Default::default()
        };
        assert!(ok.validate().is_ok());

        for bad in [
            SensorControls {
                auto_exposure: Some(false),
                auto_gain_limit: Some(48.0),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_gain_limit: Some(10.0),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_gain_limit: Some(f32::NAN),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_exposure_limit_us: Some(0.0),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_exposure_roi: Some([0.6, 0.2, 0.5, 0.7]),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_exposure_roi: Some([-0.1, 0.2, 0.5, 0.7]),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                auto_exposure_roi: Some([0.2, 0.2, f64::INFINITY, 0.7]),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                gain: Some(40.0),
                ..Default::default()
            },
            SensorControls {
                auto_exposure: Some(true),
                gain: Some(40.0),
                auto_gain_limit: Some(48.0),
                auto_exposure_roi: Some([0.35, 0.20, 0.55, 0.75]),
                ..Default::default()
            },
            SensorControls {
                gain: Some(40.0),
                auto_exposure_roi: Some([0.35, 0.20, 0.55, 0.75]),
                ..Default::default()
            },
            SensorControls {
                gain: Some(40.0),
                auto_gain_limit: Some(48.0),
                ..Default::default()
            },
        ] {
            let mut candidate = base.clone();
            candidate.cameras.realsense[0].depth_controls = bad;
            assert!(candidate.validate().is_err());
        }

        if deployed("config/vision.toml") {
            let deployed_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/vision.toml");
            let deployed_cfg = VisionConfig::load(deployed_path).unwrap();
            let w1 = deployed_cfg
                .cameras
                .realsense
                .iter()
                .find(|c| c.role == "wrist_1")
                .unwrap();
            let w2 = deployed_cfg
                .cameras
                .realsense
                .iter()
                .find(|c| c.role == "wrist_2")
                .unwrap();
            assert_eq!(w1.depth_controls.auto_exposure, Some(true));
            assert_eq!(w1.depth_controls.auto_gain_limit, Some(34.0));
            assert_eq!(
                w1.depth_controls.auto_exposure_roi,
                Some([0.35, 0.20, 0.55, 0.75])
            );
            assert_eq!(w2.depth_controls.auto_exposure, Some(true));
            assert_eq!(w2.depth_controls.auto_gain_limit, Some(34.0));
            assert_eq!(
                w2.depth_controls.auto_exposure_roi,
                Some([0.45, 0.20, 0.65, 0.75])
            );
        }
    }
}
