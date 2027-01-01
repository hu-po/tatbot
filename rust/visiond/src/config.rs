use std::{collections::HashSet, net::IpAddr, path::Path};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::{PixelFormat, StreamProfile};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub schema_version: u32,
    #[serde(default)]
    pub session: SessionConfig,
    pub cameras: CamerasConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfig {
    #[serde(default = "default_record_root")]
    pub record_root: String,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            record_root: default_record_root(),
        }
    }
}

fn default_record_root() -> String {
    "/tmp/tatbot-vision-recordings".to_string()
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
    /// The colour camera's frame in the arm's URDF. It goes out with the frames,
    /// depth's too, which is aligned to colour.
    #[serde(default)]
    pub optical_frame: Option<String>,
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
            let valid_roi = controls.auto_exposure_roi.is_none_or(|region| {
                valid_region(region) && controls.auto_exposure != Some(false)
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

/// `[min_x, min_y, max_x, max_y]` as fractions of the picture.
pub(crate) fn valid_region([x0, y0, x1, y1]: [f64; 4]) -> bool {
    0.0 <= x0 && x0 < x1 && x1 <= 1.0 && 0.0 <= y0 && y0 < y1 && y1 <= 1.0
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
