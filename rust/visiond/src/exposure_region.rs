//! Where a wrist camera measures its exposure: vision.toml's region, or the
//! fitted tool's own (`wrist_exposure_roi` in its datasheet).
//!
//! The usual region lies beside a pen's tip. An ultrasound probe's black body
//! fills most of it, which brightened the picture until the stickers bleached
//! and a scan lost them. `tatbot ros cartridge fit` writes the tool on the arm
//! into the ROS owner's `cartridge-<arm>.json`, so this looks at that file.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::config::{RealSenseConfig, valid_region};

const WHOLE_PICTURE: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

#[derive(Deserialize)]
struct Fitted {
    schema: String,
    arm: String,
    tool_id: String,
}

#[derive(Deserialize)]
struct Datasheet {
    #[serde(default)]
    wrist_exposure_roi: BTreeMap<String, [f64; 4]>,
}

pub struct ExposureRegion {
    record: PathBuf,
    tools: PathBuf,
    arm: String,
    role: String,
    usual: [f64; 4],
    /// The record's time when it was last read.
    read: Option<SystemTime>,
    told: Option<[f64; 4]>,
}

impl ExposureRegion {
    /// None for a camera on no arm: no tool stands in its picture.
    pub fn of(camera: &RealSenseConfig, calib: &Path, tools: &Path) -> Option<Self> {
        let arm = camera.arm.clone()?;
        Some(Self {
            record: calib.join(format!("cartridge-{arm}.json")),
            tools: tools.into(),
            arm,
            role: camera.role.clone(),
            usual: camera.depth_controls.auto_exposure_roi.unwrap_or(WHOLE_PICTURE),
            read: None,
            told: None,
        })
    }

    /// The region to set now: once at the start, then whenever a fitted tool
    /// changes it. Cheap enough to ask for every frame.
    pub fn change(&mut self) -> Option<[f64; 4]> {
        let written = fs::metadata(&self.record).and_then(|record| record.modified()).ok();
        // The record is away for a moment while it is replaced: the last tool
        // stays on. Without one at the start, vision.toml decides.
        if self.told.is_some() && (written.is_none() || written == self.read) {
            return None;
        }
        self.read = written;
        let region = match written.map(|_| self.fitted()) {
            Some(Ok((tool, region))) => {
                tracing::info!(camera = %self.role, tool, ?region, "exposure region of the fitted tool");
                region
            }
            Some(Err(error)) => {
                let region = self.told.unwrap_or(self.usual);
                tracing::warn!(camera = %self.role, ?region, "exposure region kept: {error:#}");
                region
            }
            None => {
                tracing::warn!(camera = %self.role, region = ?self.usual, "no fitted tool recorded in {}", self.record.display());
                self.usual
            }
        };
        (self.told.replace(region) != Some(region)).then_some(region)
    }

    fn fitted(&self) -> Result<(String, [f64; 4])> {
        let text = fs::read(&self.record).with_context(|| self.record.display().to_string())?;
        let fitted: Fitted =
            serde_json::from_slice(&text).with_context(|| self.record.display().to_string())?;
        ensure!(
            fitted.schema == "tatbot.cartridge-fit/1" && fitted.arm == self.arm,
            "{} is not the {} arm's fitted tool",
            self.record.display(),
            self.arm
        );
        let sheet = self.tools.join(format!("{}.yaml", fitted.tool_id));
        let text = fs::read(&sheet).with_context(|| sheet.display().to_string())?;
        let datasheet: Datasheet =
            serde_yaml::from_slice(&text).with_context(|| sheet.display().to_string())?;
        let region = datasheet.wrist_exposure_roi.get(&self.role).copied();
        ensure!(
            region.is_none_or(valid_region),
            "{}: wrist_exposure_roi {region:?} is not [min_x, min_y, max_x, max_y] within 0 to 1",
            sheet.display()
        );
        Ok((fitted.tool_id, region.unwrap_or(self.usual)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VisionConfig;

    /// A scan lost its stickers to bleaching (2026-12-29): with a probe fitted
    /// both wrist cameras measure above its head, and beside the pen again
    /// once a pen is back, the cameras running on.
    #[test]
    fn a_fitted_probe_moves_the_exposure_region_and_a_pen_moves_it_back() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let config = VisionConfig::load(repo.join("rust/visiond/config/vision.example.toml")).unwrap();
        let calib = tempfile::tempdir().unwrap();
        let record = calib.path().join("cartridge-xarm.json");
        // As scripts/lib/cartridge_fit.py replaces it: the old one is moved
        // away first, so for a moment there is none.
        let away = || fs::rename(&record, calib.path().join("replaced")).unwrap();
        let fit = |tool: &str, second: u64| {
            let text = format!(r#"{{"schema": "tatbot.cartridge-fit/1", "arm": "xarm", "tool_id": "{tool}", "tips": {{}}}}"#);
            fs::write(&record, text).unwrap();
            let time = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(second);
            fs::File::options().write(true).open(&record).unwrap().set_modified(time).unwrap();
        };
        let (above_the_probe, beside_the_pen) = (Some([0.30, 0.04, 0.70, 0.33]), Some([0.35, 0.20, 0.55, 0.75]));
        for mut camera in config.cameras.realsense {
            camera.depth_controls.auto_exposure_roi = beside_the_pen;
            let mut region = ExposureRegion::of(&camera, calib.path(), &repo.join("config/tools")).unwrap();
            fit("eagleview-dual-convex", 1);
            assert_eq!(region.change(), above_the_probe);
            assert_eq!(region.change(), None);
            away();
            assert_eq!(region.change(), None);
            fit("lutin-7rl", 2);
            assert_eq!(region.change(), beside_the_pen);
            fit("kasimir-felt-marker", 3);
            assert_eq!(region.change(), None);
            fit("eagleview-dual-linear", 4);
            assert_eq!(region.change(), above_the_probe);
            fit("a-tool-without-a-datasheet", 5);
            assert_eq!(region.change(), None);
        }
    }
}
