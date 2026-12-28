//! AprilTag detection and vision-only rigid EE tracking.
//!
//! This feature is deliberately independent of arm kinematics. The only
//! inputs are synchronized decoded frames, a camera calibration bundle, the
//! language-neutral fiducial inventory, and a calibrated wrist layout.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result};
use apriltag::{Detection, Detector, Family, Image, pose::TagParams};
use nalgebra::{
    DMatrix, DVector, Isometry3, Matrix3, Matrix4, Point3, SMatrix, Translation3, UnitQuaternion,
    Vector2, Vector3,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CalibrationBundle, CameraCalibration, PixelFormat, RecordedPayload, SynchronizedFrameSet,
};

const SUPPORTED_INVENTORY_SCHEMA: u32 = 2;
const SUPPORTED_LAYOUT_SCHEMA: u32 = 2;
fn tag_family(name: &str) -> Result<Family> {
    match name {
        "apriltag_16h5" => Ok(Family::tag_16h5()),
        "apriltag_36h11" => Ok(Family::tag_36h11()),
        _ => anyhow::bail!("unsupported fiducial family {name}"),
    }
}

fn family_capacity(name: &str) -> Result<usize> {
    match name {
        "apriltag_16h5" => Ok(30),
        "apriltag_36h11" => Ok(587),
        _ => anyhow::bail!("unsupported fiducial family {name}"),
    }
}
const CORNER_SIGNS: [[f64; 2]; 4] = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]];

#[derive(Debug, Clone, Deserialize)]
pub struct DetectorProfile {
    #[serde(default = "one")]
    pub scale: f64,
    #[serde(default = "default_min_side")]
    pub min_side_px: f64,
    #[serde(default = "enabled")]
    pub corner_refinement: bool,
    #[serde(default = "one")]
    pub quad_decimate: f64,
}

fn one() -> f64 {
    1.0
}

fn default_min_side() -> f64 {
    12.0
}

fn enabled() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct TargetSpec {
    #[serde(default)]
    pub family: String,
    pub role: String,
    pub ids: Vec<usize>,
    /// The black edge of every id `edge_m_by_id` does not name.
    pub edge_m: f64,
    /// The black edges of the ids whose edge differs from `edge_m`: one rigid target can carry tags of several
    /// sizes. A key that is not a decimal id fails to parse.
    #[serde(default)]
    pub edge_m_by_id: BTreeMap<usize, f64>,
    /// Read by the Python exporter (scripts/vision/export_wrist_tags.py); kept so the loader still rejects a non-path.
    pub layout: Option<PathBuf>,
    pub parent_frame: Option<String>,
    pub minimum_acquisition_ids: Option<usize>,
    pub ambiguity_group: Option<String>,
    pub minimum_calibration_observations: Option<usize>,
    pub minimum_calibration_poses_per_id: Option<usize>,
    pub max_calibration_corner_px: Option<f64>,
    pub max_calibration_residual_mm: Option<f64>,
    pub max_calibration_parent_distance_mm: Option<f64>,
}

impl TargetSpec {
    /// One tag's black edge: its own in `edge_m_by_id`, else `edge_m`.
    pub fn edge_of(&self, id: usize) -> f64 {
        self.edge_m_by_id.get(&id).copied().unwrap_or(self.edge_m)
    }
}

#[derive(Debug, Clone, Deserialize)]
struct PrintingConfig {
    #[serde(default)]
    spare_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct InventoryFile {
    schema_version: u32,
    family: String,
    #[serde(default)]
    detector: BTreeMap<String, DetectorProfile>,
    targets: BTreeMap<String, TargetSpec>,
    #[serde(default)]
    printing: Option<PrintingConfig>,
}

#[derive(Debug, Clone)]
pub struct FiducialInventory {
    pub detector: BTreeMap<String, DetectorProfile>,
    pub targets: BTreeMap<String, TargetSpec>,
    pub inventory_hash: String,
    pub source: PathBuf,
}

type TagOwners<'a> = BTreeMap<usize, Vec<(&'a str, Option<&'a str>)>>;

impl FiducialInventory {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut raw: InventoryFile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        if ![1, SUPPORTED_INVENTORY_SCHEMA].contains(&raw.schema_version) {
            anyhow::bail!(
                "unsupported fiducial inventory schema {}",
                raw.schema_version
            );
        }
        let capacity = family_capacity(&raw.family)?;
        normalize_target_families(&mut raw)?;
        if raw.targets.is_empty() {
            anyhow::bail!("fiducial inventory has no targets");
        }
        validate_detector_profiles(&raw.detector)?;
        let owners = validate_targets(&raw.targets)?;
        validate_duplicate_ids(&raw.targets, &owners)?;
        validate_spare_ids(raw.printing.as_ref(), capacity, &owners)?;
        Ok(Self {
            detector: raw.detector,
            targets: raw.targets,
            inventory_hash: hex::encode(Sha256::digest(&bytes)),
            source: path.to_path_buf(),
        })
    }

    pub fn target(&self, name: &str) -> Result<&TargetSpec> {
        self.targets
            .get(name)
            .with_context(|| format!("{} has no target {name}", self.source.display()))
    }
}

fn normalize_target_families(raw: &mut InventoryFile) -> Result<()> {
    for (name, target) in &mut raw.targets {
        if target.family.is_empty() && raw.schema_version == 1 {
            target.family.clone_from(&raw.family);
        }
        let capacity = family_capacity(&target.family)
            .with_context(|| format!("target {name} must explicitly name a supported family"))?;
        anyhow::ensure!(
            target.ids.iter().all(|id| *id < capacity),
            "target {name} ids exceed family capacity"
        );
    }
    Ok(())
}

fn validate_detector_profiles(detector: &BTreeMap<String, DetectorProfile>) -> Result<()> {
    for name in ["calibration", "live"] {
        let profile = detector
            .get(name)
            .with_context(|| format!("fiducial inventory has no detector profile {name}"))?;
        if !profile.scale.is_finite()
            || !(0.0 < profile.scale && profile.scale <= 1.0)
            || !profile.min_side_px.is_finite()
            || profile.min_side_px <= 0.0
            || !profile.quad_decimate.is_finite()
            || profile.quad_decimate <= 0.0
        {
            anyhow::bail!("invalid fiducial detector profile {name}");
        }
    }
    Ok(())
}

fn validate_targets(targets: &BTreeMap<String, TargetSpec>) -> Result<TagOwners<'_>> {
    let mut owners = TagOwners::new();
    for (name, target) in targets {
        validate_target_spec(name, target)?;
        for id in &target.ids {
            owners
                .entry(*id)
                .or_default()
                .push((name, target.ambiguity_group.as_deref()));
        }
    }
    Ok(owners)
}

fn validate_target_spec(name: &str, target: &TargetSpec) -> Result<()> {
    if target.ids.is_empty()
        || target.edge_m <= 0.0
        || !target.edge_m.is_finite()
        || target.ids.iter().collect::<BTreeSet<_>>().len() != target.ids.len()
        || target
            .parent_frame
            .as_ref()
            .is_some_and(|frame| frame.trim().is_empty())
    {
        anyhow::bail!("invalid fiducial target {name}");
    }
    if target.role == "rigid_ee" && target.parent_frame.is_none() {
        anyhow::bail!("fiducial target {name} has no parent_frame");
    }
    for (id, edge) in &target.edge_m_by_id {
        anyhow::ensure!(
            target.ids.contains(id),
            "edge_m_by_id of {name} names {id}, which is not one of its ids"
        );
        anyhow::ensure!(
            edge.is_finite() && *edge > 0.0,
            "edge_m_by_id of {name} gives {id} an edge that is not a positive length"
        );
    }
    if target
        .minimum_acquisition_ids
        .is_some_and(|count| count == 0 || count > target.ids.len())
    {
        anyhow::bail!("invalid minimum acquisition count for {name}");
    }
    if target
        .minimum_calibration_observations
        .is_some_and(|count| count < 4)
        || target
            .minimum_calibration_poses_per_id
            .is_some_and(|count| count < 2)
        || target
            .max_calibration_corner_px
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        || target
            .max_calibration_residual_mm
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        || target
            .max_calibration_parent_distance_mm
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
    {
        anyhow::bail!("invalid calibration quality gate for {name}");
    }
    Ok(())
}

fn validate_duplicate_ids(
    targets: &BTreeMap<String, TargetSpec>,
    owners: &TagOwners<'_>,
) -> Result<()> {
    for (id, matches) in owners {
        if matches.len() < 2 {
            continue;
        }
        for family in matches.iter().map(|(name, _)| &targets[*name].family) {
            let instances: Vec<_> = matches
                .iter()
                .filter(|(name, _)| &targets[*name].family == family)
                .collect();
            let groups: BTreeSet<_> = instances.iter().map(|(_, group)| *group).collect();
            if instances.len() > 1 && (groups.len() != 1 || groups.contains(&None)) {
                anyhow::bail!("id {id} is duplicated without one ambiguity_group");
            }
        }
    }
    Ok(())
}

fn validate_spare_ids(
    printing: Option<&PrintingConfig>,
    capacity: usize,
    owners: &TagOwners<'_>,
) -> Result<()> {
    let spare_ids = printing
        .map(|value| value.spare_ids.as_slice())
        .unwrap_or(&[]);
    if spare_ids
        .iter()
        .any(|id| *id >= capacity || owners.contains_key(id))
        || spare_ids.iter().collect::<BTreeSet<_>>().len() != spare_ids.len()
    {
        anyhow::bail!("spare fiducial ids overlap mounted targets or each other");
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
struct LayoutEntry {
    ee_from_tag: [[f64; 4]; 4],
    /// The tag's black edge, written only when the inventory gives it its own (`edge_m_by_id`).
    edge_m: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct LayoutFile {
    schema_version: u32,
    calibration_status: String,
    inventory_hash: String,
    target_ids: Vec<usize>,
    /// The target's `edge_m`: the edge of every tag whose entry states none.
    edge_m: f64,
    parent_frame: String,
    tags: BTreeMap<String, LayoutEntry>,
}

#[derive(Debug, Clone)]
pub struct WristLayout {
    pub family: String,
    pub require_family_ids: BTreeSet<usize>,
    pub calibration_status: String,
    /// The black edge of every tag `edge_m_by_id` does not name.
    pub edge_m: f64,
    /// The black edges of the tags whose edge differs from `edge_m`.
    pub edge_m_by_id: BTreeMap<usize, f64>,
    pub ee_from_tag: BTreeMap<usize, Isometry3<f64>>,
    pub parent_frame: String,
    pub layout_hash: String,
    pub inventory_hash: String,
}

impl WristLayout {
    /// The layout at `path`, for the end-effector target whose ids it lists.
    pub fn load(
        path: impl AsRef<Path>,
        inventory: &FiducialInventory,
        allow_pending: bool,
    ) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let raw: LayoutFile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        let target = inventory
            .targets
            .iter()
            .find(|(_, spec)| spec.role == "rigid_ee" && spec.ids == raw.target_ids)
            .map(|(name, _)| name.clone())
            .with_context(|| {
                format!(
                    "no end-effector target in the inventory has the ids {:?} of {}",
                    raw.target_ids,
                    path.display()
                )
            })?;
        Self::load_target(path, inventory, &target, allow_pending)
    }

    /// The same rigid multiview estimator can track an independently measured
    /// paper layout. Its IDs must be unambiguous while the wrist is visible.
    pub fn load_target(
        path: impl AsRef<Path>,
        inventory: &FiducialInventory,
        target: &str,
        allow_pending: bool,
    ) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let raw: LayoutFile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        let wrist = inventory.target(target)?;
        if wrist.role != "rigid_ee" {
            anyhow::ensure!(
                wrist.role == "rigid_target",
                "paper tracking requires a rigid_target inventory entry"
            );
            anyhow::ensure!(
                wrist.ids.len() >= 2,
                "paper acquisition requires at least two tags"
            );
            anyhow::ensure!(
                inventory.targets.iter().all(|(name, other)| name == target
                    || other.ids.iter().all(|id| !wrist.ids.contains(id))),
                "paper tracking IDs overlap another visible inventory target"
            );
        }
        if raw.schema_version != SUPPORTED_LAYOUT_SCHEMA {
            anyhow::bail!("unsupported wrist layout schema {}", raw.schema_version);
        }
        if !allow_pending && raw.calibration_status != "calibrated" {
            anyhow::bail!("wrist layout is {}, not calibrated", raw.calibration_status);
        }
        if raw.inventory_hash != inventory.inventory_hash {
            anyhow::bail!("wrist layout inventory hash is stale");
        }
        let expected_parent = wrist
            .parent_frame
            .as_deref()
            .context("wrist target has no parent_frame")?;
        if raw.parent_frame != expected_parent {
            anyhow::bail!(
                "wrist layout parent frame {} differs from inventory {}",
                raw.parent_frame,
                expected_parent
            );
        }
        if (raw.edge_m - wrist.edge_m).abs() > 1e-9 {
            anyhow::bail!("wrist layout edge differs from inventory");
        }
        let expected: BTreeSet<_> = wrist.ids.iter().copied().collect();
        if raw.target_ids != wrist.ids {
            anyhow::bail!("wrist layout ids differ from inventory");
        }
        let mut ee_from_tag = BTreeMap::new();
        let mut edge_m_by_id = BTreeMap::new();
        for (text, entry) in raw.tags {
            let id: usize = text
                .parse()
                .with_context(|| format!("invalid tag id {text}"))?;
            ee_from_tag.insert(id, isometry_from_array(entry.ee_from_tag)?);
            if let Some(edge_m) = entry.edge_m {
                edge_m_by_id.insert(id, edge_m);
            }
        }
        if ee_from_tag.keys().copied().collect::<BTreeSet<_>>() != expected
            && !(allow_pending
                && raw.calibration_status == "pending_recalibration"
                && ee_from_tag.is_empty())
        {
            anyhow::bail!("wrist layout transform ids differ from inventory");
        }
        let layout = Self {
            family: wrist.family.clone(),
            require_family_ids: wrist.ids.iter().copied().filter(|id| inventory.targets.values()
                .any(|other| other.family != wrist.family && other.ids.contains(id))).collect(),
            calibration_status: raw.calibration_status,
            edge_m: raw.edge_m,
            edge_m_by_id,
            ee_from_tag,
            parent_frame: raw.parent_frame,
            layout_hash: hex::encode(Sha256::digest(&bytes)),
            inventory_hash: raw.inventory_hash,
        };
        for id in layout.ee_from_tag.keys() {
            if (layout.edge_of(*id) - wrist.edge_of(*id)).abs() > 1e-9 {
                anyhow::bail!("wrist layout edge of tag {id} differs from inventory");
            }
        }
        Ok(layout)
    }

    /// One tag's black edge: its own in `edge_m_by_id`, else `edge_m`.
    pub fn edge_of(&self, tag_id: usize) -> f64 {
        self.edge_m_by_id.get(&tag_id).copied().unwrap_or(self.edge_m)
    }

    /// The smallest black edge among `tag_ids`. A pose shows a turn only across its tags' own edges, so a
    /// solve's condition limit is its smallest tag's ([`EstimatorConfig::max_condition_for`]).
    pub fn smallest_edge_of(&self, tag_ids: impl IntoIterator<Item = usize>) -> f64 {
        tag_ids
            .into_iter()
            .map(|id| self.edge_of(id))
            .fold(f64::INFINITY, f64::min)
    }

    /// The smallest black edge among the layout's tags.
    pub fn smallest_edge_m(&self) -> f64 {
        self.smallest_edge_of(self.ee_from_tag.keys().copied())
    }

    fn corners_ee(&self, tag_id: usize) -> Result<[Point3<f64>; 4]> {
        let transform = self
            .ee_from_tag
            .get(&tag_id)
            .with_context(|| format!("wrist layout has no tag {tag_id}"))?;
        let half = self.edge_of(tag_id) / 2.0;
        Ok(CORNER_SIGNS
            .map(|[x, y]| transform.transform_point(&Point3::new(x * half, y * half, 0.0))))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FiducialDetection {
    #[serde(default)]
    pub family: Option<String>,
    pub camera: String,
    pub tag_id: usize,
    pub corners_px: [[f64; 2]; 4],
    pub timestamp_ns: i128,
    pub side_px: f64,
    pub decision_margin: f32,
    pub hamming: usize,
    #[serde(default, with = "pose_candidates_serde")]
    camera_from_tag_candidates: Vec<Isometry3<f64>>,
}

// Retain the detector's planar ambiguity candidates for offline replay.
// Older logs omitted this field and still decode as an empty candidate set.
mod pose_candidates_serde {
    use super::*;

    pub fn serialize<S: serde::Serializer>(
        poses: &[Isometry3<f64>],
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        poses
            .iter()
            .map(isometry_to_array)
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Vec<Isometry3<f64>>, D::Error> {
        Vec::<[[f64; 4]; 4]>::deserialize(deserializer)?
            .into_iter()
            .map(|rows| isometry_from_array(rows).map_err(serde::de::Error::custom))
            .collect()
    }
}

/// Full-resolution TLBR crop used before detector scaling. Coordinates are
/// half-open and remain in the calibrated camera pixel frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectionRoi {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

#[derive(Debug, Default)]
pub struct FiducialDetectionSet {
    pub detections: Vec<FiducialDetection>,
    /// Slowest camera's BGR/RGB/YUYV/Y8 crop, grayscale, and scale preparation.
    pub image_prep_latency_ms: f64,
    /// Slowest camera's native AprilTag detection and pose-candidate work.
    pub apriltag_latency_ms: f64,
    pub quad_detection_latency_ms: f64,
    pub pose_candidate_latency_ms: f64,
    pub roi_camera_count: usize,
}

pub struct AprilTagDetector {
    detectors: Vec<(String, Detector, BTreeSet<usize>)>,
    scale: f64,
    min_side_px: f64,
    tag_edges_m: BTreeMap<(String, usize), Option<f64>>,
    quad_decimate: f64,
    reacquire_quad_decimate: f64,
}

/// Cloneable detector settings for parallel processing of synchronized cameras.
/// Each worker owns its native detector so no C state is shared across threads.
#[derive(Debug, Clone, PartialEq)]
pub struct AprilTagDetectorFactory {
    families: BTreeMap<String, BTreeSet<usize>>,
    scale: f64,
    min_side_px: f64,
    tag_edges_m: BTreeMap<(String, usize), Option<f64>>,
    corner_refinement: bool,
    quad_decimate: f64,
    reacquire_quad_decimate: f64,
}

thread_local! {
    // One bounded cache entry per worker. Native C state never crosses threads.
    static WORKER_DETECTOR: std::cell::RefCell<Option<(AprilTagDetectorFactory, AprilTagDetector)>> = const { std::cell::RefCell::new(None) };
}

impl AprilTagDetectorFactory {
    pub fn new(
        inventory: &FiducialInventory,
        target: Option<&str>,
        scale: Option<f64>,
    ) -> Result<Self> {
        let selected = if let Some(name) = target {
            vec![inventory.target(name)?]
        } else {
            inventory.targets.values().collect()
        };
        let mut families = BTreeMap::<String, BTreeSet<usize>>::new();
        let mut tag_edges_m = BTreeMap::new();
        for spec in selected {
            families
                .entry(spec.family.clone())
                .or_default()
                .extend(&spec.ids);
            for id in &spec.ids {
                let size = spec.edge_of(*id);
                let edge = tag_edges_m.entry((spec.family.clone(), *id)).or_insert(Some(size));
                if *edge != Some(size) {
                    *edge = None; // A phase is required to select this physical size.
                }
            }
        }
        let profile = inventory
            .detector
            .get("live")
            .cloned()
            .context("fiducial inventory has no live detector profile")?;
        let scale = scale.unwrap_or(profile.scale);
        if !(0.0..=1.0).contains(&scale) || scale == 0.0 {
            anyhow::bail!("fiducial detector scale must be in (0, 1]");
        }
        Ok(Self {
            families,
            scale,
            min_side_px: profile.min_side_px,
            tag_edges_m,
            corner_refinement: profile.corner_refinement,
            quad_decimate: profile.quad_decimate,
            reacquire_quad_decimate: profile.quad_decimate,
        })
    }

    /// Override quad-search decimation only; edge refinement still uses the
    /// original image coordinates. Recorded by trackd for trial provenance.
    pub fn with_quad_decimate(mut self, decimate: f64) -> Result<Self> {
        if !decimate.is_finite() || !(1.0..=4.0).contains(&decimate) {
            anyhow::bail!("quad decimation must be finite and in [1, 4]");
        }
        self.quad_decimate = decimate;
        Ok(self)
    }

    pub fn quad_decimate(&self) -> f64 {
        self.quad_decimate
    }

    pub fn reacquire_quad_decimate(&self) -> f64 {
        self.reacquire_quad_decimate
    }

    fn build(&self, threads: u8) -> Result<AprilTagDetector> {
        let mut detectors = Vec::new();
        for (family, ids) in &self.families {
            let mut detector = Detector::builder()
                .add_family_bits(tag_family(family)?, 0)
                .build()
                .with_context(|| format!("creating AprilTag detector for {family}"))?;
            detector.set_thread_number(threads);
            detector.set_decimation(self.quad_decimate as f32);
            detector.set_refine_edges(self.corner_refinement);
            detectors.push((family.clone(), detector, ids.clone()));
        }
        Ok(AprilTagDetector {
            detectors,
            scale: self.scale,
            min_side_px: self.min_side_px,
            tag_edges_m: self.tag_edges_m.clone(),
            quad_decimate: self.quad_decimate,
            reacquire_quad_decimate: self.reacquire_quad_decimate,
        })
    }

    pub fn detect_set(
        &self,
        calibration: &CalibrationBundle,
        set: &SynchronizedFrameSet,
    ) -> Result<Vec<FiducialDetection>> {
        Ok(self
            .detect_set_with_pose_candidates(
                calibration,
                set,
                &BTreeSet::new(),
                &BTreeMap::new(),
                true,
            )?
            .detections)
    }

    /// Tracking can use fresh multiview and recent measured initializers.
    /// The caller must restore candidates immediately on loss or stale history;
    /// periodic full-image searches do not require planar pose estimation.
    pub fn detect_set_with_pose_candidates(
        &self,
        calibration: &CalibrationBundle,
        set: &SynchronizedFrameSet,
        excluded_cameras: &BTreeSet<String>,
        rois: &BTreeMap<String, DetectionRoi>,
        pose_candidates: bool,
    ) -> Result<FiducialDetectionSet> {
        let batches = set
            .frames
            .par_iter()
            .filter(|(name, _)| !excluded_cameras.contains(*name))
            .map(|(name, frame)| {
                let camera = calibration
                    .camera(name, &frame.metadata.profile)
                    .map_err(anyhow::Error::msg)?;
                // Camera-level parallelism already occupies the cores.
                WORKER_DETECTOR.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if cache.as_ref().is_none_or(|(settings, _)| settings != self) {
                        *cache = Some((self.clone(), self.build(1)?));
                    }
                    cache.as_mut().unwrap().1.detect_frame_profiled(
                        camera,
                        frame,
                        rois.get(name).copied(),
                        pose_candidates,
                    )
                })
            })
            .collect::<Vec<_>>();
        let mut combined = FiducialDetectionSet::default();
        for batch in batches {
            let batch = batch?;
            combined.image_prep_latency_ms =
                combined.image_prep_latency_ms.max(batch.image_prep_latency_ms);
            combined.apriltag_latency_ms =
                combined.apriltag_latency_ms.max(batch.apriltag_latency_ms);
            combined.quad_detection_latency_ms =
                combined.quad_detection_latency_ms.max(batch.quad_detection_latency_ms);
            combined.pose_candidate_latency_ms =
                combined.pose_candidate_latency_ms.max(batch.pose_candidate_latency_ms);
            combined.roi_camera_count += batch.roi_camera_count;
            combined.detections.extend(batch.detections);
        }
        Ok(combined)
    }
}

/// Pixel formats the AprilTag detector reads directly.
fn detectable_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Bgr8 | PixelFormat::Rgb8 | PixelFormat::Yuyv | PixelFormat::Y8
    )
}

/// Bytes per pixel of a detectable source frame. YUYV carries luma in the first
/// byte of each two-byte pair, so it reads like a Y8 plane with a stride of two.
fn format_channels(format: PixelFormat) -> usize {
    match format {
        PixelFormat::Y8 => 1,
        PixelFormat::Yuyv => 2,
        _ => 3,
    }
}

fn prepare_grayscale_image(
    format: PixelFormat,
    width: usize,
    bytes: &[u8],
    roi: DetectionRoi,
    scale: f64,
    scaled: [usize; 2],
) -> Result<Image> {
    let [scaled_width, scaled_height] = scaled;
    let crop_width = roi.x1 - roi.x0;
    let crop_height = roi.y1 - roi.y0;
    let channels = format_channels(format);
    let mut image = Image::zeros_with_stride(scaled_width, scaled_height, scaled_width)
        .context("allocating AprilTag grayscale image")?;
    // Precompute nearest-neighbor source offsets. The former inner-loop
    // floating division dominated detector latency on five 5 MP streams.
    let source_x = (0..scaled_width)
        .map(|x| {
            (roi.x0 + ((x as f64 / scale).floor() as usize).min(crop_width - 1)) * channels
        })
        .collect::<Vec<_>>();
    let source_y = (0..scaled_height)
        .map(|y| {
            (roi.y0 + ((y as f64 / scale).floor() as usize).min(crop_height - 1))
                * width
                * channels
        })
        .collect::<Vec<_>>();
    for (y, output_row) in image
        .as_slice_mut()
        .chunks_exact_mut(scaled_width)
        .enumerate()
    {
        let input_row = source_y[y];
        for (output, x) in output_row.iter_mut().zip(&source_x) {
            let offset = input_row + x;
            if matches!(format, PixelFormat::Y8 | PixelFormat::Yuyv) {
                *output = bytes[offset];
                continue;
            }
            let (red, green, blue) = if format == PixelFormat::Bgr8 {
                (bytes[offset + 2], bytes[offset + 1], bytes[offset])
            } else {
                (bytes[offset], bytes[offset + 1], bytes[offset + 2])
            };
            *output = ((77 * red as u32 + 150 * green as u32 + 29 * blue as u32) >> 8) as u8;
        }
    }
    Ok(image)
}

/// Whether a frame can enter the detector at all. A frame set may carry
/// sensors that never hold a tag (an aligned depth plane) or undecoded
/// video; callers exclude those instead of failing the whole set.
pub fn detectable_frame(frame: &crate::FrameRecord) -> bool {
    matches!(
        &frame.payload,
        RecordedPayload::Video { format, .. } if detectable_format(*format)
    )
}

fn describe_payload(payload: &RecordedPayload) -> String {
    match payload {
        RecordedPayload::Video { format, .. } => format!("{format:?} video"),
        RecordedPayload::Encoded { format, .. } => format!("encoded {format:?}"),
        RecordedPayload::Depth { .. } => "a depth plane".into(),
    }
}

impl std::fmt::Debug for AprilTagDetector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AprilTagDetector")
            .field("families", &self.detectors.len())
            .field("scale", &self.scale)
            .field("min_side_px", &self.min_side_px)
            .finish()
    }
}

impl AprilTagDetector {
    pub fn new(
        inventory: &FiducialInventory,
        target: Option<&str>,
        scale: Option<f64>,
    ) -> Result<Self> {
        AprilTagDetectorFactory::new(inventory, target, scale)?.build(2)
    }

    pub fn detect_frame(
        &mut self,
        camera: &CameraCalibration,
        frame: &crate::FrameRecord,
    ) -> Result<Vec<FiducialDetection>> {
        Ok(self
            .detect_frame_profiled(camera, frame, None, true)?
            .detections)
    }

    fn detect_frame_profiled(
        &mut self,
        camera: &CameraCalibration,
        frame: &crate::FrameRecord,
        roi: Option<DetectionRoi>,
        pose_candidates: bool,
    ) -> Result<FiducialDetectionSet> {
        let (format, width, height, bytes) = validate_video_payload(frame)?;
        let (roi, used_roi) = resolve_detection_roi(roi, width, height)?;
        // Preserve full pixel precision inside a predicted ROI; only reacquisition is downscaled.
        let scale = if used_roi { 1.0 } else { self.scale };
        let crop_width = roi.x1 - roi.x0;
        let crop_height = roi.y1 - roi.y0;
        let prep_started = Instant::now();
        let scaled_width = ((crop_width as f64 * scale).round() as usize).max(1);
        let scaled_height = ((crop_height as f64 * scale).round() as usize).max(1);
        let decimation = if used_roi {
            self.quad_decimate
        } else {
            self.reacquire_quad_decimate
        };
        // AprilTag's C threshold routine assumes at least one 4x4 tile after
        // decimation. A clipped edge ROI can otherwise read before its heap
        // allocation. Reacquire from the full image instead of entering C.
        let minimum_side = (4.0 * decimation).ceil() as usize;
        if scaled_width < minimum_side || scaled_height < minimum_side {
            if used_roi {
                return self.detect_frame_profiled(camera, frame, None, pose_candidates);
            }
            anyhow::bail!(
                "detector image {scaled_width}x{scaled_height} is too small for decimation {decimation} (minimum side {minimum_side})"
            );
        }
        let image = prepare_grayscale_image(
            format,
            width,
            bytes,
            roi,
            scale,
            [scaled_width, scaled_height],
        )?;
        let image_prep_latency_ms = prep_started.elapsed().as_secs_f64() * 1000.0;
        let context = FrameDetectionContext {
            camera_name: &camera.sensor_name,
            timestamp_ns: frame
                .metadata
                .timestamps
                .normalized_unix_ns
                .or(frame.metadata.timestamps.source_ns)
                .unwrap_or(frame.metadata.timestamps.host_unix_ns),
            roi,
            scale,
            params: TagParams {
                tagsize: 0.0, // Assigned from the detected target below.
                fx: camera.intrinsics.fx * scale,
                fy: camera.intrinsics.fy * scale,
                cx: (camera.intrinsics.cx - roi.x0 as f64) * scale,
                cy: (camera.intrinsics.cy - roi.y0 as f64) * scale,
            },
            pose_candidates,
        };
        let detector_started = Instant::now();
        // Reacquisition is already image-downscaled. Do not multiply that
        // reduction by the ROI optimization: preserve the configured search.
        let native_detections = self.detect_native(&image, decimation);
        let quad_detection_latency_ms = detector_started.elapsed().as_secs_f64() * 1000.0;
        let candidate_started = Instant::now();
        let detections = native_detections
            .into_iter()
            .filter_map(|(family, detection)| self.build_detection(&context, family, &detection))
            .collect();
        Ok(FiducialDetectionSet {
            detections,
            image_prep_latency_ms,
            apriltag_latency_ms: detector_started.elapsed().as_secs_f64() * 1000.0,
            quad_detection_latency_ms,
            pose_candidate_latency_ms: candidate_started.elapsed().as_secs_f64() * 1000.0,
            roi_camera_count: usize::from(used_roi),
        })
    }

    fn detect_native(&mut self, image: &Image, decimation: f64) -> Vec<(String, Detection)> {
        self.detectors
            .iter_mut()
            .flat_map(|(family, detector, ids)| {
                detector.set_decimation(decimation as f32);
                detector
                    .detect(image)
                    .into_iter()
                    .filter(|detection| ids.contains(&detection.id()))
                    .map(|detection| (family.clone(), detection))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn build_detection(
        &self,
        context: &FrameDetectionContext<'_>,
        family: String,
        detection: &Detection,
    ) -> Option<FiducialDetection> {
        // Normalize AprilTag C's tag-coordinate corner numbering to the
        // TL/TR/BR/BL image contract used by OpenCV and calibration. The
        // exact permutation is locked by
        // `mixed_family_scene_filters_by_family_and_preserves_rotated_corners`.
        let raw = detection.corners();
        let mut corners_px = [raw[1], raw[0], raw[3], raw[2]];
        for corner in &mut corners_px {
            corner[0] = corner[0] / context.scale + context.roi.x0 as f64;
            corner[1] = corner[1] / context.scale + context.roi.y0 as f64;
        }
        let side_px = mean_side_px(&corners_px);
        if side_px < self.min_side_px {
            return None;
        }
        let edge = self
            .tag_edges_m
            .get(&(family.clone(), detection.id()))
            .copied()
            .flatten();
        let camera_from_tag_candidates =
            if let Some(tagsize) = edge.filter(|_| context.pose_candidates) {
                let params = TagParams {
                    tagsize,
                    ..context.params
                };
                detection
                    .estimate_tag_pose_orthogonal_iteration(&params, 50)
                    .into_iter()
                    .filter_map(|estimate| isometry_from_apriltag_pose(&estimate.pose).ok())
                    .collect()
            } else {
                Vec::new()
            };
        Some(FiducialDetection {
            family: Some(family),
            camera: context.camera_name.to_owned(),
            tag_id: detection.id(),
            corners_px,
            timestamp_ns: context.timestamp_ns,
            side_px,
            decision_margin: detection.decision_margin(),
            hamming: detection.hamming(),
            camera_from_tag_candidates,
        })
    }
}

struct FrameDetectionContext<'a> {
    camera_name: &'a str,
    timestamp_ns: i128,
    roi: DetectionRoi,
    scale: f64,
    params: TagParams,
    pose_candidates: bool,
}

fn validate_video_payload(
    frame: &crate::FrameRecord,
) -> Result<(PixelFormat, usize, usize, &[u8])> {
    let (format, width, height, bytes) = match &frame.payload {
        RecordedPayload::Video {
            format,
            width,
            height,
            bytes,
        } if detectable_format(*format) => (*format, *width as usize, *height as usize, bytes),
        _ => anyhow::bail!(
            "fiducial detection requires decoded BGR/RGB/YUYV/Y8 frames, not {}",
            describe_payload(&frame.payload)
        ),
    };
    let channels = format_channels(format);
    let expected_bytes = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| {
            anyhow::anyhow!("{format:?} frame {width}x{height} byte size overflows usize")
        })?;
    anyhow::ensure!(
        expected_bytes == bytes.len(),
        "{format:?} frame {width}x{height} carries {} bytes, expected {expected_bytes}",
        bytes.len(),
    );
    Ok((format, width, height, bytes))
}

fn resolve_detection_roi(
    roi: Option<DetectionRoi>,
    width: usize,
    height: usize,
) -> Result<(DetectionRoi, bool)> {
    let roi = roi.unwrap_or(DetectionRoi {
        x0: 0,
        y0: 0,
        x1: width,
        y1: height,
    });
    if roi.x0 >= roi.x1 || roi.y0 >= roi.y1 || roi.x1 > width || roi.y1 > height {
        anyhow::bail!(
            "invalid detector ROI [{}, {}, {}, {}] for {width}x{height}",
            roi.x0,
            roi.y0,
            roi.x1,
            roi.y1
        );
    }
    let used_roi = roi.x0 != 0 || roi.y0 != 0 || roi.x1 != width || roi.y1 != height;
    Ok((roi, used_roi))
}

fn mean_side_px(corners_px: &[[f64; 2]; 4]) -> f64 {
    (0..4)
        .map(|index| {
            let next = (index + 1) % 4;
            ((corners_px[index][0] - corners_px[next][0]).powi(2)
                + (corners_px[index][1] - corners_px[next][1]).powi(2))
            .sqrt()
        })
        .sum::<f64>()
        / 4.0
}

#[derive(Debug, Clone)]
struct CameraModel {
    calibration: CameraCalibration,
    world_from_camera: Isometry3<f64>,
}

impl CameraModel {
    fn new(calibration: &CameraCalibration) -> Result<Self> {
        Ok(Self {
            calibration: calibration.clone(),
            world_from_camera: isometry_from_pose(&calibration.world_from_camera)?,
        })
    }

    fn distortion_terms(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let coefficients = &self.calibration.distortion.coefficients;
        let value = |index: usize| coefficients.get(index).copied().unwrap_or(0.0);
        let r2 = x * x + y * y;
        let numerator = 1.0 + value(0) * r2 + value(1) * r2.powi(2) + value(4) * r2.powi(3);
        let denominator = 1.0 + value(5) * r2 + value(6) * r2.powi(2) + value(7) * r2.powi(3);
        let radial = numerator / denominator;
        let dx = 2.0 * value(2) * x * y + value(3) * (r2 + 2.0 * x * x);
        let dy = value(2) * (r2 + 2.0 * y * y) + 2.0 * value(3) * x * y;
        (radial, dx, dy)
    }

    fn project(&self, world: &Point3<f64>) -> Option<Vector2<f64>> {
        let camera = self.world_from_camera.inverse_transform_point(world);
        if camera.z <= 1e-8 {
            return None;
        }
        let x = camera.x / camera.z;
        let y = camera.y / camera.z;
        let (radial, dx, dy) = self.distortion_terms(x, y);
        let x = x * radial + dx;
        let y = y * radial + dy;
        Some(Vector2::new(
            self.calibration.intrinsics.fx * x + self.calibration.intrinsics.cx,
            self.calibration.intrinsics.fy * y + self.calibration.intrinsics.cy,
        ))
    }

    fn ray(&self, pixel: [f64; 2]) -> (Vector3<f64>, Vector3<f64>) {
        let mut x = (pixel[0] - self.calibration.intrinsics.cx) / self.calibration.intrinsics.fx;
        let mut y = (pixel[1] - self.calibration.intrinsics.cy) / self.calibration.intrinsics.fy;
        let distorted = (x, y);
        for _ in 0..8 {
            let (radial, dx, dy) = self.distortion_terms(x, y);
            x = (distorted.0 - dx) / radial;
            y = (distorted.1 - dy) / radial;
        }
        let direction = self.world_from_camera.rotation * Vector3::new(x, y, 1.0).normalize();
        (self.world_from_camera.translation.vector, direction)
    }
}

#[derive(Debug, Clone)]
pub struct EstimatorConfig {
    pub huber_px: f64,
    pub max_source_rmse_px: f64,
    pub max_total_rmse_px: f64,
    /// The pose condition limit of a solve whose smallest tag has the black edge `condition_edge_m`; a solve on
    /// other tags is held to it scaled to theirs ([`Self::max_condition_for`]).
    pub max_condition: f64,
    /// The tag edge `max_condition` is stated for.
    pub condition_edge_m: f64,
    pub max_translation_sigma_mm: f64,
    pub max_rotation_sigma_deg: f64,
    pub single_tag_reacquire_translation_m: f64,
    pub single_tag_reacquire_rotation_deg: f64,
    pub prediction_horizon_ms: f64,
    pub max_motion_window_ms: f64,
}

impl Default for EstimatorConfig {
    fn default() -> Self {
        Self {
            huber_px: 2.0,
            max_source_rmse_px: 6.0,
            max_total_rmse_px: 4.5,
            max_condition: 1e5,
            condition_edge_m: CONDITION_REFERENCE_EDGE_M,
            max_translation_sigma_mm: 3.0,
            max_rotation_sigma_deg: 1.5,
            single_tag_reacquire_translation_m: 0.08,
            single_tag_reacquire_rotation_deg: 30.0,
            prediction_horizon_ms: 250.0,
            max_motion_window_ms: 50.0,
        }
    }
}

/// The tag edge [`EstimatorConfig::default`]'s `max_condition` is stated for:
/// the xArm cube's 46 mm tags.
const CONDITION_REFERENCE_EDGE_M: f64 = 0.046;

impl EstimatorConfig {
    /// The defaults, with the condition limit stated for tags of `edge_m`: a layout's smallest
    /// ([`WristLayout::smallest_edge_m`]), so that overriding `max_condition` sets the limit of a solve on them.
    pub fn for_tag_edge(edge_m: f64) -> Result<Self> {
        anyhow::ensure!(
            edge_m.is_finite() && edge_m > 0.0,
            "tag edge {edge_m} m is not a length"
        );
        let default = Self::default();
        Ok(Self {
            max_condition: default.max_condition_for(edge_m),
            condition_edge_m: edge_m,
            ..default
        })
    }

    /// The condition limit of a solve whose smallest tag has the black edge `edge_m`.
    ///
    /// The condition divides the pose's best-observed direction (pixels per
    /// metre) by its worst (pixels per radian). The worst is a turn the tags
    /// show only across their own edges, so an equally good view's condition
    /// grows as 1/edge². The cube's two- and three-tag poses read a median of
    /// about 3.8e3, the hub's 19.5 mm pairs 2.3e4. A lone hub sticker that
    /// continues a track in one camera shows its tilt only as foreshortening
    /// and reads up to 4.9e5 facing the camera, its position still within
    /// 2.8 mm (p90) of the arm's kinematics and its tilt within 3.9°. The
    /// limit admits those and refuses what is worse: it guards against a
    /// degenerate view, and the sigma gates judge the rest.
    pub fn max_condition_for(&self, edge_m: f64) -> f64 {
        self.max_condition * (self.condition_edge_m / edge_m).powi(2)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EePoseEstimate {
    pub schema_version: u32,
    pub sequence: u64,
    pub timestamp_ns: i128,
    pub status: String,
    pub world_from_ee: Option<[[f64; 4]; 4]>,
    /// Concrete URDF frame estimated by `world_from_ee` (compatibility key).
    pub tracking_frame: String,
    pub reprojection_rmse_px: Option<f64>,
    pub used_cameras: Vec<String>,
    pub used_tags: Vec<usize>,
    pub rejected_sources: Vec<String>,
    pub corner_count: usize,
    pub condition: Option<f64>,
    pub translation_sigma_mm: Option<f64>,
    pub rotation_sigma_deg: Option<f64>,
    pub reason: Option<String>,
    pub twist: Option<[f64; 6]>,
    pub calibration_id: String,
    pub wrist_layout_hash: String,
    pub inventory_hash: String,
    pub maximum_skew_ns: u128,
    /// Cameras present in the synchronized input set. Empty for legacy or
    /// detection-only replay rows that do not retain acquisition membership.
    pub input_cameras: Vec<String>,
    /// Whether a live tracker update used fewer cameras than the calibration
    /// bundle. `None` means the replay input did not retain that distinction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_input: Option<bool>,
    /// Capture-to-processing age.  This includes decode, synchronization and
    /// bounded ingress-queue delay, unlike the detector CPU timer below.
    pub queue_latency_ms: f64,
    pub detection_latency_ms: f64,
    pub image_prep_latency_ms: f64,
    pub apriltag_latency_ms: f64,
    pub quad_detection_latency_ms: f64,
    pub pose_candidate_latency_ms: f64,
    pub roi_camera_count: usize,
    pub solver_latency_ms: f64,
    pub processing_latency_ms: f64,
    pub latency_basis: String,
    /// End-to-end capture-to-estimate latency.
    pub latency_ms: f64,
    pub detections: BTreeMap<String, Vec<FiducialDetection>>,
}

#[derive(Debug)]
pub struct RustEeTracker {
    cameras: BTreeMap<String, CameraModel>,
    calibration_id: String,
    layout: WristLayout,
    minimum_acquisition_ids: usize,
    config: EstimatorConfig,
    last_pose: Option<(i128, Isometry3<f64>)>,
    twist: [f64; 6],
}

#[derive(Debug)]
struct MeasuredPose {
    pose: Isometry3<f64>,
    rmse: f64,
    detections: Vec<FiducialDetection>,
    rejected: Vec<String>,
    condition: f64,
    translation_sigma_mm: f64,
    rotation_sigma_deg: f64,
}

#[derive(Debug)]
struct RefinedPose {
    pose: Isometry3<f64>,
    rmse: f64,
    condition: f64,
    translation_sigma_mm: f64,
    rotation_sigma_deg: f64,
}

impl RustEeTracker {
    pub fn new(
        calibration: &CalibrationBundle,
        inventory: &FiducialInventory,
        layout: WristLayout,
        config: EstimatorConfig,
    ) -> Result<Self> {
        if layout.calibration_status != "calibrated" {
            anyhow::bail!(
                "Rust EE tracking refuses {} wrist geometry",
                layout.calibration_status
            );
        }
        let layout_ids: BTreeSet<usize> = layout.ee_from_tag.keys().copied().collect();
        let target = inventory
            .targets
            .values()
            .find(|spec| {
                spec.family == layout.family
                    && spec.parent_frame.as_deref() == Some(layout.parent_frame.as_str())
                    && spec.ids.iter().copied().collect::<BTreeSet<_>>() == layout_ids
            })
            .with_context(|| {
                format!(
                    "{} has no target matching layout for {}",
                    inventory.source.display(),
                    layout.parent_frame
                )
            })?;
        let cameras = calibration
            .cameras
            .iter()
            .map(|(name, camera)| Ok((name.clone(), CameraModel::new(camera)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            cameras,
            calibration_id: calibration.bundle_id.clone(),
            layout,
            minimum_acquisition_ids: target.minimum_acquisition_ids.unwrap_or(2),
            config,
            last_pose: None,
            twist: [0.0; 6],
        })
    }

    #[allow(clippy::too_many_arguments)] // Shared live/replay estimator contract.
    pub fn update_constrained(
        &mut self,
        sequence: u64,
        timestamp_ns: i128,
        maximum_skew_ns: u128,
        detections: Vec<FiducialDetection>,
        queue_latency_ms: f64,
        detection_latency_ms: f64,
        started: Instant,
        minimum_tag_ids: usize,
    ) -> EePoseEstimate {
        let detections: Vec<_> = detections
            .into_iter()
            .filter(|detection| {
                self.cameras.contains_key(&detection.camera)
                    && self.layout.ee_from_tag.contains_key(&detection.tag_id)
                    && match &detection.family {
                        Some(family) => family == &self.layout.family,
                        None => !self.layout.require_family_ids.contains(&detection.tag_id),
                    }
            })
            .collect();
        let solver_started = Instant::now();
        let measured = self.estimate(&detections, timestamp_ns, minimum_tag_ids);
        let solver_latency_ms = solver_started.elapsed().as_secs_f64() * 1000.0;
        let grouped = group_detections(detections);
        let processing_latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut estimate = EePoseEstimate {
            schema_version: 1,
            sequence,
            timestamp_ns,
            status: String::new(),
            world_from_ee: None,
            tracking_frame: self.layout.parent_frame.clone(),
            reprojection_rmse_px: None,
            used_cameras: Vec::new(),
            used_tags: Vec::new(),
            rejected_sources: Vec::new(),
            corner_count: 0,
            condition: None,
            translation_sigma_mm: None,
            rotation_sigma_deg: None,
            reason: None,
            twist: None,
            calibration_id: self.calibration_id.clone(),
            wrist_layout_hash: self.layout.layout_hash.clone(),
            inventory_hash: self.layout.inventory_hash.clone(),
            maximum_skew_ns,
            input_cameras: Vec::new(),
            partial_input: None,
            queue_latency_ms,
            detection_latency_ms,
            image_prep_latency_ms: 0.0,
            apriltag_latency_ms: 0.0,
            quad_detection_latency_ms: 0.0,
            pose_candidate_latency_ms: 0.0,
            roi_camera_count: 0,
            solver_latency_ms,
            processing_latency_ms,
            latency_basis: "capture_to_estimate".into(),
            latency_ms: queue_latency_ms + processing_latency_ms,
            detections: grouped,
        };
        match measured {
            Ok(value) => {
                self.update_motion(timestamp_ns, &value.pose);
                self.last_pose = Some((timestamp_ns, value.pose));
                estimate.status = "measured".into();
                estimate.world_from_ee = Some(isometry_to_array(&value.pose));
                estimate.reprojection_rmse_px = Some(value.rmse);
                estimate.used_cameras = value
                    .detections
                    .iter()
                    .map(|item| item.camera.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                estimate.used_tags = value
                    .detections
                    .iter()
                    .map(|item| item.tag_id)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                estimate.rejected_sources = value.rejected;
                estimate.corner_count = value.detections.len() * 4;
                estimate.condition = Some(value.condition);
                estimate.translation_sigma_mm = Some(value.translation_sigma_mm);
                estimate.rotation_sigma_deg = Some(value.rotation_sigma_deg);
                estimate.twist = Some(self.twist);
            }
            Err(reason) => {
                let predicted = self.predict_pose(timestamp_ns);
                estimate.status = if predicted.is_some() {
                    "predicted"
                } else {
                    "unavailable"
                }
                .into();
                estimate.world_from_ee = predicted.as_ref().map(isometry_to_array);
                estimate.reason = Some(reason.to_string());
                estimate.twist = predicted.map(|_| self.twist);
            }
        }
        estimate
    }

    fn active_last_pose(&self, timestamp_ns: i128) -> Option<(f64, &Isometry3<f64>)> {
        let (last_ns, pose) = self.last_pose.as_ref()?;
        let age_ms = (timestamp_ns - *last_ns) as f64 / 1e6;
        (0.0..=self.config.prediction_horizon_ms)
            .contains(&age_ms)
            .then_some((age_ms, pose))
    }

    fn predict_pose(&self, timestamp_ns: i128) -> Option<Isometry3<f64>> {
        let (age_ms, pose) = self.active_last_pose(timestamp_ns)?;
        Some(propagate_pose(pose, self.twist, age_ms / 1000.0))
    }

    fn active_twist(&self, timestamp_ns: i128) -> [f64; 6] {
        if self.active_last_pose(timestamp_ns).is_some() {
            self.twist
        } else {
            [0.0; 6]
        }
    }

    /// Predict detector ROIs from the last measured rigid wrist pose and twist.
    /// Projection uses the same calibrated distortion model as the pose solver.
    /// Missing/expired prediction yields a full-frame reacquisition by callers.
    pub fn predicted_rois(
        &self,
        set: &SynchronizedFrameSet,
        margin_px: usize,
    ) -> BTreeMap<String, DetectionRoi> {
        let Some(predicted) = self.predict_pose(set.timestamp_ns) else {
            return BTreeMap::new();
        };
        let mut result = BTreeMap::new();
        for (name, frame) in &set.frames {
            let Some(camera) = self.cameras.get(name) else {
                continue;
            };
            let width = frame.metadata.profile.width as usize;
            let height = frame.metadata.profile.height as usize;
            if (width, height)
                != (
                    camera.calibration.intrinsics.width as usize,
                    camera.calibration.intrinsics.height as usize,
                )
            {
                continue;
            }
            let pixels = self
                .layout
                .ee_from_tag
                .keys()
                .filter_map(|id| self.layout.corners_ee(*id).ok())
                .flatten()
                .filter_map(|corner| camera.project(&predicted.transform_point(&corner)))
                .filter(|pixel| pixel.x.is_finite() && pixel.y.is_finite())
                .collect::<Vec<_>>();
            if pixels.is_empty() {
                continue;
            }
            let min_x = pixels.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) - margin_px as f64;
            let min_y = pixels.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) - margin_px as f64;
            let max_x =
                pixels.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) + margin_px as f64;
            let max_y =
                pixels.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) + margin_px as f64;
            let roi = DetectionRoi {
                x0: min_x.floor().clamp(0.0, width as f64) as usize,
                y0: min_y.floor().clamp(0.0, height as f64) as usize,
                x1: max_x.ceil().clamp(0.0, width as f64) as usize,
                y1: max_y.ceil().clamp(0.0, height as f64) as usize,
            };
            if roi.x0 < roi.x1 && roi.y0 < roi.y1 {
                result.insert(name.clone(), roi);
            }
        }
        result
    }

    fn update_motion(&mut self, timestamp_ns: i128, pose: &Isometry3<f64>) {
        let Some((last_ns, last)) = self.last_pose.as_ref() else {
            self.twist = [0.0; 6];
            return;
        };
        let dt = (timestamp_ns - *last_ns) as f64 / 1e9;
        if dt <= 1e-4 || dt > 1.0 {
            self.twist = [0.0; 6];
            return;
        }
        self.twist = world_twist(last, pose, dt);
    }

    fn required_tag_ids(&self, minimum_tag_ids: usize) -> usize {
        if self.last_pose.is_none() {
            self.minimum_acquisition_ids.max(minimum_tag_ids)
        } else {
            minimum_tag_ids
        }
    }

    fn check_tag_count(&self, tag_count: usize, minimum_tag_ids: usize) -> Result<()> {
        let required_tag_ids = self.required_tag_ids(minimum_tag_ids);
        if tag_count < required_tag_ids {
            if self.last_pose.is_none() {
                anyhow::bail!("acquisition needs {required_tag_ids} tag ids, got {tag_count}");
            }
            anyhow::bail!("pose update needs {required_tag_ids} tag ids, got {tag_count}");
        }
        Ok(())
    }

    fn check_single_tag_continuation(&self, pose: &Isometry3<f64>) -> Result<()> {
        if let Some((_, tracked)) = &self.last_pose {
            let translation = (pose.translation.vector - tracked.translation.vector).norm();
            let rotation = (tracked.rotation.inverse() * pose.rotation)
                .angle()
                .to_degrees();
            if translation > self.config.single_tag_reacquire_translation_m
                || rotation > self.config.single_tag_reacquire_rotation_deg
            {
                anyhow::bail!("single-tag continuation disagrees with tracked pose");
            }
        }
        Ok(())
    }

    /// The detections' distinct tag and camera counts, once their ids are unambiguous and enough tags are in view.
    fn validate_detections(
        &self,
        detections: &[FiducialDetection],
        minimum_tag_ids: usize,
    ) -> Result<(usize, usize)> {
        if detections.is_empty() {
            anyhow::bail!("no configured wrist tags detected");
        }
        let mut source_counts = BTreeMap::<(&str, usize), usize>::new();
        for detection in detections {
            *source_counts
                .entry((&detection.camera, detection.tag_id))
                .or_default() += 1;
        }
        let duplicate_sources = source_counts
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .map(|((camera, tag_id), count)| format!("{camera}/tag{tag_id} ({count} detections)"))
            .collect::<Vec<_>>();
        if !duplicate_sources.is_empty() {
            anyhow::bail!(
                "ambiguous duplicate wrist IDs in one camera: {}",
                duplicate_sources.join(", ")
            );
        }
        let tag_count = detections
            .iter()
            .map(|item| item.tag_id)
            .collect::<BTreeSet<_>>()
            .len();
        let camera_count = detections
            .iter()
            .map(|item| &item.camera)
            .collect::<BTreeSet<_>>()
            .len();
        self.check_tag_count(tag_count, minimum_tag_ids)?;
        Ok((tag_count, camera_count))
    }

    fn estimate(
        &self,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
        minimum_tag_ids: usize,
    ) -> Result<MeasuredPose> {
        let (tag_count, camera_count) = self.validate_detections(detections, minimum_tag_ids)?;
        let single_view = tag_count == 1 && camera_count == 1;
        let initial = if single_view {
            self.single_view_initializer(detections, timestamp_ns)?
        } else {
            self.multi_source_initializer(detections, timestamp_ns)?
        };
        // One sticker in one view has only its own four corners: eight residuals for the pose's six unknowns.
        let minimum_corners = if single_view { 4 } else { 8 };
        if tag_count == 1 {
            self.check_single_tag_continuation(&initial)?;
        }
        // The initializer was selected because it already maximizes rigid
        // source consensus. Do not immediately feed its known outliers back
        // into the first nonlinear solve: one camera that sees several tag
        // faces can otherwise pull the pose far enough to make the agreeing
        // cameras fail the second source gate. This was the camera2 failure
        // mode in the retained five-camera moving sequence.
        let initial_scores = self.source_rmses(&initial, detections, timestamp_ns);
        let initial_kept =
            sources_within_gate(detections, &initial_scores, self.config.max_source_rmse_px);
        if initial_kept.len() * 4 < minimum_corners {
            anyhow::bail!("fewer than {minimum_corners} initializer-consensus corners remain");
        }
        let first = self.refine(initial, &initial_kept, timestamp_ns)?;
        let scores = self.source_rmses(&first.pose, detections, timestamp_ns);
        let kept = sources_within_gate(detections, &scores, self.config.max_source_rmse_px);
        if kept.len() * 4 < minimum_corners {
            anyhow::bail!("fewer than {minimum_corners} inlier corners remain");
        }
        let kept_tag_count = kept
            .iter()
            .map(|item| item.tag_id)
            .collect::<BTreeSet<_>>()
            .len();
        self.check_tag_count(kept_tag_count, minimum_tag_ids)?;
        let refined = self.refine(first.pose, &kept, timestamp_ns)?;
        if kept_tag_count == 1 {
            self.check_single_tag_continuation(&refined.pose)?;
        }
        self.check_quality_gates(&refined, &kept)?;
        let kept_names: BTreeSet<_> = kept.iter().map(source_name).collect();
        let rejected = detections
            .iter()
            .map(source_name)
            .filter(|name| !kept_names.contains(name))
            .collect();
        Ok(MeasuredPose {
            pose: refined.pose,
            rmse: refined.rmse,
            detections: kept,
            rejected,
            condition: refined.condition,
            translation_sigma_mm: refined.translation_sigma_mm,
            rotation_sigma_deg: refined.rotation_sigma_deg,
        })
    }

    /// The final gates on a pose refined from the `used` detections. Its condition is held to the limit of the
    /// smallest tag among them.
    fn check_quality_gates(&self, refined: &RefinedPose, used: &[FiducialDetection]) -> Result<()> {
        if refined.rmse > self.config.max_total_rmse_px {
            anyhow::bail!("reprojection RMSE {:.2} px exceeds gate", refined.rmse);
        }
        let smallest_edge_m = self.layout.smallest_edge_of(used.iter().map(|item| item.tag_id));
        if refined.condition > self.config.max_condition_for(smallest_edge_m) {
            anyhow::bail!("pose condition {:.1} exceeds gate", refined.condition);
        }
        if refined.translation_sigma_mm > self.config.max_translation_sigma_mm
            || refined.rotation_sigma_deg > self.config.max_rotation_sigma_deg
        {
            anyhow::bail!(
                "pose uncertainty {:.2} mm / {:.2} deg exceeds {:.2} mm / {:.2} deg gate",
                refined.translation_sigma_mm,
                refined.rotation_sigma_deg,
                self.config.max_translation_sigma_mm,
                self.config.max_rotation_sigma_deg,
            );
        }
        Ok(())
    }

    /// Every source's candidates (triangulated, planar, and the tracked pose), the one with the most agreeing
    /// sources.
    fn multi_source_initializer(
        &self,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Result<Isometry3<f64>> {
        let mut candidates = self.multiview_candidates(detections)?;
        candidates.extend(self.planar_candidates(detections));
        if let Some((_, tracked)) = &self.last_pose {
            candidates.push(*tracked);
        }
        if candidates.is_empty() {
            anyhow::bail!("no valid pose initializer");
        }
        self.select_initializer(candidates, detections, timestamp_ns)
    }

    /// One sticker in one camera continues an active track, and only that. Its planar pose has two mirror
    /// solutions, which the image tells apart least when the sticker faces the camera, so the one nearest the
    /// predicted pose, or the prediction itself on a frame the detector computed none for (trackd's temporal
    /// initializers skip them while it tracks); and its distance rests on its own size, so it never starts a
    /// track.
    fn single_view_initializer(
        &self,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Result<Isometry3<f64>> {
        let predicted = self.predict_pose(timestamp_ns).context(
            "pose is not observable from one camera and one planar tag without an active track",
        )?;
        let turn = |pose: &Isometry3<f64>| (predicted.rotation.inverse() * pose.rotation).angle();
        Ok(self
            .planar_candidates(detections)
            .into_iter()
            .min_by(|a, b| turn(a).total_cmp(&turn(b)))
            .unwrap_or(predicted))
    }

    fn select_initializer(
        &self,
        mut candidates: Vec<Isometry3<f64>>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Result<Isometry3<f64>> {
        // A coarse triangulated seed may be outside the per-source gate even
        // when its robust nonlinear fit is valid. Try refinement as an extra
        // candidate only when none of the raw seeds has two agreeing sources.
        let has_consensus = candidates.iter().any(|candidate| {
            self.source_rmses(candidate, detections, timestamp_ns)
                .values()
                .filter(|rmse| **rmse <= self.config.max_source_rmse_px)
                .count()
                >= 2
        });
        if !has_consensus {
            let refined = candidates
                .iter()
                .filter_map(|candidate| {
                    self.refine(*candidate, detections, timestamp_ns)
                        .ok()
                        .map(|value| value.pose)
                })
                .collect::<Vec<_>>();
            candidates.extend(refined);
        }
        candidates
            .into_iter()
            .map(|candidate| {
                let scores = self.source_rmses(&candidate, detections, timestamp_ns);
                let inliers = scores
                    .iter()
                    .filter(|(_, rmse)| **rmse <= self.config.max_source_rmse_px)
                    .count();
                let mean = scores.values().sum::<f64>() / scores.len().max(1) as f64;
                (inliers, -mean, candidate)
            })
            .max_by(|left, right| {
                left.0
                    .cmp(&right.0)
                    .then_with(|| left.1.total_cmp(&right.1))
            })
            .map(|(_, _, pose)| pose)
            .context("pose initialization failed")
    }

    fn multiview_candidates(
        &self,
        detections: &[FiducialDetection],
    ) -> Result<Vec<Isometry3<f64>>> {
        let mut by_tag = BTreeMap::<usize, Vec<&FiducialDetection>>::new();
        for detection in detections {
            by_tag.entry(detection.tag_id).or_default().push(detection);
        }
        let mut output = Vec::new();
        for (tag_id, observations) in by_tag {
            if observations
                .iter()
                .map(|item| &item.camera)
                .collect::<BTreeSet<_>>()
                .len()
                < 2
            {
                continue;
            }
            let mut measured = Vec::new();
            for corner_index in 0..4 {
                let rays: Vec<_> = observations
                    .iter()
                    .filter_map(|item| {
                        self.cameras
                            .get(&item.camera)
                            .map(|camera| camera.ray(item.corners_px[corner_index]))
                    })
                    .collect();
                let Some(point) = triangulate(&rays) else {
                    measured.clear();
                    break;
                };
                measured.push(Point3::from(point));
            }
            if measured.len() == 4 {
                output.push(fit_rigid(&self.layout.corners_ee(tag_id)?, &measured)?);
            }
        }
        Ok(output)
    }

    fn planar_candidates(&self, detections: &[FiducialDetection]) -> Vec<Isometry3<f64>> {
        let mut output = Vec::new();
        for detection in detections {
            let Some(camera) = self.cameras.get(&detection.camera) else {
                continue;
            };
            let Some(ee_from_tag) = self.layout.ee_from_tag.get(&detection.tag_id) else {
                continue;
            };
            for raw in &detection.camera_from_tag_candidates {
                let mut best: Option<(f64, Isometry3<f64>)> = None;
                for flip in [false, true] {
                    for quarter_turn in 0..4 {
                        let z = UnitQuaternion::from_axis_angle(
                            &Vector3::z_axis(),
                            quarter_turn as f64 * std::f64::consts::FRAC_PI_2,
                        );
                        let x = if flip {
                            UnitQuaternion::from_axis_angle(
                                &Vector3::x_axis(),
                                std::f64::consts::PI,
                            )
                        } else {
                            UnitQuaternion::identity()
                        };
                        let adjusted =
                            *raw * Isometry3::from_parts(Translation3::identity(), z * x);
                        let world_from_ee =
                            camera.world_from_camera * adjusted * ee_from_tag.inverse();
                        let score = self
                            .source_rmses(
                                &world_from_ee,
                                std::slice::from_ref(detection),
                                detection.timestamp_ns,
                            )
                            .values()
                            .next()
                            .copied()
                            .unwrap_or(f64::INFINITY);
                        if best.as_ref().is_none_or(|(value, _)| score < *value) {
                            best = Some((score, world_from_ee));
                        }
                    }
                }
                if let Some((_, pose)) = best {
                    output.push(pose);
                }
            }
        }
        output
    }

    fn residuals(
        &self,
        pose: &Isometry3<f64>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Vec<f64> {
        let mut output = Vec::with_capacity(detections.len() * 8);
        let twist = self.active_twist(timestamp_ns);
        for detection in detections {
            let Some(camera) = self.cameras.get(&detection.camera) else {
                continue;
            };
            let dt = ((detection.timestamp_ns - timestamp_ns) as f64 / 1e9).clamp(
                -self.config.max_motion_window_ms / 1000.0,
                self.config.max_motion_window_ms / 1000.0,
            );
            let pose_at_camera = propagate_pose(pose, twist, dt);
            let Ok(corners) = self.layout.corners_ee(detection.tag_id) else {
                continue;
            };
            for (corner, measured) in corners.iter().zip(detection.corners_px) {
                let world = pose_at_camera.transform_point(corner);
                if let Some(projected) = camera.project(&world) {
                    output.push(projected.x - measured[0]);
                    output.push(projected.y - measured[1]);
                } else {
                    output.extend([1e3, 1e3]);
                }
            }
        }
        output
    }

    fn source_rmses(
        &self,
        pose: &Isometry3<f64>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> BTreeMap<String, f64> {
        detections
            .iter()
            .map(|item| {
                let residuals = self.residuals(pose, std::slice::from_ref(item), timestamp_ns);
                let rmse = if residuals.is_empty() {
                    f64::INFINITY
                } else {
                    rms(&residuals)
                };
                (source_name(item), rmse)
            })
            .collect()
    }

    fn huber_weight(&self, residual: f64) -> f64 {
        let magnitude = residual.abs();
        if magnitude <= self.config.huber_px {
            1.0
        } else {
            (self.config.huber_px / magnitude).sqrt()
        }
    }

    fn weighted_jacobian(
        &self,
        pose: &Isometry3<f64>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
        residuals: &[f64],
    ) -> (DMatrix<f64>, DVector<f64>) {
        let rows = residuals.len();
        let weights: Vec<f64> = residuals
            .iter()
            .map(|&value| self.huber_weight(value))
            .collect();
        let mut jacobian = DMatrix::<f64>::zeros(rows, 6);
        for column in 0..6 {
            let epsilon = if column < 3 { 1e-6 } else { 1e-5 };
            let mut delta = [0.0; 6];
            delta[column] = epsilon;
            let values = self.residuals(&apply_delta(pose, delta), detections, timestamp_ns);
            for row in 0..rows {
                jacobian[(row, column)] = (values[row] - residuals[row]) / epsilon * weights[row];
            }
        }
        let weighted_residuals = DVector::from_vec(
            residuals
                .iter()
                .zip(&weights)
                .map(|(residual, weight)| residual * weight)
                .collect(),
        );
        (jacobian, weighted_residuals)
    }

    fn refine(
        &self,
        mut pose: Isometry3<f64>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Result<RefinedPose> {
        for _ in 0..20 {
            let residuals = self.residuals(&pose, detections, timestamp_ns);
            if residuals.len() < 8 {
                anyhow::bail!("not enough reprojection residuals");
            }
            let (weighted_jacobian, weighted_residuals) =
                self.weighted_jacobian(&pose, detections, timestamp_ns, &residuals);
            let hessian = weighted_jacobian.transpose() * &weighted_jacobian;
            let gradient = weighted_jacobian.transpose() * weighted_residuals;
            let damped = &hessian + DMatrix::<f64>::identity(6, 6) * 1e-6;
            let Some(step) = damped.lu().solve(&(-gradient)) else {
                anyhow::bail!("fiducial normal equations are singular");
            };
            let delta = [step[0], step[1], step[2], step[3], step[4], step[5]];
            pose = apply_delta(&pose, delta);
            if step.norm() < 1e-7 {
                break;
            }
        }
        self.evaluate_pose_uncertainty(pose, detections, timestamp_ns)
    }

    fn evaluate_pose_uncertainty(
        &self,
        pose: Isometry3<f64>,
        detections: &[FiducialDetection],
        timestamp_ns: i128,
    ) -> Result<RefinedPose> {
        let final_residuals = self.residuals(&pose, detections, timestamp_ns);
        if final_residuals.len() < 8 {
            anyhow::bail!("not enough final reprojection residuals");
        }
        let (final_jacobian, _) =
            self.weighted_jacobian(&pose, detections, timestamp_ns, &final_residuals);
        let hessian = final_jacobian.transpose() * final_jacobian;
        let final_hessian = SMatrix::<f64, 6, 6>::from_fn(|row, col| hessian[(row, col)]);
        let rmse = rms(&final_residuals);
        let eigen = final_hessian.symmetric_eigen().eigenvalues;
        let min = eigen
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(1e-12);
        let max = eigen.iter().copied().fold(0.0_f64, f64::max);
        let condition = max / min;
        let inverse = final_hessian
            .try_inverse()
            .context("fiducial covariance matrix is singular")?;
        let variance = rmse * rmse;
        let rotation_sigma_deg = (0..3)
            .map(|index| {
                (inverse[(index, index)] * variance)
                    .max(0.0)
                    .sqrt()
                    .to_degrees()
            })
            .fold(0.0_f64, f64::max);
        let translation_sigma_mm = (3..6)
            .map(|index| (inverse[(index, index)] * variance).max(0.0).sqrt() * 1000.0)
            .fold(0.0_f64, f64::max);
        Ok(RefinedPose {
            pose,
            rmse,
            condition,
            translation_sigma_mm,
            rotation_sigma_deg,
        })
    }
}

fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|value| value * value).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

/// Group detections by camera, preserving their input order within each camera.
pub fn group_detections(
    detections: Vec<FiducialDetection>,
) -> BTreeMap<String, Vec<FiducialDetection>> {
    let mut grouped = BTreeMap::new();
    for detection in detections {
        grouped
            .entry(detection.camera.clone())
            .or_insert_with(Vec::new)
            .push(detection);
    }
    grouped
}

fn source_name(detection: &FiducialDetection) -> String {
    format!("{}:tag{}", detection.camera, detection.tag_id)
}

fn sources_within_gate(
    detections: &[FiducialDetection],
    scores: &BTreeMap<String, f64>,
    max_source_rmse_px: f64,
) -> Vec<FiducialDetection> {
    detections
        .iter()
        .filter(|item| {
            scores
                .get(&source_name(item))
                .is_some_and(|rmse| *rmse <= max_source_rmse_px)
        })
        .cloned()
        .collect()
}

fn apply_delta(pose: &Isometry3<f64>, delta: [f64; 6]) -> Isometry3<f64> {
    // Rotation and translation are independent pose parameters. Left-multiplying
    // a full SE(3) delta would rotate `pose.translation` about the world origin.
    // Besides being the wrong update for an EE rotating about its own origin,
    // that couples the covariance coordinates and makes translation_sigma_mm
    // meaningless.
    Isometry3::from_parts(
        Translation3::from(pose.translation.vector + Vector3::new(delta[3], delta[4], delta[5])),
        UnitQuaternion::from_scaled_axis(Vector3::new(delta[0], delta[1], delta[2]))
            * pose.rotation,
    )
}

fn world_twist(last: &Isometry3<f64>, pose: &Isometry3<f64>, dt: f64) -> [f64; 6] {
    // apply_delta left-multiplies orientation, so angular velocity must be
    // expressed in world axes, like the translational velocity. Reversing
    // these factors produces a body-frame velocity instead.
    let angular = (pose.rotation * last.rotation.inverse()).scaled_axis() / dt;
    let linear = (pose.translation.vector - last.translation.vector) / dt;
    [
        angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
    ]
}

fn propagate_pose(pose: &Isometry3<f64>, twist: [f64; 6], dt: f64) -> Isometry3<f64> {
    let delta = [
        twist[0] * dt,
        twist[1] * dt,
        twist[2] * dt,
        twist[3] * dt,
        twist[4] * dt,
        twist[5] * dt,
    ];
    apply_delta(pose, delta)
}

fn triangulate(rays: &[(Vector3<f64>, Vector3<f64>)]) -> Option<Vector3<f64>> {
    if rays.len() < 2 {
        return None;
    }
    let mut matrix = Matrix3::zeros();
    let mut rhs = Vector3::zeros();
    for (origin, direction) in rays {
        let projector = Matrix3::identity() - direction * direction.transpose();
        matrix += projector;
        rhs += projector * origin;
    }
    matrix.try_inverse().map(|inverse| inverse * rhs)
}

fn fit_rigid(model: &[Point3<f64>; 4], measured: &[Point3<f64>]) -> Result<Isometry3<f64>> {
    let model_center = model.iter().map(|point| point.coords).sum::<Vector3<f64>>() / 4.0;
    let measured_center = measured
        .iter()
        .map(|point| point.coords)
        .sum::<Vector3<f64>>()
        / 4.0;
    let mut covariance = Matrix3::zeros();
    for (left, right) in model.iter().zip(measured) {
        covariance += (left.coords - model_center) * (right.coords - measured_center).transpose();
    }
    let svd = covariance.svd(true, true);
    let u = svd.u.context("rigid fit has no U")?;
    let v_t = svd.v_t.context("rigid fit has no Vt")?;
    let mut correction = Matrix3::identity();
    correction[(2, 2)] = (v_t.transpose() * u.transpose()).determinant().signum();
    let rotation = v_t.transpose() * correction * u.transpose();
    let translation = measured_center - rotation * model_center;
    Ok(Isometry3::from_parts(
        Translation3::from(translation),
        UnitQuaternion::from_matrix(&rotation),
    ))
}

fn isometry_from_pose(pose: &crate::Pose) -> Result<Isometry3<f64>> {
    let rotation = Matrix3::from_row_slice(&pose.rotation);
    if (rotation.determinant() - 1.0).abs() > 0.05 {
        anyhow::bail!("calibration pose rotation is invalid");
    }
    Ok(Isometry3::from_parts(
        Translation3::new(
            pose.translation_m[0],
            pose.translation_m[1],
            pose.translation_m[2],
        ),
        UnitQuaternion::from_matrix(&rotation),
    ))
}

fn isometry_from_apriltag_pose(pose: &apriltag::pose::Pose) -> Result<Isometry3<f64>> {
    let rotation = Matrix3::from_row_slice(pose.rotation().data());
    let translation = pose.translation().data();
    if translation.len() != 3 {
        anyhow::bail!("AprilTag pose translation is not 3x1");
    }
    Ok(Isometry3::from_parts(
        Translation3::new(translation[0], translation[1], translation[2]),
        UnitQuaternion::from_matrix(&rotation),
    ))
}

fn isometry_from_array(rows: [[f64; 4]; 4]) -> Result<Isometry3<f64>> {
    let matrix = Matrix4::from_row_slice(&rows.into_iter().flatten().collect::<Vec<_>>());
    if !matrix.iter().all(|value| value.is_finite())
        || (matrix[(3, 3)] - 1.0).abs() > 1e-9
        || matrix.fixed_view::<1, 3>(3, 0).norm() > 1e-9
    {
        anyhow::bail!("invalid homogeneous transform");
    }
    let rotation = matrix.fixed_view::<3, 3>(0, 0).into_owned();
    if (rotation.determinant() - 1.0).abs() > 1e-4
        || (rotation.transpose() * rotation - Matrix3::identity()).norm() > 1e-4
    {
        anyhow::bail!("transform rotation is not rigid");
    }
    Ok(Isometry3::from_parts(
        Translation3::new(matrix[(0, 3)], matrix[(1, 3)], matrix[(2, 3)]),
        UnitQuaternion::from_matrix(&rotation),
    ))
}

fn isometry_to_array(transform: &Isometry3<f64>) -> [[f64; 4]; 4] {
    let matrix = transform.to_homogeneous();
    std::array::from_fn(|row| std::array::from_fn(|column| matrix[(row, column)]))
}

#[cfg(test)]
mod tests {
    mod detector;
    mod inventory;
    mod layout;
    mod tracker;

    use super::*;
    use crate::{
        DistortionModel, Intrinsics, PixelFormat, Pose, StreamProfile,
        calibration::CALIBRATION_SCHEMA_VERSION, config::tests::deployed,
    };

    #[test]
    fn detection_log_retains_planar_candidates_and_reads_legacy_rows() {
        let mut value = serde_json::json!({
            "camera": "camera1", "tag_id": 3,
            "corners_px": [[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]],
            "timestamp_ns": 100, "side_px": 20.0,
            "decision_margin": 100.0, "hamming": 0
        });
        let mut detection: FiducialDetection = serde_json::from_value(value.clone()).unwrap();
        assert!(detection.camera_from_tag_candidates.is_empty());
        let pose = Isometry3::new(Vector3::new(0.1, -0.2, 0.7), Vector3::new(0.2, 0.3, -0.1));
        detection.camera_from_tag_candidates = vec![pose, pose.inverse()];
        let encoded = serde_json::to_string(&detection).unwrap();
        let decoded: FiducialDetection = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.camera_from_tag_candidates.len(), 2);
        for (actual, expected) in decoded
            .camera_from_tag_candidates
            .iter()
            .zip([pose, pose.inverse()])
        {
            assert!((actual.to_homogeneous() - expected.to_homogeneous()).norm() < 1e-12);
        }
        let mut invalid = isometry_to_array(&pose);
        invalid[0][0] = 10.0;
        value["camera_from_tag_candidates"] = serde_json::json!([invalid]);
        assert!(serde_json::from_value::<FiducialDetection>(value).is_err());
    }

    #[test]
    fn inventory_target_layout_must_be_a_path_or_absent() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let base: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("config/fiducials.json")).unwrap()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        for (layout, ok) in [
            (None, true),
            (Some(serde_json::Value::Null), true),
            (Some(serde_json::json!("config/xarm_hub_tags.json")), true),
            (Some(serde_json::json!(17)), false),
        ] {
            let mut value = base.clone();
            let target = value["targets"]["xarm_hub"].as_object_mut().unwrap();
            match layout {
                Some(layout) => target.insert("layout".into(), layout),
                None => target.remove("layout"),
            };
            let path = dir.path().join("fiducials.json");
            fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            assert_eq!(FiducialInventory::load(&path).is_ok(), ok, "{value}");
        }
    }

    #[test]
    fn repository_inventory_and_layout_status_validate() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let inventory = FiducialInventory::load(root.join("config/fiducials.json")).unwrap();
        let spec = inventory.target("xarm_hub").unwrap();
        assert_eq!(spec.ids, [466, 467, 468, 418, 254, 264, 255, 263]);
        let path = root.join("config/xarm_hub_tags.json");
        let layout = WristLayout::load(&path, &inventory, true).unwrap();
        assert_eq!(layout.parent_frame, "xarm/end_effector");
        let strict = WristLayout::load(&path, &inventory, false);
        assert_eq!(strict.is_ok(), layout.calibration_status == "calibrated");
        // A layout names its target by its ids: the hub's is the hub's, each
        // tag at its own edge.
        let hub = strict.unwrap();
        assert_eq!(
            hub.ee_from_tag.keys().copied().collect::<BTreeSet<_>>(),
            spec.ids.iter().copied().collect()
        );
        assert_eq!(hub.edge_m, spec.edge_m);
        for id in &spec.ids {
            assert_eq!(hub.edge_of(*id), spec.edge_of(*id), "tag {id}");
        }
    }

    #[test]
    fn the_condition_limit_scales_with_the_tag_edge_squared() {
        let reference = EstimatorConfig::default();
        let cube = EstimatorConfig::for_tag_edge(0.046).unwrap();
        assert!((cube.max_condition - reference.max_condition).abs() < 1e-6);
        let hub = EstimatorConfig::for_tag_edge(0.0195).unwrap();
        // A lone 19.5 mm hub sticker facing the camera reads up to 4.9e5,
        // beyond the cube's limit and inside its own.
        assert!(reference.max_condition < 4.9e5 && 4.9e5 < hub.max_condition);
        assert!(
            (hub.max_condition / reference.max_condition - (0.046_f64 / 0.0195).powi(2)).abs() < 1e-9
        );
        // Wherever the limit is stated, a solve is held to its smallest tag's.
        for edge_m in [0.015_f64, 0.0195, 0.046] {
            let limit = reference.max_condition * (0.046 / edge_m).powi(2);
            for config in [&reference, &cube, &hub] {
                assert!((config.max_condition_for(edge_m) / limit - 1.0).abs() < 1e-12);
            }
        }
        assert_eq!(
            hub.max_translation_sigma_mm,
            reference.max_translation_sigma_mm
        );
        for edge in [0.0, -0.02, f64::NAN, f64::INFINITY] {
            assert!(EstimatorConfig::for_tag_edge(edge).is_err(), "{edge}");
        }
    }

    #[test]
    fn material_layout_requires_measured_unique_inventory_target() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut inventory = FiducialInventory::load(root.join("config/fiducials.json")).unwrap();
        let mut spec = inventory.target("xarm_hub").unwrap().clone();
        spec.role = "rigid_target".into();
        spec.ids = vec![20, 21];
        spec.edge_m_by_id.clear();
        spec.parent_frame = Some("paper".into());
        inventory.targets.insert("paper".into(), spec);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("layout.json");
        let mut raw = serde_json::json!({"schema_version":SUPPORTED_LAYOUT_SCHEMA,"calibration_status":"calibrated",
            "inventory_hash":inventory.inventory_hash,"target_ids":[20,21],"edge_m":inventory.target("paper").unwrap().edge_m,
            "parent_frame":"paper", "tags":{
                "20":{"ee_from_tag":[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]},
                "21":{"ee_from_tag":[[1.,0.,0.,0.1],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]}}});
        fs::write(&path, serde_json::to_vec(&raw).unwrap()).unwrap();
        assert!(WristLayout::load_target(&path, &inventory, "paper", false).is_ok());
        inventory.targets.get_mut("xarm_hub").unwrap().ids.push(20);
        assert!(WristLayout::load_target(&path, &inventory, "paper", false).is_err());
        inventory.targets.get_mut("xarm_hub").unwrap().ids.pop();
        raw["calibration_status"] = "pending".into();
        fs::write(&path, serde_json::to_vec(&raw).unwrap()).unwrap();
        assert!(WristLayout::load_target(&path, &inventory, "paper", false).is_err());
    }

    #[test]
    fn rigid_fit_recovers_transform() {
        let model = [
            Point3::new(-1.0, 1.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(1.0, -1.0, 0.0),
            Point3::new(-1.0, -1.0, 0.0),
        ];
        let truth = Isometry3::from_parts(
            Translation3::new(0.2, -0.1, 0.7),
            UnitQuaternion::from_scaled_axis(Vector3::new(0.2, -0.3, 0.4)),
        );
        let measured: Vec<_> = model
            .iter()
            .map(|point| truth.transform_point(point))
            .collect();
        let fit = fit_rigid(&model, &measured).unwrap();
        assert!((fit.translation.vector - truth.translation.vector).norm() < 1e-10);
        assert!((fit.rotation.inverse() * truth.rotation).angle() < 1e-10);
    }

    #[test]
    fn triangulation_recovers_point() {
        let point = Vector3::new(0.2, -0.1, 1.0);
        let origins = [Vector3::new(-0.5, 0.0, 0.0), Vector3::new(0.5, 0.2, 0.0)];
        let rays: Vec<_> = origins
            .into_iter()
            .map(|origin| (origin, (point - origin).normalize()))
            .collect();
        assert!((triangulate(&rays).unwrap() - point).norm() < 1e-10);
    }

    #[test]
    fn rotational_pose_delta_does_not_move_the_ee_origin() {
        let pose = Isometry3::from_parts(
            Translation3::new(0.8, -0.4, 1.2),
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        );
        let perturbed = apply_delta(&pose, [0.01, -0.02, 0.03, 0.0, 0.0, 0.0]);
        assert_eq!(perturbed.translation.vector, pose.translation.vector);
        assert!((perturbed.rotation.inverse() * pose.rotation).angle() > 0.0);
    }

    #[test]
    fn measured_twist_propagates_a_rotated_wrist_in_world_axes() {
        let last = Isometry3::from_parts(
            Translation3::new(0.8, -0.4, 1.2),
            UnitQuaternion::from_euler_angles(1.2, -0.7, 0.9),
        );
        let next = Isometry3::from_parts(
            Translation3::new(0.81, -0.42, 1.23),
            UnitQuaternion::from_euler_angles(0.04, -0.03, 0.02) * last.rotation,
        );
        let dt = 0.05;
        let twist = world_twist(&last, &next, dt);
        let forward = propagate_pose(&last, twist, dt);
        let backward = propagate_pose(&next, twist, -dt);
        assert!((forward.translation.vector - next.translation.vector).norm() < 1e-12);
        assert!((forward.rotation.inverse() * next.rotation).angle() < 1e-12);
        assert!((backward.translation.vector - last.translation.vector).norm() < 1e-12);
        assert!((backward.rotation.inverse() * last.rotation).angle() < 1e-12);
    }

    #[test]
    fn initializer_consensus_gate_drops_a_multi_tag_camera_outlier() {
        let detection = |camera: &str, tag_id| FiducialDetection {
            family: None,
            camera: camera.into(),
            tag_id,
            corners_px: [[0.0; 2]; 4],
            timestamp_ns: 0,
            side_px: 40.0,
            decision_margin: 100.0,
            hamming: 0,
            camera_from_tag_candidates: Vec::new(),
        };
        let detections = vec![
            detection("camera1", 3),
            detection("camera3", 3),
            detection("camera2", 3),
            detection("camera2", 6),
        ];
        let scores = BTreeMap::from([
            ("camera1:tag3".into(), 1.2),
            ("camera3:tag3".into(), 1.4),
            ("camera2:tag3".into(), 14.0),
            ("camera2:tag6".into(), 15.0),
        ]);

        let kept = sources_within_gate(&detections, &scores, 6.0);

        assert_eq!(kept.len(), 2);
        assert!(kept.iter().all(|item| item.camera != "camera2"));
    }

    /// A target holding only `ids` of the 36h11 tags in
    /// `scripts/tests/fixtures/fiducials/mixed.png` (3 and 5), which no
    /// mounted target carries.
    fn fixture_target(ids: &[usize], edge_m: f64) -> TargetSpec {
        serde_json::from_value(serde_json::json!({
            "family": "apriltag_36h11", "role": "test", "ids": ids, "edge_m": edge_m,
        }))
        .unwrap()
    }

    #[test]
    fn yuyv_frames_detect_from_the_luma_plane_and_depth_is_not_detectable() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut inventory = FiducialInventory::load(root.join("config/fiducials.json")).unwrap();
        inventory
            .targets
            .insert("fixture_5".into(), fixture_target(&[5], 0.046));
        let luma = image::open(root.join("scripts/tests/fixtures/fiducials/mixed.png"))
            .unwrap()
            .to_luma8();
        // Interleave a flat chroma plane the way a D555 color stream does.
        let yuyv = luma
            .as_raw()
            .iter()
            .flat_map(|&y| [y, 128])
            .collect::<Vec<u8>>();
        let profile = StreamProfile {
            stream: "color".into(),
            width: 1280,
            height: 320,
            fps_num: 30,
            fps_den: 1,
            format: PixelFormat::Yuyv,
        };
        let camera = CameraCalibration {
            sensor_name: "overhead_depth_color".into(),
            profile: profile.clone(),
            intrinsics: Intrinsics {
                width: 1280,
                height: 320,
                fx: 900.,
                fy: 900.,
                cx: 640.,
                cy: 160.,
            },
            distortion: DistortionModel {
                model: "brown_conrady".into(),
                coefficients: vec![0.; 8],
            },
            world_from_camera: Pose {
                rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                translation_m: [0.; 3],
            },
            depth_to_color: None,
            metadata: BTreeMap::new(),
        };
        let metadata = crate::FrameMetadata {
            sensor_name: camera.sensor_name.clone(),
            sensor_kind: crate::SensorKind::RealSense,
            sequence: 1,
            profile,
            timestamps: crate::FrameTimestamps {
                source_ns: None,
                source_domain: crate::TimestampDomain::HostUnix,
                rtp_timestamp: None,
                pipeline_pts_ns: None,
                pipeline_dts_ns: None,
                host_monotonic_ns: 0,
                host_unix_ns: 123,
                normalized_unix_ns: Some(123),
            },
            dropped_before: 0,
            calibration_id: None,
            flags: Vec::new(),
            attributes: BTreeMap::new(),
        };
        let color = crate::FrameRecord {
            metadata: metadata.clone(),
            payload: RecordedPayload::Video {
                width: 1280,
                height: 320,
                format: PixelFormat::Yuyv,
                bytes: yuyv,
            },
        };
        assert!(detectable_frame(&color));
        let mut detector = AprilTagDetector::new(&inventory, None, Some(1.)).unwrap();
        let found = detector.detect_frame(&camera, &color).unwrap();
        // The fixture's tag 5, the only one a target holds.
        assert_eq!(
            found.iter().map(|d| d.tag_id).collect::<BTreeSet<_>>(),
            BTreeSet::from([5])
        );

        let depth = crate::FrameRecord {
            metadata,
            payload: RecordedPayload::Depth {
                width: 1280,
                height: 320,
                bytes: vec![0; 1280 * 320 * 2],
            },
        };
        assert!(!detectable_frame(&depth));
        let error = detector
            .detect_frame(&camera, &depth)
            .unwrap_err()
            .to_string();
        assert!(error.contains("depth plane"), "{error}");
    }

    #[test]
    fn mixed_family_scene_filters_by_family_and_preserves_rotated_corners() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut inventory = FiducialInventory::load(root.join("config/fiducials.json")).unwrap();
        inventory
            .targets
            .insert("fixture_3".into(), fixture_target(&[3], 0.047));
        inventory
            .targets
            .insert("fixture_5".into(), fixture_target(&[5], 0.046));
        let original = image::open(root.join("scripts/tests/fixtures/fiducials/mixed.png"))
            .unwrap()
            .to_luma8();
        for turns in 0..4 {
            // Rotate each square in place to test decoded tag-frame ordering.
            let mut canvas = original.clone();
            for col in 0..4 {
                let mut tile =
                    image::imageops::crop_imm(&original, col * 320, 0, 320, 320).to_image();
                for _ in 0..turns {
                    tile = image::imageops::rotate270(&tile);
                }
                image::imageops::replace(&mut canvas, &tile, i64::from(col * 320), 0);
            }
            let camera = CameraCalibration {
                sensor_name: "synthetic".into(),
                profile: StreamProfile {
                    stream: "main".into(),
                    width: 1280,
                    height: 320,
                    fps_num: 20,
                    fps_den: 1,
                    format: PixelFormat::Y8,
                },
                intrinsics: Intrinsics {
                    width: 1280,
                    height: 320,
                    fx: 900.,
                    fy: 900.,
                    cx: 640.,
                    cy: 160.,
                },
                distortion: DistortionModel {
                    model: "brown_conrady".into(),
                    coefficients: vec![0.; 8],
                },
                world_from_camera: Pose {
                    rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                    translation_m: [0.; 3],
                },
                depth_to_color: None,
                metadata: BTreeMap::new(),
            };
            let frame = crate::FrameRecord {
                metadata: crate::FrameMetadata {
                    sensor_name: camera.sensor_name.clone(),
                    sensor_kind: crate::SensorKind::PoE,
                    sequence: 1,
                    profile: camera.profile.clone(),
                    timestamps: crate::FrameTimestamps {
                        source_ns: None,
                        source_domain: crate::TimestampDomain::HostUnix,
                        rtp_timestamp: None,
                        pipeline_pts_ns: None,
                        pipeline_dts_ns: None,
                        host_monotonic_ns: 0,
                        host_unix_ns: 123,
                        normalized_unix_ns: Some(123),
                    },
                    dropped_before: 0,
                    calibration_id: None,
                    flags: Vec::new(),
                    attributes: BTreeMap::new(),
                },
                payload: RecordedPayload::Video {
                    width: 1280,
                    height: 320,
                    format: PixelFormat::Y8,
                    bytes: canvas.into_raw(),
                },
            };
            // Tags 3 and 5 (36h11) are on one fixture target each, and the
            // scene's 16h5 tag is in no inventory target: each detector keeps
            // its own target's tags.
            for (target, ids) in [
                (None, vec![3, 5]),
                (Some("fixture_3"), vec![3]),
                (Some("fixture_5"), vec![5]),
            ] {
                let mut detector = AprilTagDetector::new(&inventory, target, Some(1.)).unwrap();
                let found = detector.detect_frame(&camera, &frame).unwrap();
                assert_eq!(
                    found.iter().map(|d| d.tag_id).collect::<BTreeSet<_>>(),
                    ids.into_iter().collect()
                );
                for detection in found {
                    assert_eq!(detection.family.as_deref(), Some("apriltag_36h11"));
                    let x = if detection.tag_id == 3 { 360. } else { 1000. };
                    let expected = [[x, 40.], [x + 239., 40.], [x + 239., 279.], [x, 279.]];
                    for (index, actual) in detection.corners_px.iter().enumerate() {
                        let expected = expected[(index + 4 - turns) % 4];
                        assert!((actual[0] - expected[0]).hypot(actual[1] - expected[1]) < 2.);
                    }
                    let target = if detection.tag_id == 3 { "fixture_3" } else { "fixture_5" };
                    let edge = inventory.target(target).unwrap().edge_m;
                    assert!(!detection.camera_from_tag_candidates.is_empty());
                    assert!(
                        detection.camera_from_tag_candidates.iter().any(|pose| (pose
                            .translation
                            .z
                            - 900. * edge / 240.)
                            .abs()
                            < 0.002)
                    );
                }
            }
        }
    }

    #[test]
    fn decimated_quad_search_preserves_refined_tag_corners() {
        let target: TargetSpec = serde_json::from_value(serde_json::json!({
            "family": "apriltag_16h5", "role": "test", "ids": [8], "edge_m": 0.056,
        }))
        .unwrap();
        let live = DetectorProfile {
            scale: 1.0,
            min_side_px: 12.0,
            corner_refinement: true,
            quad_decimate: 1.0,
        };
        let inventory = FiducialInventory {
            detector: BTreeMap::from([("live".into(), live)]),
            targets: BTreeMap::from([("sixteen".into(), target)]),
            inventory_hash: "synthetic-inventory".into(),
            source: PathBuf::from("synthetic"),
        };
        let factory = AprilTagDetectorFactory::new(&inventory, Some("sixteen"), Some(1.0)).unwrap();
        let tag = image::open(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../urdf/meshes/tags/16h5_008_56mm/tag.png"),
        )
        .unwrap()
        .to_luma8();
        for side in [24, 36, 72, 80, 120, 240] {
            let tag =
                image::imageops::resize(&tag, side, side, image::imageops::FilterType::Nearest);
            let mut canvas = image::GrayImage::from_pixel(side + 80, side + 80, image::Luma([255]));
            image::imageops::replace(&mut canvas, &tag, 40, 40);
            let mut input = Image::zeros_with_stride(
                canvas.width() as usize,
                canvas.height() as usize,
                canvas.width() as usize,
            )
            .unwrap();
            input.as_slice_mut().copy_from_slice(canvas.as_raw());
            let mut reference = factory
                .clone()
                .with_quad_decimate(1.0)
                .unwrap()
                .build(1)
                .unwrap();
            let mut optimized = factory
                .clone()
                .with_quad_decimate(2.0)
                .unwrap()
                .build(1)
                .unwrap();
            let a = reference.detectors[0].1.detect(&input);
            if side < 80 {
                optimized.detectors[0]
                    .1
                    .set_decimation(optimized.reacquire_quad_decimate as f32);
            }
            let b = optimized.detectors[0].1.detect(&input);
            assert_eq!(a.len(), 1, "reference side={side}");
            assert_eq!(b.len(), 1, "decimated side={side}");
            assert_eq!(a[0].id(), b[0].id());
            for (a, b) in a[0].corners().iter().zip(b[0].corners()) {
                assert!(
                    (a[0] - b[0]).hypot(a[1] - b[1]) < 0.5,
                    "corner changed at side={side}"
                );
            }
        }
        assert!(factory.clone().with_quad_decimate(f64::NAN).is_err());
        assert!(factory.with_quad_decimate(0.5).is_err());
    }
    #[test]
    fn synthetic_multicamera_tracker_recovers_ee_pose() {
        if !deployed("../../config/fiducials.json") {
            return;
        }
        let calibration = synthetic_stereo_bundle();
        let inventory = FiducialInventory {
            detector: BTreeMap::new(),
            targets: BTreeMap::from([(
                "wrist".into(),
                TargetSpec {
                    family: "apriltag_16h5".into(),
                    role: "rigid_ee".into(),
                    ids: vec![3, 6, 7, 8],
                    edge_m: 0.056,
                    edge_m_by_id: BTreeMap::new(),
                    layout: None,
                    parent_frame: Some("xarm/end_effector".into()),
                    minimum_acquisition_ids: Some(2),
                    ambiguity_group: None,
                    minimum_calibration_observations: None,
                    minimum_calibration_poses_per_id: None,
                    max_calibration_corner_px: None,
                    max_calibration_residual_mm: None,
                    max_calibration_parent_distance_mm: None,
                },
            )]),
            inventory_hash: "synthetic-inventory".into(),
            source: PathBuf::from("synthetic"),
        };
        let layout = WristLayout {
            family: "apriltag_16h5".into(),
            require_family_ids: BTreeSet::new(),
            calibration_status: "calibrated".into(),
            edge_m: 0.056,
            edge_m_by_id: BTreeMap::new(),
            ee_from_tag: BTreeMap::from([
                (3, Isometry3::translation(-0.055, 0.0, 0.0)),
                (
                    6,
                    Isometry3::from_parts(
                        Translation3::new(0.055, 0.015, 0.01),
                        UnitQuaternion::from_euler_angles(0.08, -0.12, 0.15),
                    ),
                ),
                (
                    7,
                    Isometry3::from_parts(
                        Translation3::new(0.0, -0.05, -0.01),
                        UnitQuaternion::from_euler_angles(-0.1, 0.06, -0.2),
                    ),
                ),
                (
                    8,
                    Isometry3::from_parts(
                        Translation3::new(0.0, 0.05, 0.015),
                        UnitQuaternion::from_euler_angles(0.12, 0.04, 0.22),
                    ),
                ),
            ]),
            parent_frame: "xarm/end_effector".into(),
            layout_hash: "synthetic-layout".into(),
            inventory_hash: "synthetic-inventory".into(),
        };
        let truth = Isometry3::from_parts(
            Translation3::new(0.03, -0.02, 1.1),
            UnitQuaternion::from_euler_angles(0.12, -0.16, 0.08),
        );
        let mut detections = Vec::new();
        for (camera_name, camera_calibration) in &calibration.cameras {
            let model = CameraModel::new(camera_calibration).unwrap();
            for tag_id in [3, 6] {
                let corners_px = layout.corners_ee(tag_id).unwrap().map(|corner| {
                    let pixel = model.project(&truth.transform_point(&corner)).unwrap();
                    [pixel.x, pixel.y]
                });
                detections.push(FiducialDetection {
                    family: None,
                    camera: camera_name.clone(),
                    tag_id,
                    corners_px,
                    timestamp_ns: 1_000_000_000,
                    side_px: 40.0,
                    decision_margin: 100.0,
                    hamming: 0,
                    camera_from_tag_candidates: Vec::new(),
                });
            }
        }
        let mut tracker = RustEeTracker::new(
            &calibration,
            &inventory,
            layout,
            EstimatorConfig {
                max_condition: f64::INFINITY,
                max_translation_sigma_mm: f64::INFINITY,
                max_rotation_sigma_deg: f64::INFINITY,
                ..EstimatorConfig::default()
            },
        )
        .unwrap();
        // A coarse seed outside every source gate must get a chance to
        // converge; the original seed remains among the ranked candidates.
        let coarse = apply_delta(&truth, [0.04, -0.03, 0.02, 0.04, -0.03, 0.02]);
        assert!(
            tracker
                .source_rmses(&coarse, &detections, 1_000_000_000)
                .values()
                .all(|rmse| *rmse > tracker.config.max_source_rmse_px)
        );
        let refined = tracker
            .select_initializer(vec![coarse], &detections, 1_000_000_000)
            .unwrap();
        assert!((refined.translation.vector - truth.translation.vector).norm() < 1e-6);
        assert!((refined.rotation.inverse() * truth.rotation).angle() < 1e-6);
        // An already valid initializer is not changed by the fallback.
        let exact = tracker
            .select_initializer(vec![truth], &detections, 1_000_000_000)
            .unwrap();
        assert_eq!(exact, truth);
        let wrong_family = detections.iter().cloned().map(|mut detection| {
            detection.family = Some("apriltag_36h11".into());
            detection
        }).collect();
        let rejected =
            tracker.update_constrained(3, 600_000_000, 0, wrong_family, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(rejected.status, "unavailable");
        assert!(rejected.reason.unwrap().contains("no configured wrist tags"));
        tracker.layout.require_family_ids = BTreeSet::from([3, 6]);
        let rejected = tracker.update_constrained(
            4,
            700_000_000,
            0,
            detections.clone(),
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(rejected.status, "unavailable");
        assert!(rejected.reason.unwrap().contains("no configured wrist tags"));
        tracker.layout.require_family_ids.clear();
        let mut ambiguous = detections.clone();
        ambiguous.push(detections[0].clone());
        let duplicate_rejection =
            tracker.update_constrained(5, 800_000_000, 0, ambiguous, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(duplicate_rejection.status, "unavailable");
        assert!(
            duplicate_rejection
                .reason
                .as_deref()
                .unwrap()
                .contains("ambiguous duplicate wrist IDs")
        );
        let acquisition_rejection = tracker.update_constrained(
            6,
            900_000_000,
            0,
            detections
                .iter()
                .filter(|item| item.tag_id == 3)
                .cloned()
                .collect(),
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(acquisition_rejection.status, "unavailable");
        assert!(
            acquisition_rejection
                .reason
                .as_deref()
                .unwrap()
                .contains("acquisition needs 2 tag ids")
        );
        let one_tag = detections
            .iter()
            .filter(|item| item.tag_id == 3)
            .cloned()
            .collect();
        let estimate =
            tracker.update_constrained(7, 1_000_000_000, 0, detections, 12.5, 0.0, Instant::now(), 0);
        assert_eq!(estimate.status, "measured", "{:?}", estimate.reason);
        assert_eq!(estimate.queue_latency_ms, 12.5);
        assert!(estimate.latency_ms >= estimate.queue_latency_ms);
        let recovered = isometry_from_array(estimate.world_from_ee.unwrap()).unwrap();
        assert!((recovered.translation.vector - truth.translation.vector).norm() < 1e-5);
        assert!((recovered.rotation.inverse() * truth.rotation).angle() < 1e-5);
        assert!(estimate.reprojection_rmse_px.unwrap() < 1e-5);
        assert_eq!(estimate.used_tags, [3, 6]);
        assert_eq!(estimate.used_cameras, ["cam_left", "cam_right"]);
        // ROI projection must contain the actual solved corners, and expire
        // with the pose prediction rather than hiding loss indefinitely.
        let mut set = SynchronizedFrameSet {
            sequence: 7,
            timestamp_basis: "test".into(),
            timestamp_ns: 1_000_000_000,
            maximum_skew_ns: 0,
            frames: BTreeMap::new(),
        };
        for (name, camera) in &calibration.cameras {
            let metadata = crate::FrameMetadata {
                sensor_name: name.clone(),
                sensor_kind: crate::SensorKind::PoE,
                sequence: 7,
                profile: camera.profile.clone(),
                timestamps: crate::FrameTimestamps {
                    source_ns: None,
                    source_domain: crate::TimestampDomain::HostUnix,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 0,
                    host_unix_ns: 1_000_000_000,
                    normalized_unix_ns: Some(1_000_000_000),
                },
                dropped_before: 0,
                calibration_id: Some(calibration.bundle_id.clone()),
                flags: Vec::new(),
                attributes: BTreeMap::new(),
            };
            set.frames.insert(
                name.clone(),
                crate::FrameRecord {
                    metadata,
                    payload: RecordedPayload::Encoded {
                        format: crate::PixelFormat::H264,
                        bytes: vec![0],
                    },
                },
            );
        }
        // Exercise the native detector boundary with the same calibrated
        // frame metadata. Tiny clipped ROIs must reacquire, never enter the
        // C threshold routine with fewer than one decimated 4x4 tile.
        let detector_inventory = FiducialInventory::load(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/fiducials.json"),
        )
        .unwrap();
        let mut detector =
            AprilTagDetectorFactory::new(&detector_inventory, Some("xarm_hub"), Some(1.0))
                .unwrap()
                .with_quad_decimate(2.0)
                .unwrap()
                .build(1)
                .unwrap();
        let camera = &calibration.cameras["cam_left"];
        let mut frame = set.frames["cam_left"].clone();
        frame.payload = RecordedPayload::Video {
            format: PixelFormat::Y8,
            width: 32,
            height: 32,
            bytes: vec![128; 32 * 32],
        };
        for (x1, y1) in [(3, 32), (32, 3), (3, 3)] {
            let result = detector
                .detect_frame_profiled(
                    camera,
                    &frame,
                    Some(DetectionRoi {
                        x0: 0,
                        y0: 0,
                        x1,
                        y1,
                    }),
                    false,
                )
                .unwrap();
            assert_eq!(result.roi_camera_count, 0);
            assert!(result.detections.is_empty());
        }
        frame.payload = RecordedPayload::Video {
            format: PixelFormat::Y8,
            width: 3,
            height: 32,
            bytes: vec![128; 3 * 32],
        };
        assert!(
            detector
                .detect_frame_profiled(camera, &frame, None, false)
                .is_err()
        );
        let rois = tracker.predicted_rois(&set, 20);
        assert_eq!(rois.len(), 2);
        for (name, detections) in &estimate.detections {
            for detection in detections {
                for [x, y] in detection.corners_px {
                    let roi = rois[name];
                    assert!(
                        x >= roi.x0 as f64
                            && x < roi.x1 as f64
                            && y >= roi.y0 as f64
                            && y < roi.y1 as f64
                    );
                }
            }
        }
        set.timestamp_ns += 300_000_000;
        assert!(tracker.predicted_rois(&set, 20).is_empty());

        let partial_rejection =
            tracker.update_constrained(8, 1_050_000_000, 0, one_tag, 0.0, 0.0, Instant::now(), 2);
        assert_eq!(partial_rejection.status, "predicted");
        assert!(
            partial_rejection
                .reason
                .as_deref()
                .unwrap()
                .contains("pose update needs 2 tag ids")
        );

        let predicted =
            tracker.update_constrained(9, 1_100_000_000, 0, Vec::new(), 0.0, 0.0, Instant::now(), 0);
        assert_eq!(predicted.status, "predicted");
        assert!(predicted.world_from_ee.is_some());
        let expired =
            tracker.update_constrained(10, 1_300_000_001, 0, Vec::new(), 0.0, 0.0, Instant::now(), 0);
        assert_eq!(expired.status, "unavailable");
        assert!(expired.world_from_ee.is_none());
    }

    fn synthetic_stereo_bundle() -> CalibrationBundle {
        let profile = StreamProfile {
            stream: "main".into(),
            width: 1280,
            height: 720,
            fps_num: 20,
            fps_den: 1,
            format: PixelFormat::Bgr8,
        };
        let camera = |name: &str, x: f64| CameraCalibration {
            sensor_name: name.into(),
            profile: profile.clone(),
            intrinsics: Intrinsics {
                width: 1280,
                height: 720,
                fx: 900.0,
                fy: 900.0,
                cx: 640.0,
                cy: 360.0,
            },
            distortion: DistortionModel {
                model: "brown_conrady".into(),
                coefficients: vec![0.0; 8],
            },
            world_from_camera: Pose {
                rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                translation_m: [x, 0.0, 0.0],
            },
            depth_to_color: None,
            metadata: BTreeMap::new(),
        };
        CalibrationBundle {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            bundle_id: String::new(),
            world_frame: "world".into(),
            cameras: BTreeMap::from([
                ("cam_left".into(), camera("cam_left", -0.25)),
                ("cam_right".into(), camera("cam_right", 0.25)),
            ]),
        }
        .with_computed_id()
        .unwrap()
    }

    fn project_layout_tags(
        calibration: &CalibrationBundle,
        layout: &WristLayout,
        pose: &Isometry3<f64>,
        tag_ids: &[usize],
        timestamp_ns: i128,
    ) -> Vec<FiducialDetection> {
        let mut detections = Vec::new();
        for (camera_name, camera_calibration) in &calibration.cameras {
            let model = CameraModel::new(camera_calibration).unwrap();
            for &tag_id in tag_ids {
                let corners_px = layout.corners_ee(tag_id).unwrap().map(|corner| {
                    let pixel = model.project(&pose.transform_point(&corner)).unwrap();
                    [pixel.x, pixel.y]
                });
                detections.push(FiducialDetection {
                    family: Some(layout.family.clone()),
                    camera: camera_name.clone(),
                    tag_id,
                    corners_px,
                    timestamp_ns,
                    side_px: 40.0,
                    decision_margin: 100.0,
                    hamming: 0,
                    camera_from_tag_candidates: Vec::new(),
                });
            }
        }
        detections
    }

    fn two_tag_wrist_tracker(calibration: &CalibrationBundle) -> (RustEeTracker, WristLayout) {
        let target: TargetSpec = serde_json::from_value(serde_json::json!({
            "family": "apriltag_16h5",
            "role": "rigid_ee",
            "ids": [3, 6],
            "edge_m": 0.056,
            "parent_frame": "xarm/end_effector",
            "minimum_acquisition_ids": 2,
        }))
        .unwrap();
        let inventory = FiducialInventory {
            detector: BTreeMap::new(),
            targets: BTreeMap::from([("wrist".into(), target)]),
            inventory_hash: "synthetic-inventory".into(),
            source: PathBuf::from("synthetic"),
        };
        let layout = WristLayout {
            family: "apriltag_16h5".into(),
            require_family_ids: BTreeSet::new(),
            calibration_status: "calibrated".into(),
            edge_m: 0.056,
            edge_m_by_id: BTreeMap::new(),
            ee_from_tag: BTreeMap::from([
                (3, Isometry3::translation(-0.055, 0.0, 0.0)),
                (
                    6,
                    Isometry3::from_parts(
                        Translation3::new(0.055, 0.015, 0.01),
                        UnitQuaternion::from_euler_angles(0.08, -0.12, 0.15),
                    ),
                ),
            ]),
            parent_frame: "xarm/end_effector".into(),
            layout_hash: "synthetic-layout".into(),
            inventory_hash: "synthetic-inventory".into(),
        };
        let tracker = RustEeTracker::new(
            calibration,
            &inventory,
            layout.clone(),
            // Stated at the tags' own edge, so a test's max_condition is their solve's limit.
            EstimatorConfig {
                max_condition: f64::INFINITY,
                max_translation_sigma_mm: f64::INFINITY,
                max_rotation_sigma_deg: f64::INFINITY,
                ..EstimatorConfig::for_tag_edge(0.056).unwrap()
            },
        )
        .unwrap();
        (tracker, layout)
    }

    #[test]
    fn outlier_tag_cannot_bypass_tag_count_or_single_tag_continuation_gates() {
        let calibration = synthetic_stereo_bundle();
        let (mut tracker, layout) = two_tag_wrist_tracker(&calibration);
        let truth = Isometry3::from_parts(
            Translation3::new(0.03, -0.02, 1.1),
            UnitQuaternion::from_euler_angles(0.12, -0.16, 0.08),
        );
        let outlier_tag6 = |pose: &Isometry3<f64>, timestamp_ns: i128| {
            let mut det = project_layout_tags(&calibration, &layout, pose, &[6], timestamp_ns)
                .into_iter()
                .next()
                .unwrap();
            for corner in &mut det.corners_px {
                corner[0] += 50.0;
                corner[1] += 50.0;
            }
            det
        };

        let mut acquire = project_layout_tags(&calibration, &layout, &truth, &[3], 1_000_000_000);
        acquire.push(outlier_tag6(&truth, 1_000_000_000));
        let rejected =
            tracker.update_constrained(1, 1_000_000_000, 0, acquire, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(rejected.status, "unavailable");
        assert!(rejected.reason.as_deref().unwrap().contains("acquisition needs 2 tag ids"));

        let acquired = tracker.update_constrained(
            2,
            1_000_000_000,
            0,
            project_layout_tags(&calibration, &layout, &truth, &[3, 6], 1_000_000_000),
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(acquired.status, "measured", "{:?}", acquired.reason);

        let mut partial = project_layout_tags(&calibration, &layout, &truth, &[3], 1_050_000_000);
        partial.push(outlier_tag6(&truth, 1_050_000_000));
        let partial_rejected =
            tracker.update_constrained(3, 1_050_000_000, 0, partial, 0.0, 0.0, Instant::now(), 2);
        assert_eq!(partial_rejected.status, "predicted");
        assert!(partial_rejected.reason.as_deref().unwrap().contains("pose update needs 2 tag ids"));

        let jumped = Isometry3::from_parts(Translation3::new(0.28, -0.02, 1.1), truth.rotation);
        let mut jump = project_layout_tags(&calibration, &layout, &jumped, &[3], 1_100_000_000);
        jump.push(outlier_tag6(&jumped, 1_100_000_000));
        let jump_rejected =
            tracker.update_constrained(4, 1_100_000_000, 0, jump, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(jump_rejected.status, "predicted");
        assert!(
            jump_rejected
                .reason
                .as_deref()
                .unwrap()
                .contains("single-tag continuation disagrees with tracked pose")
        );
    }

    #[test]
    fn tracker_uses_its_layouts_target_acquisition_requirement() {
        let calibration = synthetic_stereo_bundle();
        let paper_spec: TargetSpec = serde_json::from_value(serde_json::json!({
            "family": "apriltag_36h11",
            "role": "rigid_target",
            "ids": [20, 21, 22],
            "edge_m": 0.056,
            "parent_frame": "paper",
            "minimum_acquisition_ids": 3,
        }))
        .unwrap();
        let paper_layout = WristLayout {
            family: "apriltag_36h11".into(),
            require_family_ids: BTreeSet::new(),
            calibration_status: "calibrated".into(),
            edge_m: 0.056,
            edge_m_by_id: BTreeMap::new(),
            ee_from_tag: BTreeMap::from([
                (20, Isometry3::translation(-0.06, 0.0, 0.0)),
                (21, Isometry3::translation(0.0, 0.05, 0.0)),
                (22, Isometry3::translation(0.06, 0.0, 0.0)),
            ]),
            parent_frame: "paper".into(),
            layout_hash: "paper-layout".into(),
            inventory_hash: "paper-inventory".into(),
        };
        let config = EstimatorConfig {
            max_condition: f64::INFINITY,
            max_translation_sigma_mm: f64::INFINITY,
            max_rotation_sigma_deg: f64::INFINITY,
            ..EstimatorConfig::default()
        };
        let truth = Isometry3::translation(0.0, 0.0, 1.1);

        let paper_only = FiducialInventory {
            detector: BTreeMap::new(),
            targets: BTreeMap::from([("paper".into(), paper_spec)]),
            inventory_hash: "paper-inventory".into(),
            source: PathBuf::from("synthetic"),
        };
        let mut tracker =
            RustEeTracker::new(&calibration, &paper_only, paper_layout.clone(), config.clone())
                .unwrap();
        let two_tags =
            project_layout_tags(&calibration, &paper_layout, &truth, &[20, 21], 1_000_000_000);
        let rejected = tracker.update_constrained(
            1, 1_000_000_000, 0, two_tags.clone(), 0.0, 0.0, Instant::now(), 0,
        );
        assert_eq!(rejected.status, "unavailable");
        assert!(rejected.reason.as_deref().unwrap().contains("acquisition needs 3 tag ids"));
        let all_tags =
            project_layout_tags(&calibration, &paper_layout, &truth, &[20, 21, 22], 1_050_000_000);
        let acquired =
            tracker.update_constrained(2, 1_050_000_000, 0, all_tags, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(acquired.status, "measured", "{:?}", acquired.reason);

        let mut with_wrist = paper_only;
        let wrist_spec: TargetSpec = serde_json::from_value(serde_json::json!({
            "family": "apriltag_16h5",
            "role": "rigid_ee",
            "ids": [3, 6],
            "edge_m": 0.056,
            "parent_frame": "xarm/end_effector",
            "minimum_acquisition_ids": 2,
        }))
        .unwrap();
        with_wrist.targets.insert("wrist".into(), wrist_spec);
        let mut tracker =
            RustEeTracker::new(&calibration, &with_wrist, paper_layout, config).unwrap();
        let rejected =
            tracker.update_constrained(1, 1_000_000_000, 0, two_tags, 0.0, 0.0, Instant::now(), 0);
        assert_eq!(rejected.status, "unavailable");
        assert!(rejected.reason.as_deref().unwrap().contains("acquisition needs 3 tag ids"));
    }

    #[test]
    fn uncalibrated_camera_detections_cannot_satisfy_gates_or_report_as_used() {
        let calibration = synthetic_stereo_bundle();
        let (mut tracker, layout) = two_tag_wrist_tracker(&calibration);
        let truth = Isometry3::from_parts(
            Translation3::new(0.03, -0.02, 1.1),
            UnitQuaternion::from_euler_angles(0.12, -0.16, 0.08),
        );

        let mut single_calibrated =
            project_layout_tags(&calibration, &layout, &truth, &[3], 1_000_000_000)
                .into_iter()
                .find(|det| det.camera == "cam_left")
                .unwrap();
        let cam_left = CameraModel::new(&calibration.cameras["cam_left"]).unwrap();
        let camera_from_tag =
            cam_left.world_from_camera.inverse() * truth * layout.ee_from_tag[&3];
        single_calibrated.camera_from_tag_candidates = vec![camera_from_tag];

        let uncalibrated = FiducialDetection {
            family: Some("apriltag_16h5".into()),
            camera: "cam_uncalibrated".into(),
            tag_id: 6,
            corners_px: [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]],
            timestamp_ns: 1_000_000_000,
            side_px: 40.0,
            decision_margin: 100.0,
            hamming: 0,
            camera_from_tag_candidates: Vec::new(),
        };

        let scores = tracker.source_rmses(
            &truth,
            std::slice::from_ref(&uncalibrated),
            1_000_000_000,
        );
        assert!(scores["cam_uncalibrated:tag6"].is_infinite());

        let rejected = tracker.update_constrained(
            1,
            1_000_000_000,
            0,
            vec![single_calibrated, uncalibrated.clone()],
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(rejected.status, "unavailable");
        assert!(
            rejected
                .reason
                .as_deref()
                .unwrap()
                .contains("acquisition needs 2 tag ids"),
            "{:?}",
            rejected.reason
        );

        let mut with_extra =
            project_layout_tags(&calibration, &layout, &truth, &[3, 6], 1_050_000_000);
        with_extra.push(uncalibrated);
        let measured = tracker.update_constrained(
            2,
            1_050_000_000,
            0,
            with_extra,
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(measured.status, "measured", "{:?}", measured.reason);
        assert_eq!(measured.used_cameras, ["cam_left", "cam_right"]);
        assert_eq!(measured.corner_count, 16);
    }

    #[test]
    fn expired_twist_does_not_corrupt_skewed_reacquisition() {
        let calibration = synthetic_stereo_bundle();
        let (mut tracker, layout) = two_tag_wrist_tracker(&calibration);
        let start = Isometry3::translation(0.0, 0.0, 1.1);
        let moved = Isometry3::translation(0.05, 0.0, 1.1);
        let first = tracker.update_constrained(
            1, 1_000_000_000, 0,
            project_layout_tags(&calibration, &layout, &start, &[3, 6], 1_000_000_000),
            0.0, 0.0, Instant::now(), 0,
        );
        assert_eq!(first.status, "measured", "{:?}", first.reason);
        let second = tracker.update_constrained(
            2, 1_050_000_000, 0,
            project_layout_tags(&calibration, &layout, &moved, &[3, 6], 1_050_000_000),
            0.0, 0.0, Instant::now(), 0,
        );
        assert_eq!(second.status, "measured", "{:?}", second.reason);

        let moving_left = Isometry3::translation(0.10, 0.0, 1.1);
        let moving_right = Isometry3::translation(0.13, 0.0, 1.1);
        let mut skewed_moving: Vec<_> =
            project_layout_tags(&calibration, &layout, &moving_left, &[3, 6], 1_100_000_000)
                .into_iter()
                .filter(|det| det.camera == "cam_left")
                .collect();
        skewed_moving.extend(
            project_layout_tags(&calibration, &layout, &moving_right, &[3, 6], 1_130_000_000)
                .into_iter()
                .filter(|det| det.camera == "cam_right"),
        );
        let third = tracker.update_constrained(
            3, 1_100_000_000, 30_000_000, skewed_moving, 0.0, 0.0, Instant::now(), 0,
        );
        assert_eq!(third.status, "measured", "{:?}", third.reason);
        assert_eq!(third.used_cameras, ["cam_left", "cam_right"]);
        assert!(third.reprojection_rmse_px.unwrap() < 1e-5);

        let mut skewed_stationary =
            project_layout_tags(&calibration, &layout, &moved, &[3, 6], 2_000_000_000);
        for det in &mut skewed_stationary {
            if det.camera == "cam_right" {
                det.timestamp_ns = 2_030_000_000;
            }
        }
        let reacquired = tracker.update_constrained(
            4, 2_000_000_000, 30_000_000, skewed_stationary, 0.0, 0.0, Instant::now(), 0,
        );
        assert_eq!(reacquired.status, "measured", "{:?}", reacquired.reason);
        assert_eq!(reacquired.used_cameras, ["cam_left", "cam_right"]);
        assert!(reacquired.rejected_sources.is_empty());
        assert_eq!(reacquired.corner_count, 16);
        assert!(reacquired.reprojection_rmse_px.unwrap() < 1e-5);
        let recovered = isometry_from_array(reacquired.world_from_ee.unwrap()).unwrap();
        assert!((recovered.translation.vector - moved.translation.vector).norm() < 1e-5);
    }

    #[test]
    fn detect_frame_rejects_overflowing_dimensions_without_panicking() {
        let target: TargetSpec = serde_json::from_value(serde_json::json!({
            "family": "apriltag_16h5", "role": "test", "ids": [8], "edge_m": 0.056,
        }))
        .unwrap();
        let inventory = FiducialInventory {
            detector: BTreeMap::from([(
                "live".into(),
                DetectorProfile { scale: 1.0, min_side_px: 12.0, corner_refinement: true, quad_decimate: 1.0 },
            )]),
            targets: BTreeMap::from([("sixteen".into(), target)]),
            inventory_hash: "synthetic-inventory".into(),
            source: PathBuf::from("synthetic"),
        };
        let mut detector = AprilTagDetector::new(&inventory, Some("sixteen"), Some(1.0)).unwrap();
        let calibration = synthetic_stereo_bundle();
        let camera = &calibration.cameras["cam_left"];
        let frame = crate::FrameRecord {
            metadata: crate::FrameMetadata {
                sensor_name: camera.sensor_name.clone(),
                sensor_kind: crate::SensorKind::RealSense,
                sequence: 1,
                profile: camera.profile.clone(),
                timestamps: crate::FrameTimestamps {
                    source_ns: None,
                    source_domain: crate::TimestampDomain::HostUnix,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 0,
                    host_unix_ns: 123,
                    normalized_unix_ns: Some(123),
                },
                dropped_before: 0,
                calibration_id: None,
                flags: Vec::new(),
                attributes: BTreeMap::new(),
            },
            payload: RecordedPayload::Video {
                format: PixelFormat::Rgb8,
                width: u32::MAX,
                height: u32::MAX,
                bytes: Vec::new(),
            },
        };
        let error = detector.detect_frame(camera, &frame).unwrap_err();
        assert!(error.to_string().contains("byte size overflows usize"), "{error}");
    }
}
