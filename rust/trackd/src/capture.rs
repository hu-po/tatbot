//! The overhead RGB-D set as an estimator reads it: every payload written
//! digest-bound beside one `tatbot.session-surface/1` manifest. Shared by the
//! supervisors that hand the overhead view to a Python estimator.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tatbot_visiond::{FrameRecord, ReceivedFrameSet};

/// The capture group, fleet role and request key of the overhead RGB-D view.
pub const OVERHEAD: &str = "overhead-depth";

/// Every frame of the overhead set written digest-bound beside its manifest
/// entry, with the exposure window the frames span.
fn frame_entries(
    directory: &Path,
    frames: &[FrameRecord],
) -> Result<(serde_json::Map<String, serde_json::Value>, (i128, i128))> {
    ensure!(
        !frames.is_empty() && frames.len() <= 5,
        "live capture frame count"
    );
    let mut window: Option<(i128, i128)> = None;
    let mut entries = serde_json::Map::new();
    for (index, frame) in frames.iter().enumerate() {
        let name = &frame.metadata.sensor_name;
        ensure!(!entries.contains_key(name), "duplicate sensor {name}");
        let stamp = frame
            .metadata
            .timestamps
            .normalized_unix_ns
            .ok_or_else(|| anyhow::anyhow!("camera timestamp missing"))?;
        window = Some(window.map_or((stamp, stamp), |(a, b)| (a.min(stamp), b.max(stamp))));
        let filename = format!("{OVERHEAD}-{index}.pixels");
        let bytes = frame.payload.bytes();
        std::fs::write(directory.join(&filename), bytes)?;
        entries.insert(name.clone(), serde_json::json!({"metadata":frame.metadata,
            "payload_file":filename, "payload_bytes":bytes.len(), "sha256":hex::encode(Sha256::digest(bytes))}));
    }
    Ok((entries, window.expect("at least one frame")))
}

/// The overhead set as the estimator reads it: `tatbot.session-surface/1` kind `live-capture`,
/// every payload digest-bound, the exposure window the frames span, the
/// aligned RGB-D pair the bundle names.
pub fn write_capture(
    directory: &Path,
    set: &ReceivedFrameSet,
    producer: &serde_json::Value,
    calibration: &str,
) -> Result<PathBuf> {
    for frame in &set.frames {
        let name = &frame.metadata.sensor_name;
        ensure!(
            frame.metadata.calibration_id.as_deref() == Some(calibration),
            "camera calibration identity differs"
        );
        ensure!(
            ["overhead_depth_color", "overhead_depth_depth"].contains(&name.as_str()),
            "unexpected overhead sensor"
        );
    }
    let (frames, (after_ns, before_ns)) = frame_entries(directory, &set.frames)?;
    tatbot_visiond::frame_bus::validate_capture_geometry(&tatbot_visiond::SynchronizedFrameSet {
        sequence: set.sequence,
        timestamp_basis: set.timestamp_basis.clone(),
        timestamp_ns: set.timestamp_ns,
        maximum_skew_ns: set.maximum_skew_ns,
        frames: set
            .frames
            .iter()
            .map(|f| (f.metadata.sensor_name.clone(), f.clone()))
            .collect(),
    })?;
    let path = directory.join(format!("{OVERHEAD}.json"));
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "schema":"tatbot.session-surface/1", "kind":"live-capture", "producer":producer,
            "geometry_calibration_id":calibration,
            "wrist_capture_window":{"after_ns":after_ns, "before_ns":before_ns}, "frames":frames,
        }))?,
    )?;
    Ok(path)
}

/// A fresh, empty directory for one turn's capture under `work`.
pub fn prepare_capture_dir(work: &Path, turn: u64) -> Result<PathBuf> {
    let capture = work.join(format!("capture-{turn}"));
    std::fs::remove_dir_all(&capture).or_else(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            Ok(())
        } else {
            Err(error)
        }
    })?;
    std::fs::create_dir(&capture)?;
    Ok(capture)
}
