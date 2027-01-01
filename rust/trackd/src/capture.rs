//! The overhead RGB-D set as an estimator reads it: every payload written
//! digest-bound beside one `tatbot.session-surface/1` manifest. Shared by the
//! supervisors that hand the overhead view to a Python estimator.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tatbot_visiond::{FrameRecord, ReceivedFrameSet};

/// The capture group, fleet role and request key of the overhead RGB-D view.
pub const OVERHEAD: &str = "overhead-depth";

/// Validate the one permitted pair in place before hashing or writing any pixels.
fn capture_window(frames: &[FrameRecord], calibration: &str) -> Result<(i128, i128)> {
    let [first, second] = frames else {
        anyhow::bail!("expected one overhead RGBD pair");
    };
    let (color, depth) = match (
        first.metadata.sensor_name.as_str(),
        second.metadata.sensor_name.as_str(),
    ) {
        ("overhead_depth_color", "overhead_depth_depth") => (first, second),
        ("overhead_depth_depth", "overhead_depth_color") => (second, first),
        _ => anyhow::bail!("unexpected or duplicate overhead sensor"),
    };
    tatbot_visiond::frame_bus::validate_capture_pair(depth, color)?;
    let stamp = |frame: &FrameRecord| {
        ensure!(
            frame.metadata.calibration_id.as_deref() == Some(calibration),
            "camera calibration identity differs"
        );
        frame
            .metadata
            .timestamps
            .normalized_unix_ns
            .ok_or_else(|| anyhow::anyhow!("camera timestamp missing"))
    };
    let (a, b) = (stamp(first)?, stamp(second)?);
    Ok((a.min(b), a.max(b)))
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
    let (after_ns, before_ns) = capture_window(&set.frames, calibration)?;
    let mut frames = serde_json::Map::new();
    let mut pixels = Vec::with_capacity(set.frames.len());
    for (index, frame) in set.frames.iter().enumerate() {
        let filename = format!("{OVERHEAD}-{index}.pixels");
        let bytes = frame.payload.bytes();
        let metadata = serde_json::to_value(&frame.metadata)?;
        frames.insert(
            frame.metadata.sensor_name.clone(),
            serde_json::json!({
                "metadata": metadata, "payload_file": filename, "payload_bytes": bytes.len(),
                "sha256": hex::encode(Sha256::digest(bytes)),
            }),
        );
        pixels.push((filename, bytes));
    }
    for (filename, bytes) in pixels {
        std::fs::write(directory.join(filename), bytes)?;
    }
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
