use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{FrameMetadata, FrameRecord, PixelFormat};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordedPayload {
    Encoded {
        format: crate::PixelFormat,
        bytes: Vec<u8>,
    },
    Video {
        format: crate::PixelFormat,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    },
    Depth {
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    },
}

impl RecordedPayload {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Encoded { bytes, .. } | Self::Video { bytes, .. } | Self::Depth { bytes, .. } => {
                bytes
            }
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            Self::Encoded {
                format: crate::PixelFormat::H264,
                ..
            } => "h264",
            Self::Encoded {
                format: crate::PixelFormat::Jpeg,
                ..
            } => "jpg",
            Self::Encoded { .. } => "bin",
            Self::Video {
                format: crate::PixelFormat::Bgr8,
                ..
            } => "bgr8",
            Self::Video {
                format: crate::PixelFormat::Rgb8,
                ..
            } => "rgb8",
            Self::Video {
                format: crate::PixelFormat::Yuyv,
                ..
            } => "yuyv",
            Self::Video { .. } => "bin",
            Self::Depth { .. } => "z16",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingManifest {
    pub schema_version: u32,
    pub sensor_name: String,
    pub frame_count: u64,
    pub metadata_file: String,
}

#[derive(Debug)]
pub struct EvidenceRecorder {
    root: PathBuf,
    sensor_name: String,
    metadata: BufWriter<File>,
    frame_count: u64,
}

fn is_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

impl EvidenceRecorder {
    pub fn create(root: impl AsRef<Path>, sensor_name: &str) -> Result<Self> {
        if !is_single_filename(sensor_name) {
            anyhow::bail!("invalid sensor name for recorder: {sensor_name}");
        }
        let root = root.as_ref().join(sensor_name);
        fs::create_dir_all(&root)
            .with_context(|| format!("creating recording directory {}", root.display()))?;
        let metadata_path = root.join("frames.jsonl");
        if metadata_path.exists() || root.join("manifest.json").exists() {
            anyhow::bail!(
                "recording directory {} already contains evidence; choose a fresh output root",
                root.display()
            );
        }
        let metadata = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&metadata_path)
            .with_context(|| format!("opening {}", metadata_path.display()))?;
        Ok(Self {
            root,
            sensor_name: sensor_name.to_owned(),
            metadata: BufWriter::new(metadata),
            frame_count: 0,
        })
    }

    pub fn write(&mut self, frame: &FrameRecord) -> Result<PathBuf> {
        frame.validate().map_err(anyhow::Error::msg)?;
        if frame.metadata.sensor_name != self.sensor_name {
            anyhow::bail!(
                "recorder {} received {}",
                self.sensor_name,
                frame.metadata.sensor_name
            );
        }
        let sequence = frame.metadata.sequence;
        let payload_file = format!("{sequence:012}.{}", frame.payload.extension());
        let payload_path = self.root.join(&payload_file);
        let bytes = frame.payload.bytes();
        let mut payload = File::create_new(&payload_path)
            .with_context(|| format!("creating {}", payload_path.display()))?;
        if let Err(error) = payload.write_all(bytes) {
            fs::remove_file(&payload_path)
                .with_context(|| format!("removing incomplete payload {}", payload_path.display()))?;
            return Err(error).with_context(|| format!("writing {}", payload_path.display()));
        }
        let entry = RecordingEntry {
            metadata: frame.metadata.clone(),
            payload_file,
            payload_bytes: bytes.len() as u64,
            sha256: hex::encode(Sha256::digest(bytes)),
        };
        serde_json::to_writer(&mut self.metadata, &entry)?;
        self.metadata.write_all(b"\n")?;
        self.metadata.flush()?;
        self.frame_count += 1;
        Ok(payload_path)
    }

    pub fn finish(mut self) -> Result<RecordingManifest> {
        self.metadata.flush()?;
        let manifest = RecordingManifest {
            schema_version: 1,
            sensor_name: self.sensor_name,
            frame_count: self.frame_count,
            metadata_file: "frames.jsonl".into(),
        };
        let path = self.root.join("manifest.json");
        fs::write(&path, serde_json::to_vec_pretty(&manifest)?)?;
        Ok(manifest)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingEntry {
    pub metadata: FrameMetadata,
    pub payload_file: String,
    pub payload_bytes: u64,
    pub sha256: String,
}

impl RecordingEntry {
    fn read_verified_payload(&self, path: &Path) -> Result<Vec<u8>> {
        let bytes = fs::read(path).with_context(|| format!("reading payload {}", path.display()))?;
        if bytes.len() as u64 != self.payload_bytes {
            anyhow::bail!(
                "payload length mismatch for {}: expected {}, got {}",
                path.display(),
                self.payload_bytes,
                bytes.len()
            );
        }
        if hex::encode(Sha256::digest(&bytes)) != self.sha256 {
            anyhow::bail!("payload checksum mismatch for {}", path.display());
        }
        Ok(bytes)
    }
}

/// Read only the frame metadata from an evidence JSONL file.
///
/// Keeping this reader independent of payload bytes makes synchronization and
/// quality reports cheap to run over long captures.
pub fn read_recording_entries(path: impl AsRef<Path>) -> Result<Vec<RecordingEntry>> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut entries = Vec::new();
    for (line_number, line) in std::io::BufRead::lines(std::io::BufReader::new(file)).enumerate() {
        let line =
            line.with_context(|| format!("reading {} line {}", path.display(), line_number + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        entries.push(
            serde_json::from_str(&line)
                .with_context(|| format!("parsing {} line {}", path.display(), line_number + 1))?,
        );
    }
    Ok(entries)
}

/// Load one complete frame from an evidence JSONL file and verify its payload
/// checksum before returning it. This lets replay tools stream large captures
/// without loading every image into memory at once.
pub fn read_recording_frame(
    metadata_path: impl AsRef<Path>,
    entry: &RecordingEntry,
) -> Result<FrameRecord> {
    let metadata_path = metadata_path.as_ref();
    if !is_single_filename(&entry.payload_file) {
        anyhow::bail!("invalid recording payload file: {}", entry.payload_file);
    }
    let payload_path = metadata_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(&entry.payload_file);
    let bytes = entry.read_verified_payload(&payload_path)?;
    let profile = &entry.metadata.profile;
    let extension = payload_path.extension().and_then(|ext| ext.to_str());
    let stored_format = match (profile.format, extension) {
        (PixelFormat::Bgr8 | PixelFormat::Rgb8 | PixelFormat::Y8, Some("jpg")) => PixelFormat::Jpeg,
        (format, _) => format,
    };
    let payload = match stored_format {
        PixelFormat::H264 | PixelFormat::Jpeg => RecordedPayload::Encoded {
            format: stored_format,
            bytes,
        },
        PixelFormat::Bgr8 | PixelFormat::Rgb8 | PixelFormat::Yuyv | PixelFormat::Y8 => {
            RecordedPayload::Video {
                format: stored_format,
                width: profile.width,
                height: profile.height,
                bytes,
            }
        }
        PixelFormat::Z16 => RecordedPayload::Depth {
            width: profile.width,
            height: profile.height,
            bytes,
        },
    };
    #[allow(unused_mut)]
    let mut frame = FrameRecord {
        metadata: entry.metadata.clone(),
        payload,
    };
    #[cfg(any(feature = "zenoh", feature = "rerun"))]
    if stored_format == PixelFormat::Jpeg {
        let (format, bytes) = crate::frame_ops::decode_jpeg(
            frame.payload.bytes(),
            (profile.width, profile.height),
            128 * 1024 * 1024,
            profile.format,
        )?;
        frame.metadata.profile.format = format;
        frame.payload = RecordedPayload::Video {
            format,
            width: profile.width,
            height: profile.height,
            bytes,
        };
    }
    frame.validate().map_err(anyhow::Error::msg)?;
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FrameMetadata, FrameTimestamps, PixelFormat, SensorKind, StreamProfile, TimestampDomain,
    };

    #[test]
    fn recorded_wrist_jpeg_replays_in_its_pixel_format() {
        let wire =
            crate::transport::decode_frame_set(crate::transport::PYTHON_WIRE_GOLDEN).unwrap();
        let color = wire.frames.iter()
            .find(|f| f.metadata.profile.format == PixelFormat::Bgr8)
            .unwrap();
        let root = tempfile::tempdir().unwrap();
        let sensor = &color.metadata.sensor_name;
        let mut recorder = EvidenceRecorder::create(root.path(), sensor).unwrap();
        recorder.write(color).unwrap();
        recorder.finish().unwrap();

        let path = root.path().join(sensor).join("frames.jsonl");
        let entries = read_recording_entries(&path).unwrap();
        let replay = read_recording_frame(&path, &entries[0]).unwrap();
        assert_eq!(replay.metadata, color.metadata);
        #[cfg(any(feature = "zenoh", feature = "rerun"))]
        {
            let rgb = image::load_from_memory(color.payload.bytes()).unwrap().into_rgb8();
            let bgr = rgb.pixels().flat_map(|p| [p[2], p[1], p[0]]).collect();
            assert_eq!(
                replay.payload,
                RecordedPayload::Video {
                    format: PixelFormat::Bgr8,
                    width: rgb.width(),
                    height: rgb.height(),
                    bytes: bgr,
                }
            );
        }
        #[cfg(not(any(feature = "zenoh", feature = "rerun")))]
        assert_eq!(replay.payload, color.payload);
    }

    fn encoded_frame() -> FrameRecord {
        FrameRecord {
            metadata: FrameMetadata {
                sensor_name: "camera1".into(),
                sensor_kind: SensorKind::PoE,
                sequence: 0,
                profile: StreamProfile {
                    stream: "main".into(),
                    width: 2,
                    height: 1,
                    fps_num: 5,
                    fps_den: 1,
                    format: PixelFormat::H264,
                },
                timestamps: FrameTimestamps {
                    source_ns: None,
                    source_domain: TimestampDomain::Unknown,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 1,
                    host_unix_ns: 1_700_000_000_000_000_000,
                    normalized_unix_ns: None,
                },
                dropped_before: 0,
                calibration_id: None,
                flags: vec![],
                attributes: std::collections::BTreeMap::new(),
            },
            payload: RecordedPayload::Encoded {
                format: PixelFormat::H264,
                bytes: vec![1, 2, 3],
            },
        }
    }

    #[test]
    fn a_payload_collision_preserves_the_recorded_frame() {
        let directory = tempfile::tempdir().unwrap();
        let mut recorder = EvidenceRecorder::create(directory.path(), "camera1").unwrap();
        let frame = encoded_frame();
        recorder.write(&frame).unwrap();
        let mut duplicate = frame.clone();
        duplicate.payload = RecordedPayload::Encoded {
            format: PixelFormat::H264,
            bytes: vec![4, 5, 6],
        };
        let collision = recorder.write(&duplicate);
        let manifest = recorder.finish().unwrap();
        let metadata = directory.path().join("camera1/frames.jsonl");
        let entries = read_recording_entries(&metadata).unwrap();
        assert_eq!(read_recording_frame(&metadata, &entries[0]).unwrap(), frame);
        assert!(collision.is_err());
        assert_eq!(entries.len(), 1);
        assert_eq!(manifest.frame_count, 1);
    }

    #[test]
    fn recorder_and_replay_reject_path_traversal_names() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("session");
        fs::create_dir_all(&root).unwrap();
        for bad_sensor in ["", ".", "..", "a/b", "a\\b", "cam\0"] {
            assert!(
                EvidenceRecorder::create(&root, bad_sensor).is_err(),
                "accepted sensor {bad_sensor:?}"
            );
        }

        let mut recorder = EvidenceRecorder::create(&root, "camera1").unwrap();
        let frame = encoded_frame();
        recorder.write(&frame).unwrap();
        recorder.finish().unwrap();

        let outside = root.join("outside.h264");
        fs::write(&outside, frame.payload.bytes()).unwrap();
        let metadata = root.join("camera1/frames.jsonl");
        let entry = read_recording_entries(&metadata).unwrap().pop().unwrap();
        for bad_payload in [
            "../outside.h264".to_string(),
            outside.to_string_lossy().into_owned(),
            "nested/000000000000.h264".to_string(),
            "..".to_string(),
            ".".to_string(),
            String::new(),
        ] {
            let mut tampered = entry.clone();
            tampered.payload_file = bad_payload.clone();
            assert!(
                read_recording_frame(&metadata, &tampered).is_err(),
                "accepted payload_file {bad_payload:?}"
            );
        }
    }

    #[test]
    fn writes_manifest_metadata_and_checksum() {
        let directory = tempfile::tempdir().unwrap();
        let mut recorder = EvidenceRecorder::create(directory.path(), "camera1").unwrap();
        let frame = encoded_frame();
        recorder.write(&frame).unwrap();
        let manifest = recorder.finish().unwrap();
        assert_eq!(manifest.frame_count, 1);
        assert!(directory.path().join("camera1/000000000000.h264").exists());
        assert!(directory.path().join("camera1/frames.jsonl").exists());
        assert!(directory.path().join("camera1/manifest.json").exists());
        let entries =
            read_recording_entries(directory.path().join("camera1/frames.jsonl")).unwrap();
        let loaded =
            read_recording_frame(directory.path().join("camera1/frames.jsonl"), &entries[0])
                .unwrap();
        assert_eq!(loaded.payload, frame.payload);
        #[cfg(any(feature = "zenoh", feature = "rerun"))]
        {
            // Older recordings hold JPEG evidence; replay expands it to RGB.
            let jpeg_dir = tempfile::tempdir().unwrap();
            let mut recorder = EvidenceRecorder::create(jpeg_dir.path(), "camera1").unwrap();
            let mut bytes = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
                .encode(
                    &[240, 0, 0, 240, 0, 0],
                    2,
                    1,
                    image::ExtendedColorType::Rgb8,
                )
                .unwrap();
            let mut jpeg = frame.clone();
            jpeg.metadata.profile.format = PixelFormat::Jpeg;
            jpeg.payload = RecordedPayload::Encoded {
                format: PixelFormat::Jpeg,
                bytes,
            };
            let path = recorder.write(&jpeg).unwrap();
            recorder.finish().unwrap();
            assert_eq!(path.extension().unwrap(), "jpg");
            let metadata = jpeg_dir.path().join("camera1/frames.jsonl");
            let entries = read_recording_entries(&metadata).unwrap();
            let decoded = read_recording_frame(&metadata, &entries[0]).unwrap();
            assert_eq!(decoded.metadata.profile.format, PixelFormat::Rgb8);
            assert_eq!(decoded.metadata.timestamps, jpeg.metadata.timestamps);
            assert_eq!(decoded.payload.bytes().len(), 6);
            assert!(decoded.payload.bytes()[0] > 230);
            std::fs::write(path, b"corrupted").unwrap();
            assert!(read_recording_frame(&metadata, &entries[0]).is_err());
            // Calibration evidence was recorded as luma JPEG.
            let gray_dir = tempfile::tempdir().unwrap();
            let mut recorder = EvidenceRecorder::create(gray_dir.path(), "camera1").unwrap();
            let mut bytes = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
                .encode(&[110; 2], 2, 1, image::ExtendedColorType::L8)
                .unwrap();
            jpeg.payload = RecordedPayload::Encoded {
                format: PixelFormat::Jpeg,
                bytes,
            };
            recorder.write(&jpeg).unwrap();
            recorder.finish().unwrap();
            let metadata = gray_dir.path().join("camera1/frames.jsonl");
            let entries = read_recording_entries(&metadata).unwrap();
            let decoded = read_recording_frame(&metadata, &entries[0]).unwrap();
            assert_eq!(decoded.metadata.profile.format, PixelFormat::Rgb8);
            assert_eq!(decoded.payload.bytes().len(), 6);
            assert!(decoded.payload.bytes().iter().all(|v| v.abs_diff(110) <= 3));
            let mut luma_entry = entries[0].clone();
            luma_entry.metadata.profile.format = PixelFormat::Y8;
            let luma = read_recording_frame(&metadata, &luma_entry).unwrap();
            assert_eq!(luma.metadata.profile.format, PixelFormat::Y8);
            assert_eq!(luma.payload.bytes().len(), 2);
            assert!(luma.payload.bytes().iter().all(|v| v.abs_diff(110) <= 3));
        }
    }
}
