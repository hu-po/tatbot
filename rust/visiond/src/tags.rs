//! The AprilTags a wrist camera sees, sent inside the frame they were found in.
//!
//! The owner looks before it sends, so a reader gets colour, aligned depth
//! and corners from one exposure and needs no detector of its own. Which
//! stickers matter, and how small is too small, is the reader's to say:
//! everything found is sent.

#[cfg(feature = "fiducials")]
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::FrameMetadata;
#[cfg(feature = "fiducials")]
use crate::{RecordedPayload, SynchronizedFrameSet};

/// The capture group of the wrist cameras, and their place on the bus.
pub const WRIST_GROUP: &str = "d405";

/// The colour frame's attribute that holds its tags, a JSON list. An empty
/// list is a frame that was searched and shows none; no attribute is a frame
/// nobody searched.
pub const TAGS: &str = "tags";

/// One 36h11 tag. `px` runs top left, top right, bottom right, bottom left of
/// the tag itself, in AprilTag's own pixel coordinates (a pixel's centre is at
/// one half), which the arm's camera calibrations were made with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tag {
    pub id: usize,
    pub hamming: usize,
    pub margin: f32,
    pub px: [[f64; 2]; 4],
}

/// A frame's tags, None when it was not searched.
pub fn tags_of(metadata: &FrameMetadata) -> Option<Vec<Tag>> {
    serde_json::from_str(metadata.attributes.get(TAGS)?).ok()
}

/// One plain 36h11 detector: every id, at most one corrected bit, the whole
/// picture at full size. It needs no inventory and no calibration. One a
/// thread, for the C library keeps its own state.
#[cfg(feature = "fiducials")]
pub struct TagFinder(apriltag::Detector);

#[cfg(feature = "fiducials")]
impl TagFinder {
    pub fn new() -> Result<Self> {
        let mut detector = apriltag::Detector::builder()
            .add_family_bits(apriltag::Family::tag_36h11(), 1)
            .build()
            .context("creating the 36h11 detector")?;
        detector.set_thread_number(1);
        // The library halves the picture by default, which loses small tags.
        detector.set_decimation(1.0);
        detector.set_refine_edges(true);
        Ok(Self(detector))
    }

    /// Search a set's colour frames, leaving one its owner already searched.
    pub fn search(&mut self, set: &mut SynchronizedFrameSet) -> Result<()> {
        for frame in set.frames.values_mut() {
            if matches!(frame.payload, RecordedPayload::Depth { .. })
                || frame.metadata.attributes.contains_key(TAGS)
            {
                continue;
            }
            let picture = crate::fiducials::grayscale(frame)?;
            let mut tags: Vec<Tag> = self
                .0
                .detect(&picture)
                .iter()
                .map(|found| Tag {
                    id: found.id(),
                    hamming: found.hamming(),
                    margin: found.decision_margin(),
                    px: crate::fiducials::image_corners(found),
                })
                .collect();
            tags.sort_by_key(|tag| tag.id);
            let text = serde_json::to_string(&tags)?;
            frame.metadata.attributes.insert(TAGS.into(), text);
        }
        Ok(())
    }
}

/// A frame's tags as the viewer and the kiosk draw them
/// (`tatbot.wrist-markers/1`), sent beside the wrist cameras' pictures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WristMarkers {
    /// The colour sensor the frame came from, `<camera>_color`.
    pub sensor: String,
    /// The frame set's stamp, the time its image is logged at.
    pub frame_ns: i64,
    /// The frame's size, pixels.
    pub size: [u32; 2],
    /// A line for the viewer's pane: which reading found them.
    pub reading: String,
    /// Whether the reading was accepted. The owner fits nothing, so it accepts
    /// what it found; a reader that fits a sheet may say otherwise.
    pub accepted: bool,
    pub markers: Vec<WristMarker>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WristMarker {
    pub id: u32,
    /// Top left, top right, bottom right, bottom left in the frame's pixels.
    pub corners_px: [[f32; 2]; 4],
    /// Whether the reading kept it.
    pub fit: bool,
}
