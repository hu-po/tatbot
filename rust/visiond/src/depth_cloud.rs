//! RGB-coloured point clouds from aligned RealSense depth, for the viewer only.
//!
//! The owner aligns Z16 depth onto its colour grid, so depth pixel (u, v) and
//! colour pixel (u, v) are the same ray. A cloud therefore needs only the
//! payload's pinhole (`rerun_viewer::scaled_pinhole`) and the colour image.
//! Rays use Rerun's pixel-centre convention, so this cloud lands where the
//! colormapped `DepthImage` cloud under the same Pinhole was drawn.
//!
//! A display derivative, never evidence: lens distortion is ignored
//! (`scripts/lib/rgbd_geometry.py` remains the deprojection authority), the
//! cloud is decimated to a fixed budget, each point a little wider than the
//! gap to its neighbours so the cloud reads as a surface, and each source's tint
//! shifts the measured colours so the wrist and overhead clouds read apart
//! where they overlap. The ROS bridge draws the wrist cloud with the same
//! styling (`tatbot_contracts.ros_scene.WRIST_CLOUD`); keep the two in step.

use crate::{FrameRecord, PixelFormat, RecordedPayload};

/// At most this many points per logged plane: the cockpit's 320x180 D555
/// depth (57,600 pixels) at every second pixel each way. The viewer keeps
/// every row it is sent.
pub const MAX_POINTS: usize = 14_400;

/// Points per logged row. A point is 12 bytes of position and 4 of colour, so
/// a band stays within the cockpit's 60 KiB row (`frame_bus::VIEWER_ROW_BYTES`):
/// the hub streams each chunk on over the link the arm's controller shares.
pub const BAND_POINTS: usize = 3_600;

/// Rows a cloud is logged as, always all of them: a smaller cloud's leftover
/// rows go out empty, so no earlier cloud's band is still drawn.
pub const BANDS: usize = MAX_POINTS.div_ceil(BAND_POINTS);

/// Share of the source tint mixed into each measured colour: low enough that
/// the scene still reads as RGB, high enough to tell the clouds apart.
pub const TINT_SHARE: f32 = 0.1;

/// A point's radius as a share of the spacing between neighbouring points at
/// its range: a little over half, so neighbours overlap and the cloud reads
/// as a surface (as the depth image's colormapped cloud did), also where the
/// table slopes away from the camera, rather than as a grid of dots.
pub const RADIUS_SHARE: f32 = 0.6;

/// Where a depth camera sits, which sets how its cloud is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudSource {
    /// A wrist D405: centimetres away, sub-millimetre spacing.
    Wrist,
    /// The overhead D555: the whole table from about a metre.
    Overhead,
}

impl CloudSource {
    /// Wrist clouds lean warm (amber), overhead clouds lean cool (blue).
    pub fn tint(self) -> [u8; 3] {
        match self {
            Self::Wrist => [255, 150, 40],
            Self::Overhead => [40, 150, 255],
        }
    }
}

/// A colour image decoded to RGB8.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorRaster {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl ColorRaster {
    /// Decode one colour frame: raw BGR/RGB/YUYV/luma, or the owner's JPEG.
    /// Anything else, or a buffer that does not match its size, is `None`.
    pub fn from_frame(frame: &FrameRecord) -> Option<Self> {
        match &frame.payload {
            RecordedPayload::Video { format, width, height, bytes } => {
                let pixels = (*width as usize).checked_mul(*height as usize)?;
                Self::from_raw(*format, *width, *height, bytes, pixels)
            }
            // The image's own size, which the cockpit's profile also carries.
            RecordedPayload::Encoded { format: PixelFormat::Jpeg, bytes } => {
                let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
                    .ok()?
                    .into_rgb8();
                Some(Self { width: image.width(), height: image.height(), rgb: image.into_raw() })
            }
            _ => None,
        }
    }

    fn from_raw(format: PixelFormat, width: u32, height: u32, bytes: &[u8], pixels: usize) -> Option<Self> {
        if width == 0 || height == 0 || (width as usize).checked_mul(height as usize) != Some(pixels) {
            return None;
        }
        let rgb = match format {
            PixelFormat::Rgb8 if pixels.checked_mul(3) == Some(bytes.len()) => bytes.to_vec(),
            PixelFormat::Y8 if bytes.len() == pixels => bytes.iter().flat_map(|&l| [l, l, l]).collect(),
            PixelFormat::Bgr8 | PixelFormat::Yuyv => {
                crate::frame_ops::to_rgb(format, width, height, bytes).ok()?
            }
            _ => return None,
        };
        Some(Self { width, height, rgb })
    }

    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }

    /// The mean colour over what one decimated point of a `plane`-sized
    /// depth image stands for: the `step` x `step` pixels about pixel
    /// `(x, y)`'s ray, at the same normalized position in this image (the
    /// cockpit's colour is twice its depth's size). A mean, not one pixel,
    /// so a tag's cells or a ruled page come out as their shade, not noise.
    fn block_mean(&self, (x, y): (u32, u32), plane: (u32, u32), step: u32) -> [u8; 3] {
        let span = |index: u32, from: u32, to: u32| {
            let scale = f64::from(to) / f64::from(from);
            let (centre, half) = ((f64::from(index) + 0.5) * scale, f64::from(step) * scale / 2.0);
            let low = ((centre - half).floor().max(0.0) as u32).min(to - 1);
            low..((centre + half).ceil() as u32).clamp(low + 1, to)
        };
        let columns = span(x, plane.0, self.width);
        let (mut sum, mut count) = ([0_u32; 3], 0_u32);
        for row in span(y, plane.1, self.height) {
            for column in columns.clone() {
                let [r, g, b] = self.at(column, row);
                sum = [sum[0] + u32::from(r), sum[1] + u32::from(g), sum[2] + u32::from(b)];
                count += 1;
            }
        }
        sum.map(|total| ((total + count / 2) / count) as u8)
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct ColoredCloud {
    /// Points in the colour optical frame (RDF: +x right, +y down, +z forward), metres.
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
    /// The spacing between neighbouring points per metre of range: the
    /// decimation step over the focal length.
    pub spacing_per_m: f32,
}

impl ColoredCloud {
    /// The radius to draw `rows` of this cloud with, metres: `RADIUS_SHARE`
    /// of the spacing at their mean range. A band is a run of image rows, so
    /// on a table seen at a slant its points' ranges are alike.
    pub fn radius_m(&self, rows: std::ops::Range<usize>) -> f32 {
        let points = &self.positions[rows];
        if points.is_empty() {
            return 0.0;
        }
        let mean_range = points.iter().map(|p| p[2]).sum::<f32>() / points.len() as f32;
        RADIUS_SHARE * self.spacing_per_m * mean_range
    }
}

/// Mix `share` of `tint` into `rgb`.
pub fn tinted(rgb: [u8; 3], tint: [u8; 3], share: f32) -> [u8; 3] {
    let share = share.clamp(0.0, 1.0);
    std::array::from_fn(|i| (rgb[i] as f32 * (1.0 - share) + tint[i] as f32 * share).round() as u8)
}

/// Back-project one aligned Z16 plane into a decimated, coloured cloud.
///
/// `focal` and `principal` are in this plane's pixels (the Pinhole logged
/// beside it). A zero sample is no return and is skipped. The colour image
/// may be another size than the plane (the cockpit logs colour at twice the
/// depth's size); each point takes its block's mean colour there
/// (`ColorRaster::block_mean`). Without a colour image each point takes the
/// tint alone.
pub fn back_project(
    depth: (u32, u32, &[u8]),
    raw_per_metre: f32,
    focal: [f32; 2],
    principal: [f32; 2],
    color: Option<&ColorRaster>,
    source: CloudSource,
    max_points: usize,
) -> ColoredCloud {
    let (width, height, bytes) = depth;
    let mut cloud = ColoredCloud::default();
    let Some(expected_bytes) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(2))
    else {
        return cloud;
    };
    if width == 0
        || height == 0
        || max_points == 0
        || bytes.len() != expected_bytes
        || !(raw_per_metre.is_finite() && raw_per_metre > 0.0)
        || !(focal[0].is_finite() && focal[0] > 0.0 && focal[1].is_finite() && focal[1] > 0.0)
        || !(principal[0].is_finite() && principal[1].is_finite())
    {
        return cloud;
    }
    let color = color.filter(|c| {
        c.width > 0
            && c.height > 0
            && (c.width as usize)
                .checked_mul(c.height as usize)
                .and_then(|pixels| pixels.checked_mul(3))
                == Some(c.rgb.len())
    });
    let step = sample_step(width as usize, height as usize, max_points);
    let tint = source.tint();
    cloud.spacing_per_m = step as f32 * 2.0 / (focal[0] + focal[1]);
    for y in (0..height).step_by(step) {
        for x in (0..width).step_by(step) {
            let i = (y as usize * width as usize + x as usize) * 2;
            let raw = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
            if raw == 0 {
                continue;
            }
            let z = f32::from(raw) / raw_per_metre;
            cloud.positions.push([
                (x as f32 + 0.5 - principal[0]) / focal[0] * z,
                (y as f32 + 0.5 - principal[1]) / focal[1] * z,
                z,
            ]);
            let measured = color.map_or(tint, |c| c.block_mean((x, y), (width, height), step as u32));
            cloud.colors.push(tinted(measured, tint, TINT_SHARE));
        }
    }
    cloud
}

/// The smallest stride whose sampled grid fits `max_points`. A stride that does
/// not divide the plane samples a partial last row and column too.
fn sample_step(width: usize, height: usize, max_points: usize) -> usize {
    let pixels = width * height;
    let mut step = ((pixels as f64 / max_points as f64).sqrt().ceil() as usize).max(1);
    while width.div_ceil(step) * height.div_ceil(step) > max_points {
        step += 1;
    }
    step
}
