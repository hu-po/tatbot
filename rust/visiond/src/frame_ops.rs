//! Frame post-processing and rate limiting.
//!
//! Pure logic lifted out of the `tatbot-visiond` binary. It reads and writes
//! recorded frames and plain numbers, and touches no camera API, so it builds
//! and tests under every profile — including `vision-core`, which is all most
//! nodes can compile.

use std::collections::{BTreeMap, VecDeque};

// Only the `image`-backed helpers below return errors or match pixel formats;
// JPEG coding compiles with `zenoh` or `rerun`, scaling with `rerun`.
#[cfg(feature = "rerun")]
use anyhow::Context;
#[cfg(any(feature = "zenoh", feature = "rerun"))]
use anyhow::Result;

#[cfg(any(feature = "zenoh", feature = "rerun"))]
use crate::PixelFormat;
use crate::{RecordedPayload, SynchronizedFrameSet};

/// One BGR or YUYV picture as packed RGB8. YUYV is read as BT.601 over the full
/// range, so a JPEG made from it keeps the camera's own luma. The RealSense
/// cameras fill only 16 to 235, so that JPEG is paler than the scene; the bus
/// has always carried it so, and limits on its colours were chosen on it.
#[cfg(any(feature = "zenoh", feature = "rerun"))]
pub(crate) fn to_rgb(format: PixelFormat, width: u32, height: u32, bytes: &[u8]) -> Result<Vec<u8>> {
    let pixel_bytes = match format {
        PixelFormat::Bgr8 => 3,
        PixelFormat::Yuyv => 2,
        other => anyhow::bail!("{other:?} does not convert to RGB"),
    };
    let expected = u128::from(width) * u128::from(height) * pixel_bytes as u128;
    anyhow::ensure!(
        bytes.len() as u128 == expected,
        "{format:?} buffer is {} bytes, expected {expected} for {width}x{height}",
        bytes.len(),
    );
    let mut rgb = vec![0; bytes.len() / pixel_bytes * 3];
    if format == PixelFormat::Bgr8 {
        yuv::bgr_to_rgb(bytes, width * 3, &mut rgb, width * 3, width, height)?;
    } else {
        let picture = yuv::YuvPackedImage { yuy: bytes, yuy_stride: width * 2, width, height };
        let (range, matrix) = (yuv::YuvRange::Full, yuv::YuvStandardMatrix::Bt601);
        yuv::yuyv422_to_rgb(&picture, &mut rgb, width * 3, range, matrix)?;
    }
    Ok(rgb)
}

/// JPEG-encode one decoded video frame. Y8 encodes natively as grayscale.
#[cfg(any(feature = "zenoh", feature = "rerun"))]
pub(crate) fn encode_jpeg(
    format: PixelFormat,
    width: u32,
    height: u32,
    bytes: &[u8],
    quality: u8,
) -> Result<Vec<u8>> {
    use image::{ExtendedColorType, codecs::jpeg::JpegEncoder};
    let mut out = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut out, quality);
    match format {
        PixelFormat::Rgb8 => encoder.encode(bytes, width, height, ExtendedColorType::Rgb8)?,
        PixelFormat::Y8 => encoder.encode(bytes, width, height, ExtendedColorType::L8)?,
        _ => encoder.encode(&to_rgb(format, width, height, bytes)?, width, height, ExtendedColorType::Rgb8)?,
    }
    Ok(out)
}

/// Decode a JPEG payload into `Y8` when that is the `target`, else `Rgb8`,
/// checking header dimensions and decoded byte budget before allocating pixels.
#[cfg(any(feature = "zenoh", feature = "rerun"))]
pub(crate) fn decode_jpeg(
    bytes: &[u8],
    expected: (u32, u32),
    max_bytes: u64,
    target: PixelFormat,
) -> Result<(PixelFormat, Vec<u8>)> {
    use image::ImageDecoder;
    let decoder = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(bytes))?;
    anyhow::ensure!(
        decoder.dimensions() == expected && decoder.total_bytes() <= max_bytes,
        "JPEG dimensions mismatch or limit exceeded"
    );
    let image = image::DynamicImage::from_decoder(decoder)?;
    Ok(match target {
        PixelFormat::Y8 => (PixelFormat::Y8, image.into_luma8().into_raw()),
        _ => (PixelFormat::Rgb8, image.into_rgb8().into_raw()),
    })
}

fn scaled_dimension(size: u32, scale: f64) -> Option<u32> {
    if size == 0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let scaled = (f64::from(size) * scale).round();
    if scaled > f64::from(u32::MAX) {
        return None;
    }
    Some((scaled as u32).max(1))
}

/// Nearest-neighbour downscale of a packed raster whose rows are `units`
/// samples of `unit_bytes` each (a Z16 pixel is one 2-byte unit; a YUYV
/// macropixel is one 4-byte unit covering two pixels). Returns the resized
/// bytes and the new (units, rows) size; `None` if the buffer length does not
/// match the claimed geometry.
pub fn scale_packed_rows(
    bytes: &[u8],
    units: u32,
    rows: u32,
    unit_bytes: usize,
    scale: f64,
) -> Option<(Vec<u8>, u32, u32)> {
    if unit_bytes == 0 {
        return None;
    }
    let expected = (units as usize)
        .checked_mul(rows as usize)
        .and_then(|count| count.checked_mul(unit_bytes))?;
    if bytes.len() != expected {
        return None;
    }
    let new_units = scaled_dimension(units, scale)?;
    let new_rows = scaled_dimension(rows, scale)?;
    let output_bytes = (new_units as usize)
        .checked_mul(new_rows as usize)
        .and_then(|count| count.checked_mul(unit_bytes))?;
    let mut resized = Vec::with_capacity(output_bytes);
    for y in 0..new_rows {
        let src_y = ((y as u64 * rows as u64) / new_rows as u64) as usize;
        let row = &bytes[src_y * units as usize * unit_bytes..];
        for x in 0..new_units {
            let src_x = ((x as u64 * units as u64) / new_units as u64) as usize;
            resized.extend_from_slice(&row[src_x * unit_bytes..(src_x + 1) * unit_bytes]);
        }
    }
    Some((resized, new_units, new_rows))
}

pub fn note_scaled(
    frame: &mut crate::FrameRecord,
    width: u32,
    height: u32,
    new_width: u32,
    new_height: u32,
    scale: f64,
    purpose: &str,
) {
    frame.metadata.profile.width = new_width;
    frame.metadata.profile.height = new_height;
    frame
        .metadata
        .flags
        .push(format!("{purpose}_uniformly_scaled"));
    frame.metadata.attributes.insert(
        format!("{purpose}_source_dimensions"),
        format!("{width}x{height}"),
    );
    frame
        .metadata
        .attributes
        .insert(format!("{purpose}_scale"), scale.to_string());
    frame
        .metadata
        .attributes
        .insert(format!("{purpose}_resize_filter"), "nearest".into());
}

/// Nearest-neighbour downscale of every Z16 depth plane in a set (the
/// companion of `scale_video_set`, which deliberately skips depth). Sample
/// values are untouched, so `depth_units_m` stays valid; the scaled plane is
/// a visualization derivative, never evidence.
pub fn scale_depth_set(set: &SynchronizedFrameSet, scale: f64, purpose: &str) -> SynchronizedFrameSet {
    with_frames(set, |frame| {
        scale_depth_frame(frame, scale, purpose).unwrap_or_else(|| frame.clone())
    })
}

pub(crate) fn scale_depth_frame(
    frame: &crate::FrameRecord,
    scale: f64,
    purpose: &str,
) -> Option<crate::FrameRecord> {
    let RecordedPayload::Depth {
        width,
        height,
        bytes,
    } = &frame.payload
    else {
        return None;
    };
    let (resized, new_width, new_height) = scale_packed_rows(bytes, *width, *height, 2, scale)?;
    let mut out = crate::FrameRecord {
        metadata: frame.metadata.clone(),
        payload: RecordedPayload::Depth {
            width: new_width,
            height: new_height,
            bytes: resized,
        },
    };
    note_scaled(
        &mut out, *width, *height, new_width, new_height, scale, purpose,
    );
    Some(out)
}

/// `set` with each frame replaced by `frame(original)`: only what `frame`
/// builds is allocated, never a copy of the whole set first.
fn with_frames(
    set: &SynchronizedFrameSet,
    mut frame: impl FnMut(&crate::FrameRecord) -> crate::FrameRecord,
) -> SynchronizedFrameSet {
    SynchronizedFrameSet {
        sequence: set.sequence,
        timestamp_basis: set.timestamp_basis.clone(),
        timestamp_ns: set.timestamp_ns,
        maximum_skew_ns: set.maximum_skew_ns,
        frames: set.frames.iter().map(|(name, f)| (name.clone(), frame(f))).collect(),
    }
}

/// A Z16 depth plane decimated to fit `max_width` x `max_height` by an
/// integer factor, each output sample the nearest valid range in its block.
/// Averaging across a depth edge would invent surfaces between the near and
/// the far side; the minimum keeps the nearer one, and a block with no valid
/// sample stays zero (invalid). `None` when the frame is not depth or already
/// fits. The plane stays in sensor units, so `depth_units_m` holds, and a
/// Pinhole scaled by payload over full size still projects it.
pub fn decimate_depth_valid_min(
    frame: &crate::FrameRecord,
    max_width: u32,
    max_height: u32,
    purpose: &str,
) -> Option<crate::FrameRecord> {
    let RecordedPayload::Depth {
        width,
        height,
        bytes,
    } = &frame.payload
    else {
        return None;
    };
    let (width, height) = (*width, *height);
    if width == 0 || height == 0 {
        return None;
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(2))?;
    let factor = width
        .div_ceil(max_width.max(1))
        .max(height.div_ceil(max_height.max(1)));
    if factor <= 1 || bytes.len() != expected {
        return None;
    }
    let (new_width, new_height) = (width.div_ceil(factor), height.div_ceil(factor));
    let sample = |x: u32, y: u32| {
        let at = (y as usize * width as usize + x as usize) * 2;
        u16::from_le_bytes([bytes[at], bytes[at + 1]])
    };
    let mut decimated = Vec::with_capacity(new_width as usize * new_height as usize * 2);
    for row in 0..new_height {
        for column in 0..new_width {
            let nearest = (row * factor..((row + 1) * factor).min(height))
                .flat_map(|y| (column * factor..((column + 1) * factor).min(width)).map(move |x| (x, y)))
                .map(|(x, y)| sample(x, y))
                .filter(|&range| range != 0)
                .min()
                .unwrap_or(0);
            decimated.extend_from_slice(&nearest.to_le_bytes());
        }
    }
    let mut output = frame.clone();
    output.payload = RecordedPayload::Depth {
        width: new_width,
        height: new_height,
        bytes: decimated,
    };
    note_scaled(
        &mut output,
        width,
        height,
        new_width,
        new_height,
        1.0 / f64::from(factor),
        purpose,
    );
    output
        .metadata
        .attributes
        .insert(format!("{purpose}_resize_filter"), "valid_min".into());
    Some(output)
}

/// Positive finite `depth_units_m` attribute (metres per raw Z16 unit), if recorded.
pub(crate) fn depth_units_m(attributes: &BTreeMap<String, String>) -> Option<f64> {
    attributes
        .get("depth_units_m")
        .and_then(|units| units.parse::<f64>().ok())
        .filter(|units| units.is_finite() && *units > 0.0)
}

/// Zero (invalid) every sample of a Z16 depth plane beyond `max_m` metres,
/// read in the frame's own `depth_units_m`, so a display cloud keeps the
/// working volume and drops the room behind it. A plane without metric units
/// is left as it is: its scale would be a guess.
pub fn clip_depth_beyond(frame: &mut crate::FrameRecord, max_m: f64, purpose: &str) {
    if !max_m.is_finite() || max_m <= 0.0 {
        return;
    }
    let Some(units) = depth_units_m(&frame.metadata.attributes) else {
        return;
    };
    let RecordedPayload::Depth { bytes, .. } = &mut frame.payload else {
        return;
    };
    let limit = (max_m / units).round().min(f64::from(u16::MAX)) as u16;
    for sample in bytes.chunks_exact_mut(2) {
        if u16::from_le_bytes([sample[0], sample[1]]) > limit {
            sample.fill(0);
        }
    }
    frame
        .metadata
        .attributes
        .insert(format!("{purpose}_max_range_m"), max_m.to_string());
}

/// A Z16 plane (little-endian samples) as ROS `compressedDepth` RVL, the
/// payload Rerun's `EncodedDepthImage` decodes: a 12-byte config header
/// (format 0, no inverse-depth quantisation, so the samples stay in sensor
/// units), width and height, then RVL (Wilson 2017): each run of zeros and of
/// valid samples as a length, each valid sample as the zigzag of its
/// difference from the previous one, all in 3-bit groups packed eight to a
/// little-endian word. Lossless; a smooth surface costs about a byte a sample.
pub fn rvl_depth(width: u32, height: u32, samples: &[u8]) -> Vec<u8> {
    struct Nibbles {
        out: Vec<u8>,
        word: u32,
        count: u32,
    }
    impl Nibbles {
        fn push(&mut self, nibble: u32) {
            self.word = (self.word << 4) | nibble;
            self.count += 1;
            if self.count == 8 {
                self.out.extend_from_slice(&self.word.to_le_bytes());
                (self.word, self.count) = (0, 0);
            }
        }
        fn value(&mut self, mut value: u32) {
            loop {
                let low = value & 0x7;
                value >>= 3;
                self.push(if value == 0 { low } else { low | 0x8 });
                if value == 0 {
                    return;
                }
            }
        }
    }
    let samples: Vec<u16> = samples
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let mut nibbles = Nibbles {
        out: Vec::with_capacity(20 + samples.len()),
        word: 0,
        count: 0,
    };
    nibbles.out.extend_from_slice(&0_i32.to_le_bytes());
    nibbles.out.extend_from_slice(&[0; 8]);
    nibbles.out.extend_from_slice(&width.to_le_bytes());
    nibbles.out.extend_from_slice(&height.to_le_bytes());
    let (mut at, mut previous) = (0, 0_i32);
    while at < samples.len() {
        let zeros = samples[at..].iter().take_while(|&&v| v == 0).count();
        at += zeros;
        let valid = samples[at..].iter().take_while(|&&v| v != 0).count();
        nibbles.value(zeros as u32);
        nibbles.value(valid as u32);
        for &sample in &samples[at..at + valid] {
            let delta = i32::from(sample) - previous;
            nibbles.value(((delta << 1) ^ (delta >> 31)) as u32);
            previous = i32::from(sample);
        }
        at += valid;
    }
    if nibbles.count > 0 {
        let word = nibbles.word << (4 * (8 - nibbles.count));
        nibbles.out.extend_from_slice(&word.to_le_bytes());
    }
    nibbles.out
}

// Nearest-neighbour RGB/BGR/Y8 resizing goes through `image`, gated on the
// `rerun` feature (YUYV scales in packed macropixels via `scale_packed_rows`).
#[cfg(feature = "rerun")]
pub fn scale_video_set(
    set: &SynchronizedFrameSet,
    scale: f64,
    purpose: &str,
) -> Result<SynchronizedFrameSet> {
    anyhow::ensure!(
        scale.is_finite() && scale > 0.0,
        "visual scaling requires a finite positive scale"
    );
    let mut failure = None;
    let output = with_frames(set, |frame| {
        scale_video_frame(frame, scale, purpose).unwrap_or_else(|error| {
            failure.get_or_insert(error);
            frame.clone()
        })
    });
    failure.map_or(Ok(output), Err)
}

#[cfg(feature = "rerun")]
fn scale_video_frame(
    frame: &crate::FrameRecord,
    scale: f64,
    purpose: &str,
) -> Result<crate::FrameRecord> {
    let (format, width, height, bytes) = match &frame.payload {
        RecordedPayload::Video {
            format,
            width,
            height,
            bytes,
        } => (*format, *width, *height, bytes.as_slice()),
        RecordedPayload::Depth { .. } => return Ok(frame.clone()),
        _ => anyhow::bail!("visual scaling requires decoded BGR/RGB/YUYV/Y8 frames"),
    };
    let (resized, new_width, new_height) = match format {
        // RealSense colour arrives as YUYV: two pixels share one 4-byte
        // macropixel, so scale in macropixel units and keep the width even.
        PixelFormat::Yuyv => {
            anyhow::ensure!(width % 2 == 0, "YUYV frame width must be even");
            let new_width = scaled_dimension(width / 2, scale)
                .and_then(|units| units.checked_mul(2))
                .context("invalid scaled YUYV width")?;
            let Some((resized, _, new_height)) =
                scale_packed_rows(bytes, width / 2, height, 4, scale)
            else {
                anyhow::bail!("YUYV frame length does not match its dimensions");
            };
            (resized, new_width, new_height)
        }
        // A recording made by a detector-only owner holds luma: resize the
        // single plane rather than refusing the frame.
        PixelFormat::Y8 => resize_nearest::<image::Luma<u8>>(bytes, width, height, scale)
            .context("decoded luma frame length does not match its dimensions")?,
        // Nearest-neighbour preserves AprilTag edges, ignores channel order
        // (BGR resizes as RGB) and avoids the CPU a Triangle filter costs.
        PixelFormat::Bgr8 | PixelFormat::Rgb8 => {
            resize_nearest::<image::Rgb<u8>>(bytes, width, height, scale)
                .context("decoded frame length does not match its dimensions")?
        }
        _ => anyhow::bail!("visual scaling requires decoded BGR/RGB/YUYV/Y8 frames"),
    };
    let mut out = crate::FrameRecord {
        metadata: frame.metadata.clone(),
        payload: RecordedPayload::Video {
            format,
            width: new_width,
            height: new_height,
            bytes: resized,
        },
    };
    note_scaled(&mut out, width, height, new_width, new_height, scale, purpose);
    Ok(out)
}

/// Nearest-neighbour resize of a borrowed plane: the source is read in place.
#[cfg(feature = "rerun")]
fn resize_nearest<P: image::Pixel<Subpixel = u8> + 'static>(
    bytes: &[u8],
    width: u32,
    height: u32,
    scale: f64,
) -> Option<(Vec<u8>, u32, u32)> {
    let new_width = scaled_dimension(width, scale)?;
    let new_height = scaled_dimension(height, scale)?;
    let source = image::ImageBuffer::<P, &[u8]>::from_raw(width, height, bytes)?;
    let resized =
        image::imageops::resize(&source, new_width, new_height, image::imageops::FilterType::Nearest);
    Some((resized.into_raw(), new_width, new_height))
}

pub fn decimate_replay_rows(rows: &mut Vec<(i128, usize, usize)>, source_count: usize, max_fps: f64) {
    if max_fps == 0.0 {
        return;
    }
    let interval_ns = (1e9 / max_fps).round() as i128;
    let mut last_by_source = vec![None; source_count];
    rows.retain(|(timestamp_ns, source_index, _)| {
        let due =
            last_by_source[*source_index].is_none_or(|last| *timestamp_ns - last >= interval_ns);
        if due {
            last_by_source[*source_index] = Some(*timestamp_ns);
        }
        due
    });
}

#[derive(Debug)]
/// Retains the newest diagnostic window in chronological order without hiding
/// how many older entries were evicted.
pub struct BoundedStrings {
    pub values: VecDeque<String>,
    pub limit: usize,
    pub dropped: u64,
}

impl BoundedStrings {
    pub fn new(limit: usize) -> Self {
        assert!(limit > 0);
        Self {
            values: VecDeque::with_capacity(limit),
            limit,
            dropped: 0,
        }
    }

    pub fn push(&mut self, value: String) {
        if self.values.len() == self.limit {
            self.values.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.values.push_back(value);
    }

    pub fn into_vec(self) -> Vec<String> {
        self.values.into_iter().collect()
    }
}
