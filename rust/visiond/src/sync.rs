use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::{FrameMetadata, FrameRecord, TimestampDomain};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncAssessment {
    pub sample_count: usize,
    pub median_offset_ns: Option<i128>,
    pub median_absolute_deviation_ns: Option<u128>,
    pub min_offset_ns: Option<i128>,
    pub max_offset_ns: Option<i128>,
}

/// Timestamp-domain comparison between two recorded streams.
///
/// The offset is `other - reference`; a positive value means the nearest
/// sample in `other` is later than the reference sample. Samples are matched
/// by nearest timestamp, not by frame number, because independent cameras can
/// start at different frame counters and can drop different frames.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseSyncReport {
    pub timestamp_basis: String,
    pub reference_samples: usize,
    pub other_samples: usize,
    pub matched_samples: usize,
    pub median_signed_offset_ns: Option<i128>,
    pub median_absolute_offset_ns: Option<u128>,
    pub p95_absolute_offset_ns: Option<u128>,
    pub maximum_absolute_offset_ns: Option<u128>,
}

#[derive(Debug, Clone)]
pub struct SynchronizedFrameSet {
    pub sequence: u64,
    pub timestamp_basis: String,
    pub timestamp_ns: i128,
    pub maximum_skew_ns: u128,
    pub frames: BTreeMap<String, FrameRecord>,
}

impl SynchronizedFrameSet {
    /// One camera's exposure: its colour and its depth, captured together.
    /// Every camera has sets of its own, so one that stops, or that exposes
    /// at another moment, takes nothing from the others.
    pub fn of_exposure(frames: Vec<FrameRecord>) -> Result<Self, String> {
        let first = frames.first().ok_or("an exposure without frames")?;
        let sequence = first.metadata.sequence;
        let mut stamps = Vec::with_capacity(frames.len());
        for frame in &frames {
            stamps.push(sync_timestamp(&frame.metadata).ok_or("a frame without a timestamp")?);
        }
        let basis = stamps[0].0;
        if stamps.iter().any(|(other, _)| *other != basis) {
            return Err("one exposure's frames are stamped by different clocks".into());
        }
        let earliest = stamps.iter().map(|(_, at)| *at).min().unwrap_or_default();
        let latest = stamps.iter().map(|(_, at)| *at).max().unwrap_or_default();
        Ok(Self {
            sequence,
            timestamp_basis: basis.field_name().into(),
            timestamp_ns: earliest,
            maximum_skew_ns: latest.abs_diff(earliest),
            frames: frames
                .into_iter()
                .map(|frame| (frame.metadata.sensor_name.clone(), frame))
                .collect(),
        })
    }
}

/// Sets on their way to a reader, the newest of each camera. A reader that
/// falls behind loses a camera's older sets, never another camera's.
#[derive(Debug, Default)]
pub struct NewestPerCamera(VecDeque<Arc<SynchronizedFrameSet>>);

impl NewestPerCamera {
    /// The same camera's set that was still waiting, which this one replaces
    /// and whose turn it takes.
    pub fn put(&mut self, set: Arc<SynchronizedFrameSet>) -> Option<Arc<SynchronizedFrameSet>> {
        let mut waiting = self.0.iter_mut();
        if let Some(waiting) = waiting.find(|other| other.frames.keys().eq(set.frames.keys())) {
            return Some(std::mem::replace(waiting, set));
        }
        self.0.push_back(set);
        None
    }

    pub fn take(&mut self) -> Option<Arc<SynchronizedFrameSet>> {
        self.0.pop_front()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimestampBasis {
    NormalizedUnix,
    Source(TimestampDomain),
    HostUnix,
    PipelinePts,
}

impl TimestampBasis {
    fn field_name(self) -> &'static str {
        match self {
            Self::NormalizedUnix => "normalized_unix_ns",
            Self::Source(_) => "source_ns",
            Self::HostUnix => "host_unix_ns",
            Self::PipelinePts => "pipeline_pts_ns",
        }
    }
}

fn sync_timestamp(metadata: &FrameMetadata) -> Option<(TimestampBasis, i128)> {
    let timestamps = &metadata.timestamps;
    timestamps
        .normalized_unix_ns
        .map(|timestamp| (TimestampBasis::NormalizedUnix, timestamp))
        .or_else(|| {
            timestamps
                .source_ns
                .map(|timestamp| (TimestampBasis::Source(timestamps.source_domain), timestamp))
        })
        .or_else(|| {
            (timestamps.host_unix_ns > 0)
                .then_some((TimestampBasis::HostUnix, timestamps.host_unix_ns))
        })
}

fn nearest_timestamp(sorted: &[i128], target: i128) -> Option<i128> {
    let index = sorted.partition_point(|candidate| *candidate < target);
    match (
        sorted.get(index),
        index.checked_sub(1).and_then(|i| sorted.get(i)),
    ) {
        (Some(&after), Some(&before)) => {
            if (after - target).unsigned_abs() < (before - target).unsigned_abs() {
                Some(after)
            } else {
                Some(before)
            }
        }
        (Some(&after), None) => Some(after),
        (None, Some(&before)) => Some(before),
        (None, None) => None,
    }
}

pub fn pairwise_sync_report(
    reference: &[FrameMetadata],
    other: &[FrameMetadata],
) -> Result<PairwiseSyncReport, String> {
    let reference = timestamp_series(reference);
    let other = timestamp_series(other);
    if reference.is_empty() || other.is_empty() {
        return Ok(PairwiseSyncReport {
            timestamp_basis: "none".into(),
            reference_samples: reference.len(),
            other_samples: other.len(),
            matched_samples: 0,
            median_signed_offset_ns: None,
            median_absolute_offset_ns: None,
            p95_absolute_offset_ns: None,
            maximum_absolute_offset_ns: None,
        });
    }
    let basis = reference[0].0;
    if reference.iter().any(|(candidate, _)| *candidate != basis) {
        return Err("reference recording contains multiple timestamp bases".into());
    }
    if let Some((different, _)) = other.iter().find(|(candidate, _)| *candidate != basis) {
        return Err(format!(
            "timestamp basis mismatch: reference uses {basis:?}, other uses {different:?}"
        ));
    }
    let mut other_times: Vec<i128> = other.into_iter().map(|(_, timestamp)| timestamp).collect();
    other_times.sort_unstable();
    let mut signed_offsets: Vec<i128> = reference
        .iter()
        .filter_map(|&(_, timestamp)| {
            nearest_timestamp(&other_times, timestamp).map(|nearest| nearest - timestamp)
        })
        .collect();
    signed_offsets.sort_unstable();
    let mut absolute_offsets: Vec<u128> = signed_offsets
        .iter()
        .map(|offset| offset.unsigned_abs())
        .collect();
    absolute_offsets.sort_unstable();
    Ok(PairwiseSyncReport {
        timestamp_basis: basis.field_name().into(),
        reference_samples: reference.len(),
        other_samples: other_times.len(),
        matched_samples: signed_offsets.len(),
        median_signed_offset_ns: Some(median(&signed_offsets)),
        median_absolute_offset_ns: Some(median(&absolute_offsets)),
        p95_absolute_offset_ns: Some(percentile_unsigned(&absolute_offsets, 95)),
        maximum_absolute_offset_ns: absolute_offsets.last().copied(),
    })
}

fn timestamp_series(metadata: &[FrameMetadata]) -> Vec<(TimestampBasis, i128)> {
    metadata
        .iter()
        .filter_map(|frame| {
            sync_timestamp(frame).or_else(|| {
                frame
                    .timestamps
                    .pipeline_pts_ns
                    .map(|timestamp| (TimestampBasis::PipelinePts, timestamp as i128))
            })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct ClockOffsetEstimator {
    capacity: usize,
    samples: VecDeque<i128>,
}

impl ClockOffsetEstimator {
    pub fn new(capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("clock estimator capacity must be positive".into());
        }
        Ok(Self {
            capacity,
            samples: VecDeque::with_capacity(capacity),
        })
    }

    /// Add `reference - source`, both in the same time domain.
    pub fn observe(&mut self, reference_ns: i128, source_ns: i128) {
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(reference_ns - source_ns);
    }

    pub fn assessment(&self) -> SyncAssessment {
        if self.samples.is_empty() {
            return SyncAssessment {
                sample_count: 0,
                median_offset_ns: None,
                median_absolute_deviation_ns: None,
                min_offset_ns: None,
                max_offset_ns: None,
            };
        }
        let mut values: Vec<_> = self.samples.iter().copied().collect();
        values.sort_unstable();
        let median_offset = median(&values);
        let mut deviations: Vec<_> = values
            .iter()
            .map(|value| (value - median_offset).unsigned_abs())
            .collect();
        deviations.sort_unstable();
        SyncAssessment {
            sample_count: values.len(),
            median_offset_ns: Some(median_offset),
            median_absolute_deviation_ns: Some(median(&deviations)),
            min_offset_ns: values.first().copied(),
            max_offset_ns: values.last().copied(),
        }
    }
}

/// librealsense dates a picture by a line through the camera's clock and this
/// host's. That clock counts microseconds in 32 bits and starts anew every 71.6
/// minutes, and then the line can be wrong for a minute: in a night on the rig
/// a wrist camera's pictures were dated up to 1.26 s too early after one turn
/// and 0.35 s too late after another. From one picture to the next the camera's
/// own count is right, so that dates them until the line is right again.
#[derive(Debug, Default)]
pub struct SteadyStamp {
    last: Option<(u32, i128)>,
    /// The line and the count agreed: before that there is nothing to hold to.
    settled: bool,
    /// The line's own date when it left the count.
    left_at: Option<i128>,
}

impl SteadyStamp {
    /// How far the line may move from one picture to the next. Of 347 000 that
    /// night none passed it, but for the minute after a turn.
    const AGREES_NS: u128 = 300_000;
    /// Past this it was this host's clock that was set, and the line is right.
    const LONGEST_NS: u128 = 90_000_000_000;

    /// Colour and depth of a pair share the camera's clock: either may be first.
    pub fn date(&mut self, camera_us: u32, unix_ns: i128) -> i128 {
        let mut dated = unix_ns;
        if let Some((before_us, before_ns)) = self.last {
            let step_us = camera_us.wrapping_sub(before_us) as i32;
            let counted = before_ns + i128::from(step_us) * 1000;
            if counted.abs_diff(unix_ns) <= Self::AGREES_NS {
                self.settled = true;
                self.left_at = None;
            } else if self.settled {
                let left_at = *self.left_at.get_or_insert(unix_ns);
                if left_at.abs_diff(unix_ns) < Self::LONGEST_NS {
                    dated = counted;
                } else {
                    self.settled = false;
                    self.left_at = None;
                }
            }
        }
        self.last = Some((camera_us, dated));
        dated
    }
}

fn median<T: Copy>(values: &[T]) -> T {
    values[values.len() / 2]
}

fn percentile_unsigned(values: &[u128], percentile: usize) -> u128 {
    let index = ((values.len() - 1) * percentile / 100).min(values.len() - 1);
    values[index]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera at 5 Hz whose clock turns over 20 pictures in, and the line's
    /// error after the turn: `jump_ms` at once and `creep_ms` more a picture.
    fn worst_ms(jump_ms: i128, creep_ms: i128) -> (i128, i128) {
        let (mut steady, mut after, mut late) = (SteadyStamp::default(), 0, 0);
        for i in 0..1000_i128 {
            let true_ns = 1_700_000_000_000_000_000 + i * 200_000_000;
            let clock = (4_291_000_000 + i * 200_000) as u32;
            let off = if (20..320).contains(&i) {
                jump_ms + (i - 20) * creep_ms
            } else {
                0
            };
            let error = (steady.date(clock, true_ns + off * 1_000_000) - true_ns).abs() / 1_000_000;
            if i < 500 {
                after = after.max(error)
            } else {
                late = late.max(error)
            }
        }
        (after, late)
    }

    #[test]
    fn a_picture_keeps_its_date_when_the_cameras_clock_turns_over() {
        assert_eq!(worst_ms(-175, -4), (0, 0));
        assert_eq!(worst_ms(106, 1), (0, 0));
    }

    #[test]
    fn a_host_clock_that_was_set_and_a_count_that_stands_still_do_not_hold_the_date() {
        let mut steady = SteadyStamp::default();
        let (mut set, mut stuck) = (0, 0);
        for i in 0..1000_i128 {
            let line = i * 200_000_000 + if i < 20 { 0 } else { 5_000_000_000 };
            set = steady.date((i * 200_000) as u32, line) - line;
        }
        let mut steady = SteadyStamp::default();
        for i in 0..1000_i128 {
            let count = if i < 20 { i * 200_000 } else { 4_000_000 };
            stuck = steady.date(count as u32, i * 200_000_000) - i * 200_000_000;
        }
        assert_eq!((set, stuck), (0, 0));
    }
}
