use std::collections::{BTreeMap, VecDeque};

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

/// Online nearest-neighbor assembler for synchronized multi-camera frames.
///
/// Each configured sensor contributes at most one frame to a set. Frames that
/// cannot meet the configured tolerance are discarded as stale rather than
/// silently paired with a frame from the wrong time. The assembler is agnostic
/// to the device; it uses normalized source time first and host time
/// only as an explicitly weaker fallback.
#[derive(Debug)]
pub struct FrameSynchronizer {
    sensor_names: Vec<String>,
    tolerance_ns: u128,
    capacity: usize,
    buffers: BTreeMap<String, VecDeque<FrameRecord>>,
    sequence: u64,
    dropped_unmatched: u64,
}

impl FrameSynchronizer {
    pub fn new(
        sensor_names: impl IntoIterator<Item = String>,
        tolerance_ns: u128,
        capacity: usize,
    ) -> Result<Self, String> {
        if tolerance_ns == 0 {
            return Err("frame synchronizer tolerance must be positive".into());
        }
        if capacity == 0 {
            return Err("frame synchronizer capacity must be positive".into());
        }
        let sensor_names: Vec<String> = sensor_names.into_iter().collect();
        if sensor_names.is_empty() || sensor_names.iter().any(|name| name.trim().is_empty()) {
            return Err("frame synchronizer needs non-empty sensor names".into());
        }
        let mut buffers = BTreeMap::new();
        for name in &sensor_names {
            if buffers
                .insert(name.clone(), VecDeque::with_capacity(capacity))
                .is_some()
            {
                return Err(format!("duplicate frame synchronizer sensor {name}"));
            }
        }
        Ok(Self {
            sensor_names,
            tolerance_ns,
            capacity,
            buffers,
            sequence: 0,
            dropped_unmatched: 0,
        })
    }

    pub fn push(&mut self, frame: FrameRecord) -> Result<Vec<SynchronizedFrameSet>, String> {
        let sensor_name = frame.metadata.sensor_name.clone();
        let queue = self
            .buffers
            .get_mut(&sensor_name)
            .ok_or_else(|| format!("unconfigured synchronizer sensor {sensor_name}"))?;
        queue.push_back(frame);
        while queue.len() > self.capacity {
            queue.pop_front();
            self.dropped_unmatched = self.dropped_unmatched.saturating_add(1);
        }
        Ok(self.drain_ready())
    }

    pub fn dropped_unmatched(&self) -> u64 {
        self.dropped_unmatched
    }

    fn drain_ready(&mut self) -> Vec<SynchronizedFrameSet> {
        let mut output = Vec::new();
        while self.buffers.values().all(|queue| !queue.is_empty()) {
            let Some((reference_name, reference_basis, reference_time)) =
                self.earliest_front_reference()
            else {
                break;
            };
            let mut candidates = self.nearest_candidates(reference_basis, reference_time);
            self.enforce_aligned_pairs(&mut candidates, reference_basis, reference_time);
            if candidates.len() != self.sensor_names.len() {
                self.drop_unmatched(&reference_name, 0);
                continue;
            }

            let (earliest_sensor, &(earliest_index, earliest_time)) = candidates
                .iter()
                .min_by_key(|(_, (_, timestamp))| *timestamp)
                .expect("a complete set has at least one frame");
            let maximum_skew_ns = candidates
                .values()
                .map(|(_, timestamp)| timestamp.abs_diff(earliest_time))
                .max()
                .unwrap_or(0);
            if maximum_skew_ns > self.tolerance_ns {
                self.drop_unmatched(earliest_sensor, earliest_index);
                continue;
            }
            output.push(self.take_synchronized_set(
                candidates,
                reference_basis.field_name(),
                earliest_time,
                maximum_skew_ns,
            ));
        }
        output
    }

    fn earliest_front_reference(&self) -> Option<(String, TimestampBasis, i128)> {
        self.sensor_names
            .iter()
            .filter_map(|name| {
                let frame = self.buffers.get(name)?.front()?;
                let (basis, timestamp) = sync_timestamp(&frame.metadata)?;
                Some((name, basis, timestamp))
            })
            .min_by_key(|(_, _, timestamp)| *timestamp)
            .map(|(name, basis, timestamp)| (name.clone(), basis, timestamp))
    }

    fn nearest_candidates(
        &self,
        reference_basis: TimestampBasis,
        reference_time: i128,
    ) -> BTreeMap<String, (usize, i128)> {
        let mut candidates = BTreeMap::new();
        for name in &self.sensor_names {
            let Some(queue) = self.buffers.get(name) else {
                continue;
            };
            let Some((index, timestamp)) = queue
                .iter()
                .enumerate()
                .filter_map(|(index, frame)| {
                    let (basis, timestamp) = sync_timestamp(&frame.metadata)?;
                    (basis == reference_basis).then_some((index, timestamp))
                })
                .min_by_key(|(_, timestamp)| timestamp.abs_diff(reference_time))
            else {
                continue;
            };
            if timestamp.abs_diff(reference_time) <= self.tolerance_ns {
                candidates.insert(name.clone(), (index, timestamp));
            }
        }
        candidates
    }

    /// Aligned RGB-D is one observation. Never pair a depth frame with
    /// another color sequence merely because its timestamp is closer.
    fn enforce_aligned_pairs(
        &self,
        candidates: &mut BTreeMap<String, (usize, i128)>,
        reference_basis: TimestampBasis,
        reference_time: i128,
    ) {
        for name in &self.sensor_names {
            let Some(queue) = self.buffers.get(name) else {
                continue;
            };
            let Some(aligned_to) = queue
                .front()
                .and_then(|frame| frame.metadata.attributes.get("aligned_to"))
            else {
                continue;
            };
            let paired = candidates
                .get(aligned_to)
                .and_then(|(index, _)| self.buffers.get(aligned_to)?.get(*index));
            let matched = paired.and_then(|color| {
                queue.iter().enumerate().find_map(|(index, depth)| {
                    let (basis, stamp) = sync_timestamp(&depth.metadata)?;
                    (same_aligned_exposure(depth, color)
                        && basis == reference_basis
                        && stamp.abs_diff(reference_time) <= self.tolerance_ns)
                        .then_some((index, stamp))
                })
            });
            if let Some(candidate) = matched {
                candidates.insert(name.clone(), candidate);
            } else {
                candidates.remove(name);
            }
        }
    }

    fn take_synchronized_set(
        &mut self,
        candidates: BTreeMap<String, (usize, i128)>,
        timestamp_basis: &str,
        timestamp_ns: i128,
        maximum_skew_ns: u128,
    ) -> SynchronizedFrameSet {
        let mut frames = BTreeMap::new();
        for (name, (index, _)) in candidates {
            let queue = self
                .buffers
                .get_mut(&name)
                .expect("synchronizer queue disappeared");
            for _ in 0..index {
                queue.pop_front();
                self.dropped_unmatched = self.dropped_unmatched.saturating_add(1);
            }
            let frame = queue
                .pop_front()
                .expect("synchronizer candidate disappeared");
            frames.insert(name, frame);
        }
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        SynchronizedFrameSet {
            sequence,
            timestamp_basis: timestamp_basis.to_string(),
            timestamp_ns,
            maximum_skew_ns,
            frames,
        }
    }

    fn drop_unmatched(&mut self, sensor_name: &str, index: usize) {
        if self
            .buffers
            .get_mut(sensor_name)
            .and_then(|queue| queue.remove(index))
            .is_some()
        {
            self.dropped_unmatched = self.dropped_unmatched.saturating_add(1);
        }
    }
}

pub(crate) fn same_aligned_exposure(depth: &FrameRecord, color: &FrameRecord) -> bool {
    depth.metadata.sequence == color.metadata.sequence
        && depth.metadata.attributes.get("device_serial")
            == color.metadata.attributes.get("device_serial")
        && depth.metadata.attributes.get("capture_epoch")
            == color.metadata.attributes.get("capture_epoch")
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

    fn frame(sensor_name: &str, timestamp: i128) -> FrameRecord {
        FrameRecord {
            metadata: FrameMetadata {
                sensor_name: sensor_name.into(),
                sensor_kind: crate::SensorKind::PoE,
                sequence: timestamp as u64,
                profile: crate::StreamProfile {
                    stream: "main".into(),
                    width: 1,
                    height: 1,
                    fps_num: 1,
                    fps_den: 1,
                    format: crate::PixelFormat::H264,
                },
                timestamps: crate::FrameTimestamps {
                    source_ns: None,
                    source_domain: crate::TimestampDomain::Unknown,
                    rtp_timestamp: None,
                    pipeline_pts_ns: None,
                    pipeline_dts_ns: None,
                    host_monotonic_ns: 1,
                    host_unix_ns: timestamp,
                    normalized_unix_ns: None,
                },
                dropped_before: 0,
                calibration_id: None,
                flags: vec![],
                attributes: Default::default(),
            },
            payload: crate::RecordedPayload::Encoded {
                format: crate::PixelFormat::H264,
                bytes: vec![1],
            },
        }
    }

    #[test]
    fn robustly_estimates_offset() {
        let mut estimator = ClockOffsetEstimator::new(8).unwrap();
        for offset in [100, 101, 99, 100, 10_000] {
            estimator.observe(offset, 0);
        }
        let assessment = estimator.assessment();
        assert_eq!(assessment.median_offset_ns, Some(100));
        assert_eq!(assessment.sample_count, 5);
        assert_eq!(assessment.min_offset_ns, Some(99));
        assert_eq!(assessment.max_offset_ns, Some(10_000));
    }

    #[test]
    fn compares_independent_timestamp_series() {
        let make = |timestamp: i128| FrameMetadata {
            sensor_name: "sensor".into(),
            sensor_kind: crate::SensorKind::PoE,
            sequence: 0,
            profile: crate::StreamProfile {
                stream: "main".into(),
                width: 1,
                height: 1,
                fps_num: 1,
                fps_den: 1,
                format: crate::PixelFormat::H264,
            },
            timestamps: crate::FrameTimestamps {
                source_ns: None,
                source_domain: crate::TimestampDomain::Unknown,
                rtp_timestamp: None,
                pipeline_pts_ns: Some(timestamp as u64),
                pipeline_dts_ns: None,
                host_monotonic_ns: 1,
                host_unix_ns: 0,
                normalized_unix_ns: None,
            },
            dropped_before: 0,
            calibration_id: None,
            flags: vec![],
            attributes: Default::default(),
        };
        let report = pairwise_sync_report(
            &[make(1_000), make(2_000), make(3_000)],
            &[make(1_100), make(2_100), make(3_100)],
        )
        .unwrap();
        assert_eq!(report.timestamp_basis, "pipeline_pts_ns");
        assert_eq!(report.median_signed_offset_ns, Some(100));
        assert_eq!(report.maximum_absolute_offset_ns, Some(100));
    }

    #[test]
    fn pairwise_report_uses_signed_offsets_for_both_neighbors() {
        let sample = |stamp| {
            let mut metadata = frame("camera", 0).metadata;
            metadata.timestamps.source_ns = Some(stamp);
            metadata
        };
        let target = 1;
        let reference = [sample(target)];
        let other = [sample(i128::MIN), sample(target + 1)];

        // The far neighbor underflows in checked builds. With wrapping arithmetic
        // the near neighbor still wins by one nanosecond.
        let expected = std::panic::catch_unwind(|| other[0].timestamps.source_ns.unwrap() - target)
            .ok()
            .map(|_| 1);
        let actual = std::panic::catch_unwind(|| pairwise_sync_report(&reference, &other))
            .ok()
            .map(|report| report.unwrap().median_signed_offset_ns.unwrap());
        assert_eq!(actual, expected);
    }

    fn source_frame(sensor: &str, domain: TimestampDomain) -> FrameRecord {
        let mut record = frame(sensor, 10_000);
        record.metadata.timestamps.source_ns = Some(1_000);
        record.metadata.timestamps.source_domain = domain;
        record
    }

    #[test]
    fn live_sync_does_not_pair_raw_timestamps_from_different_domains() {
        use crate::TimestampDomain::{HostMonotonic, RealSenseHardware};
        let mut sync = FrameSynchronizer::new(["a".into(), "b".into()], 10, 4).unwrap();
        sync.push(source_frame("a", RealSenseHardware)).unwrap();
        assert!(
            sync.push(source_frame("b", HostMonotonic))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn recording_comparison_requires_matching_domains_only_for_raw_timestamps() {
        use crate::TimestampDomain::{HostMonotonic, RealSenseHardware};
        let mut a = [source_frame("a", RealSenseHardware).metadata];
        let mut b = [source_frame("b", RealSenseHardware).metadata];
        let raw = pairwise_sync_report(&a, &b).unwrap();
        assert_eq!(raw.timestamp_basis, "source_ns");
        assert_eq!(raw.median_signed_offset_ns, Some(0));
        b[0].timestamps.source_domain = HostMonotonic;
        assert!(pairwise_sync_report(&a, &b).is_err());
        a[0].timestamps.normalized_unix_ns = Some(90_000);
        b[0].timestamps.normalized_unix_ns = Some(90_007);
        let report = pairwise_sync_report(&a, &b).unwrap();
        assert_eq!(report.median_signed_offset_ns, Some(7));
    }

    #[test]
    fn assembles_only_frames_within_tolerance() {
        let mut synchronizer =
            FrameSynchronizer::new(["camera1".to_string(), "camera2".to_string()], 10, 4).unwrap();
        assert!(
            synchronizer
                .push(frame("camera1", 1_000))
                .unwrap()
                .is_empty()
        );
        let sets = synchronizer.push(frame("camera2", 1_007)).unwrap();
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].sequence, 0);
        assert_eq!(sets[0].maximum_skew_ns, 7);
        assert_eq!(sets[0].frames.len(), 2);

        assert!(
            synchronizer
                .push(frame("camera2", 2_000))
                .unwrap()
                .is_empty()
        );
        let sets = synchronizer.push(frame("camera1", 2_020)).unwrap();
        assert!(sets.is_empty());
        assert!(synchronizer.dropped_unmatched() > 0);
    }

    #[test]
    fn skipped_depth_does_not_date_the_aligned_pair() {
        let mut sync = FrameSynchronizer::new(["color".into(), "depth".into()], 40, 4).unwrap();
        let mut depth = frame("depth", 100);
        depth
            .metadata
            .attributes
            .insert("aligned_to".into(), "color".into());
        sync.push(depth.clone()).unwrap();
        depth.metadata.timestamps.host_unix_ns = 133;
        depth.metadata.sequence += 1;
        let mut color = frame("color", 134);
        color.metadata.sequence = depth.metadata.sequence;
        sync.push(depth).unwrap();

        let sets = sync.push(color).unwrap();
        assert_eq!(sets.len(), 1);
        assert_eq!((sets[0].timestamp_ns, sets[0].maximum_skew_ns), (133, 1));
        assert_eq!(sync.dropped_unmatched(), 1);
    }

    #[test]
    fn regressed_timestamp_cannot_put_a_set_over_the_pairwise_tolerance() {
        let mut sync = FrameSynchronizer::new(["a".into(), "b".into(), "c".into()], 10, 4).unwrap();
        sync.push(frame("a", 100)).unwrap();
        sync.push(frame("b", 108)).unwrap();
        sync.push(frame("b", 94)).unwrap();
        let sets = sync.push(frame("c", 109)).unwrap();
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].frames["b"].metadata.timestamps.host_unix_ns, 108);
        assert_eq!((sets[0].timestamp_ns, sets[0].maximum_skew_ns), (100, 9));
        assert_eq!(sync.dropped_unmatched(), 1);
    }

    #[test]
    fn aligned_depth_waits_for_the_same_color_sequence_and_epoch() {
        let mut sync =
            FrameSynchronizer::new(["color".to_string(), "depth".to_string()], 100, 8).unwrap();
        let color = frame("color", 1_000);
        let mut depth = frame("depth", 1_000);
        depth
            .metadata
            .attributes
            .insert("aligned_to".into(), "color".into());
        depth.metadata.sequence = color.metadata.sequence + 1;
        assert!(sync.push(color.clone()).unwrap().is_empty());
        assert!(sync.push(depth).unwrap().is_empty());
        let mut matching = frame("color", 1_001);
        matching.metadata.sequence = color.metadata.sequence + 1;
        let sets = sync.push(matching).unwrap();
        assert_eq!(sets.len(), 1);
        assert_eq!(
            sets[0].frames["color"].metadata.sequence,
            sets[0].frames["depth"].metadata.sequence
        );
    }
}
