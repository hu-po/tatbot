use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub sensor_name: String,
    pub frames_received: u64,
    pub frames_dropped: u64,
    pub reconnects: u64,
    pub timestamp_regressions: u64,
    pub last_sequence: Option<u64>,
    pub last_host_monotonic_ns: Option<u128>,
    pub recent_errors: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SensorHealth {
    snapshot: HealthSnapshot,
    /// Received and dropped when `losing` last looked.
    looked: (u64, u64),
}

impl SensorHealth {
    pub fn new(sensor_name: impl Into<String>) -> Self {
        Self {
            snapshot: HealthSnapshot {
                sensor_name: sensor_name.into(),
                frames_received: 0,
                frames_dropped: 0,
                reconnects: 0,
                timestamp_regressions: 0,
                last_sequence: None,
                last_host_monotonic_ns: None,
                recent_errors: Vec::new(),
            },
            looked: (0, 0),
        }
    }

    pub fn frame_received(&mut self, sequence: u64, host_monotonic_ns: u128) {
        self.snapshot.frames_received += 1;
        if let Some(previous) = self.snapshot.last_sequence {
            if sequence > previous.saturating_add(1) {
                self.snapshot.frames_dropped += sequence - previous - 1;
            }
        }
        if let Some(previous) = self.snapshot.last_host_monotonic_ns {
            if host_monotonic_ns < previous {
                self.snapshot.timestamp_regressions += 1;
            }
        }
        self.snapshot.last_sequence = Some(sequence);
        self.snapshot.last_host_monotonic_ns = Some(host_monotonic_ns);
    }

    /// Every 300 frames, when over one in fifty was lost since the last time:
    /// how many of how many.
    pub fn losing(&mut self) -> Option<(u64, u64)> {
        let now = (self.snapshot.frames_received, self.snapshot.frames_dropped);
        let (came, lost) = (now.0 - self.looked.0, now.1 - self.looked.1);
        if came < 300 {
            return None;
        }
        self.looked = now;
        (lost * 50 > came + lost).then_some((lost, came + lost))
    }

    pub fn snapshot(&self) -> HealthSnapshot {
        self.snapshot.clone()
    }
}
