use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestampDomain {
    Unknown,
    CameraNtp,
    Rtp,
    RealSenseGlobal,
    RealSenseHardware,
    HostMonotonic,
    HostUnix,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockSample {
    pub monotonic_ns: u128,
    pub unix_ns: i128,
}

#[derive(Debug, Clone)]
pub struct MonotonicClock {
    started: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

impl MonotonicClock {
    pub fn now(&self) -> ClockSample {
        let monotonic_ns = self.started.elapsed().as_nanos();
        let unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        ClockSample {
            monotonic_ns,
            unix_ns: unix_ns.as_nanos() as i128,
        }
    }
}

// A capture stamp is the camera's clock mapped onto this host's, so a fresh frame can read a
// fraction of a millisecond ahead of the clock here. That is the mapping's jitter, not a stale frame.
const CLOCK_AHEAD_MS: f64 = 5.0;

/// Whether a capture `age_ms` old is fresh enough to use.
pub fn capture_is_current(age_ms: f64, max_age_ms: f64) -> bool {
    (-CLOCK_AHEAD_MS..=max_age_ms).contains(&age_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_clock_increases() {
        let clock = MonotonicClock::default();
        let first = clock.now();
        std::thread::sleep(Duration::from_millis(1));
        let second = clock.now();
        assert!(second.monotonic_ns > first.monotonic_ns);
        assert!(second.unix_ns >= first.unix_ns);
    }

    #[test]
    fn a_capture_stamped_just_ahead_of_this_clock_is_current() {
        assert!(capture_is_current(-0.64, 250.0));
        assert!(capture_is_current(250.0, 250.0));
        assert!(!capture_is_current(-5.1, 250.0));
        assert!(!capture_is_current(250.1, 250.0));
        assert!(!capture_is_current(f64::NAN, 250.0));
    }
}
