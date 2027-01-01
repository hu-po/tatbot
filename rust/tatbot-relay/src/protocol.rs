//! Wire formats shared by the GPIO and serial inputs. Times are monotonic.
use std::time::Duration;

pub const MAX_FRAME: usize = 128;
const ESTOP_AGE: Duration = Duration::from_millis(150);

#[derive(Default)]
pub struct Framer {
    bytes: Vec<u8>,
    dropping: bool,
}

impl Framer {
    pub fn feed(&mut self, data: &[u8], mut emit: impl FnMut(&[u8])) {
        for &byte in data {
            if !self.dropping {
                self.bytes.push(byte);
                if self.bytes.len() > MAX_FRAME {
                    self.dropping = true;
                }
            }
            if byte == b'\n' {
                if !self.dropping {
                    emit(&self.bytes);
                }
                self.bytes.clear();
                self.dropping = false;
            }
        }
    }
}

fn parse(frame: &[u8], tag: &str) -> Option<(u64, bool)> {
    if frame.len() > MAX_FRAME {
        return None;
    }
    let mut fields = std::str::from_utf8(frame).ok()?.split_ascii_whitespace();
    if fields.next()? != tag {
        return None;
    }
    let seq = fields.next()?;
    if !seq.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value = match fields.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    Some((seq.parse().ok()?, value))
}

#[derive(Default)]
pub struct Probe {
    state: Option<bool>,
    edge_ns: u64,
}

impl Probe {
    pub fn serial(&mut self, line: &[u8], invert: bool, now: u64) -> Option<String> {
        let (seq, state) = parse(line, "PRB1")?;
        let touched = state ^ invert;
        if self
            .state
            .replace(touched)
            .is_some_and(|prev| prev != touched)
        {
            self.edge_ns = now;
        }
        Some(probe_frame(seq, touched, self.edge_ns, now))
    }
}

pub fn probe_frame(seq: u64, touched: bool, edge_ns: u64, now: u64) -> String {
    format!("PRB1 {seq} {} {edge_ns} {now}\n", u8::from(touched))
}

#[derive(Clone, Copy)]
struct Input {
    seq: u64,
    at: Duration,
    value: bool,
}

fn take(
    last: &mut Option<Input>,
    frame: &[u8],
    tag: &str,
    now: Duration,
    age: Duration,
) -> Option<Input> {
    let (seq, value) = parse(frame, tag)?;
    if last.is_some_and(|old| now.saturating_sub(old.at) <= age && old.seq >= seq) {
        return None;
    }
    let input = Input {
        seq,
        value,
        at: now,
    };
    *last = Some(input);
    *last
}

pub struct Machine {
    command: Option<Input>,
    release: Option<Input>,
    armed: bool,
    timeout: Duration,
}

impl Machine {
    pub fn new(timeout: Duration) -> Self {
        Self {
            command: None,
            release: None,
            armed: false,
            timeout,
        }
    }
    fn estop(&self, now: Duration) -> u8 {
        match self.release {
            Some(line) if now.saturating_sub(line.at) <= ESTOP_AGE => u8::from(line.value),
            _ => 2,
        }
    }
    pub fn heartbeat(&mut self, frame: &[u8], now: Duration) {
        // A fresh released frame arriving after a gap cannot re-arm the output.
        self.armed &= self.estop(now) == 1;
        take(&mut self.release, frame, "EST1", now, ESTOP_AGE);
        self.armed &= self.estop(now) == 1;
    }
    pub fn request(&mut self, frame: &[u8], now: Duration) -> bool {
        let Some(cmd) = take(&mut self.command, frame, "MCH1", now, self.timeout) else {
            return false;
        };
        self.armed = (self.armed || !cmd.value) && self.estop(now) == 1;
        true
    }
    pub fn powered(&mut self, now: Duration) -> bool {
        self.armed &= self.estop(now) == 1;
        self.armed
            && self
                .command
                .is_some_and(|cmd| cmd.value && now.saturating_sub(cmd.at) <= self.timeout)
    }
    pub fn reply(&self, on: bool, now: Duration) -> String {
        let cmd = self.command.expect("only accepted commands have replies");
        format!(
            "MCS1 {} {} {} {}\n",
            cmd.seq,
            u8::from(cmd.value),
            u8::from(on),
            self.estop(now)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Duration as D;
    const ZERO: D = D::ZERO;
    fn armed() -> Machine {
        let mut m = Machine::new(D::from_millis(200));
        m.heartbeat(b"EST1 0 1", ZERO);
        assert!(m.request(b"MCH1 0 1", ZERO));
        assert!(!m.powered(ZERO));
        assert!(m.request(b"MCH1 1 0", ZERO));
        assert!(m.request(b"MCH1 2 1", ZERO));
        assert!(m.powered(ZERO));
        m
    }
    #[test]
    fn independent_deadlines() {
        for fault in ["stop", "command", "silence"] {
            let mut gate = armed();
            for ms in 1..=250 {
                let now = D::from_millis(ms);
                if fault == "command" {
                    gate.heartbeat(format!("EST1 {ms} 1").as_bytes(), now);
                }
                if fault == "stop" {
                    gate.heartbeat(b"EST1 1 0", now);
                }
                let last = match fault {
                    "stop" => 0,
                    "command" => 200,
                    _ => 150,
                };
                assert_eq!(gate.powered(now), ms <= last);
            }
        }
    }
    #[test]
    fn no_restart_on_release_or_gap() {
        for time in [5, 151] {
            let mut gate = armed();
            let now = D::from_millis(time);
            if time == 5 {
                gate.heartbeat(b"EST1 1 0", now);
            }
            gate.heartbeat(b"EST1 2 1", now);
            assert!(!gate.powered(now));
            assert!(!gate.request(b"MCH1 1 0", now));
            assert!(gate.request(b"MCH1 3 1", now));
            assert!(!gate.powered(now));
            assert_eq!(gate.reply(false, now), "MCS1 3 1 0 1\n");
            gate.request(b"MCH1 4 0", now);
            gate.request(b"MCH1 5 1", now);
            assert!(gate.powered(now));
        }
    }
    #[test]
    fn invalid_and_replayed_frames_do_not_refresh() {
        let mut m = armed();
        for frame in ["EST1 0 1", "EST1 -1 1", "EST1 1 2", "MCH1 2 1", "EST1 4"] {
            m.heartbeat(frame.as_bytes(), D::from_millis(100));
        }
        assert!(!m.powered(D::from_millis(151)));
        m.heartbeat(b"EST1 0 1", D::from_millis(300));
        assert!(m.request(b"MCH1 0 0", D::from_millis(300)));
    }
}
