//! Alientek DP100 USB HID transport. Reports have a CRC over the declared
//! body, followed by padding. hidraw needs an extra zero report ID on write.
use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::fd::AsRawFd,
    path::Path,
};

const ID: &str = "HID_ID=0003:00002E3C:0000AF01";

// Signals set the sweep stop flag. Finish the in-flight HID transaction
// before restoring the original output and current settings.
fn retry_io<T>(mut operation: impl FnMut() -> io::Result<T>) -> Result<T> {
    loop {
        match operation() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => return result.map_err(absent),
        }
    }
}

fn crc(bytes: &[u8]) -> u16 {
    let mut x = 0xffff;
    for &b in bytes {
        x ^= u16::from(b);
        for _ in 0..8 {
            x = (x >> 1) ^ if x & 1 != 0 { 0xa001 } else { 0 };
        }
    }
    x
}
fn frame(op: u8, seq: u8, data: &[u8]) -> [u8; 65] {
    let mut out = [0; 65];
    out[1..5].copy_from_slice(&[0xfb, op, seq, data.len() as u8]);
    let end = 5 + data.len();
    out[5..end].copy_from_slice(data);
    let checksum = crc(&out[1..end]);
    out[end..end + 2].copy_from_slice(&checksum.to_le_bytes());
    out
}
fn parse(reply: &[u8], op: u8, seq: u8) -> Option<&[u8]> {
    if reply.get(..3)? != [0xfa, op, seq] {
        return None;
    }
    let end = 4 + *reply.get(3)? as usize;
    if end > 62 || reply.get(end..end + 2)? != crc(&reply[..end]).to_le_bytes() {
        return None;
    }
    Some(&reply[4..end])
}
fn discover(root: &Path) -> Option<PathBuf> {
    let mut devices: Vec<_> = fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    devices.sort();
    devices.into_iter().find_map(|p| {
        let name = p.file_name()?.to_str()?;
        let event = fs::read_to_string(p.join("device/uevent")).ok()?;
        (name.starts_with("hidraw") && event.split_whitespace().any(|s| s.eq_ignore_ascii_case(ID)))
            .then(|| Path::new("/dev").join(name))
    })
}

pub(super) struct Supply {
    file: File,
    seq: u8,
    guard: Instant,
    pub(super) max_volts: f64,
}
impl Supply {
    pub(super) fn open(path: Option<PathBuf>, max_volts: f64) -> Result<Self> {
        let path = path
            .or_else(|| discover(Path::new("/sys/class/hidraw")))
            .ok_or_else(|| {
                absent("no DP100 on USB: use its front USB-A port in USB device mode (USBD)")
            })?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| absent(format!("{}: {e}", path.display())))?;
        let mut supply = Self {
            file,
            seq: 0,
            guard: Instant::now(),
            max_volts,
        };
        let info = supply.info()?;
        if info["app_running"] != true {
            return Err(failed("supply is in its firmware loader, power-cycle it"));
        }
        Ok(supply)
    }
    fn read(&mut self, wait: D, buf: &mut [u8; 64]) -> Result<usize> {
        let started = Instant::now();
        if !retry_io(|| {
            linux::poll(
                &[self.file.as_raw_fd()],
                wait.saturating_sub(started.elapsed()),
            )
        })?[0]
        {
            return Ok(0);
        }
        let n = retry_io(|| self.file.read(buf))?;
        if n == 0 {
            return Err(absent("supply left USB"));
        }
        Ok(n)
    }
    pub(super) fn request(&mut self, op: u8, data: &[u8], size: usize) -> Result<Vec<u8>> {
        if op != 0x30 {
            sleep(self.guard.saturating_duration_since(Instant::now()))
        }
        let mut buf = [0; 64];
        let deadline = Instant::now() + D::from_millis(250);
        while self.read(D::ZERO, &mut buf)? != 0 {
            if Instant::now() >= deadline {
                return Err(failed("supply input did not drain"));
            }
        }
        self.seq = self.seq % 255 + 1;
        let request = frame(op, self.seq, data);
        if retry_io(|| self.file.write(&request))? != request.len() {
            return Err(absent("short HID report write"));
        }
        let deadline = Instant::now() + D::from_millis(250);
        while let Some(left) = deadline.checked_duration_since(Instant::now()) {
            let n = self.read(left, &mut buf)?;
            if let Some(payload) = parse(&buf[..n], op, self.seq) {
                if op == 0x35 && data.len() == 10 {
                    self.guard = Instant::now() + D::from_millis(100)
                }
                if payload.len() < size {
                    return Err(failed(format!(
                        "request 0x{op:02x} was refused (a {}-byte reply, {size} expected)",
                        payload.len()
                    )));
                }
                return Ok(payload.to_vec());
            }
        }
        Err(failed(format!("no reply to request 0x{op:02x} in 0.25 s")))
    }
}
