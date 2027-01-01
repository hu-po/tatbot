//! The needle machine's supply, driven through the installed program against a DP100 on a pty: it never
//! writes a voltage over the machine's limit, and never reports off while the output still reads on.
use std::{
    fs::File,
    io::{Read, Write},
    os::fd::{AsRawFd, FromRawFd},
    process::{Command, Output},
    sync::{Arc, Mutex},
    thread,
};

#[derive(Default)]
struct Dp100 {
    on: bool,
    stuck: bool,
    mv: u16,
    writes: Vec<Vec<u8>>,
}

fn crc(bytes: &[u8]) -> [u8; 2] {
    let mut x = 0xffffu16;
    for &b in bytes {
        x ^= u16::from(b);
        for _ in 0..8 {
            x = (x >> 1) ^ if x & 1 != 0 { 0xa001 } else { 0 };
        }
    }
    x.to_le_bytes()
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl Dp100 {
    fn answer(&mut self, op: u8, data: &[u8]) -> Vec<u8> {
        match (op, data.len()) {
            (0x10, _) => {
                let mut info = [0; 40];
                info[..9].copy_from_slice(b"ATK-DP100");
                info[22] = 0xaa;
                info.to_vec()
            }
            (0x30, _) => {
                let volts = if self.on { self.mv } else { 0 };
                let mut reading = words(&[20168, volts, 0, 19550, 284, 282, 5083]);
                reading.extend([if self.on { 1 } else { 2 }, 0]);
                reading
            }
            (0x35, 1) => [vec![0, 1], words(&[5000, 500, 30500, 5050])].concat(),
            (0x35, _) => {
                self.writes.push(data.to_vec());
                if !self.stuck {
                    self.on = data[1] == 1;
                    self.mv = u16::from_le_bytes([data[2], data[3]]);
                }
                vec![1]
            }
            _ => panic!("request {op:#x}"),
        }
    }
}

/// Run `tatbot-relay supply <args>` to its end against `dp`.
fn supply(dp: &Arc<Mutex<Dp100>>, args: &[&str]) -> Output {
    let (mut master, mut slave) = (-1, -1);
    // SAFETY: openpty initializes both descriptors, and cfmakeraw only edits the termios tcgetattr filled.
    let (mut device, port) = unsafe {
        let null = std::ptr::null_mut();
        assert_eq!(
            libc::openpty(
                &mut master,
                &mut slave,
                null,
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        let mut raw = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(slave, &mut raw), 0);
        libc::cfmakeraw(&mut raw);
        assert_eq!(libc::tcsetattr(slave, libc::TCSANOW, &raw), 0);
        (File::from_raw_fd(master), File::from_raw_fd(slave))
    };
    let path = std::fs::read_link(format!("/proc/self/fd/{}", port.as_raw_fd())).unwrap();
    let dp = dp.clone();
    let served = thread::spawn(move || {
        let mut report = [0; 65];
        // The read fails once the program and this test have both closed their end.
        while device.read_exact(&mut report).is_ok() {
            let (op, seq, end) = (report[2], report[3], 5 + report[4] as usize);
            assert_eq!(report[end..end + 2], crc(&report[1..end]));
            let data = dp.lock().unwrap().answer(op, &report[5..end]);
            let mut reply = [vec![0xfa, op, seq, data.len() as u8], data].concat();
            reply.extend(crc(&reply));
            reply.resize(64, 0xee);
            device.write_all(&reply).unwrap();
        }
    });
    let out = Command::new(env!("CARGO_BIN_EXE_tatbot-relay"))
        .args(["supply", "--device"])
        .arg(path)
        .args(args)
        .output()
        .unwrap();
    drop(port);
    served.join().unwrap();
    out
}

#[test]
fn a_voltage_over_the_machines_limit_is_refused_before_any_write() {
    let dp = Arc::new(Mutex::new(Dp100::default()));
    for volts in ["12.1", "nan"] {
        let out = supply(&dp, &["on", "--volts", volts]);
        assert!(!out.status.success(), "{volts}: {out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("outside this machine's 0 to 12 V"),
            "{out:?}"
        );
    }
    let dp = dp.lock().unwrap();
    assert!(dp.writes.is_empty() && !dp.on);
}

#[test]
fn off_is_reported_only_when_the_output_reads_off() {
    let dp = Arc::new(Mutex::new(Dp100::default()));
    let on = supply(&dp, &["on", "--volts", "6.5"]);
    assert!(on.status.success() && dp.lock().unwrap().on, "{on:?}");
    dp.lock().unwrap().stuck = true;
    let refused = supply(&dp, &["off"]);
    assert!(!refused.status.success(), "{refused:?}");
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("acknowledged twice but reads cv"),
        "{refused:?}"
    );
    dp.lock().unwrap().stuck = false;
    let off = supply(&dp, &["off"]);
    assert!(off.status.success() && !dp.lock().unwrap().on, "{off:?}");
}
