//! Linux GPIO character-device v2, tty and readiness operations. Linux
//! x86_64 and arm64 share the same gpio.h fixed-width layouts.
use libc::{self, POLLIN, pollfd};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read},
    os::{
        fd::{AsRawFd, FromRawFd, RawFd},
        unix::fs::OpenOptionsExt,
    },
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}
pub fn running() -> bool {
    !STOP.load(Ordering::Relaxed)
}
fn result(code: i32) -> io::Result<()> {
    if code < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
pub fn setup(lock: bool) -> io::Result<()> {
    // SAFETY: signal handler only changes an atomic flag. No memory or
    // other process state is accessed from the handler.
    unsafe {
        for signal in [libc::SIGINT, libc::SIGTERM] {
            if libc::signal(signal, stop as *const () as libc::sighandler_t) == libc::SIG_ERR {
                return Err(io::Error::last_os_error());
            }
        }
        if lock && libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) != 0 {
            eprintln!(
                "tatbot-relay: memory not locked: {}",
                io::Error::last_os_error()
            );
        }
    }
    Ok(())
}
pub fn ns() -> io::Result<u64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: t is valid for the entire call.
    result(unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) })?;
    Ok(t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
}
pub fn poll(fds: &[RawFd], wait: Duration) -> io::Result<Vec<bool>> {
    let mut list: Vec<_> = fds
        .iter()
        .map(|&fd| pollfd {
            fd,
            events: POLLIN,
            revents: 0,
        })
        .collect();
    // SAFETY: poll writes revents within this local list, including nfds=0.
    let rc = unsafe {
        libc::poll(
            list.as_mut_ptr(),
            list.len() as _,
            wait.as_millis().min(i32::MAX as u128) as i32,
        )
    };
    result(rc)?;
    Ok(list.iter().map(|e| e.revents != 0).collect())
}

pub fn open(path: &Path, serial: bool) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)?;
    let fd = file.as_raw_fd();
    // SAFETY: fd remains live, settings are initialized by tcgetattr.
    unsafe {
        if serial && libc::isatty(fd) == 1 {
            let mut tty = std::mem::zeroed();
            result(libc::tcgetattr(fd, &mut tty))?;
            libc::cfmakeraw(&mut tty);
            result(libc::tcsetattr(fd, libc::TCSAFLUSH, &tty))?;
        }
    }
    Ok(file)
}

pub enum Mode {
    Button,
    Probe,
    Output,
}
pub struct Line {
    file: File,
    output: bool,
}
impl AsRawFd for Line {
    fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}
#[repr(align(8))]
struct Aligned<const N: usize>([u8; N]);
fn gpio<const N: usize>(file: &File, nr: u32, buf: &mut Aligned<N>) -> io::Result<()> {
    let direction: u32 = if nr == 1 { 2 } else { 3 };
    let request = (direction << 30) | ((N as u32) << 16) | (0xb4 << 8) | nr;
    // SAFETY: kernel checks the request size. Each buffer is zeroed
    // and aligned for the u64 members of the corresponding gpio.h struct.
    result(unsafe { libc::ioctl(file.as_raw_fd(), request as _, buf.0.as_mut_ptr()) })
}
impl Line {
    pub fn request(name: &str, mode: Mode) -> io::Result<Self> {
        let mut paths = fs::read_dir("/dev")?
            .filter_map(Result::ok)
            .filter(|e| e.file_name().as_encoded_bytes().starts_with(b"gpiochip"))
            .map(|e| e.path())
            .collect::<Vec<_>>();
        paths.sort();
        for path in paths {
            let chip = OpenOptions::new().read(true).write(true).open(path)?;
            let mut info = Aligned([0; 68]);
            gpio(&chip, 1, &mut info)?;
            for offset in 0..u32::from_ne_bytes(info.0[64..68].try_into().unwrap()) {
                let mut line = Aligned([0; 256]);
                line.0[64..68].copy_from_slice(&offset.to_ne_bytes());
                gpio(&chip, 5, &mut line)?;
                if line.0[..32].split(|&c| c == 0).next() != Some(name.as_bytes()) {
                    continue;
                }
                let flags: u64 = match mode {
                    Mode::Button => (1 << 2) | (1 << 8), // input with pull-up
                    Mode::Probe => (1 << 2) | (1 << 8) | (1 << 4) | (1 << 5), // both edges
                    Mode::Output => 1 << 3,
                };
                let mut req = Aligned([0; 592]);
                req.0[..4].copy_from_slice(&offset.to_ne_bytes());
                req.0[256..268].copy_from_slice(b"tatbot-relay");
                req.0[288..296].copy_from_slice(&flags.to_ne_bytes());
                req.0[560..564].copy_from_slice(&1u32.to_ne_bytes());
                gpio(&chip, 7, &mut req)?;
                let fd = i32::from_ne_bytes(req.0[588..592].try_into().unwrap());
                if fd < 0 {
                    return Err(io::Error::other("GPIO request returned no line"));
                }
                // SAFETY: GPIO_V2_GET_LINE_IOCTL transferred a new descriptor to us.
                let file = unsafe { File::from_raw_fd(fd) };
                let line = Self {
                    file,
                    output: matches!(mode, Mode::Output),
                };
                if line.output {
                    line.write(false)?;
                }
                return Ok(line);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no GPIO line named {name}"),
        ))
    }

    fn values(&self, write: Option<bool>) -> io::Result<bool> {
        let mut data = Aligned([0; 16]);
        data.0[..8].copy_from_slice(&u64::from(write.unwrap_or(false)).to_ne_bytes());
        data.0[8..].copy_from_slice(&1u64.to_ne_bytes());
        gpio(&self.file, if write.is_some() { 15 } else { 14 }, &mut data)?;
        Ok(data.0[0] & 1 != 0)
    }
    pub fn high(&self) -> io::Result<bool> {
        self.values(None)
    }
    pub fn write(&self, on: bool) -> io::Result<()> {
        self.values(Some(on)).map(|_| ())
    }
    pub fn edges(&mut self) -> io::Result<Vec<(u64, bool)>> {
        let mut buf = [0; 48 * 16];
        let n = self.file.read(&mut buf)?;
        if n == 0 || n % 48 != 0 {
            return Err(io::Error::other("incomplete probe event"));
        }
        buf[..n]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|event| {
                let high = match u32::from_ne_bytes(event[8..12].try_into().unwrap()) {
                    1 => true,
                    2 => false,
                    _ => return Err(io::Error::other("unknown probe event")),
                };
                Ok((u64::from_ne_bytes(event[..8].try_into().unwrap()), high))
            })
            .collect()
    }
}
impl Drop for Line {
    fn drop(&mut self) {
        if self.output {
            let _ = self.write(false);
        }
    }
}
