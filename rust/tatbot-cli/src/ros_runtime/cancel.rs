//! A terminated SSH connection does not cancel a remote goal. Ask the
//! session to cancel and await its reply before releasing the rig turn.
use super::{CLIENT, Result, Runner, Target};
use crate::EXIT_TOOL_FAILED;
use std::{
    io::{self, BufRead, IsTerminal},
    process::{Child, Command},
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
static ACTIVE: Mutex<()> = Mutex::new(());

extern "C" fn interrupted(_: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

struct Signals {
    _guard: MutexGuard<'static, ()>,
    previous: Vec<(libc::c_int, libc::sigaction)>,
}
impl Signals {
    fn install() -> io::Result<Self> {
        let mut signals = Self {
            _guard: ACTIVE
                .lock()
                .map_err(|_| io::Error::other("signal handler unavailable"))?,
            previous: Vec::new(),
        };
        INTERRUPTED.store(false, Ordering::SeqCst);
        for signal in [libc::SIGINT, libc::SIGTERM] {
            // SAFETY: both structures are fully initialized before use. The
            // handler only stores to a static lock-free atomic and never unwinds.
            unsafe {
                let mut handler: libc::sigaction = std::mem::zeroed();
                handler.sa_sigaction = interrupted as *const () as libc::sighandler_t;
                libc::sigemptyset(&mut handler.sa_mask);
                handler.sa_flags = libc::SA_RESTART;
                let mut old = std::mem::zeroed();
                if libc::sigaction(signal, &handler, &mut old) != 0 {
                    return Err(io::Error::last_os_error());
                }
                signals.previous.push((signal, old));
            }
        }
        Ok(signals)
    }
}
impl Drop for Signals {
    fn drop(&mut self) {
        for (signal, old) in &self.previous {
            // SAFETY: old is the disposition saved for this signal on entry.
            unsafe {
                libc::sigaction(*signal, old, std::ptr::null_mut());
            }
        }
    }
}

fn failure(e: io::Error) -> super::Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

fn cancel(r: &mut Runner, t: &Target) -> i32 {
    let command = t.shell(&t.in_env(&format!("{CLIENT} cancel")), false);
    r.announce("cancel", &command);
    match Command::new("timeout")
        .args(["--kill-after=2", "60"])
        .args(command)
        .envs(r.env)
        .output()
    {
        Ok(p) => {
            let body = String::from_utf8_lossy(&p.stdout).into_owned()
                + &String::from_utf8_lossy(&p.stderr);
            if body.trim().is_empty() {
                r.say(&format!("cancel exit {}", p.status.code().unwrap_or(1)))
            } else {
                r.say(body.trim())
            }
            if p.status.success() { 130 } else { 1 }
        }
        Err(e) => {
            r.say(&format!("cancel failed: {e}"));
            1
        }
    }
}

fn follow(
    r: &mut Runner,
    t: &Target,
    child: &mut Child,
    lines: &mpsc::Receiver<String>,
) -> Result<i32> {
    let mut cancelled = None;
    loop {
        // Check the signal before reaping: a process group interrupt can
        // terminate SSH immediately, leaving the remote action running.
        if cancelled.is_none() && INTERRUPTED.load(Ordering::SeqCst) {
            cancelled = Some((cancel(r, t), Instant::now()))
        }
        if let Some(status) = child.try_wait().map_err(failure)? {
            if cancelled.is_none() && INTERRUPTED.load(Ordering::SeqCst) {
                return Ok(cancel(r, t));
            }
            return Ok(cancelled
                .map(|(code, _)| code)
                .unwrap_or(status.code().unwrap_or(1)));
        }
        if let Some((code, start)) = cancelled
            && start.elapsed() >= Duration::from_secs(45)
        {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(code);
        }
        let delay = Duration::from_millis(40);
        match lines.recv_timeout(delay) {
            Ok(line) => r.say(&line),
            Err(mpsc::RecvTimeoutError::Disconnected) => thread::sleep(delay),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

pub(super) fn run(r: &mut Runner, t: &Target, command: &str) -> Result<i32> {
    let tty = io::stdin().is_terminal();
    let argv = t.shell(&t.in_env(command), tty);
    r.announce(&t.node, &argv);
    if r.ctx.dry_run {
        return Ok(0);
    }
    t.reachable(r)?;
    let _signals = Signals::install().map_err(failure)?;
    let mut cmd = r.command(&argv);
    let pipe = if r.log.is_some() && !tty {
        let (reader, writer) = io::pipe().map_err(failure)?;
        cmd.stdout(writer.try_clone().map_err(failure)?)
            .stderr(writer);
        Some(reader)
    } else {
        None
    };
    let mut child = cmd.spawn().map_err(failure)?;
    drop(cmd);
    let (send, recv) = mpsc::channel();
    if let Some(reader) = pipe {
        thread::spawn(move || {
            let mut buf = io::BufReader::new(reader);
            let mut line = Vec::new();
            while buf.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                if send
                    .send(
                        String::from_utf8_lossy(&line)
                            .trim_end_matches(['\r', '\n'])
                            .to_owned(),
                    )
                    .is_err()
                {
                    break;
                }
                line.clear()
            }
        });
    } else {
        drop(send)
    }
    let code = follow(r, t, &mut child, &recv);
    // Consume partial final lines even when the client exited before polling.
    while let Ok(line) = recv.recv_timeout(Duration::from_secs(1)) {
        r.say(&line)
    }
    code
}
