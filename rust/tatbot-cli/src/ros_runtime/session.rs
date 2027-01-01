//! The caller follows an independent session. Killing a follower must never
//! tear down the client's process group in the middle of a goal.
use super::{Result, Runner, Target, progress, transport::tail};
use crate::{EXIT_BUSY, EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, EXIT_USAGE, gates, logs};
use serde_json::Value;
use std::{
    env, fs,
    io::{self, Read, Seek, SeekFrom},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const CHILD: &str = "TATBOT_ROS_DETACHED_CHILD";
const BUSY: &str = "pgrep -af 'install/tatbot_calib/lib/tatbot_calib/|tatbot_session[ /.]client (draw|touch|inspect|views)|tatbot_calib[.]camera (inspect|views)' | grep -v pgrep | head -1";

pub(super) fn child(verb: &str) -> bool {
    // SAFETY: getsid(0) only queries the calling process.
    env::var(CHILD).as_deref() == Ok(verb)
        && unsafe { libc::getsid(0) } == std::process::id() as libc::pid_t
}

pub(super) fn busy(r: &Runner, t: &Target, stuck: &str) -> Result<()> {
    let p = r.capture(&t.shell(BUSY, false), None)?;
    if p.status.code() == Some(255) {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("no answer from {}: {}", t.node, tail(&p.stderr)),
        ));
    }
    let line = String::from_utf8_lossy(&p.stdout);
    let line = line.trim();
    if line.is_empty() {
        return Ok(());
    }
    let what = line
        .split_once(char::is_whitespace)
        .map(|(_, cmd)| cmd.trim())
        .unwrap_or(line);
    Err((
        EXIT_BUSY,
        format!(
            "{} is already running a calibration step or an arm run ({what:.120}): wait for it, or `tatbot ros setup --progress` where it was started{stuck}",
            t.node
        ),
    ))
}

fn error(e: io::Error) -> super::Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

// Cargo puts test harnesses in deps/, next to the directory containing
// the actual CLI. Never launch a test harness to perform a CLI operation.
fn executable(path: PathBuf) -> PathBuf {
    if let Some(dir) = path.parent()
        && dir.ends_with("deps")
        && let Some(profile) = dir.parent()
        && path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit_once('-'))
            .is_some_and(|(_, hash)| {
                hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
            })
    {
        return profile.join("tatbot-cli");
    }
    path
}

pub(super) fn cli(r: &Runner, args: &[String]) -> Result<Command> {
    let mut cmd = Command::new(executable(env::current_exe().map_err(error)?));
    cmd.args(args)
        .envs(r.env)
        .env("TATBOT_REPO", &r.ctx.repo)
        .env_remove(CHILD);
    Ok(cmd)
}

pub(super) fn start(r: &mut Runner, t: &Target, verb: &str, ns: &Value) -> Result<i32> {
    start_with(r, t, verb, ns, None, |_| Ok(()))
}

pub(super) fn start_with<F>(
    r: &mut Runner,
    t: &Target,
    verb: &str,
    ns: &Value,
    minutes: Option<u32>,
    preflight: F,
) -> Result<i32>
where
    F: FnOnce(&mut Runner) -> Result<()>,
{
    if verb == "draw"
        && ns["program"]
            .as_str()
            .is_none_or(|p| p.is_empty() || !gates::expand_tilde(p).is_file())
    {
        let arg = ns["program"]
            .as_str()
            .map(|s| format!("'{s}'"))
            .unwrap_or_else(|| "None".into());
        return Err((
            EXIT_USAGE,
            format!("draw needs an existing program file, not {arg}"),
        ));
    }
    let root = logs::log_root(&r.ctx.repo).join("ros-cli");
    for v in ["setup", "draw"] {
        for (run, _) in progress::recent(&root, v, 3) {
            let row = progress::state(&run, v)?;
            if row["status"] == "running" {
                return Err((
                    EXIT_BUSY,
                    format!(
                        "a {v} is already running ({}): tatbot ros {v} --progress",
                        row["run"].as_str().unwrap()
                    ),
                ));
            }
        }
    }
    busy(r, t, "")?;
    preflight(r)?;
    let mut cmd = cli(r, &r.ctx.argv)?;
    cmd.env(CHILD, verb)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: setsid is async-signal-safe and this runs after fork, before exec.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
    let mut process = cmd.spawn().map_err(error)?;
    let path = wait_for_record(&root, verb, &mut process)?;
    if ns["detach"] == true {
        detach(r, &path, verb, minutes, &mut process)
    } else {
        follow(r, &path, verb, &mut process)
    }
}

fn wait_for_record(root: &Path, verb: &str, child: &mut Child) -> Result<PathBuf> {
    let started = Instant::now();
    loop {
        let status = child.try_wait().map_err(error)?;
        if let Some((dir, _)) = progress::recent(root, verb, 3)
            .into_iter()
            .find(|(_, pid)| *pid == Some(child.id() as u64))
        {
            return Ok(dir);
        }
        if let Some(exit) = status {
            return Err((
                exit.code().filter(|c| *c != 0).unwrap_or(1),
                format!("the {verb} exited before starting a run log"),
            ));
        }
        if started.elapsed() >= Duration::from_secs(10) {
            return Err((
                EXIT_TOOL_FAILED,
                format!("the {verb} did not start a run log in 10 s"),
            ));
        }
        thread::sleep(Duration::from_millis(250));
    }
}

fn follow(r: &mut Runner, path: &Path, verb: &str, child: &mut Child) -> Result<i32> {
    let mut seen = 0;
    loop {
        let _ = child.try_wait();
        let row = progress::state(path, verb)?;
        if let Ok(mut file) = fs::File::open(path.join("console.log"))
            && file.seek(SeekFrom::Start(seen)).is_ok()
        {
            let mut buf = Vec::new();
            if let Ok(size) = file.read_to_end(&mut buf) {
                let _ = r.out.write_all(&buf);
                let _ = r.out.flush();
                seen += size as u64;
            }
        }
        if row["status"] != "running" {
            return Ok(row["exit_code"].as_i64().unwrap_or(1) as i32);
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn detach(
    r: &mut Runner,
    path: &Path,
    verb: &str,
    minutes: Option<u32>,
    child: &mut Child,
) -> Result<i32> {
    let started = Instant::now();
    let limit = Duration::from_secs(if verb == "draw" { 60 } else { 45 });
    let what = progress::name(verb);
    let id = path.file_name().unwrap().to_string_lossy();
    loop {
        let _ = child.try_wait();
        let row = progress::state(path, verb)?;
        if row["status"] != "running" {
            let mut code = row["exit_code"].as_i64().unwrap_or(1) as i32;
            if code == 0 && row["status"] != "ok" {
                code = 1
            }
            if code != 0 {
                r.say(&format!("the {what} did NOT start: it ended at once."))
            }
            progress::report(&row, false, r.out);
            return Ok(code);
        }
        let taken = verb == "draw" && row["ops"].is_number();
        let left = limit.saturating_sub(started.elapsed());
        if taken || left.is_zero() {
            let duration = minutes
                .map(|m| format!("; it takes about {m} min"))
                .unwrap_or_default();
            let status = if taken {
                format!("the ros node took it, {}", progress::step(&row))
            } else {
                format!("now: {}", progress::step(&row))
            };
            r.say(&format!(
                "{what} started in the background: run {id}{duration}; {status}."
            ));
            if verb == "draw" && !taken {
                r.say("Waiting for the ros node to acknowledge the drawing.")
            }
            if let Some(s) = row["held"].as_str() {
                r.say(&format!("  HELD: {s:.200}"))
            }
            r.say(&format!("Follow it with `tatbot ros {verb} --progress`."));
            return Ok(0);
        }
        thread::sleep(left.min(Duration::from_secs(1)))
    }
}
