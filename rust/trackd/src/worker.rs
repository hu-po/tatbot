//! Bounded persistent estimator: a Python child on pipes, one request
//! outstanding, killed with its whole process group when dropped. No device
//! access or Rerun handle in Python; the child reads what its caller wrote.
//! Each reply is one JSON line of at most 16 MiB including its final newline.
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read, Write},
    os::unix::process::CommandExt,
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

const REPLY_LIMIT_BYTES: usize = 16 * 1024 * 1024;

/// Whether an estimator reply field holds a `rows` by `width` array of finite numbers.
pub fn finite_rows(value: &serde_json::Value, rows: usize, width: usize) -> bool {
    value.as_array().is_some_and(|items| {
        items.len() == rows
            && items.iter().all(|row| {
                row.as_array().is_some_and(|cells| {
                    cells.len() == width
                        && cells
                            .iter()
                            .all(|cell| cell.as_f64().is_some_and(f64::is_finite))
                })
            })
    })
}

fn read_reply(output: &mut impl BufRead) -> Result<serde_json::Value> {
    let mut bytes = Vec::new();
    output
        .take(REPLY_LIMIT_BYTES as u64 + 1)
        .read_until(b'\n', &mut bytes)?;
    ensure!(
        bytes.len() <= REPLY_LIMIT_BYTES && bytes.last() == Some(&b'\n'),
        "estimator ended or exceeded response limit"
    );
    Ok(serde_json::from_slice(&bytes)?)
}

pub struct Worker {
    child: Child,
    stdin: ChildStdin,
    replies: Receiver<Result<serde_json::Value, String>>,
    reader: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Spawn `python script args...` and wait 20 s for its `{"ready": true}` line.
    pub fn start(python: &Path, script: &Path, args: &[&Path]) -> Result<Self> {
        Self::start_within(python, script, args, Duration::from_secs(20))
    }

    /// As `start`, for an estimator that loads a model before it is ready.
    pub fn start_within(
        python: &Path,
        script: &Path,
        args: &[&Path],
        ready: Duration,
    ) -> Result<Self> {
        let mut child = Command::new(python)
            .arg(script)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .process_group(0)
            .spawn()
            .with_context(|| format!("starting estimator {}", script.display()))?;
        let stdin = child.stdin.take().context("estimator stdin")?;
        let output = child.stdout.take().context("estimator stdout")?;
        let (sender, replies) = mpsc::sync_channel(1);
        let reader = std::thread::spawn(move || {
            let mut output = BufReader::new(output);
            loop {
                let message = read_reply(&mut output).map_err(|error| format!("{error:#}"));
                let failed = message.is_err();
                if sender.try_send(message).is_err() || failed {
                    break;
                }
            }
        });
        let worker = Self {
            child,
            stdin,
            replies,
            reader: Some(reader),
        };
        ensure!(
            worker.receive(ready)?["ready"] == true,
            "estimator not ready"
        );
        Ok(worker)
    }

    fn receive(&self, limit: Duration) -> Result<serde_json::Value> {
        match self.replies.recv_timeout(limit) {
            Ok(value) => value.map_err(anyhow::Error::msg),
            Err(mpsc::RecvTimeoutError::Timeout) => anyhow::bail!("estimator deadline exceeded"),
            Err(error) => Err(error.into()),
        }
    }

    /// One request, one reply, within `limit`.
    pub fn request_within(
        &mut self,
        request: &serde_json::Value,
        limit: Duration,
    ) -> Result<serde_json::Value> {
        let bytes = serde_json::to_vec(request)?;
        // Only one outstanding request. Even a worker that stopped reading
        // cannot fill the pipe with this small path-only message.
        ensure!(bytes.len() < 4000, "estimator request too large");
        self.stdin.write_all(&bytes)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        self.receive(limit)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // The estimator starts in its own process group. Drop sends SIGKILL to that group,
        // including descendants that remain in it. The observer is in a separate group.
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let deadline = Instant::now() + Duration::from_millis(500);
            while !reader.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if reader.is_finished() {
                let _ = reader.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn deadline_exceeded_kills_unresponsive_estimator_without_waiting_for_reply() {
        let root = tempfile::tempdir().unwrap();
        let python = root.path().join("python");
        std::fs::write(
            &python,
            "#!/bin/sh\nprintf '{\"ready\":true}\\n'\nIFS= read -r line\nsleep 30\n",
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut worker = Worker::start(
            &python,
            Path::new("observer.py"),
            &[Path::new("binding"), root.path()],
        )
        .unwrap();
        let pid = worker.child.id();
        let started = Instant::now();
        let limit = Duration::from_millis(150);
        let error = worker
            .request_within(&serde_json::json!({"captures": {}}), limit)
            .unwrap_err();
        assert_eq!(error.to_string(), "estimator deadline exceeded");
        assert!(started.elapsed() >= limit);
        drop(worker);
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
    }
}
