//! Palette-camera metering and streaming still session for `tatbot ros calib sweep`
//! and `tatbot ros calib height` (without `--camera`).
use super::{Runner, Target};
use crate::{nodes::shell_quote, ros_plans::general};
use regex::Regex;
use serde_json::Value;
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Stdio},
    thread,
    time::{Duration, Instant},
};

pub(super) const LENS_POSITION: &str = "12.5";
pub(super) const METER_TMP: &str = "/tmp/tatbot-sweep-meter.json";
pub(super) const STILL_MAX: (i64, f64) = (60_000, 8.0);
const STILL_START: Duration = Duration::from_secs(3);

pub(super) fn meter_command() -> String {
    format!(
        "timeout 60 rpicam-still -n --mode 4624:3472:10 --autofocus-mode manual --lens-position {LENS_POSITION} --metadata {METER_TMP} -o /dev/null >/dev/null 2>&1 && cat {METER_TMP}"
    )
}

fn still_session_script(shutter: i64, gain: f64) -> String {
    let gain_s = general(gain);
    format!(
        r#"
set -u
dir=$(mktemp -d /tmp/tatbot-stills.XXXXXX)
rpicam-still -n --zsl --signal -t 0 --mode 4624:3472:10 --autofocus-mode manual --lens-position {LENS_POSITION} \
  --shutter {shutter} --gain {gain_s} -o "$dir/s-%04d.jpg" > "$dir/log" 2>&1 &
cam=$!
trap 'kill -USR2 $cam 2>/dev/null; sleep 0.5; kill $cam 2>/dev/null; rm -rf "$dir"' EXIT
n=0
while read -r _; do
  f=$(printf '%s/s-%04d.jpg' "$dir" "$n"); n=$((n + 1))
  kill -0 $cam 2>/dev/null || {{ echo "0 the camera stopped: $(tail -1 "$dir/log")"; exit 1; }}
  kill -USR1 $cam
  end=$((SECONDS + 15))
  until [ -s "$f" ] && a=$(stat -c %s "$f") && sleep 0.05 && [ "$a" = "$(stat -c %s "$f")" ] \
      && [ "$(tail -c 2 "$f" | od -An -tx1 | tr -d ' ')" = ffd9 ]; do
    [ $SECONDS -ge $end ] && {{ echo "0 no still within 15 s: $(tail -1 "$dir/log")"; exit 1; }}
    sleep 0.02
  done
  stat -c %s "$f"
  cat "$f"
  rm -f "$f"
done
"#
    )
}

fn parse_meter_json(out: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(out) {
        Ok(v) => Ok(v),
        Err(err) if err.to_string().contains("number out of range") => {
            // Tolerate an overflowing advisory Lux field while still rejecting
            // overflowing ExposureTime or AnalogueGain.
            let re = Regex::new(r#"("Lux"\s*:\s*)-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"#)
                .expect("valid Lux regex");
            let sanitized = re.replace(out, "${1}null");
            serde_json::from_str::<Value>(&sanitized).map_err(|e| e.to_string())
        }
        Err(err) => Err(err.to_string()),
    }
}

fn meter_lux(value: Option<&Value>) -> String {
    let Some(v) = value else {
        return "?".into();
    };
    if v.is_boolean() {
        return "?".into();
    }
    match v.as_f64() {
        Some(n) if n.is_finite() => format!("{n:.0}"),
        _ => "?".into(),
    }
}

fn parse_exposure(meta: &Value) -> Result<(i64, f64), String> {
    let obj = meta
        .as_object()
        .ok_or_else(|| "expected a metadata object".to_string())?;
    let raw_shutter = obj
        .get("ExposureTime")
        .ok_or_else(|| "'ExposureTime'".to_string())?;
    let raw_gain = obj
        .get("AnalogueGain")
        .ok_or_else(|| "'AnalogueGain'".to_string())?;
    if raw_shutter.is_boolean() || raw_gain.is_boolean() {
        return Err("boolean exposure field".into());
    }
    let shutter = if let Some(i) = raw_shutter.as_i64() {
        i
    } else if let Some(f) = raw_shutter.as_f64().filter(|v| v.is_finite()) {
        if f < (i64::MIN as f64) || f >= (i64::MAX as f64) {
            return Err("exposure time out of range".into());
        }
        f as i64
    } else {
        return Err("invalid ExposureTime".into());
    };
    let gain = raw_gain
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "invalid AnalogueGain".to_string())?;
    if shutter <= 0 || !gain.is_finite() || gain <= 0.0 {
        return Err(format!("non-positive exposure ({shutter}, {gain})"));
    }
    Ok((shutter, gain))
}

pub(super) fn meter(cam: &Target, r: &mut Runner) -> (i64, f64) {
    let cmd = meter_command();
    let parsed = r
        .step("meter", &cam.shell(&cmd, false), None, true)
        .map_err(|(_, msg)| msg)
        .and_then(|out| parse_meter_json(&out))
        .and_then(|meta| {
            let metered = parse_exposure(&meta)?;
            Ok((metered, meter_lux(meta.get("Lux"))))
        });
    match parsed {
        Ok((metered, lux_note)) => {
            let exposure = if (metered.0 as f64) * metered.1 <= (STILL_MAX.0 as f64) * STILL_MAX.1 {
                metered
            } else {
                STILL_MAX
            };
            r.say(&format!(
                "# meter: the camera meters {} us at gain {} ({lux_note} lux); the stills take {} us at gain {}",
                metered.0,
                general(metered.1),
                exposure.0,
                general(exposure.1)
            ));
            exposure
        }
        Err(error) => {
            r.say(&format!(
                "# meter: {error}; the stills take {} us at gain {}",
                STILL_MAX.0,
                general(STILL_MAX.1)
            ));
            STILL_MAX
        }
    }
}

struct SessionProc {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

pub(super) struct Stills<'a> {
    cam: &'a Target,
    ros: &'a Target,
    proc: Option<SessionProc>,
    control_dir: PathBuf,
    control: PathBuf,
    closed: bool,
}

impl<'a> Stills<'a> {
    pub(super) fn new(cam: &'a Target, ros: &'a Target) -> Self {
        let mut rand = [0u8; 6];
        let _ = fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut rand));
        let control_dir = env::temp_dir().join(format!(
            "tatbot-stills-{}-{}",
            std::process::id(),
            hex::encode(rand)
        ));
        let _ = fs::create_dir_all(&control_dir);
        let control = control_dir.join("ros");
        Self {
            cam,
            ros,
            proc: None,
            control_dir,
            control,
            closed: false,
        }
    }

    fn open(&mut self, r: &mut Runner) -> Result<(), String> {
        let exposure = meter(self.cam, r);
        let script = still_session_script(exposure.0, exposure.1);
        let argv: Vec<String> = match self.cam.ssh.as_deref() {
            None => vec!["bash".into(), "-c".into(), script],
            Some(ssh) => vec![
                "ssh".into(),
                "-o".into(),
                "BatchMode=yes".into(),
                "-o".into(),
                "ConnectTimeout=10".into(),
                ssh.into(),
                script,
            ],
        };
        r.say(&format!(
            "[stills] the palette camera's session on {}: rpicam-still --zsl --signal, {} us at gain {}",
            self.cam.node,
            exposure.0,
            general(exposure.1)
        ));
        let mut child = r
            .command(&argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "camera session stdout unavailable".to_string())?;
        self.proc = Some(SessionProc {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        });
        thread::sleep(STILL_START);
        Ok(())
    }

    pub(super) fn take(&mut self, r: &mut Runner, dest: &str) -> String {
        match self.take_inner(r, dest) {
            Ok(()) => "ok".into(),
            Err(msg) => {
                if msg.starts_with("error: ") {
                    msg
                } else {
                    format!("error: {msg}")
                }
            }
        }
    }

    fn take_inner(&mut self, r: &mut Runner, dest: &str) -> Result<(), String> {
        if self.proc.is_none() {
            self.open(r)?;
        }
        let proc = self
            .proc
            .as_mut()
            .ok_or_else(|| "the camera session is not open".to_string())?;
        let stdin = proc
            .stdin
            .as_mut()
            .ok_or_else(|| "the camera session stdin closed".to_string())?;
        stdin.write_all(b"\n").map_err(|e| e.to_string())?;
        stdin.flush().map_err(|e| e.to_string())?;
        let mut head = String::new();
        proc.stdout
            .read_line(&mut head)
            .map_err(|e| e.to_string())?;
        let head = head.trim();
        let size = head
            .as_bytes()
            .first()
            .filter(|b| b.is_ascii_digit())
            .and_then(|_| head.split_whitespace().next())
            .and_then(|tok| tok.parse::<usize>().ok())
            .unwrap_or(0);
        if size == 0 {
            let reason = if head.is_empty() { "it closed" } else { head };
            return Err(format!("error: the camera session: {reason}"));
        }
        let mut data = vec![0u8; size];
        let mut got = 0usize;
        while got < size {
            let n = proc
                .stdout
                .read(&mut data[got..])
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err(format!(
                    "error: the camera session sent {got} of {size} bytes"
                ));
            }
            got += n;
        }
        match self.ros.ssh.as_deref() {
            None => fs::write(dest, &data).map_err(|e| e.to_string())?,
            Some(ssh) => {
                let argv = vec![
                    "ssh".into(),
                    "-o".into(),
                    "BatchMode=yes".into(),
                    "-o".into(),
                    "ControlMaster=auto".into(),
                    "-o".into(),
                    format!("ControlPath={}", self.control.display()),
                    "-o".into(),
                    "ControlPersist=60".into(),
                    ssh.into(),
                    format!("cat > {}", shell_quote(dest)),
                ];
                let mut child = r
                    .command(&argv)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| e.to_string())?;
                if let Some(mut sink) = child.stdin.take() {
                    let _ = sink.write_all(&data);
                }
                let out = child.wait_with_output().map_err(|e| e.to_string())?;
                if !out.status.success() {
                    return Err(format!(
                        "ssh copy exited {}: {}",
                        out.status.code().unwrap_or(1),
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn close(&mut self, r: &Runner) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(mut proc) = self.proc.take() {
            drop(proc.stdin.take());
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut exited = false;
            while Instant::now() < deadline {
                match proc.child.try_wait() {
                    Ok(Some(_)) => {
                        exited = true;
                        break;
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(50)),
                    Err(_) => break,
                }
            }
            if !exited {
                let _ = proc.child.kill();
                let _ = proc.child.wait();
            }
            drop(proc.stdout);
        }
        if let Some(ssh) = self.ros.ssh.as_deref() {
            let argv = vec![
                "ssh".into(),
                "-o".into(),
                format!("ControlPath={}", self.control.display()),
                "-O".into(),
                "exit".into(),
                ssh.into(),
            ];
            let _ = r
                .command(&argv)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let _ = fs::remove_dir_all(&self.control_dir);
    }
}

impl Drop for Stills<'_> {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(mut proc) = self.proc.take() {
            drop(proc.stdin.take());
            let _ = proc.child.kill();
            let _ = proc.child.wait();
        }
        let _ = fs::remove_dir_all(&self.control_dir);
    }
}
