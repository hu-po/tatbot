//! Follow the newest local detached process from its run record and console.
//! A pause is cleared by an actual continuation, not by an unrelated log line.
use super::Result;
use crate::{Ctx, EXIT_BUSY, EXIT_TOOL_FAILED, EXIT_USAGE, logs};
use chrono::{DateTime, Local, Utc};
use regex::Regex;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::LazyLock,
    thread,
    time::{Duration, Instant},
};

macro_rules! pattern {
    ($name:ident, $s:literal) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($s).unwrap());
    };
}
pattern!(SETUP_STEP, r#"^# setup: (.+?)(?: (\d+\.\d) min)?$"#);
pattern!(
    SETUP_ACTIVITY,
    r#"^(\d\d:\d\d:\d\d |hold \d\d|# fit:|# rest prior)"#
);
// The last line of a Python traceback, when it says something ("KeyError: 'x'" does not).
pattern!(
    SETUP_RAISED,
    r#"^(?:\w+\.)*\w*(?:Error|Exception): (.+ .+)$"#
);
pattern!(DRAW_START, r#"run_start\s+\S+\s+(\d+) ops"#);
// How far the whole run is, a resumed one's earlier strokes too. An older session says only its ops,
// and the change of tool and the dips are counted as strokes then.
pattern!(DRAW_COUNT, r#"\b(\d+) of (\d+) (passes|strokes) done\b"#);
pattern!(DRAW_END, r#"\brun_end\s+\S+?:\s+(.*)$"#);
pattern!(DRAW_PAUSE, r#"\[\w+\] pause \S+ (.*)$"#);
// Waiting for the stickers, and seen again. Each in the session's words first, then in those of the
// Python session, which the arm may still run.
pattern!(
    DRAW_WAIT,
    r#"\[\w+\] page\s+(waiting for the (?:sheet|limb's other sticker patch): .*|the page has been lost .*waiting.*)$"#
);
pattern!(
    DRAW_SEEN,
    r#"\[\w+\] page\s+(?:the page is .* seen from above|sticker patches in view|scan overhead=)"#
);
pattern!(
    DRAW_SWAP,
    r#"\[\w+\] cartridge swap \S+ \(\S+\): fit the (\S+), then press Fn\+Enter"#
);
pattern!(
    DRAW_DEPTH_HOLD,
    r#"\[\w+\] pen_trim \S+ ((?:depth hold|depth sample) .*; Fn\+S .*Fn\+E takes the (?:depth|wet trim))$"#
);
pattern!(
    DRAW_DEPTH_TAKEN,
    r#"\[\w+\] pen_trim \S+ (?:touch|preview|tactile) (?:taken|sample \d+ of \d+ selected)"#
);
pattern!(
    DRAW_DECIDE,
    r#"\[\w+\] decision\s+(?:\S+ )?waiting for a decision: (.*)$"#
);
pattern!(
    DRAW_DECIDED,
    r#"\[\w+\] decision\s+(?:\S+ )?(?:continue|skip|redraw|land|landing)$"#
);
pattern!(
    DRAW_STEP,
    r#"\[\w+\] \d+/\d+ \S+ (plan|travel|descend|draw|lift)$"#
);

const STEPS: [(&str, u32); 6] = [
    ("register", 12),
    ("overhead", 10),
    ("station", 6),
    ("height", 2),
    ("gauge", 13),
    ("page", 3),
];

fn newest(root: &Path, verb: &str) -> Option<PathBuf> {
    recent(root, verb, 1)
        .into_iter()
        .next()
        .map(|(path, _)| path)
}
pub(super) fn recent(root: &Path, verb: &str, limit: usize) -> Vec<(PathBuf, Option<u64>)> {
    let Ok(files) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut names: Vec<_> = files
        .flatten()
        .map(|e| e.file_name())
        .filter(|s| s.as_encoded_bytes().starts_with(b"2"))
        .collect();
    names.sort_unstable();
    let needle = format!("\"{verb}\"");
    names
        .into_iter()
        .rev()
        .filter_map(|name| {
            let dir = root.join(name);
            let raw = fs::read_to_string(dir.join("meta.json")).ok()?;
            if !raw.contains(&needle) {
                return None;
            }
            let meta: Value = serde_json::from_str(&raw).ok()?;
            (meta["cmd"]["argv"][1] == verb).then(|| (dir, meta["node"]["pid"].as_u64()))
        })
        .take(limit)
        .collect()
}

pub(super) fn option<'a>(args: &[&'a str], flag: &str) -> Option<&'a str> {
    let prefix = format!("{flag}=");
    args.windows(2)
        .find(|v| v[0] == flag)
        .map(|v| v[1])
        .or_else(|| args.iter().find_map(|v| v.strip_prefix(&prefix)))
}

fn program<'a>(args: &[&'a str]) -> Option<&'a str> {
    let mut rest = args
        .iter()
        .skip_while(|arg| **arg != "draw")
        .skip(1)
        .copied();
    while let Some(arg) = rest.next() {
        if matches!(
            arg,
            "--from-op"
                | "--resume"
                | "--speed"
                | "--at"
                | "--width"
                | "--run-id"
                | "--ee-tool"
                | "--standoff-mm"
                | "--trim-mm"
                | "--dry-dips"
                | "--ends"
                | "--pace"
                | "--works-on"
                | "--site"
                | "--constellation"
        ) {
            rest.next();
        } else if !arg.starts_with('-') {
            return Some(arg);
        }
    }
    None
}

fn capture<'a>(rx: &Regex, line: &'a str) -> Option<&'a str> {
    Some(rx.captures(line)?.get(1)?.as_str())
}

#[derive(Default, serde::Serialize)]
struct Reading {
    done: Vec<(String, f64)>,
    step: Option<String>,
    last: Option<String>,
    error: Option<String>,
    ops: Option<usize>,
    ops_done: usize,
    #[serde(skip)]
    passes: bool, // of a scan: no strokes
    drew: bool, // the pen went to the skin
    ended: Option<String>,
    held: Option<String>,
    not_landed: Option<String>,
}

impl Reading {
    fn draw_line(&mut self, line: &str) {
        if let Some(ops) = capture(&DRAW_START, line) {
            self.ops = ops.parse().ok()
        }
        if line.contains(" op_done ") {
            self.ops_done += 1
        }
        if let Some(count) = DRAW_COUNT.captures(line) {
            self.ops_done = count[1].parse().unwrap_or_default();
            self.ops = count[2].parse().ok();
            self.passes = &count[3] == "passes";
        }
        self.drew |= matches!(capture(&DRAW_STEP, line), Some("descend" | "draw"));
        if let Some(end) = capture(&DRAW_END, line) {
            self.ended = Some(end.trim().into());
            self.held = None;
        } else if let Some(why) = [&DRAW_PAUSE, &DRAW_WAIT, &DRAW_DECIDE]
            .iter()
            .find_map(|rx| capture(rx, line))
        {
            self.held = Some(why.trim().into())
        } else if let Some(tool) = capture(&DRAW_SWAP, line) {
            self.held = Some(format!(
                "cartridge swap: fit the {tool}, then press Fn+Enter on the station keyboard"
            ))
        } else if let Some(prompt) = capture(&DRAW_DEPTH_HOLD, line) {
            self.held = Some(format!("{prompt} on the station keyboard"))
        } else if [&DRAW_STEP, &DRAW_DEPTH_TAKEN, &DRAW_SEEN, &DRAW_DECIDED]
            .iter()
            .any(|rx| rx.is_match(line))
        {
            self.held = None
        }
        if line.trim_start().starts_with('{')
            && let Ok(row) = serde_json::from_str::<Value>(line)
        {
            if row.get("swapped").is_some() {
                self.held = None;
            }
            if row["ok"].is_boolean() && row["landed"].is_array() {
                self.not_landed = (row["ok"] != true)
                    .then(|| row["message"].as_str().unwrap_or("not landed").into());
            } else if row["ok"] == false && row.get("landed").is_none() {
                let reason = row["message"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| {
                        row["why"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join("; ")
                    });
                if !reason.is_empty() {
                    self.last = Some(reason)
                }
            }
        }
    }

    fn read(log: &Path) -> Self {
        let mut result = Self::default();
        let mut lost = None;
        let bytes = fs::read(log).unwrap_or_default();
        for line in String::from_utf8_lossy(&bytes).lines() {
            result.draw_line(line);
            if let Some(step) = SETUP_STEP.captures(line) {
                if let Some(duration) = step.get(2) {
                    if let Ok(minutes) = duration.as_str().parse() {
                        result.done.push((step[1].into(), minutes))
                    }
                } else {
                    result.step = Some(step[1].into());
                    result.last = None
                }
            } else if SETUP_ACTIVITY.is_match(line) && !line.contains("] land: ") {
                result.last = Some(line.trim().into())
            } else if let Some(raised) = capture(&SETUP_RAISED, line) {
                result.last = Some(raised.into())
            } else if let Some(error) = line
                .strip_prefix("tatbot ros draw: ")
                .or_else(|| line.strip_prefix("tatbot ros setup: "))
            {
                result.error = Some(error.trim().into())
            } else if let Some(why) = line.strip_prefix("tatbot_session client: ") {
                lost = Some(why.trim().to_owned())
            }
        }
        // A session that is gone writes no run_end: only its client says what happened.
        if result.ended.is_none() {
            result.error = result.error.or(lost)
        }
        result
    }
}

fn failure(e: impl std::fmt::Display) -> super::Failure {
    (EXIT_TOOL_FAILED, format!("cannot read run state: {e}"))
}

fn timestamp(value: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value)
        .map(|v| v.with_timezone(&Utc))
        .map_err(failure)
}

pub(super) fn state(run: &Path, verb: &str) -> Result<Value> {
    let meta: Value = serde_json::from_slice(&fs::read(run.join("meta.json")).map_err(failure)?)
        .map_err(failure)?;
    let mut status = meta["status"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let pid = &meta["node"]["pid"];
    if status == "running"
        && !pid
            .as_u64()
            .or_else(|| pid.as_str()?.parse().ok())
            .is_some_and(|id| id > 0 && Path::new("/proc").join(id.to_string()).exists())
    {
        status = "stopped: its process was killed partway (a closed terminal or a command timeout), not a robot fault";
    }
    let log = run.join("console.log");
    let start = timestamp(meta["started_at"].as_str().unwrap_or_default())?;
    let until = match meta["ended_at"].as_str().filter(|s| !s.is_empty()) {
        Some(s) => timestamp(s)?,
        None if status != "running" && log.exists() => log
            .metadata()
            .and_then(|m| m.modified())
            .map_err(failure)?
            .into(),
        None => Utc::now(),
    };
    let minutes = ((until - start).num_milliseconds() as f64 / 6000.).round_ties_even() / 10.;
    let args: Vec<_> = meta["cmd"]["argv"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut read = Reading::read(&log);
    if meta["ended_at"].as_str().is_some_and(|s| !s.is_empty()) {
        read.held = None // its last line may have asked for a cartridge: nothing waits for that any more
    }
    let mut row = json!({"run":run.file_name().unwrap().to_string_lossy(),"verb":verb,"status":status,"minutes":minutes,"exit_code":meta["exit_code"]});
    if verb == "draw" {
        let what = if read.passes { "passes" } else { "strokes" };
        read.step = read
            .ops
            .map(|ops| format!("{} of {ops} {what} done", read.ops_done));
        row["program"] = json!(program(&args));
        row["resumes"] = json!(option(&args, "--resume"));
        row["rehearse"] = json!(args.contains(&"--rehearse"));
    } else {
        row["from"] = json!(option(&args, "--from").filter(|k| STEPS.iter().any(|(n, _)| n == k)));
        if args.contains(&"--rig-only") {
            row["rig_only"] = json!(true)
        }
        row["short"] = json!(
            args.iter()
                .any(|s| matches!(*s, "--rig-only" | "--cartridge-only" | "--only"))
        );
    }
    row.as_object_mut()
        .unwrap()
        .extend(json!(read).as_object().unwrap().clone());
    Ok(row)
}

pub(super) fn name(verb: &str) -> &'static str {
    if verb == "setup" {
        "calibration"
    } else {
        "drawing"
    }
}
pub(super) fn step(row: &Value) -> &str {
    row["step"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("starting")
}
fn clipped(value: &str, len: usize) -> String {
    value.chars().take(len).collect()
}

pub(super) fn report(row: &Value, repeat: bool, out: &mut dyn Write) {
    let verb = row["verb"].as_str().unwrap();
    let what = name(verb);
    let run = row["run"].as_str().unwrap();
    let status = row["status"].as_str().unwrap();
    let minutes = row["minutes"].as_f64().unwrap();
    let current = step(row);
    if status == "running" {
        if repeat {
            let _ = writeln!(
                out,
                "unchanged: still {current} ({minutes:.0} min). Stop here; check again only when the person asks."
            );
            return;
        }
        let typical = if verb == "setup" && row["short"] != true {
            let start = STEPS
                .iter()
                .position(|(n, _)| row["from"] == *n)
                .unwrap_or_default();
            format!(
                " of about {}",
                STEPS[start..].iter().map(|(_, m)| m).sum::<u32>()
            )
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "{what} running, {minutes:.0}{typical} min, now: {current}"
        );
        if let Some(held) = row["held"].as_str() {
            let _ = writeln!(
                out,
                "  HELD: {:.200}\n  The arm waits: tell the person this line. Fn+Enter on the station keyboard continues a pause.",
                held
            );
        }
        let _ = writeln!(
            out,
            "Tell the person it is running and stop here; check again only when they ask."
        );
        return;
    }
    let suffix = if verb == "draw" && !row["step"].is_null() {
        format!(", {current}")
    } else {
        String::new()
    };
    let _ = writeln!(out, "{what} {run}: {status}, {minutes:.1} min{suffix}");
    let done = row["done"].as_array().unwrap();
    if !done.is_empty() {
        let _ = writeln!(
            out,
            "  took: {}",
            done.iter()
                .map(|r| format!(
                    "{} {:.1} min",
                    r[0].as_str().unwrap(),
                    r[1].as_f64().unwrap()
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
    } else if verb != "draw" && !row["step"].is_null() {
        let detail = row["last"]
            .as_str()
            .map(|s| format!(" -- {s:.110}"))
            .unwrap_or_default();
        let _ = writeln!(out, "  stopped at: {current}{detail}");
    }
    for (key, label, len) in [
        ("ended", "ended on the ros node", 200),
        ("not_landed", "NOT LANDED, the arm holds over the skin", 300),
        ("error", "failed", 160),
    ] {
        if let Some(s) = row[key]
            .as_str()
            .filter(|v| !v.is_empty() && !(key == "ended" && *v == "complete"))
        {
            let _ = writeln!(out, "  {label}: {}", clipped(s, len));
        }
    }
}

fn asked(run: &Path, row: &Value, dry: bool) -> bool {
    let path = run.join("progress-asked.json");
    let now = Utc::now().timestamp_millis() as f64 / 1000.;
    if let Ok(s) = fs::read_to_string(&path)
        && let Ok(prev) = serde_json::from_str::<Value>(&s)
        && prev["step"] == row["step"]
        && prev["held"] == row["held"]
        && now - prev["t"].as_f64().unwrap_or_default() < 120.
    {
        return true;
    }
    if !dry {
        let _ = fs::write(
            path,
            json!({"step":row["step"],"held":row["held"],"t":now}).to_string(),
        );
    }
    false
}

pub(super) fn poll(ctx: &Ctx, verb: &str, ns: &Value, out: &mut dyn Write) -> Result<i32> {
    let wait = if ns["progress"] == true {
        None
    } else {
        let raw = ns["wait"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("540");
        let seconds = raw
            .parse::<f64>()
            .map_err(|_| (EXIT_USAGE, format!("invalid --wait: {raw}")))?;
        if !seconds.is_finite() || seconds < 0. {
            return Err((
                EXIT_USAGE,
                format!("--wait must be finite and >= 0, not {seconds:?}"),
            ));
        }
        if ctx.dry_run {
            let _ = writeln!(
                out,
                "# then wait up to {} s for the newest {} from this computer to end or to hold for a person",
                crate::ros_plans::general(seconds),
                name(verb)
            );
            return Ok(0);
        }
        Some(seconds)
    };
    let Some(run) = newest(&logs::log_root(&ctx.repo).join("ros-cli"), verb) else {
        if ctx.json {
            let _ = writeln!(out, "{}", json!({"verb":verb,"run":null,"status":"no_run"}));
        } else {
            let _ = writeln!(out, "no {} has run from this computer", name(verb));
        }
        return Ok(0);
    };
    if let Some(seconds) = wait {
        return follow(&run, verb, seconds, ctx.json, out);
    }
    let row = state(&run, verb)?;
    if ctx.json {
        let _ = writeln!(out, "{row}");
    } else {
        report(&row, asked(&run, &row, ctx.dry_run), out);
    }
    Ok(0)
}

fn follow(run: &Path, verb: &str, seconds: f64, json: bool, out: &mut dyn Write) -> Result<i32> {
    let start = Instant::now();
    let mut row = state(run, verb)?;
    let mut waived = row["held"].clone();
    let mut said = None;
    while row["status"] == "running" {
        if row["held"].is_null() {
            waived = Value::Null
        }
        let current = (&row["step"], &row["held"]);
        if !json && said.as_ref().map(|(s, h)| (s, h)) != Some(current) {
            said = Some((current.0.clone(), current.1.clone()));
            let suffix = row["held"]
                .as_str()
                .map(|s| format!("; HELD: {s:.200}"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "{} {}{suffix}",
                Local::now().format("%H:%M:%S"),
                step(&row)
            );
            let _ = out.flush();
        }
        let left = seconds - start.elapsed().as_secs_f64();
        if row["held"] != waived || left <= 0. {
            break;
        }
        thread::sleep(Duration::from_secs_f64(left.min(1.)));
        row = state(run, verb)?;
    }
    let held_anew = !row["held"].is_null() && row["held"] != waived;
    let running = row["status"] == "running";
    let what = name(verb);
    let id = row["run"].as_str().unwrap();
    if json {
        row["held_anew"] = json!(held_anew);
        let _ = writeln!(out, "{row}");
    } else if !running {
        report(&row, false, out)
    } else if held_anew {
        let _ = writeln!(
            out,
            "{what} {id} HELD: {:.300}\n  The arm waits for a person: tell them this line; `--wait` again follows the run on from it.",
            row["held"].as_str().unwrap()
        );
    } else {
        let suffix = row["held"]
            .as_str()
            .map(|s| format!("; held since before this wait: {s:.200}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "{what} {id} still running after {} s, now: {}{suffix}. Wait again: tatbot ros {verb} --wait",
            crate::ros_plans::general(seconds),
            step(&row)
        );
    }
    Ok(if running {
        EXIT_BUSY
    } else {
        row["exit_code"].as_i64().unwrap_or(1) as i32
    })
}
