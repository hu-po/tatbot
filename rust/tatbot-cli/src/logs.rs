mod fleet;
pub(crate) use fleet::read_remote;
mod maintenance;
pub(crate) mod retention;
use chrono::{DateTime, NaiveDateTime, Utc};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{Map, Value, json};

use crate::gates;
use crate::{Ctx, EXIT_OK, EXIT_TOOL_FAILED, EXIT_USAGE, emit_error, json_pretty};

/// Resolve run-log root with exact `tatbot_runlog.log_root` precedence:
/// `TATBOT_LOG_ROOT` > `~/.config/tatbot/runlog.json` > `<repo>/config/runlog.json`
/// > `$XDG_STATE_HOME/tatbot/logs` > `~/.local/state/tatbot/logs`.
pub fn log_root(repo: &Path) -> PathBuf {
    if let Ok(raw) = env::var("TATBOT_LOG_ROOT")
        && !raw.trim().is_empty()
    {
        return gates::expand_tilde(raw.trim());
    }
    let mut configured: Option<String> = None;
    let layers = [
        Some(repo.join("config").join("runlog.json")),
        Some(gates::expand_tilde("~/.config/tatbot/runlog.json")),
    ];
    for path in layers.into_iter().flatten() {
        if let Ok(text) = fs::read_to_string(&path)
            && let Ok(doc) = serde_json::from_str::<Value>(&text)
            && let Some(r) = doc.get("log_root").and_then(Value::as_str)
            && !r.trim().is_empty()
        {
            configured = Some(r.to_string());
        }
    }
    if let Some(root) = configured {
        return gates::expand_tilde(&root);
    }
    if let Ok(xdg) = env::var("XDG_STATE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg.trim()).join("tatbot").join("logs");
    }
    gates::expand_tilde("~/.local/state/tatbot/logs")
}

type Row = Map<String, Value>;

/// Stream transitions once. Status needs a trustworthy index. Browsing and
/// counting should still work during a concurrent, partially written append.
fn read_index(root: &Path, strict: bool, mut visit: impl FnMut(String, Row)) -> io::Result<()> {
    let file = match fs::File::open(root.join("index.jsonl")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        other => other?,
    };
    for (i, line) in BufReader::new(file).split(b'\n').enumerate() {
        let line = line?;
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if let Ok(row) = serde_json::from_slice::<Row>(&line)
            && let Some(id) = row
                .get("run_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            visit(id.to_owned(), row);
        } else if strict {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid run index row {}", i + 1),
            ));
        }
    }
    Ok(())
}

pub(crate) fn timestamp(stamp: &str) -> Option<DateTime<Utc>> {
    if let Ok(time) = DateTime::parse_from_rfc3339(stamp) {
        return Some(time.to_utc());
    }
    stamp.parse::<NaiveDateTime>().ok().map(|d| d.and_utc())
}

fn run_order(row: &Row) -> Option<DateTime<Utc>> {
    let key = if row.get("schema").and_then(Value::as_str) == Some("legacy") {
        "ended_at"
    } else {
        "started_at"
    };
    row.get(key)
        .and_then(Value::as_str)
        .and_then(timestamp)
        .or_else(|| {
            let id = row.get("run_id")?.as_str()?.split('-').next()?;
            NaiveDateTime::parse_from_str(id, "%Y%m%dT%H%M%SZ")
                .ok()
                .map(|d| d.and_utc())
        })
}

fn read_runs(root: &Path, workflow: Option<&str>, strict: bool) -> io::Result<Vec<Row>> {
    // A stable timestamp sort keeps the run_id tie-break from the ordered map.
    let mut merged = BTreeMap::<String, Row>::new();
    read_index(root, strict, |id, row| {
        merged.entry(id).or_default().extend(row);
    })?;
    let mut runs: Vec<_> = merged
        .into_values()
        .filter(|row| {
            workflow.is_none_or(|prefix| {
                row.get("workflow")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .starts_with(prefix)
            })
        })
        .collect();
    runs.sort_by_cached_key(run_order);
    Ok(runs)
}

pub fn index_runs(repo: &Path, workflow: Option<&str>) -> Vec<Row> {
    read_runs(&log_root(repo), workflow, false).unwrap_or_default()
}

fn boot_epoch() -> Option<i64> {
    static BOOT: OnceLock<Option<i64>> = OnceLock::new();
    *BOOT.get_or_init(|| {
        fs::read_to_string("/proc/stat")
            .ok()?
            .lines()
            .find_map(|line| line.strip_prefix("btime ")?.parse().ok())
    })
}

const CRASHED: &str = "crashed (no finalize)";

fn checked_status<'a>(row: &'a Row, local_node: &str) -> io::Result<&'a str> {
    let status = row
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    if status != "running" {
        return Ok(status);
    }
    if row.get("data_present") == Some(&Value::Bool(false)) {
        return Ok("pruned");
    }
    if row.get("node").and_then(Value::as_str) != Some(local_node) {
        return Ok("running (elsewhere)");
    }
    // PIDs can be reused after reboot. Match the run log's 60 s clock skew grace.
    if let Some(start) = row
        .get("started_at")
        .and_then(Value::as_str)
        .and_then(timestamp)
        && let Some(boot) = boot_epoch()
        && start.timestamp() < boot - 60
    {
        return Ok(CRASHED);
    }
    let pid = row
        .get("pid")
        .and_then(Value::as_u64)
        .filter(|&p| p > 0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "run pid must be a positive integer",
            )
        })?;
    Ok(if Path::new(&format!("/proc/{pid}")).try_exists()? {
        "running"
    } else {
        CRASHED
    })
}

fn resolve_status<'a>(row: &'a Row, local_node: &str) -> &'a str {
    checked_status(row, local_node).unwrap_or(CRASHED)
}

fn safe_component(name: &str) -> bool {
    !name.is_empty() && !matches!(name, "." | "..") && !name.contains('/')
}

fn live_ci_wait(meta: &Value) -> Option<Map<String, Value>> {
    let wait = meta.get("ci_wait")?.as_object()?;
    let mut out = wait.clone();
    if let Some(since) = wait.get("since").and_then(Value::as_f64) {
        let now = Utc::now().timestamp_millis() as f64 / 1000.0;
        let elapsed = ((now - since).max(0.0) * 10.0).round() / 10.0;
        out.insert("elapsed_s".into(), json!(elapsed));
    }
    Some(out)
}

fn format_ci_wait(wait: &Map<String, Value>) -> String {
    let mut label = wait
        .get("label")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("yielding")
        .to_owned();
    let mut timing = Vec::new();
    if let Some(seconds) = wait.get("elapsed_s").and_then(Value::as_f64) {
        timing.push(format!("{seconds:.1}s"));
    }
    if wait.get("draining") == Some(&Value::Bool(true)) {
        timing.push("draining".into());
    }
    let mut parts = Vec::new();
    if !timing.is_empty() {
        parts.push(timing.join(", "));
    }
    if let Some(units) = wait.get("units").and_then(Value::as_array)
        && !units.is_empty()
        && wait.get("suite").is_some_and(|s| !s.is_null() && s != "")
    {
        parts.push(format!(
            "unit {}",
            units
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !parts.is_empty() {
        label.push_str(&format!(" ({})", parts.join("; ")));
    }
    label
}

pub(crate) fn running_runs(root: &Path, node: &str) -> io::Result<Value> {
    let mut running = Vec::new();
    for row in read_runs(root, None, true)? {
        let status = checked_status(&row, node)?;
        if status.starts_with("running") {
            let mut entry = Map::new();
            entry.insert("run_id".into(), row.get("run_id").cloned().unwrap_or(Value::Null));
            entry.insert("workflow".into(), row.get("workflow").cloned().unwrap_or(Value::Null));
            entry.insert("status".into(), json!(status));
            if status == "running"
                && let Some(wf) = row.get("workflow").and_then(Value::as_str)
                && let Some(id) = row.get("run_id").and_then(Value::as_str)
                && safe_component(wf)
                && safe_component(id)
                && let Ok(text) = fs::read_to_string(root.join(wf).join(id).join("meta.json"))
                && let Ok(meta) = serde_json::from_str::<Value>(&text)
                && let Some(wait) = live_ci_wait(&meta)
            {
                entry.insert("phase".into(), json!("yielding"));
                entry.insert("detail".into(), json!(format_ci_wait(&wait)));
                entry.insert("ci_wait".into(), Value::Object(wait));
            }
            running.push(Value::Object(entry));
        }
    }
    Ok(Value::Array(running))
}

pub fn count_launches(repo: &Path, workflow: &str) -> usize {
    let mut seen = BTreeSet::new();
    // Launch reconciliation uses an exact workflow, unlike list and last.
    let _ = read_index(&log_root(repo), false, |id, row| {
        if row.get("workflow").and_then(Value::as_str) == Some(workflow)
            && row
                .get("started_at")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        {
            seen.insert(id);
        }
    });
    seen.len()
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if meta.is_symlink() {
                total = total.saturating_add(meta.len());
                continue;
            }
            if meta.is_dir() {
                total = total.saturating_add(dir_size(&p));
            } else {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn human_bytes(bytes: u64) -> String {
    let mut n = bytes as f64;
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if n < 1024.0 || unit == "TB" {
            return format!("{n:.1}{unit}");
        }
        n /= 1024.0;
    }
    format!("{bytes}B")
}

fn display_value(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(data) => data.to_string(),
    }
}

fn fmt_row(row: &Map<String, Value>, local_node: &str) -> String {
    let status = resolve_status(row, local_node);
    let mark = match status {
        "ok" => ' ',
        "running" => '*',
        "pruned" => '-',
        _ => '!',
    };
    let dur_s = match row.get("duration_s").and_then(Value::as_f64) {
        Some(d) => format!("{d:6.1}s"),
        None => "      -".to_string(),
    };
    let run_id = row.get("run_id").and_then(Value::as_str).unwrap_or("");
    let workflow = row.get("workflow").and_then(Value::as_str).unwrap_or("");
    let summary = display_value(row.get("summary"));
    let line = format!(" {mark} {run_id:<30} {workflow:<14} {status:<22} {dur_s}  {summary}");
    line.chars().take(200).collect()
}

fn find_local_run(repo: &Path, run_id: &str) -> Option<PathBuf> {
    if run_id.is_empty() || matches!(run_id, "." | "..") || run_id.contains('/') {
        return None;
    }
    let root = log_root(repo);
    for entry in fs::read_dir(&root).ok()?.flatten() {
        let wf_dir = entry.path();
        if !wf_dir.is_dir() || entry.file_name() == ".remote" {
            continue;
        }
        let exact = wf_dir.join(run_id);
        if exact.is_dir() {
            return Some(exact);
        }
        if let Ok(sub) = fs::read_dir(&wf_dir) {
            for cand in sub.flatten() {
                if let Some(name) = cand.file_name().to_str()
                    && name.starts_with(run_id)
                    && fleet::node_of(name).is_some()
                    && cand.path().is_dir()
                {
                    return Some(cand.path());
                }
            }
        }
    }
    // Both fetched layouts exist: .remote/node/id and .remote/node/workflow/id.
    let mut parents: Vec<PathBuf> = fs::read_dir(root.join(".remote"))
        .ok()?.flatten().map(|e| e.path()).collect();
    for _ in 0..2 {
        let mut children = Vec::new();
        for path in parents {
            for entry in fs::read_dir(path).into_iter().flatten().flatten() {
                if !entry.path().is_dir() { continue; }
                if entry.file_name().to_string_lossy().starts_with(run_id) {
                    return Some(entry.path());
                }
                children.push(entry.path());
            }
        }
        parents = children;
    }
    None
}

// Search back from a single snapshot of EOF. A long recording can have a
// multi-gigabyte console. A torn UTF-8 character should not hide the tail.
fn console_tail(file: &mut (impl Read + Seek), mut lines: usize) -> io::Result<String> {
    let end = file.seek(SeekFrom::End(0))?;
    let mut offset = end;
    let mut next = None;
    let mut block = [0u8; 8192];
    'scan: while offset > 0 && lines > 0 {
        let size = offset.min(block.len() as u64);
        offset -= size;
        file.seek(SeekFrom::Start(offset))?;
        let bytes = &mut block[..size as usize];
        file.read_exact(bytes)?;
        for (i, &byte) in bytes.iter().enumerate().rev() {
            // Count CRLF once, including when the pair straddles a block.
            if next.is_some() && (byte == b'\n' || (byte == b'\r' && next != Some(b'\n'))) {
                lines -= 1;
                if lines == 0 {
                    offset += i as u64 + 1;
                    break 'scan;
                }
            }
            next = Some(byte);
        }
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut tail = Vec::new();
    file.take(end - offset).read_to_end(&mut tail)?;
    let text = String::from_utf8(tail).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    if text.contains('\r') {
        return Ok(text.replace("\r\n", "\n").replace('\r', "\n"));
    }
    Ok(text)
}

fn live_wait(meta: &Value, node: &str) -> Option<String> {
    let row = json!({
        "status": meta["status"], "started_at": meta["started_at"],
        "node": meta["node"]["hostname"], "pid": meta["node"]["pid"]
    });
    if resolve_status(row.as_object()?, node) != "running" {
        return None;
    }
    let wait = live_ci_wait(meta)?;
    Some(format_ci_wait(&wait))
}

fn show_local_run(run_dir: &Path, tail: usize, node: &str, stdout: &mut dyn Write) -> i32 {
    let meta: Value = fs::read_to_string(run_dir.join("meta.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| json!({}));
    let run_name = run_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let _ = writeln!(stdout, "run     {run_name}");
    let _ = writeln!(stdout, "dir     {}", run_dir.display());
    let status = meta.get("status").and_then(Value::as_str).unwrap_or("None");
    let exit_code = meta
        .get("exit_code")
        .map(Value::to_string)
        .unwrap_or_else(|| "None".to_string());
    let dur = meta
        .get("duration_s")
        .map(Value::to_string)
        .unwrap_or_else(|| "None".to_string());
    let _ = writeln!(stdout, "status  {status} exit={exit_code} duration={dur}s");
    if let Some(wait) = live_wait(&meta, node) {
        let _ = writeln!(stdout, "wait    {wait}");
    }
    if let Some(sha) = meta["revision"]["sha"].as_str() {
        // a deployed copy is no git checkout: what the deploy wrote is the build it ran
        let _ = writeln!(stdout, "build   {sha:.12} dirty={}", meta["revision"]["dirty"]);
    } else if let Some(git) = meta.get("git").and_then(Value::as_object) {
        let short = git.get("short").and_then(Value::as_str).unwrap_or("None");
        let branch = git.get("branch").and_then(Value::as_str).unwrap_or("None");
        let dirty = git.get("dirty").map(Value::to_string).unwrap_or_else(|| "None".into());
        let behind = git.get("behind").map(Value::to_string).unwrap_or_else(|| "None".into());
        let _ = writeln!(stdout, "git     {short} {branch} dirty={dirty} behind={behind}");
    }
    if let Some(versions) = meta["versions"]["python_packages"].as_object()
        && !versions.is_empty()
    {
        let text = versions.iter().map(|(name, v)| format!("{name}={}", display_value(Some(v))))
            .collect::<Vec<_>>().join(" ");
        let _ = writeln!(stdout, "versions {text}");
    }
    if let Some(argv) = meta
        .get("cmd")
        .and_then(|c| c.get("argv"))
        .and_then(Value::as_array)
    {
        let joined: Vec<&str> = argv.iter().filter_map(Value::as_str).collect();
        let _ = writeln!(stdout, "argv    {}", joined.join(" "));
    }
    let summary = display_value(meta.get("summary"));
    if !summary.is_empty() {
        let _ = writeln!(stdout, "summary {summary}");
    }
    let mut files: Vec<String> = fs::read_dir(run_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    files.sort();
    let _ = writeln!(stdout, "files   {}", files.join(", "));
    let console = run_dir.join("console.log");
    if tail > 0 && console.is_file()
        && let Ok(mut file) = fs::File::open(console)
        && let Ok(text) = console_tail(&mut file, tail)
    {
        let _ = writeln!(stdout, "\n--- console.log (last {tail}) ---");
        let _ = writeln!(stdout, "{}", text.strip_suffix('\n').unwrap_or(&text));
    }
    EXIT_OK
}

pub fn exec_logs(
    ctx: &Ctx,
    verb_args: &[String],
    passthrough: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let mut rest: Vec<String> = verb_args.to_vec();
    rest.extend(passthrough.iter().cloned());

    let sub = rest.first().map(String::as_str).unwrap_or("");
    if ctx.json && !matches!(sub, "list" | "last") {
        return emit_error(
            true,
            EXIT_USAGE,
            None,
            "logs supports global --json for list and last; other subcommands are text-only",
            None,
            stderr,
        );
    }

    match sub {
        "root" if rest.len() == 1 => {
            let _ = writeln!(stdout, "{}", log_root(&ctx.repo).display());
            return EXIT_OK;
        }
        "du" if rest.len() == 1 => {
            let root = log_root(&ctx.repo);
            if !root.is_dir() {
                let _ = writeln!(stdout, "{} does not exist", root.display());
                return EXIT_OK;
            }
            let mut dirs: Vec<PathBuf> = fs::read_dir(&root)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            let mut total = 0u64;
            for wf in dirs {
                let sz = dir_size(&wf);
                total = total.saturating_add(sz);
                let count = fs::read_dir(&wf)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
                    .count();
                let name = wf.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let _ = writeln!(
                    stdout,
                    "{name:<20} {:>10}  {count:>4} entries",
                    human_bytes(sz)
                );
            }
            let _ = writeln!(stdout, "{:<20} {:>10}", "TOTAL", human_bytes(total));
            return EXIT_OK;
        }
        "count" => return exec_count(ctx, &rest[1..], stdout, stderr),
        "list" => return fleet::list(ctx, &rest, stdout, stderr),
        "prune" => return retention::prune(ctx, &rest, stdout, stderr),
        "fetch" => return fleet::fetch(ctx, &rest, stdout, stderr),
        "tail" => return fleet::tail(ctx, &rest, stdout, stderr),
        "last" | "show" => return exec_show(ctx, &rest, stdout, stderr),
        _ => {}
    }

    maintenance::execute(ctx,&rest,stdout,stderr)
}

fn exec_count(
    ctx: &Ctx,
    args: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let mut workflow: Option<String> = None;
    let mut expect: Option<usize> = None;
    let mut before: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--expect" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    return emit_error(ctx.json, EXIT_USAGE, None, "--expect needs an integer", None, stderr);
                };
                expect = Some(val);
                i += 2;
            }
            tok if tok.starts_with("--expect=") => {
                let Some(val) = tok.strip_prefix("--expect=").and_then(|s| s.parse::<usize>().ok()) else {
                    return emit_error(ctx.json, EXIT_USAGE, None, "--expect needs an integer", None, stderr);
                };
                expect = Some(val);
                i += 1;
            }
            "--before" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    return emit_error(ctx.json, EXIT_USAGE, None, "--before needs an integer", None, stderr);
                };
                before = Some(val);
                i += 2;
            }
            tok if tok.starts_with("--before=") => {
                let Some(val) = tok.strip_prefix("--before=").and_then(|s| s.parse::<usize>().ok()) else {
                    return emit_error(ctx.json, EXIT_USAGE, None, "--before needs an integer", None, stderr);
                };
                before = Some(val);
                i += 1;
            }
            tok if tok.starts_with('-') => {
                return emit_error(ctx.json, EXIT_USAGE, None, &format!("unknown logs count option '{tok}'"), None, stderr);
            }
            tok => {
                if workflow.is_some() {
                    return emit_error(ctx.json, EXIT_USAGE, None, "logs count takes one workflow", None, stderr);
                }
                workflow = Some(tok.to_string());
                i += 1;
            }
        }
    }
    let Some(wf) = workflow else {
        return emit_error(ctx.json, EXIT_USAGE, None, "logs count requires <workflow>", None, stderr);
    };
    let n = count_launches(&ctx.repo, &wf);
    let Some(exp) = expect else {
        let _ = writeln!(stdout, "{n}");
        return EXIT_OK;
    };
    let Some(bef) = before else {
        let _ = writeln!(
            stderr,
            "logs count: --expect needs --before <count from `logs count` taken before the launches>; without it the comparison is against the all-time total"
        );
        return EXIT_USAGE;
    };
    let got = n as i128 - bef as i128;
    let ok = got == exp as i128;
    let verdict = if ok {
        "OK"
    } else {
        "MISMATCH — STOP, investigate before more motion"
    };
    let _ = writeln!(
        stdout,
        "reconcile {wf}: launched {exp}, index gained {got} ({bef} -> {n}) — {verdict}"
    );
    if ok { EXIT_OK } else { EXIT_TOOL_FAILED }
}

fn exec_show(
    ctx: &Ctx,
    rest: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let last = rest[0] == "last";
    let mut target = None;
    let mut tail = 40usize;
    let mut json_flag = ctx.json;
    let mut args = rest[1..].iter().map(String::as_str);
    while let Some(arg) = args.next() {
        if arg == "--tail" || arg.starts_with("--tail=") {
            let value = arg.strip_prefix("--tail=").or_else(|| args.next());
            let Some(count) = value.and_then(|s| s.parse().ok()) else {
                return emit_error(ctx.json, EXIT_USAGE, None, "--tail needs a nonnegative integer", None, stderr);
            };
            tail = count;
        } else if arg == "--json" && last {
            json_flag = true;
        } else if arg.starts_with('-') || target.is_some() {
            if last {
                return emit_error(ctx.json, EXIT_USAGE, None, &format!("unexpected logs last argument '{arg}'"), None, stderr);
            }
            return emit_error(ctx.json, EXIT_USAGE, None, &format!("unexpected logs show argument '{arg}'"), None, stderr);
        } else {
            target = Some(arg);
        }
    }
    if !last {
        if let Some(id) = target && let Some(dir) = find_local_run(&ctx.repo, id) {
            return show_local_run(&dir, tail, &ctx.node, stdout);
        }
        return match target {
            Some(id) => fleet::missing(ctx, id, tail, stdout, stderr),
            None => emit_error(ctx.json, EXIT_USAGE, None, "logs show needs a run id", None, stderr),
        };
    }
    let Some(row) = index_runs(&ctx.repo, target).pop() else {
        let _ = writeln!(
            stderr,
            "no runs indexed for {} on {}",
            target.unwrap_or("any workflow"),
            ctx.node
        );
        return EXIT_TOOL_FAILED;
    };
    if json_flag {
        let _ = writeln!(stdout, "{}", json_pretty(&Value::Object(row)));
        return EXIT_OK;
    }
    let Some(run_id) = row.get("run_id").and_then(Value::as_str) else {
        return EXIT_TOOL_FAILED;
    };
    if let Some(dir) = find_local_run(&ctx.repo, run_id) {
        return show_local_run(&dir, tail, &ctx.node, stdout);
    }
    // Pruned records and fetched/remote logs use the same lookup as logs show.
    fleet::missing(ctx, run_id, tail, stdout, stderr)
}
