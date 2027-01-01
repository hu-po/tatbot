//! Fleet log reads run the same front end on each owner, including its source
//! fallback. Keep failed nodes visible even when the caller consumes JSON.
use super::{display_value, find_local_run, fmt_row, index_runs, log_root, resolve_status};
use crate::{
    Ctx, EXIT_USAGE, gates, json_pretty,
    nodes::{self, NodeMap},
    options, shell_join,
};
use clap::Parser;
use regex::Regex;
use serde_json::Value;
use std::{
    env, fs,
    io::Write,
    path::{Component, Path},
    process::Command,
    sync::LazyLock,
    thread,
};

static RUN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[0-9]{8}T[0-9]{6}Z-([a-z0-9][a-z0-9_.-]*)-[0-9a-f]{4}$").unwrap()
});
const SSH: &[&str] = &[
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "StrictHostKeyChecking=accept-new",
];

pub(super) fn node_of(id: &str) -> Option<&str> {
    Some(RUN.captures(id)?.get(1)?.as_str())
}
fn component(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with(['-', '.'])
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}
fn target<'a>(map: &'a NodeMap, node: &'a str) -> &'a str {
    nodes::ssh_target(map, node)
        .filter(|v| !v.is_empty())
        .unwrap_or(node)
}
fn remote(map: &NodeMap, node: &str, args: &[String]) -> (i32, String) {
    read_remote(map, node, args, None)
}

// A single owner read must not fan out again on that node. Simulator lanes
// keep their logs under the mounted workspace, outside the host's log index.
pub(crate) fn read_remote(
    map: &NodeMap,
    node: &str,
    args: &[String],
    log_root: Option<&str>,
) -> (i32, String) {
    if !component(node) || target(map, node).starts_with('-') {
        return (EXIT_USAGE, format!("invalid node '{node}'"));
    }
    let dir = map
        .get(node)
        .and_then(|r| r.checkout.as_deref())
        .filter(|v| !v.is_empty())
        .unwrap_or("~/tatbot");
    let root = log_root
        .map(|dir| format!("TATBOT_LOG_ROOT={} ", nodes::shell_quote(dir)))
        .unwrap_or_default();
    let script = format!(
        "{root}TATBOT_LOG_LOCAL=1 {}/scripts/tatbot logs {}",
        nodes::quote_remote(dir),
        shell_join(args)
    );
    if args.first().is_some_and(|s| s == "tail") {
        // Follow streams directly to the caller's terminal, without a
        // deadline or an ever-growing in-memory capture.
        return match Command::new("ssh")
            .arg("-t")
            .args(SSH)
            .args([target(map, node), &script])
            .status()
        {
            Ok(status) => (status.code().unwrap_or(255), String::new()),
            Err(e) => (255, format!("{node}: unreachable ({e})")),
        };
    }
    let p = Command::new("timeout")
        .args(["60", "ssh", "-n"])
        .args(SSH)
        .args([target(map, node), &script])
        .output();
    match p {
        Err(e) => (255, format!("{node}: unreachable ({e})")),
        Ok(p) => {
            let code = p.status.code().unwrap_or(255);
            let text = if p.stdout.is_empty() {
                p.stderr
            } else {
                p.stdout
            };
            (
                if code == 124 { 255 } else { code },
                String::from_utf8_lossy(&text).into_owned(),
            )
        }
    }
}

#[derive(Parser)]
#[command(name = "tatbot logs list")]
struct Listing {
    workflow: Option<String>,
    #[arg(short = 'n', long = "limit", default_value_t = 20)]
    limit: usize,
    #[arg(long)]
    status: Option<String>,
    #[arg(long)]
    json: bool,
    #[arg(long = "node")]
    nodes: Vec<String>,
    #[arg(long)]
    all_nodes: bool,
}

fn wanted(ctx: &Ctx, map: &NodeMap, asked: &Listing) -> (Vec<String>, Vec<String>) {
    if !asked.all_nodes {
        return (asked.nodes.clone(), vec![]);
    }
    if let Ok(raw) = env::var("TATBOT_NODES")
        && !raw.is_empty()
    {
        return (raw.split_whitespace().map(String::from).collect(), vec![]);
    }
    let mut names = options::Targets::new(&ctx.repo, map).order;
    for path in [
        ctx.repo.join("config/runlog.json"),
        gates::expand_tilde("~/.config/tatbot/runlog.json"),
    ] {
        if let Ok(bytes) = fs::read(path)
            && let Ok(config) = serde_json::from_slice::<Value>(&bytes)
            && let Some(rows) = config["nodes"].as_array()
        {
            names = if rows.is_empty() {
                options::Targets::new(&ctx.repo, map).order
            } else {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            };
        }
    }
    names
        .into_iter()
        .partition(|name| map.get(name).is_none_or(|row| !row.roles.is_empty()))
}

fn sweep(ctx: &Ctx, list: &Listing, out: &mut dyn Write, err: &mut dyn Write) -> (i32, Vec<Value>) {
    let map = nodes::load_nodes(&ctx.repo);
    let (names, retired) = wanted(ctx, &map, list);
    let mut args = vec!["list".to_owned()];
    args.extend(list.workflow.clone());
    args.extend(["-n".to_owned(), list.limit.to_string()]);
    if let Some(filter) = &list.status {
        args.extend(["--status".into(), filter.clone()])
    }
    if list.json {
        args.push("--json".into())
    }
    let mut exit = 0;
    let mut rows = Vec::new();
    let entries: Vec<_> = names.iter().filter(|name| **name != ctx.node).collect();
    // Bound resource use for a user-supplied, repeatedly specified --node.
    for chunk in entries.chunks(32) {
        thread::scope(|scope| {
            let fetch = |name: &str| remote(&map, name, &args);
            let handles = chunk
                .iter()
                .map(|name| (name, scope.spawn(move || fetch(name))))
                .collect::<Vec<_>>();
            for (name, handle) in handles {
                let (mut code, text) = handle.join().unwrap_or((255, "unreachable".into()));
                if !list.json {
                    let _ = writeln!(
                        out,
                        "--- {name} ---\n{}",
                        if text.trim().is_empty() {
                            "(no runs)"
                        } else {
                            text.trim_end()
                        }
                    );
                } else if code == 0 {
                    match serde_json::from_str::<Vec<Value>>(&text) {
                        Ok(data) => rows.extend(data),
                        Err(_) => code = 1,
                    }
                }
                if code != 0 {
                    let _ = writeln!(err, "{name}: listing failed (exit {code})");
                    if exit == 0 {
                        exit = code
                    }
                }
            }
        });
    }
    let note = "retired: no roles in config/nodes.json; not swept — `logs show <run-id>` still resolves its runs";
    for name in retired {
        if list.json {
            let _ = writeln!(err, "{name}: {note}");
        } else {
            let _ = writeln!(out, "--- {name} ---\n({note})");
        }
    }
    if !names.is_empty() && !list.json {
        let _ = writeln!(out, "--- {} (local) ---", ctx.node);
    }
    (exit, rows)
}

pub(super) fn list(ctx: &Ctx, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let mut list = match Listing::try_parse_from(args) {
        Ok(v) => v,
        Err(e) if ctx.json => {
            return crate::emit_error(true, EXIT_USAGE, None, &e.to_string(), None, err);
        }
        Err(e) => {
            let _ = write!(err, "{e}");
            return e.exit_code();
        }
    };
    list.json |= ctx.json;
    let (code, mut rows) = if list.all_nodes || !list.nodes.is_empty() {
        sweep(ctx, &list, out, err)
    } else {
        (0, Vec::new())
    };
    let mut local = index_runs(&ctx.repo, list.workflow.as_deref());
    if let Some(filter) = list.status {
        local.retain(|r| resolve_status(r, &ctx.node).starts_with(&filter))
    }
    if list.limit > 0 && local.len() > list.limit {
        local = local.split_off(local.len() - list.limit)
    }
    if list.json {
        rows.extend(local.into_iter().map(Value::Object));
        let _ = writeln!(out, "{}", json_pretty(&Value::Array(rows)));
    } else if local.is_empty() {
        let _ = writeln!(out, "(no runs indexed)");
    } else {
        for row in local {
            let _ = writeln!(out, "{}", fmt_row(&row, &ctx.node));
        }
    }
    code
}

fn parse<T: Parser>(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Result<T, i32> {
    T::try_parse_from(args).map_err(|e| {
        let code = e.exit_code();
        if code == 0 {
            let _ = write!(out, "{e}");
        } else {
            let _ = write!(err, "{e}");
        }
        code
    })
}

pub(super) fn missing(
    ctx: &Ctx,
    id: &str,
    tail: usize,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    if let Some(row) = index_runs(&ctx.repo, None)
        .into_iter()
        .find(|r| r.get("run_id").and_then(Value::as_str) == Some(id))
        && row.get("status").and_then(Value::as_str) == Some("pruned")
    {
        let _ = writeln!(
            out,
            "{id}: pruned {} — data deleted by retention, record kept",
            display_value(row.get("pruned_at"))
        );
        if let Some(workflow) = row.get("workflow").and_then(Value::as_str)
            && component(workflow)
            && component(id)
            && let Ok(text) = fs::read_to_string(
                log_root(&ctx.repo)
                    .join(workflow)
                    .join(".pruned")
                    .join(format!("{id}.meta.json")),
            )
        {
            let _ = writeln!(out, "{text}");
        }
        return 0;
    }
    if let Some(node) = node_of(id)
        && node != ctx.node
        && env::var_os("TATBOT_LOG_LOCAL").is_none()
    {
        let (code, text) = remote(
            &nodes::load_nodes(&ctx.repo),
            node,
            &["show".into(), id.into(), "--tail".into(), tail.to_string()],
        );
        let _ = writeln!(out, "{}", text.trim_end());
        return code;
    }
    let _ = writeln!(err, "{id}: not found on {}", ctx.node);
    1
}

#[derive(Parser)]
#[command(name = "tatbot logs fetch")]
struct Fetch {
    run_id: String,
    #[arg(long)]
    node: Option<String>,
    #[arg(long)]
    all: bool,
}

pub(super) fn fetch(ctx: &Ctx, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let fetch: Fetch = match parse(args, out, err) {
        Ok(v) => v,
        Err(code) => return code,
    };
    let id = &fetch.run_id;
    let Some(node) = fetch
        .node
        .as_deref()
        .or_else(|| node_of(id))
        .filter(|v| *v != ctx.node)
    else {
        let _ = writeln!(err, "run is already local");
        return 1;
    };
    let map = nodes::load_nodes(&ctx.repo);
    let host = target(&map, node);
    if !component(id) || !component(node) || host.starts_with('-') {
        let _ = writeln!(err, "invalid run id or node");
        return EXIT_USAGE;
    }
    let dest = log_root(&ctx.repo).join(".remote").join(node);
    if let Err(e) = fs::create_dir_all(&dest) {
        let _ = writeln!(err, "{}: {e}", dest.display());
        return 1;
    }
    let (code, text) = remote(&map, node, &["root".into()]);
    let root = if code == 0 {
        text.trim().lines().next_back().unwrap_or("~/tatbot-logs")
    } else {
        "~/tatbot-logs"
    };
    let mut cmd = vec!["rsync", "-a", "-H", "--partial", "--info=progress2"];
    if nodes::roles_of(&map, node).iter().any(|r| r == "ros") {
        cmd.push("--bwlimit=5000")
    }
    if !fetch.all {
        cmd.extend([
            "--exclude=poe/",
            "--exclude=rs/",
            "--exclude=*.rrd",
            "--exclude=*.z16",
            "--exclude=*.jpg",
            "--exclude=*.png",
            "--exclude=*.mp4",
        ])
    }
    let transport = format!("ssh {}", SSH.join(" "));
    let source = format!("{host}:{root}/*/{id}*/");
    let into = format!("{}/", dest.join(id).display());
    cmd.extend(["-e", &transport, &source, &into]);
    let _ = writeln!(out, "{}", cmd.join(" "));
    run(&cmd, err)
}

fn run(argv: &[&str], err: &mut dyn Write) -> i32 {
    match Command::new(argv[0]).args(&argv[1..]).status() {
        Ok(p) => p.code().unwrap_or(1),
        Err(e) => {
            let _ = writeln!(err, "{}: {e}", argv[0]);
            1
        }
    }
}

#[derive(Parser)]
#[command(name = "tatbot logs tail")]
struct Tail {
    run_id: String,
    #[arg(short = 'f', long)]
    follow: bool,
    #[arg(short = 'n', default_value_t = 40)]
    lines: usize,
    #[arg(long, default_value = "console.log")]
    file: String,
}
pub(super) fn tail(ctx: &Ctx, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let t: Tail = match parse(args, out, err) {
        Ok(v) => v,
        Err(code) => return code,
    };
    let id = &t.run_id;
    let Some(dir) = find_local_run(&ctx.repo, id) else {
        if let Some(node) = node_of(id)
            && node != ctx.node
        {
            let _ = writeln!(
                err,
                "run is on {node}; ssh {node} and tail there, or 'tatbot-logs fetch {id}'"
            );
        } else {
            let _ = writeln!(err, "{id}: not found");
        }
        return 1;
    };
    let path = dir.join(&t.file);
    if !Path::new(&t.file)
        .components()
        .all(|v| matches!(v, Component::Normal(_) | Component::CurDir))
        || !path.is_file()
    {
        let _ = writeln!(err, "{} does not exist", path.display());
        return 1;
    }
    let mut args = vec!["tail", "-n"];
    let count = t.lines.to_string();
    args.push(&count);
    if t.follow {
        args.push("-f")
    }
    let text = path.to_string_lossy();
    args.extend(["--", &text]);
    run(&args, err)
}
