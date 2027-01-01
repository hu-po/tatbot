use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::completion;
use crate::gates;
use crate::ink;
use crate::logs;
use crate::nodes::{self, NodeMap};
use crate::profiles;
use crate::registry::{self, Plan, Verb};
use crate::status;
use crate::tool_sync;
use crate::tools;
use crate::track;
use crate::{
    Ctx, EXIT_GATE_REFUSED, EXIT_OK, EXIT_TOOL_FAILED, EXIT_USAGE, json_pretty, shell_join,
};

pub fn effective_output_at(repo: &Path, verb: &Verb, verb_args: &[String]) -> &'static str {
    match (verb.noun, verb.verb) {
        ("logs", "") => match verb_args.first().map(String::as_str) {
            Some("list") | Some("last") => "json",
            _ => "text",
        },
        ("schema", "") => {
            let md = verb_args
                .iter()
                .any(|a| a == "--md" || a == "--disposition");
            let check = verb_args
                .iter()
                .any(|a| a == "--check" || a.starts_with("--check="));
            if md && !check { "text" } else { "json" }
        }
        ("ros", "draw") => {
            if crate::ros_plans::is_readonly_draw(repo, verb, verb_args) {
                "json"
            } else {
                "text"
            }
        }
        ("ros", "setup") => {
            if crate::ros_plans::is_readonly_setup(repo, verb, verb_args) {
                "json"
            } else {
                "text"
            }
        }
        _ => verb.output,
    }
}

pub fn build_plan(
    ctx: &Ctx,
    verb: &Verb,
    verb_args: &[String],
    passthrough: &[String],
    nmap: &NodeMap,
) -> Result<Plan, (i32, String)> {
    if (verb.noun, verb.verb) == ("ink", "status") {
        if !passthrough.is_empty() {
            return Err((EXIT_USAGE, "ink status takes its flags before --".into()));
        }
        if ctx.dry_run {
            ink::status_args(verb_args).map_err(|e| (EXIT_USAGE, e))?;
        }
    }
    if (verb.noun, verb.verb) == ("track", "status") {
        track::parse_status_args(verb_args, passthrough).map_err(|e| (EXIT_USAGE, e))?;
    }
    if matches!((verb.noun,verb.verb),("body","audit"|"bootstrap")) && !ctx.dry_run {
        let ns=crate::options::parse(verb,verb_args)?;
        return py_plan(ctx,"scripts/lib/tatbot_cli/_collect.py",&[verb.verb.into(), if ctx.json{"json"}else{"text"}.into(),ns.to_string()],&[]);
    }
    if verb.native || matches!((verb.noun,verb.verb),("body","audit"|"bootstrap")) {
        return Ok(Plan {
            kind: "native".to_string(),
            argv: Vec::new(),
            cwd: None,
            env: BTreeMap::new(),
            notes: Vec::new(),
        });
    }
    match (verb.noun, verb.verb) {
        ("check", "") => exec_plan(vec![ctx.repo_path("scripts/check")], verb_args, passthrough),
        ("node", "run") => build_node_run_plan(verb_args, passthrough, nmap),
        ("estop", "check") => py_plan(ctx, "scripts/estop_check.py", verb_args, passthrough),
        ("tool", "sync") => Ok(Plan {
            kind: "native".to_string(),
            argv: Vec::new(),
            cwd: None,
            env: BTreeMap::new(),
            notes: Vec::new(),
        }),
        ("tool", "urdf") => py_plan(ctx, "scripts/gen_tool_urdf.py", verb_args, passthrough),
        ("ink", sub) => build_ink_plan(ctx, sub, verb_args, passthrough),
        ("vision", "capture") => py_plan(ctx, "scripts/vision_capture.py", verb_args, passthrough),
        ("vision", "d") => {
            let mut plan = exec_plan(vec![ctx.repo_path("rust/target/release/tatbot-visiond")], verb_args, passthrough)?;
            plan.notes.push("built by `cargo build --release --features rerun` (scripts/check rust builds without the release profile)".into());
            Ok(plan)
        }
        ("inkmap", "dev" | "replay-prepare" | "resolve") => {
            crate::artwork_tools::inkmap(ctx, verb, verb_args, passthrough)
        }
        ("drawingbot", _) => crate::artwork_tools::drawingbot(ctx, verb, verb_args),
        (noun, _) if crate::direct::owns(noun) => crate::direct::plan(ctx, verb, verb_args),
        ("vision" | "mcp" | "inkmap" | "inkgen" | "body", _) => crate::workers::build(ctx,verb,verb_args,passthrough,nmap),
        ("ros", "compile") => crate::artwork::plan(ctx, verb_args),
        ("ros", "drawn") => crate::artwork::drawn(ctx, verb_args),
        ("ros", "turn") => {
            if std::env::var_os("TATBOT_ROS_LANE").is_some_and(|lane| !lane.is_empty()) {
                return Err((EXIT_USAGE, "a sim lane has no rig turn".into()));
            }
            crate::ros_plans::plan(ctx, verb, verb_args, passthrough)
        }
        ("ros", "stop-report") => {
            let mut pos = Vec::new();
            for arg in verb_args {
                if arg.starts_with('-') {
                    return Err((EXIT_USAGE, format!("tatbot ros stop-report: unrecognized argument {arg}")));
                }
                pos.push(arg.clone());
            }
            if pos.len() != 2 {
                return Err((
                    EXIT_USAGE,
                    "tatbot ros stop-report: expected two arguments: draw stack".into(),
                ));
            }
            py_plan(ctx, "ros/tatbot_bringup/scripts/stop_report.py", &pos, passthrough)
        }
        ("ros", _) => crate::ros_plans::plan(ctx, verb, verb_args, passthrough),
        ("track", _) => crate::workers::build(ctx,verb,verb_args,passthrough,nmap),
        _ => {
            #[cfg(tatbot_private_nouns)]
            if let Some(res) = crate::private_nouns::build_private_plan(ctx, verb, verb_args, passthrough) {
                return res;
            }
            Err((
                EXIT_USAGE,
                format!("unsupported verb plan: {}", verb.full_name()),
            ))
        }
    }
}

// Absolute entry points leave relative paths in the caller's working directory.
pub(crate) fn exec_plan(
    mut argv: Vec<String>,
    verb_args: &[String],
    passthrough: &[String],
) -> Result<Plan, (i32, String)> {
    argv.extend_from_slice(verb_args);
    argv.extend_from_slice(passthrough);
    Ok(Plan {
        kind: "exec".to_string(),
        argv,
        cwd: None,
        env: BTreeMap::new(),
        notes: Vec::new(),
    })
}

pub(crate) fn py_plan(
    ctx: &Ctx,
    rel_script: &str,
    verb_args: &[String],
    passthrough: &[String],
) -> Result<Plan, (i32, String)> {
    exec_plan(vec!["python3".into(), ctx.repo_path(rel_script)], verb_args, passthrough)
}

fn build_ink_plan(
    ctx: &Ctx,
    sub: &str,
    args: &[String],
    rest: &[String],
) -> Result<Plan, (i32, String)> {
    const EDIT: &[&str] = &["load", "dump", "bottle", "cartridge", "caps", "reconcile", "weigh"];
    let usage = |s: &str| (EXIT_USAGE, s.to_owned());
    let mut argv = Vec::new();
    match sub {
        "" | "edit" => {
            if !args.is_empty() {
                return Err(usage("use ink status, mise-en-place, edit --, sync or ink -- <command>"));
            }
            let command = rest.first().ok_or_else(|| usage("missing ink command after --"))?;
            if sub == "edit" && matches!(command.as_str(), "-h" | "--help") {
                return Ok(Plan {
                    kind: "native".to_string(),
                    argv: Vec::new(),
                    cwd: None,
                    env: BTreeMap::new(),
                    notes: Vec::new(),
                });
            }
            let edits = EDIT.contains(&command.as_str());
            if edits != (sub == "edit") {
                return Err(usage("only ink edit -- accepts commands that change inventory or the ledger"));
            }
            if command == "sync" {
                return Err(usage("sync reaches other nodes, use ink sync"));
            }
        }
        "sync" => {
            if args.is_empty() || args.iter().any(|s| s.starts_with('-')) {
                return Err(usage("ink sync requires one or more nodes"));
            }
            argv.push("sync".into());
            argv.extend_from_slice(args);
        }
        "mise-en-place" => {
            let command = match args {
                [] => "mise-en-place",
                [flag, _, ..] if flag == "--strokes" => "plan",
                _ => return Err(usage("expected --strokes MM,S[,INK] ... or -- followed by checklist flags")),
            };
            argv.push(command.into());
            if let Some(tool) = &ctx.ee_tool {
                argv.extend(["--ee-tool".into(), tool.clone()]);
            }
            argv.extend_from_slice(args);
        }
        _ => return Err(usage("unknown ink command")),
    }
    let mut plan = py_plan(ctx, "scripts/ink.py", &argv, rest)?;
    if sub == "sync" {
        plan.notes.push(format!(
            "scp from {} (BatchMode, 8 s timeout)",
            args.join(", ")
        ));
    }
    Ok(plan)
}

fn build_node_run_plan(
    verb_args: &[String],
    passthrough: &[String],
    nmap: &NodeMap,
) -> Result<Plan, (i32, String)> {
    let Some(node_arg) = verb_args.first() else {
        return Err((EXIT_USAGE, "node run requires a <node> argument".to_string()));
    };
    let Some(resolved) = nodes::resolve_node(nmap, node_arg) else {
        let known: Vec<&str> = nmap.keys().map(String::as_str).collect();
        return Err((
            EXIT_USAGE,
            format!("unknown node {node_arg} (known: {})", known.join(", ")),
        ));
    };
    let Some(target) = nodes::ssh_target(nmap, &resolved) else {
        return Err((
            EXIT_USAGE,
            format!("{resolved} has no configured ssh target"),
        ));
    };
    let rec = &nmap[&resolved];
    let checkout = if rec.checkout_explicit_null {
        None
    } else {
        Some(rec.checkout.as_deref().unwrap_or("~/tatbot"))
    };
    let cd = checkout
        .map(|c| format!("cd {} && ", nodes::quote_remote(c)))
        .unwrap_or_default();
    let where_desc = match checkout {
        Some(c) => format!("{resolved}'s checkout {c}"),
        None => format!("{resolved}'s home directory (it has no checkout)"),
    };
    let mut cmd_tokens: Vec<String> = verb_args[1..].to_vec();
    cmd_tokens.extend(passthrough.iter().cloned());
    if cmd_tokens.is_empty() {
        return Ok(Plan {
            kind: "exec".to_string(),
            argv: vec![
                "ssh".to_string(),
                "-t".to_string(),
                target.to_string(),
                format!("{cd}exec bash -l"),
            ],
            cwd: None,
            env: BTreeMap::new(),
            notes: vec![format!(
                "no command given: an interactive login shell in {where_desc}"
            )],
        });
    }
    let mut notes = Vec::new();
    if checkout.is_none() {
        notes.push(format!("runs in {where_desc}"));
    }
    Ok(Plan {
        kind: "exec".to_string(),
        argv: vec![
            "ssh".to_string(),
            "-o".to_string(),
            "BatchMode=yes".to_string(),
            target.to_string(),
            format!("{cd}{}", shell_join(&cmd_tokens)),
        ],
        cwd: None,
        env: BTreeMap::new(),
        notes,
    })
}

pub fn exec_native(
    ctx: &Ctx,
    verb: &Verb,
    verb_args: &[String],
    passthrough: &[String],
    nmap: &NodeMap,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    match (verb.noun, verb.verb) {
        ("ink", "edit") => {
            let _ = writeln!(
                stdout,
                "usage: tatbot ink edit -- <subcommand> …        (mutates-config; commit the result)\n\n  load <slot> <ink_id> --ul <n> [--bottle <id>] [--cap-stock <id>]   put ink in a cap → palette_load.yaml + cap.fill\n  dump <slot>                                     empty a cap → palette_load.yaml + cap.dump\n  bottle add <id> --ink <ink_id> --ml <n> | open <id> | retire <id>   → inventory.yaml\n  cartridge add|fit|count|retire <id> [n]         needle cartridges → inventory.yaml\n  caps count <id> <n>                             blank caps → inventory.yaml\n  weigh <slot|bottle_id> <grams> --when before|after   one `weigh` ledger event (the input of `ink -- fit`)\n  reconcile [--write]                             ledger use vs palette_load.yaml; --write folds it in\n\n`tatbot ink edit -- <subcommand> --help` shows that subcommand's options (ink.py validates them).\nReads are `tatbot ink status`; anything else ink.py offers is `tatbot ink -- …`."
            );
            EXIT_OK
        }
        ("node", "list") => exec_node_list(ctx, verb_args, nmap, stdout, stderr),
        ("tool", "list") => exec_tool_list(ctx, stdout),
        ("tool", "show") => tools::exec_tool_show(ctx, verb_args, passthrough, stdout, stderr),
        ("tool", "sync") => tool_sync::exec_tool_sync(ctx, verb_args, stdout, stderr),
        ("track", "status") => track::exec_status(ctx, verb_args, passthrough, stdout, stderr),
        ("ink", "status") => ink::exec_status(ctx, verb_args, stdout, stderr),
        ("profile", "list") => exec_profile_list(ctx, stdout),
        ("profile", "show") => exec_profile_show(ctx, verb_args, stdout, stderr),
        ("profile", "check") => exec_profile_check(ctx, verb_args, stdout, stderr),
        ("schema", "") => exec_schema(ctx, verb_args, nmap, stdout, stderr),
        ("completion", "bash") => exec_completion_bash(&ctx.repo, nmap, stdout),
        ("status", "") => status::exec_status(ctx, verb, verb_args, nmap, stdout, stderr),
        ("logs", "") => logs::exec_logs(ctx, verb_args, passthrough, stdout, stderr),
        _ => {
            #[cfg(tatbot_private_nouns)]
            if let Some(code) = crate::private_nouns::exec_private_native(ctx, verb, stdout, stderr) {
                return code;
            }
            let _ = writeln!(stderr, "tatbot: native handler missing for {}", verb.full_name());
            EXIT_TOOL_FAILED
        }
    }
}

fn exec_node_list(
    ctx: &Ctx,
    verb_args: &[String],
    nmap: &NodeMap,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    if let Some(name) = verb_args.first() {
        let Some(resolved) = nodes::resolve_node(nmap, name) else {
            let known: Vec<&str> = nmap.keys().map(String::as_str).collect();
            return crate::emit_error(
                ctx.json,
                EXIT_USAGE,
                None,
                &format!("unknown node {name} (known: {})", known.join(", ")),
                None,
                stderr,
            );
        };
        let mut obj = Map::new();
        obj.insert(resolved.clone(), nmap[&resolved].raw.clone());
        let _ = writeln!(stdout, "{}", json_pretty(&Value::Object(obj)));
        return EXIT_OK;
    }
    if ctx.json {
        let mut obj = Map::new();
        for (n, rec) in nmap {
            obj.insert(n.clone(), rec.raw.clone());
        }
        let _ = writeln!(stdout, "{}", json_pretty(&Value::Object(obj)));
        return EXIT_OK;
    }
    for (n, rec) in nmap {
        let me = if n == &ctx.node { " (this node)" } else { "" };
        let ssh = rec.ssh.as_deref().unwrap_or("");
        let arch = rec.arch.as_deref().unwrap_or("");
        let _ = writeln!(
            stdout,
            "{n:<11} {ssh:<24} {arch:<8} {}{me}",
            rec.roles.join(", ")
        );
    }
    EXIT_OK
}

fn exec_tool_list(ctx: &Ctx, stdout: &mut dyn Write) -> i32 {
    let tools = gates::known_tools(&ctx.repo);
    if ctx.json {
        let _ = writeln!(
            stdout,
            "{}",
            json!({ "schema": "tatbot.tools/1", "tools": tools })
        );
    } else {
        for t in tools {
            let _ = writeln!(stdout, "{t}");
        }
    }
    EXIT_OK
}

fn exec_profile_list(ctx: &Ctx, stdout: &mut dyn Write) -> i32 {
    let mut rows = Vec::new();
    for name in profiles::available(&ctx.repo) {
        let status = match profiles::load_profile(&ctx.repo, Some(&name)) {
            Ok(p) => {
                if profiles::hardware_errors(&ctx.repo, &p).is_empty() {
                    "hardware".to_string()
                } else {
                    "synthetic/incomplete".to_string()
                }
            }
            Err(e) => format!("INVALID: {e}"),
        };
        rows.push((name, status));
    }
    if ctx.json {
        let list: Vec<Value> = rows
            .iter()
            .map(|(n, s)| json!({ "name": n, "status": s }))
            .collect();
        let _ = writeln!(
            stdout,
            "{}",
            json!({ "schema": "tatbot.profiles/1", "profiles": list })
        );
    } else {
        for (n, s) in rows {
            let _ = writeln!(stdout, "{n:<16} {s}");
        }
    }
    EXIT_OK
}

fn exec_profile_show(
    ctx: &Ctx,
    verb_args: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let stated = verb_args.first().map(String::as_str);
    let p = match profiles::load_profile(&ctx.repo, stated) {
        Ok(p) => p,
        Err(e) => {
            return crate::emit_error(ctx.json, EXIT_USAGE, None, &format!("profile: {e}"), None, stderr);
        }
    };
    if ctx.json {
        let _ = writeln!(stdout, "{}", json_pretty(&p.raw));
        return EXIT_OK;
    }
    let errs = profiles::hardware_errors(&ctx.repo, &p);
    let _ = writeln!(stdout, "profile   {}  ({})", p.name, p.path.display());
    let driver = p.raw.get("driver").and_then(Value::as_object);
    let backend = driver
        .and_then(|d| d.get("backend"))
        .and_then(Value::as_str)
        .unwrap_or("-");
    let _ = writeln!(stdout, "  backend {backend}");
    let ctrl_field = profiles::drawing_controller_field(&ctx.repo).ok();
    let ctrl = ctrl_field
        .as_deref()
        .and_then(|f| driver.and_then(|d| d.get(f)).and_then(Value::as_str))
        .unwrap_or("(not stated)");
    let _ = writeln!(stdout, "  xArm    {ctrl}");
    let estop = driver
        .and_then(|d| d.get("estop_device"))
        .and_then(Value::as_str)
        .unwrap_or("(not stated)");
    let _ = writeln!(stdout, "  e-stop  {estop}");
    if errs.is_empty() {
        let _ = writeln!(stdout, "  hardware: YES — this profile may drive an arm");
    } else {
        let _ = writeln!(stdout, "  hardware: NO — {}", errs.join("; "));
    }
    EXIT_OK
}

fn exec_profile_check(
    ctx: &Ctx,
    verb_args: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let stated = verb_args.first().map(String::as_str);
    let p = match profiles::load_profile(&ctx.repo, stated) {
        Ok(p) => p,
        Err(e) => {
            return crate::emit_error(
                ctx.json,
                EXIT_GATE_REFUSED,
                Some("profile"),
                &format!("profile: {e}"),
                None,
                stderr,
            );
        }
    };
    let errs = profiles::hardware_errors(&ctx.repo, &p);
    if !errs.is_empty() {
        return crate::emit_error(
            ctx.json,
            EXIT_GATE_REFUSED,
            Some("profile"),
            &format!(
                "profile '{}' cannot drive hardware: {}",
                p.name,
                errs.join("; ")
            ),
            None,
            stderr,
        );
    }
    let env_map = profiles::env_exports(&p);
    if ctx.json {
        let _ = writeln!(
            stdout,
            "{}",
            json!({
                "schema": "tatbot.profile-check/1",
                "name": p.name,
                "complete": true,
                "env": env_map,
            })
        );
    } else {
        let pairs: Vec<String> = env_map.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let _ = writeln!(
            stdout,
            "profile '{}' is complete: {}",
            p.name,
            pairs.join(", ")
        );
    }
    EXIT_OK
}

fn exec_schema(
    ctx: &Ctx,
    verb_args: &[String],
    nmap: &NodeMap,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let mut version = 2;
    let mut md = false;
    let mut full = false;
    let mut disposition = false;
    let mut check_path = None;
    let mut args = verb_args.iter().map(String::as_str);
    while let Some(token) = args.next() {
        match token {
            "--md" => md = true,
            "--full" => full = true,
            "--disposition" => disposition = true,
            _ => {
                let (key, inline) = token.split_once('=').map_or((token, None), |(k, v)| (k, Some(v)));
                if !matches!(key, "--check" | "--schema-version") {
                    return crate::emit_error(ctx.json, EXIT_USAGE, None,
                        &format!("unknown schema option '{token}'"), None, stderr);
                }
                let Some(value) = inline.or_else(|| args.next()) else {
                    return crate::emit_error(ctx.json, EXIT_USAGE, None,
                        &format!("{key} needs a value"), None, stderr);
                };
                if key == "--check" {
                    check_path = Some(value);
                } else {
                    let Ok(v @ (1 | 2)) = value.parse::<i32>() else {
                        return crate::emit_error(ctx.json, EXIT_USAGE, None,
                            "supported schema versions are 1 and 2", None, stderr);
                    };
                    version = v;
                }
            }
        }
    }
    if !md && !disposition && check_path.is_none() {
        return match registry::schema_json(&ctx.repo, nmap, version) {
            Ok(doc) => {
                let _ = writeln!(stdout, "{}", json_pretty(&doc));
                EXIT_OK
            }
            Err(msg) => crate::emit_error(ctx.json, EXIT_USAGE, None, &msg, None, stderr),
        };
    }
    let want = crate::options::render(&ctx.repo, nmap, full, disposition);
    if let Some(target) = check_path {
        let have = std::fs::read_to_string(target).unwrap_or_default();
        if have != want {
            let flags = if disposition {
                "--disposition"
            } else if full {
                "--md --full"
            } else {
                "--md"
            };
            let msg = format!("{target} is stale — regenerate: scripts/tatbot schema {flags} > {target}");
            if ctx.json {
                return crate::emit_error(true, EXIT_TOOL_FAILED, None, &msg, None, stderr);
            }
            let _ = writeln!(stderr, "{msg}");
            return EXIT_TOOL_FAILED;
        }
        if ctx.json {
            let _ = writeln!(
                stdout,
                "{}",
                json!({ "schema": "tatbot.schema-check/1", "path": target, "current": true })
            );
        } else {
            let _ = writeln!(stdout, "{target} is current");
        }
        return EXIT_OK;
    }
    let _ = write!(stdout, "{want}");
    EXIT_OK
}

fn exec_completion_bash(repo: &Path, nmap: &NodeMap, stdout: &mut dyn Write) -> i32 {
    let _ = writeln!(stdout, "{}", completion::bash(repo, nmap));
    EXIT_OK
}
