//! Session client invocations reached only after the turn check.
use super::{CLIENT, Result, Runner, Target, cancel, session, stack, status};
use crate::{
    EXIT_TOOL_FAILED, EXIT_USAGE, gates,
    nodes::shell_quote,
    ros_plans::{general, token, worker_args},
    shell_join,
};
use serde_json::Value;
use std::{
    fs,
    io::{self, IsTerminal},
};

const VIEWS: &str = "tatbot-logs/ros-views";
fn file_error(e: io::Error) -> super::Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

fn capture(r: &mut Runner, t: &Target, command: &str, land: bool) -> Result<i32> {
    let script = if land {
        format!(
            "{command}; rc=$?; {} || rc=1; exit $rc",
            stack::land_command()
        )
    } else {
        format!("exec {command}")
    };
    cancel::run(r, t, &script)
}

fn fetch(r: &mut Runner, t: &Target, remote: &str, local: &str, directory: bool) -> Result<i32> {
    let path = gates::expand_tilde(local);
    if !r.ctx.dry_run {
        let dir = if directory {
            &path
        } else {
            path.parent().unwrap_or(&path)
        };
        fs::create_dir_all(dir).map_err(file_error)?;
    }
    let suffix = if directory { "/" } else { "" };
    let mut argv = vec!["rsync".into(), "-a".into()];
    let source = if let Some(ssh) = &t.ssh {
        if directory {
            argv.push("--bwlimit=5000".into())
        }
        format!("{ssh}:{remote}{suffix}")
    } else {
        format!(
            "{}{suffix}",
            gates::expand_tilde(format!("~/{remote}")).display()
        )
    };
    argv.extend([source, format!("{}{suffix}", path.display())]);
    r.step("fetch", &argv, None, false)?;
    Ok(0)
}

fn photo(r: &mut Runner, t: &Target, ns: &Value, local: &str) -> Result<i32> {
    stack::wake(r, t, &status::arm(&r.ctx.repo)?, true, false)?;
    let there = format!(
        "{VIEWS}/photo-{}.jpg",
        chrono::Local::now().format("%Y%m%dT%H%M%S")
    );
    let mut cmd = format!(
        "{CLIENT} inspect --photo ~/{there} --frames {}",
        ns["frames"].as_u64().unwrap_or(3)
    );
    if let Some(run) = ns["run"].as_str().filter(|v| !v.is_empty()) {
        cmd += &format!(" --run {}", shell_quote(run))
    }
    let code = capture(r, t, &cmd, true)?;
    if code != 0 {
        return Ok(code);
    }
    fetch(r, t, &there, local, false)
}

fn views(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let label = ns["label"].as_str().unwrap_or_default();
    if label.len() > 120
        || label
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_alphanumeric())
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    {
        return Err((
            EXIT_USAGE,
            "--label names the views: letters, digits and _ . - only".into(),
        ));
    }
    let wrist = ns["wrist"] != false;
    if !wrist && ns["overhead"] != true {
        return Err((
            EXIT_USAGE,
            "--no-wrist leaves only the overhead: add --overhead".into(),
        ));
    }
    if wrist && ns["wake"] != false {
        stack::wake(r, t, &status::arm(&r.ctx.repo)?, true, false)?;
    }
    let there = format!("{VIEWS}/{label}");
    let mut cmd = format!("{CLIENT} views --out ~/{there}");
    for key in ["points", "run", "frames"] {
        if !ns[key].is_null() && ns[key] != "" {
            cmd += &format!(
                " --{}={}",
                key.replace('_', "-"),
                shell_quote(&token(&ns[key]))
            )
        }
    }
    if ns["overhead"] == true {
        cmd += " --overhead"
    }
    if !wrist {
        cmd += " --no-wrist"
    }
    if ns["depth"] == true {
        cmd += " --depth"
    }
    if ns["land"] == false {
        cmd += " --no-rest" // the client lands the arm at its end otherwise
    }
    if let Some(hover) = ns["hover_mm"].as_f64() {
        cmd += &format!(" --hover={}", general(hover / 1000.))
    }
    let code = capture(r, t, &cmd, wrist && ns["land"] != false)?;
    if code == 0
        && let Some(dest) = ns["fetch"].as_str().filter(|s| !s.is_empty())
    {
        return fetch(r, t, &there, dest, true);
    }
    Ok(code)
}

pub(super) fn run(r: &mut Runner, t: &Target, verb: &str, ns: &Value) -> Result<i32> {
    // A look lands the arm at its end, also when its first move was refused: out of a running drawing.
    let moves = match verb {
        "views" => ns["wrist"] != false,
        "inspect" => ns["depth_only"] != true,
        _ => verb == "touch",
    };
    if moves && !r.ctx.dry_run {
        session::busy(r, t, "")?;
    }
    match verb {
        "down" => return stack::down(r, t, ns),
        "views" => return views(r, t, ns),
        "inspect" if ns["photo"].as_str().is_some_and(|s| !s.is_empty()) => {
            return photo(r, t, ns, ns["photo"].as_str().unwrap());
        }
        _ => {}
    }
    let args = worker_args(r.ctx, verb, ns)?;
    let command = format!("exec {CLIENT} {}", shell_join(&args));
    if verb == "touch" {
        return cancel::run(r, t, &command);
    }
    let argv = t.shell(&t.in_env(&command), io::stdin().is_terminal());
    r.exec(t, &argv)
}
