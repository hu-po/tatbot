//! Stage one program. A swap resumes the same ledger, while a completed or
//! failed draw lands unless the caller explicitly requested a hold.
use super::{
    CLIENT, Result, Runner, Target, cancel, program, progress, session, stack, status,
    transport::tail,
};
use crate::{
    EXIT_TOOL_FAILED, gates, logs,
    nodes::{self, shell_quote},
    shell_join,
};
use regex::Regex;
use serde_json::Value;
use std::{collections::HashSet, fs, io::Read, path::Path, process::Command, time::Duration};

const SWAPPED: i32 = 10;

fn error(e: impl std::fmt::Display) -> super::Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

/// The run on the ros node that this node's `tatbot ros draw` in `dir` began or went on with, if it got that far.
fn owner_run(dir: &Path) -> Option<String> {
    let log = fs::read(dir.join("console.log")).ok()?;
    let start = Regex::new(r"run_start\s+(\S+)").unwrap();
    Some(start.captures(&String::from_utf8_lossy(&log))?[1].into())
}

fn resume(root: &Path, id: &str) -> String {
    let mut current = id.to_owned();
    let mut seen = HashSet::new();
    while !current.contains('/') && seen.insert(current.clone()) {
        let dir = root.join(&current);
        if let Some(run) = owner_run(&dir) {
            return run;
        }
        let Some(meta) = fs::read(dir.join("meta.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        else {
            break;
        };
        let args: Vec<_> = meta["cmd"]["argv"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let Some(parent) = progress::option(&args, "--resume").filter(|v| !v.is_empty()) else {
            break;
        };
        current = parent.into();
    }
    current
}

fn filename(ns: &Value) -> Result<String> {
    let stem = Path::new(ns["program"].as_str().unwrap())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let stem = Regex::new("[^A-Za-z0-9_-]+")
        .unwrap()
        .replace_all(stem, "-");
    let stem = stem.trim_matches('-').chars().take(64).collect::<String>();
    let stem = if stem.is_empty() { "program" } else { &stem };
    let tag = if ns["rehearse"] == true {
        "-rehearse"
    } else {
        ""
    };
    let mut id = [0u8; 16];
    fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut id))
        .map_err(error)?;
    Ok(format!("{stem}{tag}-{}.json", hex::encode(id)))
}

fn send(r: &mut Runner, t: &Target, file: &Path, name: &str) -> Result<()> {
    r.step(
        "inbox",
        &t.shell(&format!("mkdir -p {}/inbox", t.root), false),
        None,
        false,
    )?;
    let from = std::path::absolute(file)
        .map_err(error)?
        .display()
        .to_string();
    let mut args = if t.ssh.is_some() {
        vec![
            "scp".into(),
            "-q".into(),
            "-o".into(),
            "BatchMode=yes".into(),
        ]
    } else {
        vec!["cp".into()]
    };
    args.extend([from, t.dest(&format!("inbox/{name}"))]);
    r.step("send", &args, None, false)?;
    Ok(())
}

fn viewer(r: &mut Runner, t: &Target) {
    if !t.production
        || !nodes::roles_of(&nodes::load_nodes(&r.ctx.repo), &t.node)
            .iter()
            .any(|role| role == "ros")
    {
        return;
    }
    let args = [
        r.ctx.repo_path("scripts/tatbot"),
        "viewer".into(),
        "reset".into(),
    ];
    r.announce("viewer", &args);
    if r.ctx.dry_run {
        return;
    }
    let failed = match Command::new("timeout")
        .arg("10")
        .args(args)
        .envs(r.env)
        .output()
    {
        Ok(p) if p.status.success() => return,
        Ok(p) => String::from_utf8_lossy(&p.stderr)
            .trim()
            .lines()
            .next_back()
            .map(String::from)
            .unwrap_or_else(|| format!("exit {}", p.status.code().unwrap_or(1))),
        Err(e) => e.to_string(),
    };
    r.say(&format!(
        "# the viewer was not reset ({failed}): display only, the draw goes on"
    ))
}

fn transition(ns: &Value, human: bool) -> (bool, String) {
    let hold = ns["hold"] == true;
    let inspect =
        ns["rehearse"] != true && ns["no_inspect"] != true && (!human || ns["inspect"] == true);
    if inspect {
        let what = if human {
            "wrist-camera views (close-up skipped on human_skin)"
        } else {
            "inspection"
        };
        let after = if hold {
            "then leaving arm holding (--hold)"
        } else {
            "then landing arm"
        };
        return (
            true,
            format!("drawing complete: starting post-draw {what}, {after}"),
        );
    }
    let after = if hold {
        "leaving arm holding (--hold)"
    } else {
        "landing arm now"
    };
    let (what, why) = if ns["rehearse"] == true {
        ("rehearsal", "")
    } else if ns["no_inspect"] == true {
        ("drawing", " (--no-inspect)")
    } else {
        ("drawing", " on human_skin (pass --inspect to include)")
    };
    (
        false,
        format!("{what} complete: skipping post-draw inspection{why}, {after}"),
    )
}

fn command(root: &str, ns: &Value, name: &str, flags: &str, human: bool) -> String {
    let (inspect, notice) = transition(ns, human);
    let check = if inspect {
        // The inspection lands the arm itself, unless the arm is to stay up.
        let stay = if ns["hold"] == true { " --no-rest" } else { "" };
        format!(" {CLIENT} inspect{stay} || rc=1;")
    } else {
        String::new()
    };
    let land = if ns["hold"] == true {
        String::new()
    } else {
        format!(
            "[ $rc -eq {SWAPPED} ] || {} || rc=1; ",
            stack::land_command()
        )
    };
    format!(
        "{CLIENT} draw {root}/inbox/{name}{flags}; rc=$?; if [ $rc -eq 0 ]; then printf '%s\\n' {};{check} fi; {land}exit $rc",
        shell_quote(&notice)
    )
}

fn swap_command(r: &Runner, tool: &str, args: &[&str], capture: bool) -> Result<Command> {
    let invocation = &r.ctx.invocation;
    let mut flags = invocation.global_tokens.clone();
    // An explicit tool was for the previous cartridge. A carried override
    // must refer to the replacement before we ask for its calibration.
    if let Some(i) = flags.iter().position(|s| s == "--ee-tool") {
        flags[i + 1] = tool.into();
    }
    if capture && !r.ctx.json {
        flags.push("--json".into());
    }
    flags.extend_from_slice(&invocation.routing_tokens);
    flags.push("ros".into());
    flags.extend(args.iter().map(|s| s.to_string()));
    let mut cmd = session::cli(r, &flags)?;
    if r.env.contains_key("TATBOT_EE_TOOL") {
        cmd.env("TATBOT_EE_TOOL", tool);
    }
    cmd.current_dir(&r.ctx.repo);
    Ok(cmd)
}

fn sibling(r: &mut Runner, tool: &str, args: &[&str], capture: bool) -> Result<String> {
    let cmd = swap_command(r, tool, args, capture)?;
    r.checked_step("swap", cmd, None, capture)
}

fn swap(r: &mut Runner, t: &Target, ns: &Value, name: &str, arm: &str) -> Result<String> {
    let path = format!(
        "{}/inbox/{}.swap.json",
        t.root,
        name.trim_end_matches(".json")
    );
    let text = r.step(
        "swapped",
        &t.shell(&format!("cat {path}"), false),
        None,
        true,
    )?;
    let swap: Value = serde_json::from_str(&text).map_err(error)?;
    let field = |k: &str| {
        swap[k]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| error(format!("invalid cartridge swap: missing {k}")))
    };
    let tool = field("tool")?;
    let id = field("run_id")?;
    let op = field("op")?;
    r.say(&format!("# {tool} fitted at {op} of run {id}: recording it, restoring its stored calibration or calibrating it at the probe station (calib cartridge), then resuming the run"));
    let work = (|| -> Result<()> {
        sibling(r, tool, &["cartridge", "fit", tool], false)?;
        let status = sibling(r, tool, &["cartridge", "status"], true)?;
        let report = status
            .lines()
            .rev()
            .find_map(|s| serde_json::from_str::<Value>(s).ok())
            .ok_or_else(|| error("no cartridge status"))?;
        let tip = &report["tip"];
        if report["next"].as_array().is_none_or(Vec::is_empty) && tip["state"] == "restored" {
            r.say(&format!(
                "# {tool}: its stored calibration restored ({}): no calibration",
                tip["source"].as_str().unwrap_or("?")
            ));
        } else if ns["depth_hold"] == true
            && tip["state"] == "carried"
            && fs::read(r.ctx.repo.join("config/tools").join(format!("{tool}.yaml")))
                .ok()
                .and_then(|b| serde_yaml::from_slice::<Value>(&b).ok())
                .is_some_and(|doc| doc["kind"] == "marker")
        {
            r.say(&format!("# {tool}: carried calibration kept under --depth-hold (marker swap): no station calibration"));
        } else {
            sibling(r, tool, &["calib", "cartridge"], false)?;
        }
        Ok(())
    })();
    if let Err((code, why)) = work {
        let path = std::path::absolute(gates::expand_tilde(ns["program"].as_str().unwrap()))
            .map_err(error)?;
        let by_hand = shell_join(&[
            "tatbot".into(),
            "ros".into(),
            "draw".into(),
            path.display().to_string(),
            "--resume".into(),
            id.into(),
        ]);
        return Err((
            code,
            format!("{why}; the run waits at its cartridge swap: after that, {by_hand}"),
        ));
    }
    if ns["no_wake"] != true {
        stack::wake(r, t, arm, true, false)?;
    }
    Ok(format!(" --run-id {}", shell_quote(id)))
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let arm = status::arm(&r.ctx.repo)?;
    let (file, substrate) = program::prepare(r, ns, &arm)?;
    let human = substrate.as_deref() == Some("human_skin");
    if human && ns["rehearse"] != true && ns["inspect"] != true && ns["no_inspect"] != true {
        r.say("# human_skin: skipping post-draw inspection by default (pass --inspect to include wrist-camera views)")
    }
    let name = filename(ns)?;
    send(r, t, &file, &name)?;
    let mut flags = String::new();
    if let Some(op) = ns["from_op"].as_str().filter(|s| !s.is_empty()) {
        flags += &format!(" --from-op {}", shell_quote(op))
    }
    if let Some(id) = ns["resume"].as_str().filter(|s| !s.is_empty()) {
        let owner = resume(&logs::log_root(&r.ctx.repo).join("ros-cli"), id);
        if owner != id {
            r.say(&format!("# --resume {id} is this node's tatbot ros draw; its drawing on the ros node is {owner}"))
        }
        flags += &format!(" --run-id {}", shell_quote(&owner))
    }
    viewer(r, t);
    if ns["no_wake"] != true {
        stack::wake(r, t, &arm, true, false)?;
    }
    let code = loop {
        let exit = cancel::run(r, t, &command(&t.root, ns, &name, &flags, human))?;
        if exit != SWAPPED {
            break exit;
        }
        flags = swap(r, t, ns, &name, &arm)?;
    };
    if r.ctx.dry_run || !matches!(code, 0 | 130) {
        stack::recover(r, t, &arm)?;
    }
    Ok(code)
}

/// dose.json, passes.json and drawn.svg of the drawing that ended, for what it drew. They are counted on the node that
/// holds the run, at the lowest priority. Whoever asked for the drawing has its exit code by now, so a failure is a line in the log.
pub(super) fn records(r: &mut Runner) {
    let Some(id) = r.log.as_ref().and_then(|log| owner_run(&log.dir)) else {
        return;
    };
    let run = format!(
        "\"${{TATBOT_LOG_ROOT:-$HOME/tatbot-logs}}\"/ros-draw/{}",
        shell_quote(&id)
    );
    // The Python session, which the arm may still run, has written them itself.
    let command = format!(
        "{{ [ {run}/drawn.svg -nt {run}/ledger.jsonl ] || nice -n 19 python3 -m tatbot_ink drawn {run}; }}"
    );
    let done = Target::resolve(r.ctx).and_then(|t| {
        let argv = t.shell(&t.in_env(&command), false);
        r.capture_within(&argv, None, Duration::from_secs(300))
    });
    let why = match done {
        Ok(p) if p.status.success() => return,
        Ok(p) => tail(&p.stderr)
            .lines()
            .last()
            .unwrap_or("no reason given")
            .to_owned(),
        Err((_, why)) => why,
    };
    r.say(&format!(
        "# {id} has no new dose.json, passes.json and drawn.svg: {why}"
    ));
}
