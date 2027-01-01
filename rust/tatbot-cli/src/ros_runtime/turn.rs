//! The arm owner's lock is held from the clock read until the replacement
//! has been acknowledged. Closing stdin without a decision leaves it untouched.
use super::{Result, Runner, Target, transport::tail};
use crate::{
    EXIT_BUSY, EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, EXIT_USAGE, rig_turn, ros_plans::general,
};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    process::{Command, Stdio},
    thread,
};

const TRANSACTION: &str = r#"set -e
p="$HOME/tatbot-ros/turn.json"
if [ ! -d "$HOME/tatbot-ros" ]; then echo missing; date +%s.%N; exit; fi
exec 9>> "$p.lock"
flock -x 9
echo locked
date +%s.%N
if [ -f "$p" ]; then tr '\n' ' ' < "$p"; fi
echo
IFS= read -r update
case "$update" in
  unchanged) ;;
  release) rm -- "$p" ;;
  '{'*) tmp=$(mktemp "$p.XXXXXXXX"); printf '%s\n' "$update" > "$tmp"; mv -- "$tmp" "$p" ;;
  *) exit 2 ;;
esac
echo done"#;

fn exchange(output: impl io::Read, mut input: impl Write, request: &Value) -> io::Result<Value> {
    let mut lines = io::BufReader::new(output).lines();
    let mut read = || {
        lines
            .next()
            .unwrap_or_else(|| Err(io::Error::other("incomplete rig turn response")))
    };
    let mode = read()?;
    let now = read()?
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| io::Error::other("missing owner clock"))?;
    if mode == "missing" {
        return Ok(json!({"missing":true,"now_s":now,"turn":null,"refused":false}));
    }
    if mode != "locked" {
        return Err(io::Error::other("no turn lock"));
    }
    let old = serde_json::from_str::<Value>(&read()?).ok();
    let result = rig_turn::apply(old.as_ref(), request, now);
    let update = rig_turn::change(request, &result);
    writeln!(input, "{}", update.as_deref().unwrap_or("unchanged"))?;
    input.flush()?;
    if read()? != "done" {
        return Err(io::Error::other("no turn acknowledgement"));
    }
    Ok(result)
}

fn error(e: impl std::fmt::Display) -> super::Failure {
    (
        EXIT_TOOL_FAILED,
        format!("the rig turn could not be read: {e}"),
    )
}

pub(super) fn ask(r: &Runner, t: &Target, mut request: Value) -> Result<Value> {
    assert!(!r.ctx.dry_run);
    request["by"] = json!(r.ctx.node);
    if t.ssh.is_none() {
        return rig_turn::local(&request).map_err(error);
    }
    let mut child = Command::new("timeout")
        .arg("30")
        .args(t.host(TRANSACTION, false))
        .envs(r.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(error)?;
    let input = child.stdin.take().unwrap();
    let output = child.stdout.take().unwrap();
    let (answer, done) = thread::scope(|s| {
        let op = s.spawn(move || exchange(output, input, &request));
        let done = child.wait_with_output();
        (op.join().unwrap(), done)
    });
    let done = done.map_err(error)?;
    if done.status.code() == Some(255) {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("no answer from {}: {}", t.node, tail(&done.stderr)),
        ));
    }
    if !done.status.success() {
        return Err(error(format!(
            "the rig turn on {} did not answer (exit {}): {}",
            t.node,
            done.status.code().unwrap_or(1),
            tail(&done.stderr)
        )));
    }
    answer.map_err(error)
}

fn request(ns: &Value) -> Result<Value> {
    let name = rig_turn::who(ns["holder"].as_str()).map_err(|e| (EXIT_USAGE, e))?;
    let action = ns["action"].as_str().unwrap_or("show");
    if action == "show" {
        return Ok(json!({"do":"read"}));
    }
    let Some(holder) = name else {
        return Err((
            EXIT_USAGE,
            format!(
                "name the session that {action}s the rig: --as <name> or TATBOT_RIG_TURN=<name>"
            ),
        ));
    };
    let mut ask = json!({"do":action,"holder":holder,"over":ns["over"]==true});
    if action == "take" {
        let why = ns["why"].as_str().unwrap_or_default().trim();
        if why.is_empty() {
            return Err((
                EXIT_USAGE,
                "say what the rig is taken for: tatbot ros turn take \"<why>\"".into(),
            ));
        }
        let minutes = ns["minutes"].as_f64().unwrap_or(30.);
        if !(minutes > 0. && minutes <= 720.) {
            return Err((
                EXIT_USAGE,
                format!(
                    "--minutes is over 0 and at most 720, not {}",
                    general(minutes)
                ),
            ));
        }
        ask["seconds"] = json!(minutes * 60.);
        ask["why"] = json!(why)
    }
    Ok(ask)
}

pub(super) fn turn(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let request = request(ns)?;
    if r.ctx.dry_run {
        let fields = request
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| format!("\"{key}\": {value}"))
            .collect::<Vec<_>>()
            .join(", ");
        r.say(&format!("# the rig turn on {}: {{{fields}}}", t.node));
        return Ok(0);
    }
    let row = ask(r, t, request)?;
    if r.ctx.json {
        r.say(&row.to_string())
    }
    let stands = format!(
        "the rig is {}",
        rig_turn::describe(row.get("turn"), row["now_s"].as_f64().unwrap())
    );
    if row["refused"] == true {
        let how = if ns["action"] == "release" {
            "`tatbot ros turn release --over` ends it"
        } else {
            "once he has given you the rig, `tatbot ros turn take \"<why>\" --over` takes it"
        };
        return Err((
            EXIT_BUSY,
            format!("{stands}: wait for it, or ask the owner; {how}"),
        ));
    }
    if !r.ctx.json {
        r.say(&format!(
            "{stands}{}",
            if ns["action"] == "release" && row["was"].is_null() {
                " (no turn was held)"
            } else {
                ""
            }
        ))
    }
    Ok(0)
}

/// A motion invocation takes or renews the named session's turn before
/// starting any client. An early refusal drops only a newly taken turn.
pub(super) fn with_turn(
    r: &mut Runner,
    t: &Target,
    verb: &str,
    body: impl FnOnce(&mut Runner) -> Result<i32>,
) -> Result<i32> {
    if t.lane.is_some() {
        return body(r);
    }
    if r.ctx.dry_run {
        r.say("# an arm verb: refused (exit 6) under another session's rig turn (tatbot ros turn)");
        return body(r);
    }
    let holder = rig_turn::who(None).map_err(|msg| (EXIT_USAGE, msg))?;
    let request = json!({"do":"use","seconds":300.,"holder":holder,"last":verb});
    let started = match ask(r, t, request.clone()) {
        Ok(answer) if answer["refused"] == true => {
            let stands = rig_turn::describe(answer.get("turn"), answer["now_s"].as_f64().unwrap());
            return Err((
                EXIT_BUSY,
                format!(
                    "the rig is {stands}: wait for it, or ask the owner. Once he has given you the rig, `tatbot ros turn take \"<why>\" --over` takes it"
                ),
            ));
        }
        Ok(answer) => answer["started"] == true,
        Err((EXIT_TOOL_FAILED, msg)) => {
            let _ = writeln!(
                r.err,
                "tatbot ros {verb}: the rig turn could not be read, going on without it ({msg})"
            );
            false
        }
        Err(e) => return Err(e),
    };
    if holder.is_none() {
        let _ = writeln!(
            r.err,
            "tatbot ros {verb}: this session has no name on the rig (TATBOT_RIG_TURN=<name>): it holds no turn, and nothing keeps another session off between its runs"
        );
        return body(r);
    }
    let outcome = body(r);
    let code = match &outcome {
        Ok(code) | Err((code, _)) => *code,
    };
    let after = if started
        && matches!(
            code,
            EXIT_USAGE | crate::EXIT_WRONG_NODE | EXIT_HW_UNREACHABLE | EXIT_BUSY
        ) {
        json!({"do":"release","holder":holder})
    } else {
        request
    };
    match ask(r, t, after) {
        Err((_, reason)) => {
            let _ = writeln!(
                r.err,
                "tatbot ros {verb}: the rig turn was not renewed ({reason})"
            );
        }
        Ok(answer) if answer["refused"] == true => {
            let stands = rig_turn::describe(answer.get("turn"), answer["now_s"].as_f64().unwrap());
            let _ = writeln!(
                r.err,
                "tatbot ros {verb}: the rig was taken over while this ran: it is {stands}"
            );
        }
        _ => {}
    }
    outcome
}
