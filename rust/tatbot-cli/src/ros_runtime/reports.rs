//! Run queries use the checkout's history reader so an older deployment can
//! answer a current CLI. Scan materialization needs the owner's bag libraries.
use super::{Result, Runner, Target, owner::bad, transport::tail};
use crate::{EXIT_HW_UNREACHABLE, EXIT_USAGE, gates, nodes::shell_quote, tools};
use serde_json::{Value, json};
use std::fs;

fn tool_words(r: &Runner) -> Result<Value> {
    let mut words = json!({});
    for id in gates::known_tools(&r.ctx.repo) {
        let tool = tools::load_tool(&r.ctx.repo, &id).map_err(bad)?;
        let name = tool
            .display_name
            .split(" (")
            .next()
            .unwrap_or_default()
            .rsplit(", ")
            .next()
            .unwrap_or_default();
        let mut chars = name.chars();
        let title = chars
            .next()
            .map(|c| format!("{}{}", c.to_uppercase(), chars.as_str()))
            .unwrap_or_default();
        words[id] = json!([tool.kind, title]);
    }
    Ok(words)
}

fn print_history(r: &mut Runner, row: &Value) {
    let codes = row["calibrations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c["run_id"].as_str())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.chars()
                .skip(s.chars().count().saturating_sub(4))
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ");
    let field = |k: &str| row[k].as_str().filter(|s| !s.is_empty()).unwrap_or("-");
    let state = if codes.is_empty() {
        field("state")
    } else {
        &codes
    };
    r.say(&format!(
        "{}  {:<11}  {:<13}  {:6.0} s  {:<11}  {state:<11}  {}",
        field("run_id"),
        field("type"),
        field("site"),
        row["seconds"].as_f64().unwrap_or_default(),
        field("ended"),
        field("title")
    ));
}

pub(super) fn history(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let query =
        json!({"calib":format!("{}/calib",t.root_arg),"tools":tool_words(r)?,"kept":ns["kept"]});
    let argv = t.shell(
        &format!("nice -n 19 python3 - {}", shell_quote(&query.to_string())),
        false,
    );
    if r.ctx.dry_run {
        r.announce("history", &argv);
        return Ok(0);
    }
    let reader = fs::read(r.ctx.repo.join("scripts/lib/tatbot_run_history.py")).map_err(bad)?;
    let reply = r.capture(&argv, Some(&reader))?;
    if !reply.status.success() {
        let code = match reply.status.code() {
            Some(255) => EXIT_HW_UNREACHABLE,
            Some(c) => c,
            None => 1,
        };
        return Err((code, format!("history failed: {}", tail(&reply.stderr))));
    }
    let output = String::from_utf8_lossy(&reply.stdout);
    let doc = output
        .lines()
        .rev()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .find(|v| v["history"].is_array())
        .ok_or_else(|| bad("no history returned by the owner"))?;
    let kind = ns["type"].as_str().unwrap_or_default();
    let rows = doc["history"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| kind.is_empty() || row["type"] == kind)
        .collect::<Vec<_>>();
    if r.ctx.json {
        r.say(&json!({"history":rows}).to_string());
    } else {
        for row in rows {
            print_history(r, row);
        }
    }
    Ok(0)
}

pub(super) fn scan(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let script = format!("{}/repo/ros/tatbot_bringup/scripts/scan_report.py", t.root);
    if ns["list"] == true {
        return r.exec(t, &t.shell(&format!("exec python3 {script} --list"), false));
    }
    let id = ns["run_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (EXIT_USAGE, "scan-report needs a run id, or --list".into()))?;
    if id.contains('/') || matches!(id, "." | "..") {
        return Err((EXIT_USAGE, "scan-report needs a run id, not a path".into()));
    }
    let surface = if ns["surface_now"] == true {
        " --surface-now"
    } else {
        ""
    };
    let cmd = t.in_env(&format!("python3 {script} {}{surface}", shell_quote(id)));
    let output = r.step("report", &t.shell(&cmd, false), None, false)?;
    if ns["no_fetch"] == true || r.ctx.dry_run {
        return Ok(0);
    }
    let pattern = regex::Regex::new(r"(?m)^scan-report: (/\S+/scan) ").unwrap();
    let Some(captures) = pattern.captures(&output) else {
        r.say("scan-report: the report did not name its files");
        return Ok(1);
    };
    let path = &captures[1];
    let local = gates::expand_tilde(ns["fetch"].as_str().unwrap_or_default()).join(id);
    fs::create_dir_all(&local).map_err(bad)?;
    let mut argv = vec!["rsync".into(), "-rt".into()];
    if let Some(ssh) = &t.ssh {
        argv.extend(["--bwlimit=5000".into(), format!("{ssh}:{path}/")]);
    } else {
        argv.push(format!("{path}/"));
    }
    argv.push(format!("{}/", local.display()));
    r.step("fetch", &argv, None, false)?;
    r.say(&format!("scan-report: {}/report.html", local.display()));
    Ok(0)
}
