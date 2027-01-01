//! Parse probe results where the operator invoked the CLI, using the owner's
//! clock for the registration freshness window and turn expiry.
use super::{CLIENT, Result, Runner, Target, transport::tail};
use crate::{
    EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, nodes::shell_quote, rig_turn, ros_plans::general,
};
use chrono::Utc;
use serde_json::{Value, json};
use std::{fs, path::Path};

const PROBE: &str = include_str!("../ros_status.sh.in");
const SIM_PROBE: &str = include_str!("../ros_sim_status.sh.in");
const LANE_UP_TEMPLATE: &str = include_str!("../ros_lane_up.sh.in");

fn lane_up_script(t: &Target, lane: u8, emit: bool) -> String {
    let endpoint_port = super::transport::SIM_LANES.endpoint_port + 2 * u16::from(lane);
    LANE_UP_TEMPLATE
        .trim_end_matches('\n')
        .replace("{root_q}", &t.root_in_quotes())
        .replace("{domain}", &t.domain())
        .replace("{router_port}", &t.port())
        .replace("{endpoint_port}", &endpoint_port.to_string())
        .replace("{emit}", if emit { "1" } else { "0" })
}

pub(super) fn stack_up(t: &Target) -> String {
    if let Some(lane) = t.lane {
        lane_up_script(t, lane, false)
    } else {
        format!(
            "case \"$(systemctl is-active {} 2>&1)\" in active|*\"Failed to\"*) true;; *) false;; esac",
            t.units[1]
        )
    }
}

fn sim_status_client_script(t: &Target) -> String {
    t.in_env(&format!(
        concat!(
            r#"if _s=$(timeout 15 {client} status --json 2>&1); then "#,
            r#"printf 'client=%s\n' "$(printf '%s\n' "$_s" | tail -1)"; "#,
            r#"else _src=$?; _last=$(printf '%s\n' "$_s" | tail -1); "#,
            r#"case "$_last" in "#,
            r#"('{{"safety":{{}}}}'|'{{"safety": {{}}}}') printf 'client=%s\n' "$_last" ;; "#,
            r#"(*'{{'*) printf 'client=client status exit %s: %s\n' "$_src" "$_last" ;; "#,
            r#"(*) printf 'client=%s\n' "$_last" ;; "#,
            r#"esac; fi"#,
        ),
        client = CLIENT,
    ))
}

fn sim_page_watch_script(t: &Target) -> String {
    format!(
        concat!(
            "cd {} 2>/dev/null || exit 0\n",
            r#"[ -f env.sh ] && source env.sh && echo "page=$(timeout 10 ros2 run tatbot_bridge page_watch --seconds 2 --json 2>/dev/null | grep '"summary"')""#,
        ),
        t.root,
    )
}

struct SimEvidence<'a> {
    meta: Option<&'a str>,
    pids: Option<&'a str>,
    btime: Option<&'a str>,
    hz: Option<&'a str>,
    owner_now: Option<&'a str>,
}

fn extract_sim_evidence(text: &str) -> SimEvidence<'_> {
    let mut ev = SimEvidence {
        meta: None,
        pids: None,
        btime: None,
        hz: None,
        owner_now: None,
    };
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "stack_meta" => ev.meta = Some(value),
            "stack_pids" => ev.pids = Some(value),
            "proc_btime" => ev.btime = Some(value),
            "proc_hz" => ev.hz = Some(value),
            "now_s" => ev.owner_now = Some(value),
            _ => {}
        }
    }
    ev
}

fn is_proven_down(probe_ok: bool, unit_state: Option<&str>, ev: &SimEvidence<'_>) -> bool {
    probe_ok && unit_state == Some("inactive") && ev.pids == Some("down")
}

fn is_active_fixed_sim(probe_ok: bool, unit_state: Option<&str>, ev: &SimEvidence<'_>) -> bool {
    if !probe_ok || unit_state != Some("active") {
        return false;
    }
    let (Some(meta_raw), Some(pids_raw), Some(btime_raw), Some(hz_raw), Some(now_raw)) =
        (ev.meta, ev.pids, ev.btime, ev.hz, ev.owner_now)
    else {
        return false;
    };
    let (Ok(btime), Ok(hz)) = (
        btime_raw.trim().parse::<u64>(),
        hz_raw.trim().parse::<u64>(),
    ) else {
        return false;
    };
    let Ok(owner_now_s) = now_raw.trim().parse::<f64>() else {
        return false;
    };
    if btime == 0 || hz == 0 || !owner_now_s.is_finite() || owner_now_s <= 0.0 {
        return false;
    }
    if (btime as f64) > owner_now_s {
        return false;
    }
    let tokens: Vec<&str> = pids_raw.split_whitespace().collect();
    if tokens.len() != 1 {
        return false;
    }
    let Some((pid_s, ticks_s)) = tokens[0].split_once(':') else {
        return false;
    };
    let (Ok(live_pid), Ok(live_ticks)) = (pid_s.parse::<u64>(), ticks_s.parse::<u64>()) else {
        return false;
    };
    if live_pid == 0 || live_ticks == 0 {
        return false;
    }
    let proc_start_s = btime as f64 + (live_ticks as f64) / (hz as f64);
    if !proc_start_s.is_finite() || proc_start_s >= owner_now_s + 1.0 {
        return false;
    }
    let Ok(meta) = serde_json::from_str::<Value>(meta_raw) else {
        return false;
    };
    if meta["workflow"].as_str() != Some("ros-stack")
        || meta["status"].as_str() != Some("running")
        || meta["hardware"].as_str() != Some("sim")
        || meta["page_source"].as_str() != Some("fixed")
        || meta["node"]["pid"].as_u64() != Some(live_pid)
    {
        return false;
    }
    let Some(started_at) = meta["started_at"].as_str() else {
        return false;
    };
    let Ok(dt) = chrono::DateTime::parse_from_rfc3339(started_at) else {
        return false;
    };
    let meta_start_s = dt.timestamp_micros() as f64 / 1e6;
    if !meta_start_s.is_finite() {
        return false;
    }
    // Bound started_at against BOTH the live launcher's /proc start time
    // (rejecting recycled-PID stale meta) AND the same probe's authoritative
    // owner now_s (strictly < owner_now_s + 1.0 for date +%s subsecond truncation).
    meta_start_s + 1.0 >= proc_start_s && meta_start_s < owner_now_s + 1.0
}

fn script(t: &Target) -> String {
    let escaped = t
        .root_arg
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`");
    if let Some(lane) = t.lane {
        return SIM_PROBE
            .replace("{{", "{")
            .replace("}}", "}")
            .replace("{unit_name}", &t.units[0])
            .replace("{unit_up_pids}", &lane_up_script(t, lane, true))
            .replace("{client_status}", &sim_status_client_script(t))
            .replace("{turn_file}", "$HOME/tatbot-ros/turn.json")
            .replace("{root}", &t.root)
            .replace("{root_arg}", &escaped);
    }
    let mut units = t.units.clone();
    if t.production {
        units.push("tatbot-light.service".into())
    }
    let unit_lines = format!(
        "for u in {}; do echo \"unit:$u=$(systemctl is-active $u 2>/dev/null)\"; done",
        units.join(" ")
    );
    // The template is shared with the bare checkout's str.format renderer.
    PROBE
        .replace("{{", "{")
        .replace("}}", "}")
        .replace("{unit_lines}", &unit_lines)
        .replace("{unit_up}", &stack_up(t))
        .replace("{turn_file}", "$HOME/tatbot-ros/turn.json")
        .replace("{root}", &t.root)
        .replace("{root_arg}", &escaped)
}

pub(super) fn arm(repo: &Path) -> Result<String> {
    let path = repo.join("ros/tatbot_bringup/config/stack.yaml");
    let data = fs::read_to_string(&path)
        .map_err(|e| (EXIT_TOOL_FAILED, format!("{}: {e}", path.display())))?;
    let config: Value =
        serde_yaml::from_str(&data).map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    let arms = &config["arms"];
    arms[0]
        .as_str()
        .or_else(|| arms.as_str()?.split(',').next())
        .filter(|id| !id.is_empty())
        .map(String::from)
        .ok_or_else(|| {
            (
                EXIT_TOOL_FAILED,
                "stack.yaml does not name the drawing arm".into(),
            )
        })
}

pub(super) fn parse(text: &str, node: &str, arm: &str) -> Value {
    let mut row = json!({"node":node,"arm":arm,"units":{}});
    for line in text.lines() {
        let (key, value) = line.split_once('=').unwrap_or((line, ""));
        if let Some(unit) = key.strip_prefix("unit:") {
            row["units"][unit] = json!(value)
        } else if matches!(key, "client" | "page" | "registration_watch") {
            row[if key == "client" { "stack" } else { key }] =
                serde_json::from_str(value).unwrap_or_else(|_| json!({"error":value}))
        } else if key == "turn" {
            row[key] = serde_json::from_str(value).unwrap_or_default()
        } else if matches!(key, "stack_meta" | "stack_pids" | "proc_btime" | "proc_hz") {
            // Internal sim-lane status evidence: never expose in status output.
        } else if !key.is_empty() {
            row[key] = json!(value)
        }
    }
    let clock = row["now_s"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|s| s.is_finite());
    if let Some(watch) = row.get("registration_watch") {
        let updated = watch["updated_ns"].as_f64().unwrap_or_default();
        let age = clock.unwrap_or_default() - updated / 1e9;
        if updated == 0. || !(-1.0..4.0).contains(&age) {
            row["registration_watch"] = json!({"status":"unavailable"})
        }
    }
    let now = clock.unwrap_or_else(|| Utc::now().timestamp_micros() as f64 / 1e6);
    row["now_s"] = json!(now);
    row["turn"] = rig_turn::live_from_value(row.get("turn"), now)
        .cloned()
        .unwrap_or_default();
    row
}

pub(super) fn controller(repo: &Path) -> Option<String> {
    let arms = crate::profiles::arm_registry(repo).ok()?;
    let field = arms["arms"]["xarm"]["profile_ip_field"].as_str()?;
    let profile: Value =
        serde_json::from_slice(&fs::read(repo.join("config/profiles/tatbot.json")).ok()?).ok()?;
    profile["driver"][field]
        .as_str()
        .filter(|v| !v.is_empty())
        .map(String::from)
}

fn control_box_stop(r: &Runner, t: &Target) -> Option<bool> {
    let repo = &r.ctx.repo;
    let addr = controller(repo)?;
    let argv = t.host(
        &format!("python3 - {} --reported", shell_quote(&addr)),
        false,
    );
    let input = fs::read(repo.join("scripts/lib/tatbot_cli/arm_stop.py")).ok()?;
    let output = r.capture(&argv, Some(&input)).ok()?;
    let line = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<Value>(line.trim().lines().next_back()?).ok()?["stop"].as_bool()
}

fn registration(watch: &Value) -> String {
    let signal = if watch["alert"] == true {
        "DRIFT WARNING"
    } else {
        "monitor"
    };
    let mut detail = watch["status"].as_str().unwrap_or("unavailable").to_owned();
    let age = |v: &Value| ((number(&watch["updated_ns"]) - number(&v["stamp_ns"])) / 1e9).max(0.);
    let last = &watch["last"];
    if last.is_object() {
        detail += &format!(
            ", last {:.2} px / {:.2} px limit ({:.0}s ago)",
            number(&last["median_px"]),
            number(&last["limit_px"]),
            age(last)
        );
    }
    if let Some(reference) = watch["reference"].as_str() {
        let depth = &watch["depth"];
        detail = format!(
            "{reference} {detail}, palette depth {}{}",
            if depth["alert"] == true {
                "WARNING "
            } else {
                ""
            },
            depth["status"].as_str().unwrap_or("unavailable")
        );
        let sample = &depth["last"];
        if sample.is_object() {
            detail += &format!(
                " {:+.2} mm / ±{} mm ({:.0}s ago)",
                number(&sample["delta_mm"]),
                general(number(&sample["limit_mm"])),
                age(sample)
            )
        }
    }
    format!("{signal} {detail}")
}
fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or_default()
}
fn show(v: &Value, default: &str) -> String {
    match v {
        Value::Null => default.into(),
        Value::String(s) => s.clone(),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(|v| show(v, "None"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => v.to_string(),
    }
}

fn print(r: &mut Runner, t: &Target, row: &Value, text: &str) {
    let get = |key: &str, default: &str| {
        row[key]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(default)
            .to_owned()
    };
    r.say(&format!(
        "ros node   {}:{}  revision {:.12}{}",
        t.node,
        get("root", &t.root_arg),
        show(&row["revision"], "?"),
        if row["dirty"] == "1" { " (dirty)" } else { "" }
    ));
    r.say(&format!(
        "runs with  {}",
        get("effective", "(stack.yaml defaults: no tatbot ros up yet)")
    ));
    r.say(&format!("draws with {}", get("arm", "?")));
    let units = text
        .lines()
        .filter_map(|line| line.strip_prefix("unit:")?.split_once('='))
        .map(|(u, s)| format!("{u} {s}"))
        .collect::<Vec<_>>()
        .join("  ");
    r.say(&format!("units      {units}"));
    r.say(&format!(
        "args       {}",
        get("args", "(stack.yaml defaults)")
    ));
    r.say(&format!(
        "overhead   {}",
        registration(&row["registration_watch"])
    ));
    r.say(&format!("newest run {}", get("newest_run", "-")));
    r.say(&format!(
        "turn       {}",
        rig_turn::describe(row.get("turn"), number(&row["now_s"]))
    ));
    let wifi = get("probe_wifi", "");
    if !wifi.is_empty() {
        r.say(&format!("probe      Wi-Fi {wifi}"))
    }
    let page = &row["page"]["summary"];
    let last = &page["last"];
    r.say(&format!(
        "page       {} measured / {} lost in 2 s on the bus; last {} age {} ms, in base {} mm",
        show(&page["measured"], "?"),
        show(&page["lost"], "?"),
        show(&last["source"], "-"),
        show(&last["age_ms"], "-"),
        show(&last["base_xyz_mm"], "-")
    ));
    if let Some(stack) = row.get("stack") {
        r.say(&format!("stack      {stack}"))
    }
}

pub(super) fn status(r: &mut Runner, t: &Target) -> Result<i32> {
    let argv = t.shell(&script(t), false);
    if r.ctx.dry_run {
        r.announce("status", &argv);
        return Ok(0);
    }
    let arm = arm(&r.ctx.repo)?;
    let p = r.capture(&argv, None)?;
    if p.status.code() == Some(255) || p.stdout.is_empty() {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("no answer from {}: {}", t.node, tail(&p.stderr)),
        ));
    }
    let text = String::from_utf8_lossy(&p.stdout);
    let mut row = parse(&text, &t.node, &arm);
    if row["missing"].as_str().is_some_and(|s| !s.is_empty()) {
        return Err((
            EXIT_TOOL_FAILED,
            format!(
                "no workspace at {}:{} (tatbot ros deploy)",
                t.node, t.root_arg
            ),
        ));
    }
    if t.lane.is_some() {
        let ev = extract_sim_evidence(&text);
        let probe_ok = p.status.success();
        let unit_state = row["units"][&t.units[0]].as_str();
        let proven_down = is_proven_down(probe_ok, unit_state, &ev);
        let fixed_sim = !proven_down && is_active_fixed_sim(probe_ok, unit_state, &ev);
        if !proven_down && !fixed_sim {
            let page_argv = t.shell(&sim_page_watch_script(t), false);
            let p2 = r.capture(&page_argv, None)?;
            if p2.status.code() == Some(255) {
                return Err((
                    EXIT_HW_UNREACHABLE,
                    format!("no answer from {}: {}", t.node, tail(&p2.stderr)),
                ));
            }
            for line in String::from_utf8_lossy(&p2.stdout).lines() {
                if let Some(value) = line.strip_prefix("page=") {
                    row["page"] =
                        serde_json::from_str(value).unwrap_or_else(|_| json!({"error": value}));
                }
            }
        }
    }
    // At rest the driver has closed its session with the controller and hears of no error there, and with the software
    // down nothing else hears of it.
    let unheard = match row["stack"]["safety"].as_object() {
        Some(map) if !map.is_empty() => map.values().any(|v| {
            v["landed"] == true
                || v["controller_error"] == true
                || number(&v["controller_error"]) != 0.
        }),
        _ => t.lane.is_none(),
    };
    if unheard {
        row["control_box_stop"] = json!(arm == "xarm" && control_box_stop(r, t).unwrap_or(false))
    }
    if r.ctx.json {
        r.say(&row.to_string())
    } else {
        print(r, t, &row, &text)
    }
    Ok(0)
}

/// Local machine observation only. Never honor a lane or a remote target here.
pub(crate) fn read_local(
    repo: &Path,
    node: &str,
    deadline: crate::status::Deadline,
) -> std::result::Result<Value, String> {
    let target = Target::local(node).map_err(|(_, message)| message)?;
    let arm = arm(repo).map_err(|(_, message)| message)?;
    let text = deadline
        .cap(10.)
        .text(std::process::Command::new("bash").args(["-c", &script(&target)]))?;
    if text.is_empty() {
        return Err(format!("no answer from {node}"));
    }
    let row = parse(&text, node, &arm);
    if row.get("missing").is_some() {
        return Err(format!(
            "no workspace at {node}:{} (tatbot ros deploy)",
            target.root_arg
        ));
    }
    Ok(row)
}
