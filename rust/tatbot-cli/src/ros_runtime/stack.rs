//! Arm lifecycle shared by stop, wake and recovery. A missing SafetyState
//! cannot be taken as evidence the driver released the arm.
use super::{CLIENT, Result, Runner, Target, status};
use crate::{EXIT_GATE_REFUSED, EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, nodes::shell_quote};
use serde_json::Value;
use std::{
    fs, thread,
    time::{Duration, Instant},
};

const LAND_PROBE: &str = include_str!("../ros_land_probe.sh.in");
const READY_PAGE: &str = include_str!("../ros_ready_page.sh.in");
pub(super) fn land_command() -> String {
    format!("timeout 150 {CLIENT} land")
}

pub(super) fn flag(value: &Value) -> bool {
    value == true || value.as_f64().is_some_and(|v| v != 0.)
}
fn show(value: &Value) -> String {
    match value {
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::String(s) => s.clone(),
        _ => value.to_string(),
    }
}

fn status_probe_script(t: &Target) -> String {
    t.in_env(&format!(
        r#"echo "client=$(timeout 15 {CLIENT} status --json 2>/dev/null | tail -1)""#
    ))
}

pub(super) fn probe_script(t: &Target) -> String {
    LAND_PROBE
        .replace("{{", "{")
        .replace("}}", "}")
        .replace("{driver_lock}", "/tmp/tatbot-arm-driver.lock")
        .replace("{unit_up}", &status::stack_up(t))
        .replace("{root}", &t.root)
        .replace("{client_status}", &status_probe_script(t))
}

pub(super) fn probe(r: &mut Runner, t: &Target) -> Result<Value> {
    let text = r.step("arms", &t.shell(&probe_script(t), false), None, true)?;
    Ok(status::parse(&text, &t.node, ""))
}

pub(super) fn land(r: &mut Runner, t: &Target, arm: &str) -> Result<()> {
    r.step(
        &format!("land {arm}"),
        &t.shell(&t.in_env(&land_command()), false),
        None,
        false,
    )?;
    Ok(())
}

fn refuse_in_cap(r: &mut Runner, t: &Target, arm: Option<&str>) -> Result<()> {
    let pattern = arm.map(shell_quote).unwrap_or_else(|| "*".into());
    let cmd = format!("ls $HOME/.local/state/tatbot/in-cap-{pattern}.json 2>/dev/null || true");
    let found = r.step("in-cap", &t.shell(&cmd, false), None, true)?;
    if !found.trim().is_empty() {
        return Err((
            EXIT_GATE_REFUSED,
            format!(
                "a tool may be in a palette cap ({}): stopping without landing would drop it into the cap. Withdraw it first: resume the run (tatbot ros draw <program> --resume <run>), whose next draw withdraws before anything, or, when the stack cannot withdraw it, lift it out by hand and remove the marker once clear",
                found.trim().replace('\n', ", ")
            ),
        ));
    }
    Ok(())
}

fn effective<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.split_whitespace()
        .find_map(|item| item.strip_prefix(key))
}

fn hardware(r: &Runner, text: &str) -> String {
    if !text.is_empty() {
        return effective(text, "hardware=").unwrap_or_default().into();
    }
    fs::read(r.ctx.repo.join("ros/tatbot_bringup/config/stack.yaml"))
        .ok()
        .and_then(|bytes| serde_yaml::from_slice::<Value>(&bytes).ok())
        .and_then(|doc| doc["hardware"].as_str().map(String::from))
        .unwrap_or_default()
}

fn holds_no_arm(report: &Value, hardware: &str) -> bool {
    matches!(hardware, "fake" | "sim" | "mock") || report["driver_lock"] == "free"
}

/// How the running stack's arms stand. One question can go unanswered while the stack is well: its client's messaging
/// session can come up deaf and then hang as it closes, and the next process is answered at once. Asking moves nothing.
fn arms(r: &mut Runner, t: &Target) -> Result<Value> {
    let mut report = probe(r, t)?;
    for _ in 0..2 {
        let Some(text) = report["effective"].as_str() else {
            break;
        };
        let answered = report["stack"]["safety"].as_object().is_some_and(|m| !m.is_empty());
        if r.ctx.dry_run || answered || holds_no_arm(&report, &hardware(r, text)) {
            break;
        }
        r.say("# no arm answered: asking again");
        report = probe(r, t)?;
    }
    Ok(report)
}

fn unanswered(report: &Value, hardware: &str) -> Result<()> {
    if holds_no_arm(report, hardware) {
        return Ok(());
    }
    let why = report["stack"]["error"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("no SafetyState");
    let hardware = if hardware.is_empty() {
        "unknown"
    } else {
        hardware
    };
    let lock = report["driver_lock"].as_str().unwrap_or("unknown");
    Err((
        EXIT_GATE_REFUSED,
        format!(
            "the stack is running (hardware {hardware}, driver lock {lock}) but no arm answered ({why:.200}), so none can be landed, or seen landed, before it stops; an arm that has not landed can drop when its driver exits. Either its session hung while the driver holds the arm, or this install's message types no longer match the running stack's. Look at the arm: once it is at rest (or you accept the drop), `tatbot ros down --hold`, then go on (`tatbot ros up` with the same flags, or the command that refused)"
        ),
    ))
}

pub(super) fn land_before_stop(r: &mut Runner, t: &Target, hold: bool) -> Result<Vec<String>> {
    if hold {
        refuse_in_cap(r, t, None)?;
        r.say("# --hold: stopping without landing; an arm that has not landed can drop when its driver exits");
        return Ok(vec![]);
    }
    let report = arms(r, t)?;
    if r.ctx.dry_run {
        r.say("# then, when the stack runs hardware other than mock: `client land` for each arm that has not landed and reports no controller error, before the stop (--hold skips this)");
        return Ok(vec![]);
    }
    let Some(text) = report["effective"].as_str() else {
        return Ok(vec![]);
    };
    r.say(&format!(
        "# the stack runs with {}",
        if text.is_empty() {
            "(stack.yaml defaults)"
        } else {
            text
        }
    ));
    let hardware = hardware(r, text);
    let Some(rows) = report["stack"]["safety"]
        .as_object()
        .filter(|m| !m.is_empty())
    else {
        unanswered(&report, &hardware)?;
        r.say(&format!("# no SafetyState from the stack (hardware {hardware}, driver lock {}): no driver holds an arm, so nothing can drop",show(&report["driver_lock"])));
        return Ok(vec![]);
    };
    let mut faulted = vec![];
    for (arm, row) in rows {
        r.say(&format!(
            "# {arm}: landed={} latched={} ({}) estop_ok={} controller_error={}",
            show(&row["landed"]),
            show(&row["latched"]),
            show(&row["latch_reason"]),
            show(&row["estop_ok"]),
            show(&row["controller_error"])
        ));
        if hardware == "mock" || flag(&row["landed"]) {
            continue;
        }
        if flag(&row["controller_error"]) {
            refuse_in_cap(r, t, Some(arm))?;
            r.say(&format!("# {arm}: the controller reports an error and refuses to land; it lands after the restart"));
            faulted.push(arm.clone());
        } else if let Err((code, detail)) = land(r, t, arm) {
            if code == EXIT_HW_UNREACHABLE {
                return Err((code, format!("{arm} did not land ({detail}). Restart or stop without landing: --hold")));
            }
            return Err((
                EXIT_TOOL_FAILED,
                format!(
                    "{arm} did not land ({detail}); the stack is still up and holding. Release the e-stop and run `tatbot ros decide land`, or stop without landing: --hold"
                ),
            ));
        }
    }
    Ok(faulted)
}

pub(super) fn down(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let mut units = t.units[1..].to_vec();
    if ns["router"] == true && t.lane.is_none() {
        units.push(t.units[0].clone())
    }
    let what = if let Some(id) = t.lane {
        format!("sim lane {id} ({})", t.units[0])
    } else {
        units.join(" ")
    };
    r.say(&format!("# down on {}:{}: stop {what}", t.node, t.root_arg));
    land_before_stop(r, t, ns["hold"] == true)?;
    if t.lane.is_some() {
        let root = &t.root;
        r.step(
            "stop",
            &t.host(
                &format!("{root}/repo/containers/ros-sim/run.sh down {root}"),
                false,
            ),
            None,
            false,
        )?;
        let adopt = format!(
            "{root}/repo/scripts/tatbot logs adopt {root}/logs || echo \"# adopt failed (exit $?): the lane's runs stay in {root}/logs\""
        );
        r.step("adopt", &t.host(&adopt, false), None, false)?;
    } else {
        let command = format!(
            "sudo systemctl stop {what}; systemctl is-active {} || true",
            t.units.join(" ")
        );
        r.step("stop", &t.shell(&command, false), None, false)?;
    }
    Ok(0)
}

fn ready_status_script(t: &Target) -> String {
    t.in_env(&format!(
        "timeout 15 {CLIENT} status --json 2>/dev/null | tail -1"
    ))
}

pub(super) fn ready(r: &mut Runner, t: &Target, arm: &str, awake: bool, page: bool) -> Result<()> {
    if !awake {
        let start = Instant::now();
        let cmd = ready_status_script(t);
        loop {
            let raw = r.step("ready", &t.shell(&cmd, false), None, true)?;
            if let Ok(doc) = serde_json::from_str::<Value>(raw.trim()) {
                let row = &doc["safety"][arm];
                if ["landed", "latched"]
                    .iter()
                    .all(|k| row[*k] == false || row[*k].as_f64() == Some(0.))
                {
                    break;
                }
            }
            if start.elapsed() >= Duration::from_secs(90) {
                return Err((
                    EXIT_TOOL_FAILED,
                    format!("{arm} not active 90 s after waking it: {}", raw.trim()),
                ));
            }
            thread::sleep(Duration::from_millis(500))
        }
    }
    if page {
        let cmd = format!(
            "source {}/env.sh\n{}",
            t.root,
            READY_PAGE.replace("{wait_s}", "10")
        );
        r.step("ready", &t.shell(&cmd, false), None, false)?;
    }
    Ok(())
}

fn wake_command_script(t: &Target) -> String {
    t.in_env(&format!("timeout 60 {CLIENT} wake"))
}

pub(super) fn wake(r: &mut Runner, t: &Target, arm: &str, page: bool, rest: bool) -> Result<()> {
    let report = probe(r, t)?;
    if r.ctx.dry_run {
        let when = if rest {
            format!("# then land {arm} unless it has landed")
        } else {
            format!("# then, when {arm} reports landed")
        };
        r.say(&format!(
            "{when}: wake {arm} alone and wait for it active{}",
            if page {
                " and, on the constellation page source, a measured page"
            } else {
                ""
            }
        ));
        return Ok(());
    }
    let row = &report["stack"]["safety"][arm];
    if !flag(&row["landed"]) {
        if !rest || row.as_object().is_none_or(|m| m.is_empty()) {
            return Ok(());
        }
        r.say(&format!(
            "# {arm} is awake where its last goal left it: landing it, so it is taken back at rest"
        ));
        land(r, t, arm)?;
    }
    r.say(&format!("# {arm} landed and idle: waking it alone"));
    let raw = r.step(
        &format!("wake {arm}"),
        &t.shell(&wake_command_script(t), false),
        None,
        false,
    )?;
    let awake = raw
        .lines()
        .rev()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .find(Value::is_object)
        .is_some_and(|d| d["ok"] == true && d["woken"] == true);
    let source =
        effective(report["effective"].as_str().unwrap_or_default(), "page=").unwrap_or_default();
    if let Err(error) = ready(
        r,
        t,
        arm,
        awake,
        page && matches!(source, "" | "constellation"),
    ) {
        r.say(&format!("# not ready: landing {arm} again"));
        if let Err((_, msg)) = land(r, t, arm) {
            r.say(&format!(
                "# {arm} did not land ({msg}); it holds (tatbot ros decide land)"
            ))
        }
        return Err(error);
    }
    Ok(())
}

fn lane_router_command(t: &Target) -> String {
    debug_assert!(!t.production && t.lane.is_none());
    t.in_env(concat!(
        r#"export ZENOH_CONFIG_OVERRIDE="$ZENOH_ROUTER_OVERRIDE"; "#,
        r#"_z=""; IFS=: read -r -a _p <<< "${AMENT_PREFIX_PATH:-/opt/ros/jazzy}"; "#,
        r#"for _d in "${_p[@]}"; do if [ -n "$_d" ] && [ -f "$_d/lib/rmw_zenoh_cpp/rmw_zenohd" ] && [ -x "$_d/lib/rmw_zenoh_cpp/rmw_zenohd" ]; then _z="$_d/lib/rmw_zenoh_cpp/rmw_zenohd"; break; fi; done; "#,
        r#"if [ -n "$_z" ]; then exec "$_z"; else exec ros2 run rmw_zenoh_cpp rmw_zenohd; fi"#,
    ))
}

fn lane_start(t: &Target) -> String {
    debug_assert!(!t.production && t.lane.is_none());
    let router = &t.units[0];
    let stack = &t.units[1];
    let root = &t.root;
    let run = "sudo systemd-run --quiet --collect --uid \"$USER\" --setenv=HOME=\"$HOME\" --unit";
    let router_cmd = shell_quote(&lane_router_command(t));
    let stack_cmd =
        shell_quote(&t.in_env("exec ros2 launch tatbot_bringup stack.launch.py $TATBOT_ROS_ARGS"));
    format!(
        "sudo systemctl stop {stack} {router} 2>/dev/null; sudo systemctl reset-failed {stack} {router} 2>/dev/null; {run} {router} -p Restart=on-failure -p RestartSec=2 /bin/bash -c {router_cmd} && {run} {stack} -p Requires={router} -p After={router} -p LimitRTPRIO=95 -p LimitMEMLOCK=infinity -p KillSignal=SIGINT -p TimeoutStopSec=20 -p EnvironmentFile=-{root}/stack.env /bin/bash -c {stack_cmd}"
    )
}

pub(super) fn restart(r: &mut Runner, t: &Target) -> Result<()> {
    if t.lane.is_some() {
        let root = &t.root;
        let run = format!("{root}/repo/containers/ros-sim/run.sh");
        r.step(
            "restart",
            &t.host(
                &format!("{run} down {root} && {run} up {root} && sleep 3 && {run} running {root}"),
                false,
            ),
            None,
            false,
        )?;
        return Ok(());
    }
    let start = if t.production {
        format!("sudo systemctl restart {}", t.units.join(" "))
    } else {
        lane_start(t)
    };
    let check=t.units.iter().map(|unit|format!("case \"$(systemctl is-active {unit} 2>&1)\" in active|*\"Failed to\"*) true;; *) false;; esac")).collect::<Vec<_>>().join(" && ");
    let args = t.shell(&format!("{start} && sleep 3 && {check}"), false);
    r.step("restart", &args, None, false)
        .map_err(|(code, msg)| {
            let hint = if t.production {
                "; units installed? (tatbot ros deploy --units)"
            } else {
                ""
            };
            (
                if code == EXIT_HW_UNREACHABLE { code } else { 1 },
                format!("{msg}; journalctl -u {} on {}{hint}", t.units[1], t.node),
            )
        })?;
    Ok(())
}

pub(super) fn land_after_fault(r: &mut Runner, t: &Target, arm: &str) -> Result<()> {
    r.say(&format!("# {arm}: its controller reported an error before the restart: withdrawing the pen and landing it"));
    ready(r, t, arm, false, false)?;
    land(r, t, arm)
}

pub(super) fn recover(r: &mut Runner, t: &Target, arm: &str) -> Result<()> {
    if r.ctx.dry_run {
        r.say(&format!("# a draw that ends with {arm}'s controller reporting an error restarts the stack and lands {arm}, the pen withdrawn first"));
        return Ok(());
    }
    if !flag(&probe(r, t)?["stack"]["safety"][arm]["controller_error"]) {
        return Ok(());
    }
    r.say(&format!("# {arm}: the controller dropped during the run; restarting the stack to withdraw the pen and land it"));
    let faulted = land_before_stop(r, t, false)?;
    if !faulted.is_empty() {
        restart(r, t)?;
        for arm in faulted {
            land_after_fault(r, t, &arm)?;
        }
    }
    Ok(())
}
