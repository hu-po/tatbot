//! Stack startup. A simulated lane must be selected before resolving an arm
//! target or taking the turn, and must never use the host's stack.
use super::{
    CLIENT, Result, Runner, Target,
    owner::{self, bad},
    session, stack, status,
};
use crate::{
    EXIT_BUSY, EXIT_GATE_REFUSED, EXIT_USAGE, gates,
    nodes::{self, shell_quote},
};
use serde_json::{Value, json};
use std::{
    env, fs, thread,
    time::{Duration, Instant},
};

pub(super) const STOP_PRESSED: &str = "the emergency stop on the arm's control box is pressed: twist the red button out, then start again";
const SIM_BUSY: &str = include_str!("../ros_sim_busy.sh.in");

pub(super) fn validate_lane(ns: &Value) -> Result<()> {
    let lane = env::var("TATBOT_ROS_LANE").is_ok_and(|s| !s.is_empty());
    match (lane,ns["hardware"].as_str()){
 (false,Some("sim"))=>Err((EXIT_USAGE,"--hardware sim needs TATBOT_ROS_LANE=<0-39> exported: draw, status and down follow it, and without it act on the ros node's live stack".into())),
 (true,Some(hardware)) if hardware!="sim"=>Err((EXIT_USAGE,format!("TATBOT_ROS_LANE selects a sim lane, which runs hardware sim only, not {hardware}"))),
 _=>Ok(())
 }
}

fn write_env(r: &mut Runner, t: &Target, args: &str, effective: &str) -> Result<()> {
    if args.contains(['\n', '\r']) || effective.contains(['\n', '\r']) {
        return Err((
            EXIT_USAGE,
            "a stack setting cannot contain a line break".into(),
        ));
    }
    let data = format!("TATBOT_ROS_ARGS={args}\nTATBOT_ROS_EFFECTIVE={effective}\n");
    r.step(
        "stack.env",
        &t.host(&format!("cat > {}/stack.env", t.root), false),
        Some(data.as_bytes()),
        false,
    )?;
    Ok(())
}

fn sim(r: &mut Runner, t: &Target, ns: &Value, lane: u8) -> Result<i32> {
    let given = ["estop", "relay_addr", "probe", "pattern", "rerun"]
        .into_iter()
        .filter(|k| ns[*k] == true || ns[*k].as_str().is_some_and(|v| !v.is_empty()))
        .map(|k| format!("--{}", k.replace('_', "-")))
        .collect::<Vec<_>>();
    if !given.is_empty() {
        return Err((
            EXIT_USAGE,
            format!(
                "{}: a sim lane takes its e-stop, probe and page from --config (the sim overlay), and runs without Rerun",
                given.join(", ")
            ),
        ));
    }
    let file=ns["config"].as_str().filter(|p|!p.is_empty()).ok_or_else(||(EXIT_USAGE,"--hardware sim needs --config <stack.yaml>: the run's stack with the sim overlay, a path on the ros-sim owner".into()))?;
    let config = gates::expand_tilde(file);
    if !config.is_absolute() || config.parent().is_none() || (t.ssh.is_none() && !config.is_file())
    {
        return Err((
            EXIT_USAGE,
            format!(
                "--config {file}: an absolute path to a stack.yaml on {}",
                t.node
            ),
        ));
    }
    let port = super::transport::SIM_LANES.endpoint_port + 2 * u16::from(lane);
    let endpoint = format!("tcp://127.0.0.1:{port}");
    let touch = if ns["no_touch"] == true {
        " touch:=false"
    } else {
        ""
    };
    let args = format!(
        "hardware:=sim config:={} sim_endpoint:={endpoint} rerun:=false{touch}",
        config.display()
    );
    let eff = format!("hardware=sim lane={lane} config={}", config.display());
    let root = &t.root;
    let run = format!("{root}/repo/containers/ros-sim/run.sh");
    r.say(&format!(
        "# up on {}:{} (sim lane {lane}, container {}): {eff}",
        t.node, t.root_arg, t.units[0]
    ));
    r.say(&format!(
        "#   ros2 launch tatbot_bringup stack.launch.py {args}"
    ));
    r.say(&format!("#   ROS_DOMAIN_ID {}, router 127.0.0.1:{}, sim server {endpoint}, machine relay udp://127.0.0.1:{}",t.domain(),t.port(),port+1));
    let script = SIM_BUSY
        .replace("{run_sh}", &run)
        .replace("{root}", root)
        .replace("{lane}", &lane.to_string());
    let text = r.step("busy", &t.host(&script, false), None, true)?;
    if r.ctx.dry_run {
        r.say("# then refuse (exit 6) while CI runs on the node or the lane is up; exit 1 before a lane deploy")
    }
    let busy = text
        .lines()
        .filter_map(|s| s.strip_prefix("busy="))
        .collect::<Vec<_>>();
    if !busy.is_empty() {
        return Err((EXIT_BUSY, busy.join("; ")));
    }
    if text.contains("missing=1") {
        return Err(bad(format!(
            "no built workspace at {}:{}: TATBOT_ROS_LANE={lane} tatbot ros deploy",
            t.node, t.root_arg
        )));
    }
    r.say(&format!(
        "# {}/stack.env: TATBOT_ROS_ARGS={args} (on stdin)",
        t.root_arg
    ));
    write_env(r, t, &args, &eff)?;
    let mount = shell_quote(&config.parent().unwrap().to_string_lossy());
    r.step(
        "start",
        &t.host(
            &format!("{run} up {root} --mount {mount} && sleep 1 && {run} running {root}"),
            false,
        ),
        None,
        false,
    )?;
    r.say(&format!(
        "# lane {lane} is up: draw, status, logs and down follow it with TATBOT_ROS_LANE={lane}"
    ));
    Ok(0)
}

fn launch(r: &mut Runner, t: &Target, ns: &Value) -> Result<(String, String)> {
    let fitted = owner::fitted(r, t)?;
    let repo = &r.ctx.repo;
    let map = nodes::load_nodes(repo);
    let d = owner::yaml(&repo.join("ros/tatbot_bringup/config/stack.yaml"))?;
    let mut args = Vec::new();
    for (key, flag) in [
        ("hardware", "hardware"),
        ("estop_source", "estop"),
        ("page_source", "page"),
    ] {
        if let Some(value) = ns[flag].as_str() {
            args.push(format!("{key}:={value}"))
        }
    }
    let hardware = ns["hardware"]
        .as_str()
        .or(d["hardware"].as_str())
        .unwrap_or("None");
    let estop = ns["estop"]
        .as_str()
        .or(d["estop"]["source"].as_str())
        .unwrap_or("None");
    let page = ns["page"]
        .as_str()
        .or(d["page"]["source"].as_str())
        .unwrap_or("None");
    if estop == "udp" && (ns["estop"] == "udp" || hardware != "mock") {
        args.push(format!(
            "estop_relay_addr:={}",
            fitted.relay_addr(&map, ns, "--estop udp")?
        ));
    } else if let Some(addr) = ns["relay_addr"].as_str() {
        args.push(format!("estop_relay_addr:={addr}"))
    }
    if ns["probe"] == true {
        args.push("probe:=true".into());
        args.push(format!(
            "probe_relay_addr:={}",
            fitted.relay_addr(&map, ns, "--probe")?
        ))
    }
    // Only a real arm switches the palette's machine (stack.yaml on_rig). A mock or fake one has its own.
    if hardware == "real"
        && d["on_rig"]["machine"]["switch"] == "pi"
        && d["machine"]["addr"].as_str().unwrap_or("").is_empty()
        && !fitted.relay["machine"].is_null()
    {
        args.push(format!(
            "machine_addr:={}",
            fitted.relay_addr(&map, ns, "machine.switch pi")?
        ))
    }
    let keypad = &d["keypad"];
    if !keypad["port"].is_null()
        && keypad["port"] != 0
        && keypad["port"] != "0"
        && keypad["from_addr"].as_str().unwrap_or("").is_empty()
        && let Some(addr) = owner::role_lan(&map, "station")
    {
        args.push(format!("keypad_from:={addr}"))
    }
    if ns["no_touch"] == true {
        args.push("touch:=false".into())
    }
    if ns["rerun"] == true {
        args.push("rerun:=true".into())
    } else if !t.production {
        args.push("rerun:=false".into())
    }
    Ok((
        args.join(" "),
        format!("hardware={hardware} estop={estop} page={page}"),
    ))
}

fn ask_stops(r: &mut Runner, t: &Target, relay: &str) -> Result<Value> {
    let repo = &r.ctx.repo;
    let Some(addr) =
        status::controller(repo).filter(|_| status::arm(repo).as_deref() == Ok("xarm"))
    else {
        return Ok(Value::Null);
    };
    let heard = if relay.is_empty() {
        String::new()
    } else {
        format!(" {} 7640", shell_quote(relay))
    };
    let argv = t.host(&format!("python3 - {}{heard}", shell_quote(&addr)), false);
    let script = fs::read(repo.join("scripts/lib/tatbot_cli/arm_stop.py")).map_err(bad)?;
    let text = r.step("arm stop", &argv, Some(&script), true)?;
    text.lines()
        .rev()
        .find(|s| s.starts_with('{'))
        .map(|s| serde_json::from_str(s).map_err(bad))
        .unwrap_or(Ok(Value::Null))
}

pub(super) fn read_stops(r: &mut Runner, t: &Target, relay: &str) -> Result<Value> {
    let said = ask_stops(r, t, relay)?;
    if said["stop"] != "driven" {
        return Ok(said);
    }
    let report = stack::probe(r, t)?;
    if report["stack"]["safety"].as_object().is_some_and(|rows| {
        !rows.is_empty() && rows.values().all(|row| stack::flag(&row["landed"]))
    }) {
        r.say("# the arm's controller reports an emergency stop its landed driver does not see: stopping the stack to look");
        stack::down(r, t, &json!({}))?;
        return ask_stops(r, t, relay);
    }
    Ok(said)
}

pub(super) fn wait(r: &mut Runner, t: &Target) -> Result<()> {
    let start = Instant::now();
    let cmd = t.in_env(&format!(
        "timeout 10 {CLIENT} status --json 2>/dev/null | tail -1"
    ));
    let unit = &t.units[1];
    let check = format!(
        r#"{} || echo "exited=$(journalctl -u {unit} --since=-60s --no-pager -o cat 2>/dev/null | sed -nE 's/.*(xarm controller error|arm activate failed): //p' | tail -1)""#,
        status::stack_up(t)
    );
    loop {
        let text = r.step("ready", &t.shell(&cmd, false), None, true)?;
        if serde_json::from_str::<Value>(text.trim())
            .is_ok_and(|v| v["safety"].as_object().is_some_and(|m| !m.is_empty()))
        {
            return Ok(());
        }
        let p = r.capture(&t.shell(&check, false), None)?;
        if p.status.code() == Some(255) {
            return Err((
                crate::EXIT_HW_UNREACHABLE,
                format!("no answer from {}", t.node),
            ));
        }
        let content = String::from_utf8_lossy(&p.stdout);
        if let Some(reason) = content.trim().strip_prefix("exited=") {
            if reason.is_empty() {
                return Err(bad(format!(
                    "the stack stopped as it started: no reason in its journal ({unit} on {})",
                    t.node
                )));
            }
            if reason.contains("emergency stop") {
                return Err((EXIT_GATE_REFUSED, STOP_PRESSED.into()));
            }
            return Err(bad(format!("the stack stopped as it started: {reason}")));
        }
        if start.elapsed() >= Duration::from_secs(45) {
            let said = format!(
                r"journalctl -u {unit} --since=-120s --no-pager -o cat 2>/dev/null | sed -nE 's/^\[session-[0-9]+\] //p' | tail -1"
            );
            let p = r.capture(&t.shell(&said, false), None)?;
            let last = String::from_utf8_lossy(&p.stdout);
            return Err(bad(format!(
                "the stack started, but its session does not answer after 45 s; it said last: {}",
                if last.trim().is_empty() {
                    "nothing"
                } else {
                    last.trim()
                }
            )));
        }
        thread::sleep(Duration::from_millis(500))
    }
}

/// Whether the running stack has these settings and its arms are well. `eff` alone is too little: it leaves out the
/// touch probe, and a stack started without it refuses every touch.
fn already_runs(report: &Value, args: &str, eff: &str) -> bool {
    report["args"] == args
        && report["effective"] == eff
        && report["stack"]["safety"].as_object().is_some_and(|rows| {
            !rows.is_empty()
                && rows.values().all(|row| {
                    !stack::flag(&row["controller_error"]) && !stack::flag(&row["latched"])
                })
        })
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    if let Some(lane) = t.lane {
        return sim(r, t, ns, lane);
    }
    if ns["config"].as_str().is_some_and(|s| !s.is_empty()) {
        return Err((
            EXIT_USAGE,
            "--config is a sim lane's stack (--hardware sim); the ros node runs deploy's".into(),
        ));
    }
    let (args, eff) = launch(r, t, ns)?;
    if ns["if_needed"] == true && !r.ctx.dry_run {
        let report = stack::probe(r, t)?;
        if already_runs(&report, &args, &eff) {
            r.say(&format!(
                "# the stack already runs with {eff}; skipping restart"
            ));
            return Ok(0);
        }
    }
    r.say(&format!(
        "# up on {}:{} ({}): {eff}",
        t.node,
        t.root_arg,
        t.units.join(" and ")
    ));
    let real = eff.starts_with("hardware=real ");
    if real && eff.contains("estop=none") {
        r.say("# note: hardware real with estop none: no e-stop input; the arm's rocker switch is the only stop (--estop udp|serial)")
    }
    r.say(format!("#   ros2 launch tatbot_bringup stack.launch.py {args}").trim_end());
    r.say(&format!(
        "# {}/stack.env: TATBOT_ROS_ARGS={args} (on stdin)",
        t.root_arg
    ));
    if r.ctx.dry_run {
        r.say("# then refuse (exit 6) while the stack is up and its node runs a calibration step or an arm run (draw, touch, inspect, views)")
    } else if r
        .capture(&t.shell(&status::stack_up(t), false), None)?
        .status
        .success()
    {
        session::busy(
            r,
            t,
            ". A restart would land the arm out of it, so `up` refuses; a run that is stuck is stopped with `tatbot ros down`, and `tatbot ros up` then starts the stack",
        )?
    }
    if real {
        let said = read_stops(r, t, "")?;
        if r.ctx.dry_run {
            r.say("# then refuse (exit 3) while the emergency stop on the arm's control box is pressed")
        } else if said["stop"] == "pressed" {
            return Err((EXIT_GATE_REFUSED, STOP_PRESSED.into()));
        }
    }
    let faulted = stack::land_before_stop(r, t, ns["hold"] == true)?;
    write_env(r, t, &args, &eff)?;
    stack::restart(r, t)?;
    for arm in faulted {
        stack::land_after_fault(r, t, &arm)?
    }
    if !r.ctx.dry_run && ns["no_wait"] != true {
        wait(r, t)?
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stack_without_the_touch_probe_is_not_the_one_a_calibration_asks_for() {
        let (plain, probed) = ("hardware:=real", "hardware:=real probe:=true");
        let eff = "hardware=real estop=udp page=constellation";
        let running = |args: &str, latched: bool| {
            json!({"args": args, "effective": eff,
                   "stack": {"safety": {"xarm": {"controller_error": false, "latched": latched}}}})
        };
        assert!(already_runs(&running(probed, false), probed, eff));
        assert!(!already_runs(&running(plain, false), probed, eff));
        assert!(!already_runs(&running(probed, true), probed, eff));
        assert!(!already_runs(&json!({"effective": eff}), probed, eff));
    }
}
