//! Full rig setup (`tatbot ros setup`), partial calibration (`--only`, `--rig-only`,
//! `--cartridge-only`), and read-only calibration due overview (`--due`).
use super::{
    CLIENT, Result, Runner, Target, calib, cancel, cartridge::show, deploy,
    owner::{self, bad},
    registration, session, stack, status, up,
};
use crate::{
    EXIT_GATE_REFUSED, EXIT_HW_UNREACHABLE, EXIT_USAGE, calib_due,
    nodes::{self, shell_quote},
    ros_plans::general,
    shell_join, vision,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const BUTTON_PRESSED: &str =
    "the palette's emergency stop button is pressed: release it, then start again";
const BUTTON_SILENT: &str = "the palette's emergency stop button does not answer: check that the palette's computer is on and connected";
const OVERHEAD_MOVED: &str =
    "the overhead camera has moved since it was calibrated, so it must be calibrated first";
const PALETTE_TILTED: &str =
    "the palette leans more than the 45 degrees the arm can work around, so set it flatter";
const LENGTH_NOTE: &str = "the tip and its length";

const SETUP_HOLDS: i64 = 40;
const SETUP_HEIGHTS: [f64; 4] = [0.10, 0.14, 0.18, 0.22];
const FIND_HOLDS: i64 = 48;
const SETUP_MIN: [(&str, u32); 6] = [
    ("register", 12),
    ("overhead", 10),
    ("station", 6),
    ("height", 2),
    ("gauge", 13),
    ("page", 3),
];

fn supplied(ns: &Value, key: &str) -> bool {
    ns[key] == true || ns[key].as_str().is_some_and(|s| !s.is_empty())
}

fn only_parts(ns: &Value) -> Vec<String> {
    ns["only"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(super) fn validate(ns: &Value) -> Result<()> {
    let rig_only = ns["rig_only"] == true;
    let cartridge_only = ns["cartridge_only"] == true;
    let only = only_parts(ns);
    let has_start = supplied(ns, "start");
    let has_tile = supplied(ns, "tile");
    let has_verify = supplied(ns, "verify");
    if supplied(ns, "prior") && !rig_only {
        return Err((EXIT_USAGE, "setup --prior requires --rig-only".into()));
    }
    if cartridge_only && (rig_only || has_start || has_tile || has_verify) {
        return Err((
            EXIT_USAGE,
            "setup --cartridge-only runs one step: no --rig-only, --from, --tile or --verify"
                .into(),
        ));
    }
    if !only.is_empty() && (rig_only || cartridge_only || has_start || has_tile || has_verify) {
        return Err((
            EXIT_USAGE,
            "setup --only measures the named parts alone: no --rig-only, --cartridge-only, --from, --tile or --verify"
                .into(),
        ));
    }
    let start = ns["start"].as_str().filter(|s| !s.is_empty());
    if rig_only && (has_tile || !matches!(start, None | Some("register" | "station"))) {
        return Err((
            EXIT_USAGE,
            "rig-only setup takes no --tile and resumes at register or station".into(),
        ));
    }
    Ok(())
}

fn setup_minutes(start: Option<&str>) -> u32 {
    let key = start.filter(|s| !s.is_empty()).unwrap_or("register");
    let idx = SETUP_MIN.iter().position(|(k, _)| *k == key).unwrap_or(0);
    SETUP_MIN[idx..].iter().map(|(_, m)| *m).sum()
}

fn read_calibrations(r: &mut Runner, t: &Target, arm: &str) -> Result<Value> {
    let script = fs::read(r.ctx.repo.join("scripts/lib/tatbot_cli/calib_read.py")).map_err(bad)?;
    let calib_dir = format!("{}/calib", t.root_arg);
    let argv = t.host(
        &format!(
            "python3 - {} {}",
            shell_quote(arm),
            shell_quote(&calib_dir)
        ),
        false,
    );
    let out = r.step("calibrations", &argv, Some(&script), true)?;
    Ok(registration::outcome(&out))
}

fn session_camera(repo: &Path) -> Result<String> {
    let doc = owner::yaml(&repo.join("ros/tatbot_bringup/config/stack.yaml"))?;
    Ok(doc["page"]["camera"]
        .as_str()
        .unwrap_or_default()
        .to_owned())
}

pub(super) fn due(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    validate(ns)?;
    let arm = status::arm(&r.ctx.repo)?;
    if r.ctx.dry_run {
        let _ = read_calibrations(r, t, &arm)?;
        let _ = super::cartridge::status_report(r, t)?;
        return Ok(0);
    }
    let mut sink = std::io::sink();
    let (read, cartridge, kind, by_touch, blocked) = {
        let mut silent = Runner {
            ctx: r.ctx,
            out: &mut sink,
            err: r.err,
            env: r.env,
            launch: r.launch,
            log: None,
        };
        let read = read_calibrations(&mut silent, t, &arm)?;
        let cartridge = super::cartridge::status_report(&mut silent, t)?;
        let tool_id = cartridge["tool_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad("cartridge status returned no tool_id"))?;
        let tool_doc = owner::yaml(&r.ctx.repo.join(format!("config/tools/{tool_id}.yaml")))?;
        let kind = tool_doc["kind"].as_str().unwrap_or_default().to_owned();
        let accuracy = tool_doc["calibration"]["accuracy_profile"]
            .as_str()
            .unwrap_or_default();
        let by_touch = calib::measured_by_touch(accuracy, &mut silent, t)?;
        let blocked = if by_touch {
            calib::length_unmeasured(&cartridge).to_owned()
        } else if kind == "ultrasound_probe" {
            String::new()
        } else {
            calib::palette_camera_unreachable(&mut silent, t)?
        };
        (read, cartridge, kind, by_touch, blocked)
    };
    let cameras = vision::mounted_for_arm(&r.ctx.repo, &arm).map_err(bad)?;
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let rows =
        calib_due::overview(&read, &cartridge, &kind, &cameras, &blocked, now_s, by_touch)
            .map_err(bad)?;
    if r.ctx.json {
        let payload = json!({"tool_id": cartridge["tool_id"], "parts": rows});
        let _ = writeln!(r.out, "{payload}");
        return Ok(0);
    }
    let mut due_parts = Vec::new();
    for row in &rows {
        let state = row["state"].as_str().unwrap_or("");
        let part = row["part"].as_str().unwrap_or("");
        let name = row["name"].as_str().unwrap_or("");
        let why = row["why"].as_str().unwrap_or("");
        let minutes = row["minutes"].as_i64().unwrap_or(0);
        let detail = row["detail"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        let _ = writeln!(
            r.out,
            "{state:<8} {part:<9} {name}: {why}{detail}; about {minutes} min"
        );
        if state == "due" {
            due_parts.push(part);
        }
    }
    if due_parts.is_empty() {
        let _ = writeln!(r.out, "nothing is due");
    } else {
        let _ = writeln!(
            r.out,
            "run what is due: tatbot ros setup --only {}",
            due_parts.join(" ")
        );
    }
    Ok(0)
}

fn held_by_stop(r: &mut Runner, t: &Target, arm: &str) -> bool {
    stack::probe(r, t)
        .ok()
        .is_some_and(|report| report["stack"]["safety"][arm]["estop_ok"] == false)
}

fn refuse_pressed_stops(r: &mut Runner, t: &Target, ns: &Value) -> Result<()> {
    let relay = if ns["estop"] == "udp" {
        let map = nodes::load_nodes(&r.ctx.repo);
        owner::fitted(r, t)?.relay_addr(&map, ns, "--estop udp")?
    } else {
        String::new()
    };
    let said = up::read_stops(r, t, &relay)?;
    let mut button = said["button"].as_str().unwrap_or_default();
    if button == "driven" {
        button = if held_by_stop(r, t, "xarm") {
            "pressed"
        } else {
            "released"
        };
    }
    let mut pressed = Vec::new();
    if said["stop"] == "pressed" {
        pressed.push(up::STOP_PRESSED);
    }
    if button == "pressed" {
        pressed.push(BUTTON_PRESSED);
    }
    if button == "silent" {
        pressed.push(BUTTON_SILENT);
    }
    if !pressed.is_empty() {
        return Err((EXIT_GATE_REFUSED, pressed.join("; ")));
    }
    Ok(())
}

fn see_palette(r: &mut Runner, t: &Target, overhead_first: bool) -> Result<()> {
    match registration::fix(r, t, "", true, 1) {
        Ok(_) => Ok(()),
        Err((code, msg)) => {
            if overhead_first && (msg == OVERHEAD_MOVED || msg == PALETTE_TILTED) {
                r.say("# the overhead camera sees the palette but has moved, so it is calibrated first");
                Ok(())
            } else {
                Err((code, msg))
            }
        }
    }
}

pub(super) fn start(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let only = only_parts(ns);
    let full_setup = ns["rig_only"] != true && ns["cartridge_only"] != true && only.is_empty();
    let minutes = full_setup.then(|| setup_minutes(ns["start"].as_str()));
    session::start_with(r, t, "setup", ns, minutes, |r| {
        if ns["hardware"] == "real" {
            refuse_pressed_stops(r, t, ns)?;
            if only.iter().any(|p| p == "wrist" || p == "tool") {
                stack::land_before_stop(r, t, false)?;
                see_palette(r, t, only.iter().any(|p| p == "overhead"))?;
            }
        }
        Ok(())
    })
}

fn setup_stack(r: &mut Runner, t: &Target, ns: &Value) -> Result<Value> {
    let mut hardware = ns["hardware"].as_str().map(str::to_owned);
    if hardware.is_none() && !r.ctx.dry_run {
        let state = stack::probe(r, t)?;
        if let Some(eff) = state["effective"].as_str() {
            for tok in eff.split_whitespace() {
                if let Some(val) = tok.strip_prefix("hardware=")
                    && matches!(val, "mock" | "fake" | "real")
                {
                    hardware = Some(val.to_owned());
                    break;
                }
            }
        }
    }
    Ok(json!({
        "hardware": hardware,
        "estop": ns["estop"],
        "relay_addr": ns["relay_addr"],
        "probe": true,
        "no_touch": false,
        "rerun": ns["rerun"] == true,
        "hold": false,
        "config": Value::Null,
        "no_wait": false,
    }))
}

fn deploy_if_behind(r: &mut Runner, t: &Target) -> Result<()> {
    let here = Command::new("git")
        .arg("-C")
        .arg(&r.ctx.repo)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_owned()
        })
        .unwrap_or_default();
    let there_raw = r.step(
        "deployed",
        &t.shell(&format!("head -1 {}/repo/REVISION 2>/dev/null; true", t.root), false),
        None,
        true,
    )?;
    let there = there_raw
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_owned();
    if there.is_empty() || here.is_empty() || there == here {
        return Ok(());
    }
    let behind = Command::new("git")
        .arg("-C")
        .arg(&r.ctx.repo)
        .args(["merge-base", "--is-ancestor", &there, &here])
        .status()
        .is_ok_and(|s| s.success());
    let there_short: String = there.chars().take(12).collect();
    let here_short: String = here.chars().take(12).collect();
    if behind {
        r.say(&format!(
            "# the ros node runs {there_short}, older than this checkout's {here_short}: deploying it first"
        ));
        let deploy_ns = json!({"no_build": false, "units": false, "clean": false});
        deploy::run(r, t, &deploy_ns)?;
    } else {
        r.say(&format!(
            "# the ros node runs {there_short}, which this checkout ({here_short}) does not have: left as it is (git pull here, or deploy from the newer checkout)"
        ));
    }
    Ok(())
}

fn measured_lines(r: &mut Runner, t: &Target) -> Vec<String> {
    let report = match super::cartridge::status_report(r, t) {
        Ok(doc) => doc,
        Err((_, msg)) => {
            return vec![format!("the fitted cartridge could not be read ({msg})")];
        }
    };
    let tip = &report["tip"];
    let touch = &tip["touchoff"];
    let length = if touch["note"] == LENGTH_NOTE {
        "measured"
    } else {
        "NOT measured (the installed one)"
    };
    let method = touch["method"].as_str().unwrap_or("?");
    let session_id = touch["session"].as_str().unwrap_or("?");
    let mut lines = vec![format!(
        "{}'s tip across its axis: {}, {method} ({session_id}); its length {length}",
        show(&report["tool_id"]),
        show(&tip["state"])
    )];
    for (role, gauge) in report["gauges"].as_object().into_iter().flatten() {
        let how = match gauge["derived"].as_str().filter(|s| !s.is_empty()) {
            Some(src) => format!("derived from {src}'s tip, not measured, for"),
            None => "measured with".into(),
        };
        let detail = if gauge["current"] == true {
            format!("{how} {} ({})", show(&gauge["measured_with"]), show(&gauge["utc"]))
        } else {
            format!(
                "NOT measured with this cartridge ({}, {})",
                show(&gauge["measured_with"]),
                show(&gauge["utc"])
            )
        };
        lines.push(format!("wrist camera {role}'s tip: {detail}"));
    }
    let height_src = report["station_touch"]["height_source"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("NOT measured, the station touch's own (a needle's touch never trips on the ball's top): tatbot ros calib height, or calib height --camera ROLE through a wrist gauge");
    lines.push(format!("ball height: {height_src}"));
    lines
}

fn finish_setup(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    timings: &[(String, f64)],
    profile: Option<&Value>,
) {
    let held = !r.ctx.dry_run && held_by_stop(r, t, arm);
    if held {
        r.say(&format!(
            "# {arm} holds where it is: the emergency stop is pressed"
        ));
    } else if !r.ctx.dry_run
        && let Err((_, msg)) = stack::land(r, t, arm)
    {
        r.say(&format!(
            "# {arm} did not land ({msg}); it holds (tatbot ros decide land)"
        ));
    }
    for (label, seconds) in timings {
        r.say(&format!("# setup: {label} {:.1} min", seconds / 60.0));
    }
    if !r.ctx.dry_run && profile.is_none_or(|p| p["mode"] == "tube") {
        for line in measured_lines(r, t) {
            r.say(&format!("# measured: {line}"));
        }
    }
}

fn timed<F>(r: &mut Runner, timings: &mut Vec<(String, f64)>, label: &str, body: F) -> Result<()>
where
    F: FnOnce(&mut Runner) -> Result<i32>,
{
    let started = Instant::now();
    r.say(&format!("# setup: {label}"));
    let code = body(r)?;
    timings.push((label.to_owned(), started.elapsed().as_secs_f64()));
    if code != 0 {
        return Err((code, format!("{label} failed (exit {code})")));
    }
    Ok(())
}

fn heading_str(ns: &Value) -> String {
    ns["heading_deg"]
        .as_f64()
        .map(general)
        .or_else(|| ns["heading_deg"].as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn resume_flags(ns: &Value, tool_override: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    for (flag, key) in [
        ("--hardware", "hardware"),
        ("--estop", "estop"),
        ("--relay-addr", "relay_addr"),
    ] {
        if let Some(val) = ns[key].as_str().filter(|s| !s.is_empty()) {
            out.extend([flag.into(), val.into()]);
        }
    }
    if ns["rig_only"] == true {
        out.push("--rig-only".into());
        if let Some(prior) = ns["prior"].as_str().filter(|s| !s.is_empty()) {
            out.extend(["--prior".into(), prior.into()]);
        }
        if let Some(tool) = tool_override.filter(|s| !s.is_empty()) {
            out.extend(["--ee-tool".into(), tool.into()]);
        }
        if let Some(h) = ns["heading_deg"].as_f64() {
            out.push(format!("--heading-deg={}", general(h)));
        }
    }
    if let Some(verify) = ns["verify"].as_str().filter(|s| !s.is_empty()) {
        out.extend(["--verify".into(), verify.into()]);
    }
    if ns["rerun"] == true {
        out.push("--rerun".into());
    }
    out
}

fn up_with_page(r: &mut Runner, t: &Target, stack_cfg: &Value, page: &str, if_needed: bool) -> Result<i32> {
    let mut cfg = stack_cfg.clone();
    cfg["page"] = json!(page);
    cfg["if_needed"] = json!(if_needed);
    up::run(r, t, &cfg)
}

fn parse_table_z(argv: &[Value]) -> Option<f64> {
    let strs: Vec<&str> = argv.iter().filter_map(Value::as_str).collect();
    for i in 0..strs.len() {
        if strs[i] == "--table-z" {
            if let Some(val) = strs.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                return Some(val);
            }
        } else if let Some(rest) = strs[i].strip_prefix("--table-z=")
            && let Ok(val) = rest.parse::<f64>()
        {
            return Some(val);
        }
    }
    None
}

fn repeat_registration(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    tool: Option<&str>,
) -> Result<i32> {
    let installed = read_calibrations(r, t, arm)?;
    let overhead = &installed["overhead"];
    if overhead.is_null() || !overhead.is_object() {
        return Err((
            EXIT_GATE_REFUSED,
            "the overhead camera was never calibrated to this arm: tatbot ros setup --rig-only"
                .into(),
        ));
    }
    let argv = overhead["argv"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let table_z = parse_table_z(argv);
    let prior = overhead["run"].as_str().unwrap_or_default();
    let reg_ns = json!({
        "table_z": table_z,
        "center": Value::Null,
        "spread": Value::Null,
        "heights": Value::Null,
        "max_holds": 0,
        "holds": FIND_HOLDS,
        "find": true,
        "prior": prior,
        "adopt": true,
        "plan_only": false,
        "wrist_only": true,
        "cover_tags": false,
        "verify": "",
    });
    registration::run_with_tool(r, t, "register", &reg_ns, tool)
}

fn calib_ns(
    action: &str,
    heading: &str,
    station_only: bool,
    camera: &str,
    adopt: bool,
    mount_only: bool,
    ball_reference: bool,
) -> Value {
    json!({
        "action": action,
        "run": "",
        "attitudes": "",
        "heading_deg": heading,
        "station_only": station_only,
        "camera": camera,
        "adopt": adopt,
        "force": false,
        "across_only": false,
        "derive_gauges": false,
        "tile": "",
        "convex_tilts": false,
        "mount_only": mount_only,
        "ball_reference": ball_reference,
    })
}

struct RigCtx<'a> {
    t: &'a Target,
    arm: &'a str,
    ns: &'a Value,
    tool: Option<&'a str>,
    wrap_resume: bool,
}

fn run_rig_step<F>(
    r: &mut Runner,
    ctx: &RigCtx<'_>,
    timings: &mut Vec<(String, f64)>,
    label: &str,
    body: F,
) -> Result<()>
where
    F: FnOnce(&mut Runner) -> Result<i32>,
{
    match timed(r, timings, label, body) {
        Ok(()) => Ok(()),
        Err((code, msg)) if ctx.wrap_resume => {
            let flags = shell_join(&resume_flags(ctx.ns, ctx.tool));
            Err((
                code,
                format!(
                    "{msg}; once fixed, resume from this step: tatbot ros setup {flags} --from station --detach"
                ),
            ))
        }
        Err(e) => Err(e),
    }
}

fn run_rig_measurements(
    r: &mut Runner,
    ctx: &RigCtx<'_>,
    profile: &Value,
    timings: &mut Vec<(String, f64)>,
) -> Result<()> {
    let mode = profile["mode"].as_str().unwrap_or_default();
    let heading = heading_str(ctx.ns);
    let cameras: Vec<String> = profile["cameras"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();

    if mode == "tube" || mode == "lens" {
        let label = if mode == "lens" {
            "touch the station with the convex lens"
        } else {
            "touch the station with the tube"
        };
        let cns = calib_ns("run", &heading, true, "", false, false, false);
        run_rig_step(r, ctx, timings, label, |r| {
            calib::calib_run(r, ctx.t, ctx.arm, &cns, ctx.tool)
        })?;
    }
    if mode == "tube" {
        let cns = calib_ns("height", &heading, false, "", false, false, false);
        run_rig_step(
            r,
            ctx,
            timings,
            "measure the ball's height with the palette camera",
            |r| calib::calib_sweep(r, ctx.t, ctx.arm, &cns, "height", ctx.tool),
        )?;
    }
    for role in &cameras {
        let wlabel = format!("fit {role} and check the palette against the D555");
        let wns = calib_ns("wristcam", &heading, false, role, true, false, false);
        run_rig_step(r, ctx, timings, &wlabel, |r| {
            calib::wristcam(r, ctx.t, ctx.arm, &wns, true, ctx.tool.map(str::to_owned))
        })?;
        if mode == "tube" {
            let glabel = format!("check {role} against the measured probe height");
            let gns = calib_ns("gauge", &heading, false, role, false, false, false);
            run_rig_step(r, ctx, timings, &glabel, |r| {
                calib::gauge(r, ctx.t, ctx.arm, &gns, false, ctx.tool)
            })?;
        }
    }
    Ok(())
}

fn setup_only(r: &mut Runner, t: &Target, arm: &str, ns: &Value) -> Result<i32> {
    let only = only_parts(ns);
    let stack_cfg = setup_stack(r, t, ns)?;
    let mut tool_override = calib::explicit_tool(r).map(str::to_owned);
    let profile = calib::rig_preflight(r, t, &mut tool_override)?;
    let mut by_touch = false;
    if only.iter().any(|p| p == "tool")
        && matches!(profile["mode"].as_str(), Some("tube" | "optical"))
    {
        by_touch =
            calib::require_measurable(r, t, &mut tool_override, Some(profile.clone()))?.is_some();
    }
    let overhead = only.iter().any(|p| p == "overhead");
    let wrist = only.iter().any(|p| p == "wrist");
    let tool_part = only.iter().any(|p| p == "tool");
    if r.ctx.dry_run {
        r.say("# The ROS owner names the fitted tool and its wrist cameras at execution time.");
        r.say("# overhead: the arm finds the camera first, then shows it the wrist stickers around there; adopted when it passes.");
        r.say("# wrist: each wrist camera's mount from views of the palette's tag, adopted.");
        r.say("# tool: a linear ultrasound head's face on the touch probe, its length adopted; a convex head's installed");
        r.say("#   fit checked; a pen or marker by the palette's camera, contact-free; a felt marker on a palette without");
        r.say("#   one by its side on the touch probe, then by both wrist cameras. Finally land.");
    }
    let mut timings = Vec::new();
    let start_page = if overhead { "fixed" } else { "constellation" };
    timed(r, &mut timings, "start the drawing software", |r| {
        up_with_page(r, t, &stack_cfg, start_page, !overhead)
    })?;
    let body_result: Result<()> = (|| {
        if r.ctx.dry_run {
            return Ok(());
        }
        if overhead {
            timed(r, &mut timings, "calibrate the overhead camera", |r| {
                repeat_registration(r, t, arm, tool_override.as_deref())
            })?;
            timed(r, &mut timings, "restart the drawing software", |r| {
                up_with_page(r, t, &stack_cfg, "constellation", true)
            })?;
        }
        let heading = heading_str(ns);
        let cameras: Vec<String> = profile["cameras"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        if wrist && !by_touch {
            if profile["mode"] == "lens" {
                for role in &cameras {
                    let label = format!("calibrate {}", role.replace('_', " camera "));
                    let wns = calib_ns("wristcam", &heading, false, role, true, true, false);
                    timed(r, &mut timings, &label, |r| {
                        calib::wristcam(r, t, arm, &wns, false, tool_override.clone())
                    })?;
                }
            } else {
                let rctx = RigCtx {
                    t,
                    arm,
                    ns,
                    tool: tool_override.as_deref(),
                    wrap_resume: false,
                };
                run_rig_measurements(r, &rctx, &profile, &mut timings)?;
            }
        }
        if tool_part {
            if by_touch {
                timed(
                    r,
                    &mut timings,
                    "touch the palette's touch probe with the marker's side",
                    |r| calib::calib_marker_touch(r, t, arm, tool_override.as_deref()),
                )?;
                for role in &cameras {
                    let label = format!("look at the marker with {}", role.replace('_', " camera "));
                    let wns = calib_ns("wristcam", &heading, false, role, true, false, false);
                    timed(r, &mut timings, &label, |r| {
                        calib::wristcam(r, t, arm, &wns, true, tool_override.clone())
                    })?;
                }
            } else if profile["mode"] != "lens" {
                let cns = calib_ns("cartridge", &heading, false, "", false, false, false);
                timed(
                    r,
                    &mut timings,
                    "measure the fitted pen with the palette camera",
                    |r| calib::calib_cartridge(r, t, arm, &cns, tool_override.clone()),
                )?;
            } else {
                for role in &cameras {
                    let label = format!(
                        "look at the palette's touch probe with {}",
                        role.replace('_', " camera ")
                    );
                    let wns = calib_ns("wristcam", &heading, false, role, true, false, true);
                    timed(r, &mut timings, &label, |r| {
                        calib::wristcam(r, t, arm, &wns, false, tool_override.clone())
                    })?;
                }
                if profile["profile"] == "flat-lens" {
                    let cns = calib_ns("run", &heading, false, "", false, false, false);
                    timed(
                        r,
                        &mut timings,
                        "touch the palette's touch probe with the ultrasound probe",
                        |r| calib::calib_flat_lens(r, t, arm, &cns, tool_override.as_deref()),
                    )?;
                } else {
                    let cns = calib_ns("verify", &heading, false, "", false, false, false);
                    timed(
                        r,
                        &mut timings,
                        "check the ultrasound probe on the palette's touch probe",
                        |r| calib::calib_run(r, t, arm, &cns, tool_override.as_deref()),
                    )?;
                }
            }
        }
        Ok(())
    })();
    finish_setup(r, t, arm, &timings, Some(&profile));
    body_result?;
    if !r.ctx.dry_run {
        let ordered: Vec<&str> = calib_due::PARTS
            .iter()
            .copied()
            .filter(|part| only.iter().any(|p| p == part))
            .collect();
        r.say(&format!(
            "# measured {} with {}",
            ordered.join(", "),
            show(&profile["tool"])
        ));
    }
    Ok(0)
}

fn setup_height(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    tool: Option<&str>,
    by_gauge: &mut Option<String>,
) -> Result<i32> {
    let why = calib::palette_camera_unreachable(r, t)?;
    if why.is_empty() {
        let cns = calib_ns("height", "", false, "", false, false, false);
        return calib::calib_sweep(r, t, arm, &cns, "height", tool);
    }
    let role = session_camera(&r.ctx.repo)?;
    if role.is_empty() {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("{why}, and the stack names no session camera whose gauge stands in"),
        ));
    }
    r.say(&format!(
        "# setup: {why}: the wrist gauge {role} measures the ball's height instead (tatbot ros calib height --camera {role})"
    ));
    let gns = calib_ns("height", "", false, &role, false, false, false);
    let code = calib::gauge(r, t, arm, &gns, true, tool)?;
    if code == 0 {
        *by_gauge = Some(role);
    }
    Ok(code)
}

fn setup_gauge(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    tool: Option<&str>,
    by_gauge: Option<&str>,
) -> Result<i32> {
    if let Some(role) = by_gauge {
        r.say(&format!(
            "# setup: the ball's height is the wrist gauge {role}'s own reading, which the gauge is never fitted against: the installed gauge stays"
        ));
        return Ok(0);
    }
    let role = session_camera(&r.ctx.repo)?;
    let check = format!(
        "test -f \"$HOME\"/tatbot-ros/calib/wrist-gauge-{}-{}.json && echo yes || echo no",
        shell_quote(arm),
        shell_quote(&role)
    );
    let have = r.step("gauge file", &t.shell(&check, false), None, true)?;
    if !r.ctx.dry_run && have.trim() == "no" {
        let wns = calib_ns("wristcam", "", false, "", true, false, false);
        let code = calib::wristcam(r, t, arm, &wns, false, tool.map(str::to_owned))?;
        if code != 0 {
            return Ok(code);
        }
    }
    let gns = calib_ns("gauge", "", false, "", false, false, false);
    match calib::gauge(r, t, arm, &gns, false, tool) {
        Ok(code) => Ok(code),
        Err((EXIT_GATE_REFUSED, _)) => {
            r.say("# setup: the gauge's new reading was not adopted (the line above says why); the installed gauge stays");
            Ok(0)
        }
        Err(e) => Err(e),
    }
}

fn preview_rig(r: &mut Runner) -> Result<i32> {
    r.say("# The ROS owner selects the procedure from its fitted tool and palette at execution time.");
    r.say("# Needle tube: ink-cap palette required, station touches, palette-camera height and gauge checks.");
    r.say("# Convex ultrasound: lens touches and camera mounts. Markers: contact-free views, the tip unchanged.");
    r.say("# Each mounted wrist camera: fit on the palette, compare to the D555 and adopt. Finally land.");
    Ok(0)
}

fn wrap_step_error(
    res: Result<()>,
    key: Option<&str>,
    ns: &Value,
    tool: Option<&str>,
) -> Result<()> {
    match res {
        Ok(()) => Ok(()),
        Err((code, msg)) => {
            let Some(k) = key else {
                return Err((code, msg));
            };
            let flags = shell_join(&resume_flags(ns, tool));
            Err((
                code,
                format!(
                    "{msg}; once fixed, resume from this step: tatbot ros setup {flags} --from {k} --detach"
                ),
            ))
        }
    }
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    validate(ns)?;
    let arm = status::arm(&r.ctx.repo)?;
    if !only_parts(ns).is_empty() {
        return setup_only(r, t, &arm, ns);
    }
    let stack_cfg = setup_stack(r, t, ns)?;
    let mut tool_override = calib::explicit_tool(r).map(str::to_owned);
    let cartridge_only = ns["cartridge_only"] == true;
    if cartridge_only {
        calib::require_measurable(r, t, &mut tool_override, None)?;
    }
    let rig_only = ns["rig_only"] == true;
    if rig_only && !r.ctx.dry_run {
        deploy_if_behind(r, t)?;
    }
    let profile = if rig_only {
        Some(calib::rig_preflight(r, t, &mut tool_override)?)
    } else {
        None
    };

    let mut timings = Vec::new();
    let body_result: Result<()> = (|| {
        if cartridge_only {
            let cns = calib_ns("cartridge", "", false, "", false, false, false);
            timed(r, &mut timings, "measure the fitted pen", |r| {
                calib::calib_cartridge(r, t, &arm, &cns, tool_override.clone())
            })?;
            return Ok(());
        }
        if !rig_only && !r.ctx.dry_run {
            deploy_if_behind(r, t)?;
        }
        let start_key = ns["start"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("register");
        let tile = ns["tile"].as_str().unwrap_or_default();
        let has_overhead = !rig_only && (!tile.is_empty() || start_key == "overhead");
        let mut order: Vec<&str> = vec!["register"];
        if rig_only {
            order.push("station");
        } else {
            if has_overhead {
                order.push("overhead");
            }
            order.extend(["station", "height", "gauge", "page"]);
        }
        let start_idx = order.iter().position(|k| *k == start_key).unwrap_or(0);
        let should_run = |k: &str| {
            order
                .iter()
                .position(|entry| *entry == k)
                .is_none_or(|idx| idx >= start_idx)
        };

        if should_run("register") {
            wrap_step_error(
                timed(r, &mut timings, "restart with a fixed page", |r| {
                    up_with_page(r, t, &stack_cfg, "fixed", false)
                }),
                Some("register"),
                ns,
                tool_override.as_deref(),
            )?;
            let prior = ns["prior"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("rest");
            let verify = ns["verify"].as_str().unwrap_or_default();
            let reg_ns = json!({
                "center": Value::Null,
                "table_z": Value::Null,
                "spread": Value::Null,
                "heights": SETUP_HEIGHTS,
                "max_holds": 0,
                "prior": prior,
                "holds": SETUP_HOLDS,
                "adopt": true,
                "plan_only": false,
                "wrist_only": false,
                "cover_tags": true,
                "verify": verify,
            });
            wrap_step_error(
                timed(r, &mut timings, "register the arm to the D555", |r| {
                    registration::run_with_tool(
                        r,
                        t,
                        "register",
                        &reg_ns,
                        tool_override.as_deref(),
                    )
                }),
                Some("register"),
                ns,
                tool_override.as_deref(),
            )?;
        }
        // The constellation restart runs unconditionally so a resumed setup loads the newest build on the page.
        timed(r, &mut timings, "restart on constellation", |r| {
            up_with_page(r, t, &stack_cfg, "constellation", true)
        })?;

        if let Some(prof) = profile.as_ref() {
            if should_run("station") {
                if r.ctx.dry_run {
                    wrap_step_error(
                        timed(
                            r,
                            &mut timings,
                            "measure the rig with the fitted tool",
                            preview_rig,
                        ),
                        Some("station"),
                        ns,
                        tool_override.as_deref(),
                    )?;
                } else {
                    let rctx = RigCtx {
                        t,
                        arm: &arm,
                        ns,
                        tool: tool_override.as_deref(),
                        wrap_resume: true,
                    };
                    run_rig_measurements(r, &rctx, prof, &mut timings)?;
                }
            }
            return Ok(());
        }

        if has_overhead && should_run("overhead") {
            let eff_tile = if tile.is_empty() { "forearm18" } else { tile };
            let ons = json!({
                "action": "overhead",
                "tile": eff_tile,
                "adopt": true,
            });
            wrap_step_error(
                timed(r, &mut timings, "register the D555 through the wrist", |r| {
                    calib::overhead(r, t, &arm, &ons, tool_override.as_deref())
                }),
                Some("overhead"),
                ns,
                tool_override.as_deref(),
            )?;
        }

        let mut by_gauge: Option<String> = None;
        if should_run("station") {
            let heading = heading_str(ns);
            let sns = calib_ns("run", &heading, true, "", false, false, false);
            wrap_step_error(
                timed(r, &mut timings, "touch the station probe", |r| {
                    calib::calib_run(r, t, &arm, &sns, tool_override.as_deref())
                }),
                Some("station"),
                ns,
                tool_override.as_deref(),
            )?;
        }
        if should_run("height") {
            wrap_step_error(
                timed(r, &mut timings, "measure the ball's height", |r| {
                    setup_height(r, t, &arm, tool_override.as_deref(), &mut by_gauge)
                }),
                Some("height"),
                ns,
                tool_override.as_deref(),
            )?;
        }
        if should_run("gauge") {
            wrap_step_error(
                timed(
                    r,
                    &mut timings,
                    "measure the wrist gauge on the probe's top",
                    |r| setup_gauge(r, t, &arm, tool_override.as_deref(), by_gauge.as_deref()),
                ),
                Some("gauge"),
                ns,
                tool_override.as_deref(),
            )?;
        }
        if should_run("page") {
            wrap_step_error(
                timed(r, &mut timings, "set the page up", |r| {
                    stack::wake(r, t, &arm, true, false)?;
                    cancel::run(r, t, &format!("exec {CLIENT} touch"))
                }),
                Some("page"),
                ns,
                tool_override.as_deref(),
            )?;
        }
        Ok(())
    })();

    finish_setup(r, t, &arm, &timings, profile.as_ref());
    body_result?;
    if let Some(prof) = profile.as_ref()
        && !r.ctx.dry_run
    {
        let roles: Vec<&str> = prof["cameras"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        r.say(&format!(
            "# rig: calibrated {} with {}. The fitted tip is unchanged.",
            roles.join(", "),
            show(&prof["tool"])
        ));
        if prof["mode"] == "lens" {
            r.say("# lens: camera mounts saved separately. Absolute apex height remains unverified.");
        } else if prof["mode"] == "optical" {
            r.say("# marker: contact-free. A new tip needs `tatbot ros setup --only tool`.");
        }
    }
    Ok(0)
}
