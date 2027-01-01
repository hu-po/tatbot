//! ROS calibration orchestration owned by the native CLI.
//! Dispatches every `tatbot ros calib` action (`apply`, `run`, `verify`,
//! `gauge`, `height`, `sweep`, `overhead`, `wristcam`, `swap`, `cartridge`)
//! against the installed calibration modules on the ROS owner.
use super::{
    Result, Runner, Target,
    cartridge::show,
    owner::{self, bad},
    palette, registration, relay, session, stack, status, stills,
};
use crate::{
    EXIT_GATE_REFUSED, EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, EXIT_USAGE,
    nodes::shell_quote,
    ros_plans::general,
    shell_join,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

const TOUCHED_MARKERS: &[&str] = &["felt-marker"];

// Keep one authoritative CAD/URDF tag-seat editor in scripts/lib/palette_tag_adopt.py
// (exact Python float rounding and JSON key-order/indentation parity).
const TAG_SEAT_ADOPT: &str = r#"import json, sys
sys.path.insert(0, sys.argv[1])
import palette_tag_adopt
candidate = json.load(sys.stdin)
design = open(sys.argv[2], encoding="utf-8").read()
urdf = open(sys.argv[3], encoding="utf-8").read()
try:
    edited_design, edited_urdf, lines = palette_tag_adopt.apply(candidate, design, urdf)
except ValueError as err:
    print(json.dumps({"error": str(err)}))
    sys.exit(0)
print(json.dumps({"design": edited_design, "urdf": edited_urdf, "lines": lines}))
"#;

fn supplied(ns: &Value, key: &str) -> bool {
    ns[key] == true || ns[key].as_str().is_some_and(|s| !s.is_empty())
}

pub(super) fn is_palette_probe(ns: &Value) -> bool {
    supplied(ns, "palette_probe")
}

pub(super) fn explicit_tool<'a>(r: &'a Runner) -> Option<&'a str> {
    r.ctx
        .ee_tool
        .as_deref()
        .filter(|s| !s.is_empty() && r.ctx.tool_source.as_deref() != Some("configured"))
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn calib_station_args(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    started: f64,
    hover: bool,
) -> Result<String> {
    let opening = registration::fix(r, t, "", hover, 4)?;
    stack::wake(r, t, arm, false, true)?;
    Ok(format!(
        "--station {opening}/station.json --run-started {started:.3}"
    ))
}

fn calib_step(r: &mut Runner, label: &str, argv: &[String]) -> Result<String> {
    r.step(label, argv, None, false).map_err(|(code, msg)| {
        if code == EXIT_GATE_REFUSED {
            (
                code,
                "the tool cannot be calibrated on the station probe (the line above says why)"
                    .into(),
            )
        } else {
            (code, msg)
        }
    })
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    // Preserve the worker's diagnostic order for conflicting flags.
    for (key, flag) in [
        ("ball_reference", "--ball-reference"),
        ("mount_only", "--mount-only"),
    ] {
        if supplied(ns, key) && (ns["action"] != "wristcam" || !supplied(ns, "camera")) {
            return Err((
                EXIT_USAGE,
                format!("{flag} requires wristcam --camera ROLE"),
            ));
        }
    }
    if is_palette_probe(ns) {
        return palette_probe(r, t, ns);
    }
    if supplied(ns, "convex_tilts")
        && (ns["action"] != "run" || supplied(ns, "station_only") || supplied(ns, "attitudes"))
    {
        return Err((
            EXIT_USAGE,
            "--convex-tilts requires calib run without --station-only or --attitudes".into(),
        ));
    }
    if ns["action"] == "verify"
        && [
            "station_only",
            "attitudes",
            "adopt",
            "force",
            "run",
            "across_only",
            "derive_gauges",
            "tile",
            "camera",
        ]
        .iter()
        .any(|key| supplied(ns, key))
    {
        return Err((
            EXIT_USAGE,
            "calib verify takes only a fitted tool and optional --heading-deg".into(),
        ));
    }

    if ns["action"] != "apply" && !r.ctx.dry_run {
        session::busy(r, t, "")?; // each step lands an arm that is awake first, also one that draws
    }
    let arm = status::arm(&r.ctx.repo)?;
    let tool = explicit_tool(r).map(str::to_owned);
    match ns["action"].as_str().unwrap_or("run") {
        "apply" => apply(
            r,
            t,
            &arm,
            ns["run"].as_str().unwrap_or_default(),
            ns["across_only"] == true,
            ns["derive_gauges"] == true,
        ),
        "run" | "verify" => calib_run(r, t, &arm, ns, tool.as_deref()),
        "gauge" => gauge(r, t, &arm, ns, false, tool.as_deref()),
        "height" if supplied(ns, "camera") => gauge(r, t, &arm, ns, true, tool.as_deref()),
        "sweep" | "height" => calib_sweep(
            r,
            t,
            &arm,
            ns,
            ns["action"].as_str().unwrap_or("sweep"),
            tool.as_deref(),
        ),
        "overhead" => overhead(r, t, &arm, ns, tool.as_deref()),
        "wristcam" => wristcam(r, t, &arm, ns, false, tool),
        "swap" => swap(r, t, &arm, ns, false, tool.as_deref()),
        "cartridge" => calib_cartridge(r, t, &arm, ns, tool),
        other => Err((
            EXIT_TOOL_FAILED,
            format!("unsupported native calib action {other}"),
        )),
    }
}

fn palette_probe(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    if ns["action"] != "apply"
        || [
            "run",
            "across_only",
            "derive_gauges",
            "adopt",
            "force",
            "camera",
            "station_only",
            "attitudes",
            "tile",
            "heading_deg",
        ]
        .iter()
        .any(|key| supplied(ns, key))
    {
        return Err((
            EXIT_USAGE,
            "use calib apply --palette-probe JSON on its own".into(),
        ));
    }

    let arm = status::arm(&r.ctx.repo)?;
    if !r.ctx.dry_run {
        session::busy(r, t, "")?;
    }
    let path = ns["palette_probe"]
        .as_str()
        .ok_or_else(|| (EXIT_USAGE, "missing palette probe file".to_string()))?;
    let data = fs::read_to_string(path).map_err(|e| (EXIT_TOOL_FAILED, format!("{path}: {e}")))?;
    let cmd = t.in_env(&format!(
        "python3 -m tatbot_calib.palette_probe {}",
        shell_quote(&arm)
    ));
    r.step(
        "palette probe",
        &t.shell(&cmd, false),
        Some(data.as_bytes()),
        false,
    )?;
    r.say("# refresh the station guard with tatbot ros station before motion");
    Ok(0)
}

pub(super) fn calib_run_result(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    tool_id: Option<&str>,
) -> Result<Value> {
    let started = unix_now();
    let mut tool = tool_id
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    if ns["convex_tilts"] == true {
        tool.push_str(" --convex-tilts");
    }
    if ns["action"] == "verify" {
        tool.push_str(" --verify-convex");
    }
    calib_step(
        r,
        "check tool",
        &t.shell(
            &t.in_env(&format!("exec ros2 run tatbot_calib calib check-tool{tool}")),
            false,
        ),
    )?;
    let station_args = calib_station_args(r, t, arm, started, true)?;
    let mut extra = tool;
    for (flag, key) in [("--attitudes", "attitudes"), ("--heading-deg", "heading_deg")] {
        if let Some(value) = ns[key].as_str().filter(|s| !s.is_empty()) {
            extra.push_str(&format!(" {flag}={}", shell_quote(value)));
        }
    }
    if ns["station_only"] == true {
        extra.push_str(" --station-only");
    }
    let out = calib_step(
        r,
        "calibrate",
        &t.shell(
            &t.in_env(&format!(
                "exec ros2 run tatbot_calib calib run {station_args}{extra}"
            )),
            false,
        ),
    )?;
    Ok(registration::outcome(&out))
}

pub(super) fn calib_run(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    tool_id: Option<&str>,
) -> Result<i32> {
    let done = calib_run_result(r, t, arm, ns, tool_id)?;
    Ok(i32::from(!done["ok"].as_bool().unwrap_or(r.ctx.dry_run)))
}

pub(super) fn calib_flat_lens(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    tool_id: Option<&str>,
) -> Result<i32> {
    let done = calib_run_result(r, t, arm, ns, tool_id)?;
    let run_id = if r.ctx.dry_run {
        "<calib-run>".to_owned()
    } else {
        if done["ok"] != true {
            return Ok(1);
        }
        let id = run_dir_name(&done)?;
        let text = r.step(
            "candidate",
            &t.shell(
                &format!(
                    "cat $HOME/tatbot-logs/ros-calib/{}/candidate.json",
                    shell_quote(&id)
                ),
                false,
            ),
            None,
            true,
        )?;
        let doc: Value = serde_json::from_str(&text)
            .map_err(|e| bad(format!("invalid candidate.json for {id}: {e}")))?;
        if doc["fit"]["length_measured"] != true {
            return Err(bad(
                "the touches gave the probe's lean but not its length: both wrist cameras have to see the touch probe's ball in the ten minutes before them. The installed tip stays",
            ));
        }
        id
    };
    apply(r, t, arm, &run_id, false, false)
}

pub(super) fn gauge(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    ball_height: bool,
    tool_id: Option<&str>,
) -> Result<i32> {
    let station_args = calib_station_args(r, t, arm, unix_now(), false)?;
    let mut extra = tool_id
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    if let Some(camera) = ns["camera"].as_str().filter(|s| !s.is_empty()) {
        extra.push_str(&format!(" --camera {}", shell_quote(camera)));
    }
    let tail = if ball_height {
        "--ball-height"
    } else if ns["force"] == true {
        "--adopt --force"
    } else {
        "--adopt"
    };
    let label = if ball_height { "ball height" } else { "gauge" };
    let out = r.step(
        label,
        &t.shell(
            &t.in_env(&format!(
                "exec ros2 run tatbot_calib gaugecal {station_args}{extra} {tail}"
            )),
            false,
        ),
        None,
        false,
    )?;
    let done = registration::outcome(&out);
    if !ball_height && !r.ctx.dry_run && done["ok"] == true && done["adopted"] == false {
        r.say("# gauge: not adopted (the installed gauge is depth-pinned; pass --force to override)");
    }
    Ok(i32::from(!done["ok"].as_bool().unwrap_or(r.ctx.dry_run)))
}

pub(super) fn overhead(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    tool_id: Option<&str>,
) -> Result<i32> {
    let started = unix_now();
    let tile = ns["tile"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("forearm18");
    let station_args = calib_station_args(r, t, arm, started, false)?;
    let tool = tool_id
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    let adopt = if ns["adopt"] == true { " --adopt" } else { "" };
    let out = r.step(
        "overhead",
        &t.shell(
            &t.in_env(&format!(
                "exec ros2 run tatbot_calib overhead {station_args} --tile {}{tool}{adopt}",
                shell_quote(tile)
            )),
            false,
        ),
        None,
        false,
    )?;
    let done = registration::outcome(&out);
    if ns["adopt"] == true && done["ok"] == true {
        r.step(
            "restart",
            &t.shell(
                "sudo systemctl restart tatbot-constellationd.service tatbot-trackd.service tatbot-ros.service",
                false,
            ),
            None,
            false,
        )?;
        stack::ready(r, t, arm, false, false)?;
        registration::keep(r, t, arm)?;
        r.say("# adopted: constellationd, the EE tracker and the stack restarted on it; touch the station again (tatbot ros calib run --station-only, then tatbot ros calib height)");
    }
    Ok(i32::from(!done["ok"].as_bool().unwrap_or(r.ctx.dry_run)))
}

fn camera_node_unreachable(r: &mut Runner, pal: &owner::Palette) -> Result<String> {
    if pal.relay["camera"] != true {
        return Ok(format!(
            "the fitted palette, {}, carries no camera",
            pal.revision
        ));
    }
    let Some(role) = pal.relay["role"].as_str() else {
        return Ok(String::new());
    };
    let Ok(cam) = relay::target(r, role, "camera") else {
        return Ok(String::new());
    };
    if cam.ssh.is_none() {
        return Ok(String::new());
    }
    match r.step("palette camera", &cam.host("true", false), None, false) {
        Ok(_) => Ok(String::new()),
        Err((EXIT_HW_UNREACHABLE, _)) => Ok(format!(
            "the palette camera's node {} cannot be reached from here",
            cam.node
        )),
        Err(e) => Err(e),
    }
}

pub(super) fn palette_camera_unreachable(r: &mut Runner, t: &Target) -> Result<String> {
    let pal = owner::fitted(r, t)?;
    camera_node_unreachable(r, &pal)
}

pub(super) fn measured_by_touch(
    accuracy_profile: &str,
    r: &mut Runner,
    t: &Target,
) -> Result<bool> {
    if !TOUCHED_MARKERS.contains(&accuracy_profile) {
        return Ok(false);
    }
    Ok(owner::fitted(r, t)?.relay["camera"] != true)
}

pub(super) fn length_unmeasured(cartridge: &Value) -> &'static str {
    if cartridge["tip"]["state"] == "nominal" {
        "its length was never measured on this arm, which takes the palette with the camera once"
    } else {
        ""
    }
}

pub(super) fn require_measurable(
    r: &mut Runner,
    t: &Target,
    tool_override: &mut Option<String>,
    profile: Option<Value>,
) -> Result<Option<Value>> {
    let pal = owner::fitted(r, t)?;
    if !r.ctx.dry_run && pal.relay["camera"] != true {
        let profile = match profile {
            Some(p) => p,
            None => rig_preflight(r, t, tool_override)?,
        };
        let acc = profile["profile"].as_str().unwrap_or_default();
        if TOUCHED_MARKERS.contains(&acc) {
            let cartridge = super::cartridge::status_report(r, t)?;
            let why = length_unmeasured(&cartridge);
            if !why.is_empty() {
                return Err((
                    EXIT_GATE_REFUSED,
                    format!("{}: {why}", show(&profile["tool"])),
                ));
            }
            return Ok(Some(profile));
        }
    }
    let why = camera_node_unreachable(r, &pal)?;
    if !why.is_empty() {
        let none = pal.relay["camera"] != true;
        return Err((
            if none {
                EXIT_GATE_REFUSED
            } else {
                EXIT_HW_UNREACHABLE
            },
            format!("{why}, and a pen is measured by it: the installed calibration stays"),
        ));
    }
    Ok(None)
}

fn run_dir_name(done: &Value) -> Result<String> {
    let dir = done["run_dir"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad("calibration returned ok without run_dir"))?;
    Path::new(dir)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| bad(format!("invalid run_dir {dir:?}")))
}

fn sweep_run(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    action: &str,
    tool_id: Option<&str>,
) -> Result<Value> {
    let cam_palette = owner::carrying(&r.ctx.repo, "camera")?;
    let cam_role = cam_palette.relay["role"]
        .as_str()
        .ok_or_else(|| bad("palette carrying camera has no relay role"))?;
    let cam = relay::target(r, cam_role, "camera")?;
    cam.reachable(r)?; // before the arm wakes and moves for its stills
    let station_args = calib_station_args(r, t, arm, unix_now(), false)?;
    let tool = tool_id
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    let yaw = match ns["heading_deg"].as_str().filter(|s| !s.is_empty()) {
        Some(raw) => {
            let value = raw
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| (EXIT_USAGE, format!("invalid --heading-deg {raw:?}")))?;
            format!(" --yaw={}", general(value))
        }
        None => String::new(),
    };
    let height = if action == "height" { " --height" } else { "" };
    let argv = t.shell(
        &t.in_env(&format!(
            "exec ros2 run tatbot_calib sweep {station_args}{tool}{yaw}{height}"
        )),
        false,
    );
    r.announce("sweep", &argv);
    if r.ctx.dry_run {
        let meter_argv = cam.shell(&stills::meter_command(), false);
        r.say(&format!(
            "# at the first hold: {}, then one camera session (STILL_SESSION: rpicam-still --zsl --signal at the metered exposure) for every still, each copied into the run's stills/ over one kept connection to the ros node",
            shell_join(&meter_argv)
        ));
        return Ok(json!({}));
    }
    t.reachable(r)?;
    let (reader, writer) = io::pipe().map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    let mut cmd = r.command(&argv);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(writer.try_clone().map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?)
        .stderr(writer)
        .spawn()
        .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    drop(cmd);
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| (EXIT_TOOL_FAILED, "sweep stdin unavailable".into()))?;
    let mut done = json!({});
    let mut session = stills::Stills::new(&cam, t);
    let loop_result = (|| -> Result<()> {
        let mut lines = BufReader::new(reader);
        let mut line = String::new();
        loop {
            line.clear();
            let n = lines
                .read_line(&mut line)
                .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
            if n == 0 {
                break;
            }
            let text = line.trim_end_matches(['\n', '\r']);
            r.say(text);
            if text.starts_with("{\"still\"") {
                let req: Value = serde_json::from_str(text).map_err(bad)?;
                let dest = req["still"]
                    .as_str()
                    .ok_or_else(|| bad("still request missing destination path"))?;
                let reply = session.take(r, dest);
                writeln!(stdin, "{reply}").map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
                stdin.flush().map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
            } else if text.starts_with("{\"ok\"") {
                done = serde_json::from_str(text).map_err(bad)?;
            }
        }
        Ok(())
    })();
    session.close(r);
    drop(stdin);
    let status = child
        .wait()
        .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    loop_result?;
    if status.code() == Some(EXIT_GATE_REFUSED) {
        return Err((
            EXIT_GATE_REFUSED,
            format!("calib {action} refused (the line above says why)"),
        ));
    }
    Ok(done)
}

pub(super) fn calib_sweep(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    action: &str,
    tool_id: Option<&str>,
) -> Result<i32> {
    let done = sweep_run(r, t, arm, ns, action, tool_id)?;
    Ok(i32::from(!done["ok"].as_bool().unwrap_or(r.ctx.dry_run)))
}

pub(super) fn calib_marker_touch(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    tool_id: Option<&str>,
) -> Result<i32> {
    let blank = json!({
        "action": "run",
        "run": "",
        "attitudes": "",
        "station_only": false,
        "camera": "",
        "adopt": false,
        "heading_deg": "",
        "convex_tilts": false,
    });
    let done = calib_run_result(r, t, arm, &blank, tool_id)?;
    if !r.ctx.dry_run && done["ok"] != true {
        return Ok(1);
    }
    let run_id = if r.ctx.dry_run {
        "<calib-run>".to_owned()
    } else {
        run_dir_name(&done)?
    };
    apply(r, t, arm, &run_id, true, false)
}

pub(super) fn cartridge_by_touch(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    tool_override: Option<String>,
    profile: &Value,
) -> Result<i32> {
    r.say("# touch the palette's touch probe with the marker's side");
    let code = calib_marker_touch(r, t, arm, tool_override.as_deref())?;
    if code != 0 {
        return Ok(code);
    }
    for role in profile["cameras"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        r.say(&format!(
            "# look at the marker with {}",
            role.replace('_', " camera ")
        ));
        let cam_ns = json!({
            "action": "wristcam",
            "camera": role,
            "adopt": true,
            "mount_only": false,
            "ball_reference": false,
        });
        let code = wristcam(r, t, arm, &cam_ns, true, tool_override.clone())?;
        if code != 0 {
            return Ok(code);
        }
    }
    Ok(0)
}

pub(super) fn calib_cartridge(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    mut tool_override: Option<String>,
) -> Result<i32> {
    if !r.ctx.dry_run {
        if let Some(marker) = require_measurable(r, t, &mut tool_override, None)? {
            return cartridge_by_touch(r, t, arm, tool_override, &marker);
        }
        let report = super::cartridge::status_report(r, t)?;
        if report["contact_model"] == "convex_lens" {
            return Err((
                EXIT_GATE_REFUSED,
                "a lens has no pen sweep. Use calib verify for guarded centre touches".into(),
            ));
        }
        if report["station_touch"]["before_fit"] == true {
            r.say("# note: station touch predates this cartridge; if calib swap refuses, gauges will be derived from the sweep tip (run `tatbot ros setup --from station` before drawing)");
        }
    }
    let done = sweep_run(r, t, arm, ns, "sweep", tool_override.as_deref())?;
    if !r.ctx.dry_run && done["ok"] != true {
        return Ok(1);
    }
    let run_id = if r.ctx.dry_run {
        "<sweep-run>".to_owned()
    } else {
        run_dir_name(&done)?
    };
    apply(r, t, arm, &run_id, true, false)?;
    match swap(r, t, arm, ns, true, tool_override.as_deref()) {
        Ok(code) => Ok(code),
        Err((EXIT_GATE_REFUSED, msg)) if !r.ctx.dry_run => {
            r.say(&format!(
                "# calib swap refused ({msg}); deriving wrist gauges from sweep {run_id} instead"
            ));
            apply(r, t, arm, &run_id, true, true)
        }
        Err(e) => Err(e),
    }
}

pub(super) fn rig_preflight(r: &mut Runner, t: &Target, tool_override: &mut Option<String>) -> Result<Value> {
    let stated = tool_override
        .as_deref()
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    let out = r.step(
        "rig profile",
        &t.shell(
            &t.in_env(&format!(
                "exec ros2 run tatbot_calib calib check-tool --rig-only{stated}"
            )),
            false,
        ),
        None,
        false,
    )?;
    let profile = registration::outcome(&out);
    if r.ctx.dry_run {
        return Ok(json!({"mode": "preview", "cameras": []}));
    }
    let valid_mode = matches!(profile["mode"].as_str(), Some("tube" | "lens" | "optical"));
    let cameras: Vec<&str> = profile["cameras"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if profile["ok"] != true || !valid_mode || cameras.is_empty() {
        return Err((
            EXIT_GATE_REFUSED,
            "no supported rig calibration profile from the ROS owner".into(),
        ));
    }
    if let Some(id) = profile["tool"].as_str().filter(|s| !s.is_empty()) {
        *tool_override = Some(id.to_owned());
    }
    r.say(&format!(
        "# rig: {}, {}, {} ink caps, cameras {}",
        show(&profile["tool"]),
        show(&profile["profile"]),
        show(&profile["caps"]),
        cameras.join(", ")
    ));
    Ok(profile)
}

pub(super) fn wristcam(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    rig_only: bool,
    mut tool_override: Option<String>,
) -> Result<i32> {
    let optical = if ns["ball_reference"] == true {
        "--ball-reference"
    } else if ns["mount_only"] == true {
        "--mount-only"
    } else {
        ""
    };
    if !optical.is_empty() {
        let profile = rig_preflight(r, t, &mut tool_override)?;
        let camera = ns["camera"].as_str().unwrap_or_default();
        let mounted = profile["cameras"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|c| c.as_str() == Some(camera)));
        if !r.ctx.dry_run && (profile["mode"] != "lens" || !mounted) {
            return Err((
                EXIT_GATE_REFUSED,
                format!("{optical} requires a fitted convex lens and a mounted --camera"),
            ));
        }
    }
    let station_args = calib_station_args(r, t, arm, unix_now(), !optical.is_empty() || rig_only)?;
    let mut extra = tool_override
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    if let Some(camera) = ns["camera"].as_str().filter(|s| !s.is_empty()) {
        extra.push_str(&format!(" --camera {}", shell_quote(camera)));
    }
    if ns["adopt"] == true {
        extra.push_str(" --adopt");
    }
    if rig_only {
        extra.push_str(" --rig-only");
    }
    if !optical.is_empty() {
        extra.push(' ');
        extra.push_str(optical);
    }
    let out = r.step(
        "wristcam",
        &t.shell(
            &t.in_env(&format!(
                "exec ros2 run tatbot_calib wristcam {station_args}{extra}"
            )),
            false,
        ),
        None,
        false,
    )?;
    let done = registration::outcome(&out);
    Ok(i32::from(!done["ok"].as_bool().unwrap_or(r.ctx.dry_run)))
}

fn swap(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    ns: &Value,
    keep_tcp: bool,
    tool_id: Option<&str>,
) -> Result<i32> {
    let station_args = calib_station_args(r, t, arm, unix_now(), false)?;
    let tool = tool_id
        .filter(|s| !s.is_empty())
        .map(|id| format!(" --tool {}", shell_quote(id)))
        .unwrap_or_default();
    let held = if keep_tcp { " --keep-tcp" } else { "" };
    let out = r
        .step(
            "swap",
            &t.shell(
                &t.in_env(&format!(
                    "exec ros2 run tatbot_calib swap {station_args}{tool}{held}"
                )),
                false,
            ),
            None,
            false,
        )
        .map_err(|(code, msg)| {
            if code == EXIT_GATE_REFUSED {
                (
                    code,
                    "calib swap refused, nothing adopted (the lines above say why)".into(),
                )
            } else {
                (code, msg)
            }
        })?;
    let run_id = if r.ctx.dry_run {
        "<swap-run>".to_owned()
    } else {
        let done = registration::outcome(&out);
        if done["ok"] != true {
            return Ok(1);
        }
        done["run_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad("swap returned ok without run_id"))?
            .to_owned()
    };
    apply(r, t, arm, &run_id, true, ns["derive_gauges"] == true)
}

fn apply(
    r: &mut Runner,
    t: &Target,
    arm: &str,
    run_id: &str,
    across_only: bool,
    derive_gauges: bool,
) -> Result<i32> {
    if run_id.is_empty() {
        return Err((
            EXIT_USAGE,
            "calib apply needs --run <ros-calib run id>".into(),
        ));
    }
    let text = r.step(
        "candidate",
        &t.shell(
            &format!(
                "cat $HOME/tatbot-logs/ros-calib/{}/candidate.json",
                shell_quote(run_id)
            ),
            false,
        ),
        None,
        true,
    )?;
    if !r.ctx.dry_run {
        let candidate: Value = serde_json::from_str(&text)
            .map_err(|e| bad(format!("invalid candidate.json for {run_id}: {e}")))?;
        if candidate.get("tag_seat").is_some() {
            return apply_tag_seat(r, arm, run_id, &candidate);
        }
        session::busy(r, t, "")?;
    }
    let mut args = vec!["adopt".into(), "--run".into(), run_id.into()];
    if across_only {
        args.push("--across-only".into());
    }
    if derive_gauges {
        args.push("--derive-gauges".into());
    }
    let report = owner::report(r, t, "cartridge", &args)?;
    if report.is_null() {
        palette::reload(r, t, "the stack plans with the tip it started with")?;
        return Ok(0);
    }
    if report["changed"] == false {
        r.say(&format!(
            "# already adopted: {run_id} is the {arm} arm's {} tip on {} ({}); nothing changed",
            show(&report["tool_id"]),
            t.node,
            show(&report["record"])
        ));
        return Ok(0);
    }
    let moved = report["moved_mm"]
        .as_array()
        .filter(|v| v.len() == 3)
        .ok_or_else(|| bad("missing moved_mm in adopt report"))?;
    let (dx, dy, dz) = (
        moved[0].as_f64().unwrap_or(0.0),
        moved[1].as_f64().unwrap_or(0.0),
        moved[2].as_f64().unwrap_or(0.0),
    );
    let along = if dz != 0.0 {
        format!(" and {dz:+.2} mm along it")
    } else {
        " (its length kept)".into()
    };
    r.say(&format!(
        "# adopted {run_id}: the {arm} arm's {} tip moved ({dx:+.2}, {dy:+.2}) mm across its axis{along}, on {} ({})",
        show(&report["tool_id"]),
        t.node,
        show(&report["record"])
    ));
    for line in gauge_lines(&report["gauges_followed"]) {
        r.say(&format!("# {line}"));
    }
    for file in report["gauges_installed"]
        .as_array()
        .into_iter()
        .flatten()
    {
        r.say(&format!(
            "# {}: installed as {run_id} measured it",
            show(file)
        ));
    }
    palette::reload(r, t, "the stack plans with the tip it started with")?;
    for line in report["next"].as_array().into_iter().flatten() {
        r.say(&format!("# next: {}", show(line)));
    }
    Ok(0)
}

fn gauge_lines(followed: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    for (role, gauge) in followed.as_object().into_iter().flatten() {
        if gauge.get("why").is_some() {
            lines.push(format!(
                "wrist gauge {role}: cannot follow the tip: {}",
                show(&gauge["why"])
            ));
            continue;
        }
        let Some(arr) = gauge["tip_moved_cam_mm"].as_array().filter(|v| v.len() == 3) else {
            continue;
        };
        let (x, y, z) = (
            arr[0].as_f64().unwrap_or(0.0),
            arr[1].as_f64().unwrap_or(0.0),
            arr[2].as_f64().unwrap_or(0.0),
        );
        let height = gauge["along_normal_mm"]
            .as_f64()
            .map(|h| format!(", {h:+.2} mm along its plane's normal"))
            .unwrap_or_default();
        let moved = format!("its tip ({x:+.2}, {y:+.2}, {z:+.2}) mm in its camera{height}");
        if gauge["derived"] == true {
            lines.push(format!("wrist gauge {role}: derived from the tip, {moved}"));
        } else {
            lines.push(format!(
                "wrist gauge {role}: kept as measured; --derive-gauges would move {moved}"
            ));
        }
    }
    lines
}

fn run_palette_tag_adopt(
    repo: &Path,
    candidate: &Value,
    design_path: &Path,
    urdf_path: &Path,
) -> Result<Value> {
    let lib = repo.join("scripts/lib");
    let helper = lib.join("palette_tag_adopt.py");
    if !helper.is_file() {
        return Err((
            EXIT_TOOL_FAILED,
            format!("palette tag adoption requires {}", helper.display()),
        ));
    }
    let mut child = Command::new("python3")
        .args(["-I", "-B", "-c", TAG_SEAT_ADOPT])
        .arg(&lib)
        .arg(design_path)
        .arg(urdf_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let payload = serde_json::to_vec(candidate).map_err(bad)?;
        stdin
            .write_all(&payload)
            .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()))?;
    if !output.status.success() {
        let msg = String::from_utf8_lossy(&output.stderr);
        return Err((
            output.status.code().unwrap_or(EXIT_TOOL_FAILED),
            format!("palette_tag_adopt failed: {}", msg.trim()),
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(bad)
}

fn apply_tag_seat(r: &mut Runner, arm: &str, run_id: &str, candidate: &Value) -> Result<i32> {
    let measured_arm = candidate["gauge"]["arm"].as_str();
    if measured_arm != Some(arm) {
        return Err((
            EXIT_USAGE,
            format!(
                "run {run_id} measured on the {} arm, not {arm}",
                show(&candidate["gauge"]["arm"])
            ),
        ));
    }
    let Some(revision) = candidate["tag_seat"]["palette"].as_str() else {
        return Err((
            EXIT_USAGE,
            format!("run {run_id}'s tag seat names no palette: measure it again with calib wristcam"),
        ));
    };
    let registry_path = r.ctx.repo.join("config/palette_geometry.json");
    let reg: Value =
        serde_json::from_slice(&fs::read(&registry_path).map_err(bad)?).map_err(bad)?;
    let palettes = &reg["palettes"];
    let Some(entry) = palettes.get(revision).filter(|v| v.is_object()) else {
        let known = palettes
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(bad(format!(
            "config/palette_geometry.json describes no palette '{revision}' (it has {known})"
        )));
    };
    let _ = owner::spec(palettes, revision.to_owned())?;
    let cad_design = entry["cad_design"]
        .as_str()
        .ok_or_else(|| bad(format!("{revision}: missing cad_design")))?;
    let urdf_rel = entry["urdf"]
        .as_str()
        .ok_or_else(|| bad(format!("{revision}: missing urdf")))?;
    let design_path = r.ctx.repo.join(cad_design);
    let urdf_path = r.ctx.repo.join(urdf_rel);
    let design_before = fs::read_to_string(&design_path).map_err(bad)?;
    let urdf_before = fs::read_to_string(&urdf_path).map_err(bad)?;
    let reply = run_palette_tag_adopt(&r.ctx.repo, candidate, &design_path, &urdf_path)?;
    if let Some(error) = reply["error"].as_str() {
        r.say(&format!("# not adopted: {error}"));
        return Ok(EXIT_GATE_REFUSED);
    }
    let design_text = reply["design"]
        .as_str()
        .ok_or_else(|| bad("palette_tag_adopt returned no design"))?;
    let urdf_text = reply["urdf"]
        .as_str()
        .ok_or_else(|| bad("palette_tag_adopt returned no urdf"))?;
    let lines: Vec<&str> = reply["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if design_text == design_before && urdf_text == urdf_before {
        if let Some(first) = lines.first() {
            r.say(&format!("# {first}; nothing changed"));
        }
        return Ok(0);
    }
    fs::write(&design_path, design_text).map_err(bad)?;
    fs::write(&urdf_path, urdf_text).map_err(bad)?;
    for line in &lines {
        r.say(&format!("# adopted {run_id}: {line}"));
    }
    r.say(&format!(
        "# {cad_design} and {urdf_rel} changed: commit and land them, `tatbot ros deploy`, then touch the station again (its fix's yaw moved with the tag)"
    ));
    Ok(0)
}
