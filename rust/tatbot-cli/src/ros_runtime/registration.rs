//! Registration executes the existing calibration program in the active
//! overlay. Registration adoption is explicit and must be acknowledged.
use super::{Result, Runner, Target, owner::bad, session, stack, status};
use crate::{
    EXIT_GATE_REFUSED, EXIT_HW_UNREACHABLE, EXIT_USAGE, gates,
    ros_plans::{coordinate, token},
    shell_join,
};
use serde_json::Value;
use std::{fs, thread, time::Duration};

const OVERHEAD_SILENT: &str =
    "the overhead camera is not sending pictures, so check its power and its cable";
const PALETTE_HIDDEN: &str =
    "the overhead camera can't fully see the palette's fiducial, so check that nothing is covering it";

pub(super) fn outcome(text: &str) -> Value {
    text.lines()
        .rev()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .find(|v| v["ok"].is_boolean())
        .unwrap_or_default()
}

fn calibrate(t: &Target, cmd: &str) -> Vec<String> {
    let effective = format!(
        "$(sed -n 's/^TATBOT_ROS_EFFECTIVE=//p' {}/stack.env 2>/dev/null)",
        t.root
    );
    t.shell(
        &t.in_env(&format!(
            "exec env TATBOT_ROS_EFFECTIVE=\"{effective}\" ros2 run tatbot_calib {cmd}"
        )),
        false,
    )
}

fn refused(code: i32, text: &str) -> String {
    match code{
 1=>return "the station moved since the fix it was compared with: the data taken between them is not used".into(),
 EXIT_HW_UNREACHABLE=>return OVERHEAD_SILENT.into(),
 EXIT_GATE_REFUSED=>{},
 _=>return format!("fix failed (exit {code})")
 }
    let report = outcome(text);
    let msg = report["message"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("it gave no reason");
    let reasons = [
        (
            "may need a light",
            "the overhead camera's picture is too dark to find the palette's fiducial, so turn on a light",
        ),
        ("the tag unseen", PALETTE_HIDDEN),
        (
            "camera has moved",
            "the overhead camera has moved since it was calibrated, so it must be calibrated first",
        ),
        (
            "the palette leans",
            "the palette leans more than the 45 degrees the arm can work around, so set it flatter",
        ),
        (
            "moved during the fix",
            "the palette moved while the overhead camera was looking at it, so keep it still",
        ),
    ];
    reasons
        .into_iter()
        .find_map(|(key, s)| msg.contains(key).then(|| s.to_owned()))
        .unwrap_or_else(|| format!("the overhead camera cannot place the palette: {msg}"))
}

pub(super) fn fix(
    r: &mut Runner,
    t: &Target,
    against: &str,
    hover: bool,
    tries: usize,
) -> Result<String> {
    let mut args = vec!["station".into(), "fix".into()];
    if hover {
        args.push("--hover".into());
    }
    if !against.is_empty() {
        args.extend(["--against".into(), against.into()]);
    }
    let cmd = calibrate(t, &shell_join(&args));
    for attempt in 1..=tries {
        let output = match r.step_result("fix", &cmd, None, false) {
            Ok((0, text)) => {
                return Ok(outcome(&text)["run_dir"]
                    .as_str()
                    .unwrap_or("<station run>")
                    .into());
            }
            Ok((code, output)) => (code, output),
            Err(e) => e,
        };
        if output.0 != EXIT_HW_UNREACHABLE || attempt == tries {
            return Err((output.0, refused(output.0, &output.1)));
        }
        r.say("# the D555's owner gave no frame yet: the fix again in 10 s");
        thread::sleep(Duration::from_secs(10));
    }
    Err(bad("no station fix requested"))
}

fn usage(msg: &str) -> super::Failure {
    (EXIT_USAGE, msg.to_owned())
}
fn list<'a>(ns: &'a Value, name: &str) -> &'a [Value] {
    ns[name].as_array().map(Vec::as_slice).unwrap_or_default()
}
fn present(v: &Value) -> bool {
    !v.is_null() && v != "" && v != false && !v.as_array().is_some_and(Vec::is_empty)
}
fn append(args: &mut Vec<String>, name: &str, value: &Value) {
    let flag = format!("--{}", name.replace('_', "-"));
    if let Some(values) = value.as_array() {
        args.push(flag);
        args.extend(values.iter().map(coordinate));
    } else if value.is_f64() {
        args.push(format!("{flag}={}", token(value)));
    } else {
        args.extend([flag, token(value)]);
    }
}

fn diagnostics(ns: &Value, allowed: bool, args: &mut Vec<String>) -> Result<()> {
    let headings = list(ns, "palette_headings");
    let heights = list(ns, "palette_heights_mm");
    let offsets = list(ns, "palette_offsets_mm");
    let trial = list(ns, "inclination_test");
    let approach = present(&ns["approach_test"]);
    if !trial.is_empty() {
        if !allowed
            || !headings.is_empty()
            || !heights.is_empty()
            || !offsets.is_empty()
            || approach
            || !(2..=5).contains(&trial.len())
            || trial[1..].iter().any(|v| {
                !v.as_str()
                    .is_some_and(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
            })
        {
            return Err(usage(
                "--inclination-test needs RUN and 1–4 hold numbers alone in joint mode",
            ));
        }
        append(args, "inclination_test", &ns["inclination_test"]);
        return Ok(());
    }
    if !offsets.is_empty()
        && (offsets.len() != 2 * headings.len()
            || offsets.as_chunks::<2>().0.iter().any(|xy| {
                xy.iter()
                    .map(|v| v.as_f64().unwrap_or(f64::INFINITY).powi(2))
                    .sum::<f64>()
                    > 35. * 35.
            }))
    {
        return Err(usage(
            "--palette-offsets-mm needs one X Y pair within 35 mm per heading",
        ));
    }
    if !heights.is_empty()
        && (heights.len() != headings.len()
            || heights
                .iter()
                .any(|v| !v.as_i64().is_some_and(|h| (80..=125).contains(&h))))
    {
        return Err(usage(
            "--palette-heights-mm needs one height in [80,125] per --palette-headings entry",
        ));
    }
    if !headings.is_empty() {
        if !allowed || approach {
            return Err(usage(
                "--palette-headings requires joint mode without other tests or fit options",
            ));
        }
        let angles = headings
            .iter()
            .filter_map(Value::as_i64)
            .collect::<Vec<_>>();
        if !(2..=12).contains(&angles.len())
            || angles.iter().any(|v| !(-180..=180).contains(v))
            || angles
                .iter()
                .all(|v| v.rem_euclid(360) == angles[0].rem_euclid(360))
        {
            return Err(usage(
                "use 2–12 headings in [-180,180] with at least two distinct angles",
            ));
        }
        for name in [
            "palette_headings",
            "palette_heights_mm",
            "palette_offsets_mm",
        ] {
            if !list(ns, name).is_empty() {
                append(args, name, &ns[name]);
            }
        }
    } else if approach {
        if !allowed {
            return Err(usage(
                "--approach-test excludes adoption, verification, bootstrap and grid options",
            ));
        }
        append(args, "approach_test", &ns["approach_test"]);
    }
    Ok(())
}

pub(super) fn flags(ns: &Value, tool: Option<&str>) -> Result<Vec<String>> {
    let joint = ns["wrist_only"] != true;
    let verify = present(&ns["verify"]);
    if verify && (!joint || ns["plan_only"] == true) {
        return Err(usage("--verify requires a live joint registration"));
    }
    let mut args = vec![];
    for key in [
        "center",
        "table_z",
        "spread",
        "heights",
        "max_holds",
        "prior",
        "holds",
    ] {
        if present(&ns[key]) && !(key == "max_holds" && ns[key] == 0) {
            append(&mut args, key, &ns[key]);
        }
    }
    diagnostics(
        ns,
        joint && !verify && ns["adopt"] != true && args.is_empty(),
        &mut args,
    )?;
    for (key, flag) in [
        ("find", "--find"),
        ("adopt", "--adopt"),
        ("plan_only", "--dry-run"),
    ] {
        if ns[key] == true {
            args.push(flag.into());
        }
    }
    if joint {
        args.push("--joint".into());
        if verify {
            append(&mut args, "verify", &ns["verify"]);
        }
        if let Some(id) = tool.filter(|s| !s.is_empty()) {
            args.extend(["--tool".into(), id.into()]);
        }
    }
    if joint || ns["cover_tags"] == true {
        args.push("--cover-tags".into());
    }
    Ok(args)
}

pub(super) fn keep(r: &mut Runner, t: &Target, arm: &str) -> Result<()> {
    if t.ssh.is_none() {
        return Ok(());
    }
    let name = format!("arm-registration-{arm}-current.json");
    let dir = gates::expand_tilde("~/tatbot-logs/vision");
    fs::create_dir_all(&dir).map_err(bad)?;
    let path = dir.join(&name);
    if path.is_file() {
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
        fs::copy(&path, dir.join(format!("{name}.replaced-{stamp}"))).map_err(bad)?;
    }
    r.step(
        "keep",
        &[
            "rsync".into(),
            "-a".into(),
            t.dest(&format!("calib/{name}")),
            path.to_string_lossy().into_owned(),
        ],
        None,
        false,
    )?;
    r.say(&format!(
        "# {name} kept in {}: the next deploy carries this registration",
        dir.display()
    ));
    Ok(())
}

pub(super) fn run(r: &mut Runner, t: &Target, verb: &str, ns: &Value) -> Result<i32> {
    if verb == "register" && ns["plan_only"] != true && !r.ctx.dry_run {
        session::busy(r, t, "")?; // it lands an arm that is awake first, also one that draws
    }
    let tool = r
        .ctx
        .ee_tool
        .as_deref()
        .filter(|_| r.ctx.tool_source.as_deref() != Some("configured"))
        .map(str::to_owned);
    run_with_tool(r, t, verb, ns, tool.as_deref())
}

pub(super) fn run_with_tool(
    r: &mut Runner,
    t: &Target,
    verb: &str,
    ns: &Value,
    tool: Option<&str>,
) -> Result<i32> {
    if verb == "station" {
        fix(r, t, ns["against"].as_str().unwrap_or_default(), false, 4)?;
        return Ok(0);
    }
    let joint = ns["wrist_only"] != true;
    let args = flags(ns, tool)?;
    let arm = status::arm(&r.ctx.repo)?;
    if joint && ns["plan_only"] != true {
        stack::wake(r, t, &arm, false, true)?;
    }
    let cmd = calibrate(t, &format!("register {}", shell_join(&args)));
    let text = r.step("register", &cmd, None, false)?;
    if ns["plan_only"] == true || r.ctx.dry_run {
        return Ok(0);
    }
    let done = outcome(&text);
    let adopted = done["adopted"] == true;
    if joint && ns["adopt"] == true && !adopted {
        return Err((EXIT_GATE_REFUSED, "registration was not adopted".into()));
    }
    if adopted {
        r.step(
            "owner",
            &t.shell("sudo systemctl restart tatbot-visiond-d555.service", false),
            None,
            false,
        )?;
        let id = done["bundle_id"]
            .as_str()
            .unwrap_or_default()
            .chars()
            .take(12)
            .collect::<String>();
        r.say(&format!(
            "# adopted on {}: the D555 owner restarted under bundle {id}",
            t.node
        ));
        keep(r, t, &arm)?;
    }
    Ok(if done["ok"] == true {
        0
    } else {
        EXIT_GATE_REFUSED
    })
}
