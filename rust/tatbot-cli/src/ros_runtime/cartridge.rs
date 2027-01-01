//! Cartridge changes are applied on the owner, with a landing and restart
//! when the installed cartridge or tip used by the running stack changes.
use super::{
    Result, Runner, Target,
    files::Files,
    owner::{self, bad},
    palette, session,
};
use crate::{EXIT_USAGE, tools};
use serde_json::{Map, Value, json};
use std::path::Path;

const ARM: &str = "xarm";
const SCHEMA: &str = "tatbot.cartridge-fit/1";
const SEED: &str = "config/workspace.yaml";
const NOMINAL: &str = "nominal";
const TOUCH_CARRIES_M: f64 = 0.005;
const TIP_KEYS: &[&str] = &[
    "pen_tip_offset_x",
    "pen_tip_offset_y",
    "pen_tip_offset_z",
    "mechanical_contact_x",
    "mechanical_contact_y",
    "mechanical_contact_z",
    "mechanical_contact_reference",
    "mechanical_contact_profile",
    "mechanical_contact_status",
    "mechanical_contact_session",
    "touchoff",
    "tool_fit",
];
const STATUS_INPUTS: &str = "config/workspace.yaml ../calib/cartridge-xarm.json ../calib/station-touch-xarm.json ../calib/wrist-gauge-xarm-*.json config/tools/*.yaml";

pub(super) fn show(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        _ => v.to_string(),
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn json_str_or_empty(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => String::new(),
        Some(other) => other.to_string(),
    }
}

fn validate_record(doc: &Value, arm: &str) -> Result<()> {
    let where_ = format!("cartridge-{arm}.json");
    let Some(obj) = doc.as_object() else {
        return Err(bad(format!(
            "{where_}: not a {SCHEMA} record for the {arm} arm"
        )));
    };
    if obj.get("schema").and_then(Value::as_str) != Some(SCHEMA)
        || obj.get("arm").and_then(Value::as_str) != Some(arm)
    {
        return Err(bad(format!(
            "{where_}: not a {SCHEMA} record for the {arm} arm"
        )));
    }
    let tool = obj
        .get("tool_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let tips = obj.get("tips").and_then(Value::as_object);
    let (Some(tool), Some(tips)) = (tool, tips) else {
        return Err(bad(format!(
            "{where_}: no tip for its fitted tool {}",
            show(obj.get("tool_id").unwrap_or(&Value::Null))
        )));
    };
    if !tips.contains_key(tool) {
        return Err(bad(format!(
            "{where_}: no tip for its fitted tool {tool:?}"
        )));
    }
    for (name, tip) in tips {
        let Some(section) = tip.as_object().and_then(|t| t.get("section")).and_then(Value::as_object)
        else {
            return Err(bad(format!(
                "{where_}: {name}'s tip is not three finite numbers"
            )));
        };
        let ok = ["pen_tip_offset_x", "pen_tip_offset_y", "pen_tip_offset_z"]
            .into_iter()
            .all(|k| {
                section
                    .get(k)
                    .and_then(Value::as_f64)
                    .is_some_and(f64::is_finite)
            });
        if !ok {
            return Err(bad(format!(
                "{where_}: {name}'s tip is not three finite numbers"
            )));
        }
    }
    if tips[tool].as_object().and_then(|t| t.get("source")).is_none() {
        return Err(bad(format!("{where_}: {tool}'s tip has no source")));
    }
    Ok(())
}

fn seeded_record(section: &Map<String, Value>, arm: &str) -> Result<Value> {
    let tool = section
        .get("tool_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad(format!("config/workspace.yaml names no tool_id for the {arm} arm")))?;
    let tip_utc = section
        .get("touchoff")
        .and_then(Value::as_object)
        .and_then(|t| t.get("utc"))
        .cloned()
        .unwrap_or(Value::Null);
    let mut tip_section = Map::new();
    for &key in TIP_KEYS {
        if let Some(val) = section.get(key) {
            tip_section.insert(key.into(), val.clone());
        }
    }
    Ok(json!({
        "schema": SCHEMA,
        "arm": arm,
        "tool_id": tool,
        "instance": null,
        "fitted_utc": null,
        "tips": {
            tool: {
                "utc": tip_utc,
                "source": SEED,
                "section": Value::Object(tip_section),
            }
        }
    }))
}

fn fitted_section(seed: &Map<String, Value>, rec: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, v) in seed {
        if !TIP_KEYS.contains(&k.as_str()) {
            out.insert(k.clone(), v.clone());
        }
    }
    let tool_id = rec["tool_id"].as_str().unwrap_or_default();
    out.insert("tool_id".into(), Value::String(tool_id.into()));
    if let Some(tip_sec) = rec["tips"][tool_id]["section"].as_object() {
        for (k, v) in tip_sec {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

fn tip_state(rec: &Value) -> &'static str {
    let tool_id = rec["tool_id"].as_str().unwrap_or_default();
    let tip = &rec["tips"][tool_id];
    match tip["source"].as_str() {
        Some(NOMINAL) => return NOMINAL,
        Some(SEED) => return "carried",
        _ => {}
    }
    let fitted = rec["fitted_utc"].as_str().filter(|s| !s.is_empty());
    if let Some(fitted) = fitted {
        if json_str_or_empty(tip.get("restored_utc")).as_str() >= fitted {
            return "restored";
        }
        if json_str_or_empty(tip.get("utc")).as_str() >= fitted {
            "measured"
        } else {
            "carried"
        }
    } else {
        "measured"
    }
}

fn load_tool_sheet(files: &Files, tool_id: &str) -> Result<tools::ToolSummary> {
    let path = format!("config/tools/{tool_id}.yaml");
    let text = files
        .opt_read(&path)
        .ok_or_else(|| bad(format!("unknown tool {tool_id:?}: no {path}")))?;
    tools::read_sheet(tool_id, text).map_err(|e| bad(format!("{path}: {e}")))
}

fn same_machine(files: &Files, tool_a: Option<&str>, tool_b: &str) -> bool {
    let Some(a) = tool_a else {
        return false;
    };
    if a == tool_b {
        return true;
    }
    let (Ok(sa), Ok(sb)) = (load_tool_sheet(files, a), load_tool_sheet(files, tool_b)) else {
        return false;
    };
    match (sa.body.as_ref(), sb.body.as_ref()) {
        (Some(ba), Some(bb)) => truthy(ba) && ba == bb,
        _ => false,
    }
}

fn parse_lenient_obj(text: Option<&str>) -> Map<String, Value> {
    text.and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| match v {
            Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [
        (a[0] - b[0]).abs(),
        (a[1] - b[1]).abs(),
        (a[2] - b[2]).abs(),
    ];
    let m = d[0].max(d[1]).max(d[2]);
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    m * ((d[0] / m).powi(2) + (d[1] / m).powi(2) + (d[2] / m).powi(2)).sqrt()
}

fn touch_carries(
    files: &Files,
    touch: &Map<String, Value>,
    tool_id: &str,
    tcp: [f64; 3],
) -> Result<Option<String>> {
    if touch.is_empty() {
        return Ok(Some(
            "the station has not been touched with this arm".into(),
        ));
    }
    let touch_tool_val = touch.get("tool_id").unwrap_or(&Value::Null);
    if !same_machine(files, touch_tool_val.as_str(), tool_id) {
        return Ok(Some(format!(
            "the station was touched with {}, another machine than {tool_id}",
            show(touch_tool_val)
        )));
    }
    let moved = match touch.get("tcp_m") {
        None | Some(Value::Null) => f64::INFINITY,
        Some(Value::Array(arr)) if arr.is_empty() => f64::INFINITY,
        Some(Value::Array(arr)) if arr.len() == 3 => {
            let mut other = [0.0_f64; 3];
            for (i, item) in arr.iter().enumerate() {
                other[i] = item
                    .as_f64()
                    .ok_or_else(|| bad("station-touch tcp_m must be three numbers"))?;
            }
            dist3(tcp, other)
        }
        Some(_) => {
            return Err(bad(
                "station-touch tcp_m must have the same number of dimensions",
            ));
        }
    };
    if moved > TOUCH_CARRIES_M || !moved.is_finite() {
        return Ok(Some(format!(
            "the tcp stands {:.1} mm from the touch's, past {:.0}",
            moved * 1000.0,
            TOUCH_CARRIES_M * 1000.0
        )));
    }
    Ok(None)
}

fn next_steps(
    tool_id: &str,
    state: &str,
    not_carried: Option<&str>,
    gauges: &Map<String, Value>,
) -> Vec<String> {
    let mut todo = Vec::new();
    if state == NOMINAL {
        todo.push(format!(
            "tatbot ros calib sweep, then tatbot ros calib apply --run <its run>: {tool_id} was never measured on this arm"
        ));
    }
    if let Some(why) = not_carried {
        todo.push(format!(
            "tatbot ros calib run --station-only, then tatbot ros calib height ({why})"
        ));
    }
    if state == "restored" {
        let stale: Vec<&str> = gauges
            .iter()
            .filter_map(|(role, g)| (g["current"] != true).then_some(role.as_str()))
            .collect();
        if !stale.is_empty() {
            todo.push(format!(
                "tatbot ros calib cartridge: the stored calibration's gauges for {} were not put back (a fit restores a gauge only while its camera stands where it did)",
                stale.join(", ")
            ));
        }
    } else if state == "carried" {
        todo.push(
            "tatbot ros calib cartridge: the tip across its axis from the palette camera's sweep, or a felt marker's from the touch probe on a palette without a camera, then every wrist gauge pinned at it; when it refuses, the step it names"
                .into(),
        );
    } else {
        for (role, g) in gauges {
            if g["current"] != true {
                todo.push(format!("tatbot ros calib wristcam --camera {role} --adopt"));
            }
        }
    }
    todo
}

fn status_from_files(files: &Files) -> Result<Value> {
    let workspace = match files.opt_yaml(SEED)? {
        Some(Value::Object(map)) => map,
        Some(_) => return Err(bad(format!("{SEED}: expected a mapping"))),
        None => Map::new(),
    };
    let Some(raw_arm) = workspace.get(ARM) else {
        return Err((
            EXIT_USAGE,
            format!("{SEED} has no {ARM} section"),
        ));
    };
    let Some(seed_section) = raw_arm.as_object() else {
        return Err(bad(format!("{SEED}: {ARM} must be a mapping")));
    };
    let (rec, has_record) = match files.record(&format!("../calib/cartridge-{ARM}.json"))? {
        Some(doc) => {
            validate_record(&doc, ARM)?;
            (doc, true)
        }
        None => (seeded_record(seed_section, ARM)?, false),
    };
    let section = fitted_section(seed_section, &rec);
    let tool_id = rec["tool_id"].as_str().unwrap_or_default();
    let tip = &rec["tips"][tool_id];
    let state = tip_state(&rec);
    let mut tcp_vals = Vec::with_capacity(3);
    let mut tcp = [0.0_f64; 3];
    for (i, axis) in ['x', 'y', 'z'].into_iter().enumerate() {
        let key = format!("pen_tip_offset_{axis}");
        let val = section
            .get(&key)
            .ok_or_else(|| bad(format!("missing {key} in {ARM} section")))?;
        let num = val
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad(format!("{key} is not a finite number")))?;
        tcp_vals.push(val.clone());
        tcp[i] = num;
    }
    let sheet = load_tool_sheet(files, tool_id)?;
    let since = rec["fitted_utc"].as_str().unwrap_or("");
    let touch = parse_lenient_obj(files.opt_read(&format!("../calib/station-touch-{ARM}.json")));
    let not_carried = touch_carries(files, &touch, tool_id, tcp)?;
    let height_source = touch
        .get("height_source")
        .filter(|v| truthy(v))
        .cloned()
        .unwrap_or(Value::Null);
    let before_fit =
        !touch.is_empty() && json_str_or_empty(touch.get("measured_utc")).as_str() < since;
    let restored = (state == "restored")
        .then(|| tip.get("source"))
        .flatten()
        .filter(|v| !v.is_null());
    let mut gauges = Map::new();
    for (role, text) in files.matching(&format!("../calib/wrist-gauge-{ARM}-"), ".json") {
        let gauge = parse_lenient_obj(Some(text));
        let measured_with = gauge.get("measured_with").cloned().unwrap_or(Value::Null);
        let utc = gauge.get("utc").cloned().unwrap_or(Value::Null);
        let derived = gauge
            .get("derived")
            .and_then(Value::as_array)
            .and_then(|arr| arr.last())
            .and_then(Value::as_object)
            .and_then(|last| last.get("run"))
            .cloned()
            .unwrap_or(Value::Null);
        let same_tool = measured_with.as_str() == Some(tool_id);
        let fresh_utc = json_str_or_empty(gauge.get("utc")).as_str() >= since;
        let matches_restored = restored.is_some_and(|src| gauge.get("run") == Some(src));
        let current = same_tool && (fresh_utc || matches_restored);
        gauges.insert(
            role.to_owned(),
            json!({
                "measured_with": measured_with,
                "utc": utc,
                "derived": derived,
                "current": current,
            }),
        );
    }
    let model = sheet.face_kind.unwrap_or(Value::Null);
    let mut ultrasound: Option<Value> = None;
    let todo = match model.as_str() {
        Some("convex_lens") => {
            gauges.clear();
            ultrasound = Some(json!({
                "imaging": "check live frames and coupling separately from arm calibration",
                "straight sweep": "requires tracking and guarded surface touches. A station check alone cannot clear it",
                "fan": "beam alignment unverified by lens contacts. Requires separate image registration",
            }));
            if section
                .get("mechanical_contact_status")
                .and_then(Value::as_str)
                != Some("fit_passed")
            {
                vec![
                    "tatbot ros calib run --convex-tilts: nominal lens, measure before verification"
                        .into(),
                ]
            } else {
                vec![
                    "tatbot ros calib verify: check upright repeatability only. Absolute length and beam alignment require separate measurements"
                        .into(),
                ]
            }
        }
        Some("flat_lens") => {
            gauges.clear();
            vec![
                "tatbot ros calib wristcam --ball-reference --camera ROLE --adopt for each wrist camera, then tatbot ros calib run: four light touches on the soft face"
                    .into(),
            ]
        }
        _ => next_steps(tool_id, state, not_carried.as_deref(), &gauges),
    };
    let record_path = if has_record {
        Path::new(&files.repo_dir)
            .parent()
            .map(|p| {
                Value::String(
                    p.join(format!("calib/cartridge-{ARM}.json"))
                        .to_string_lossy()
                        .into_owned(),
                )
            })
            .unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    let mut report = Map::new();
    report.insert("ok".into(), json!(true));
    report.insert("arm".into(), json!(ARM));
    report.insert("tool_id".into(), json!(tool_id));
    report.insert(
        "instance".into(),
        rec.get("instance").cloned().unwrap_or(Value::Null),
    );
    report.insert(
        "fitted_utc".into(),
        rec.get("fitted_utc").cloned().unwrap_or(Value::Null),
    );
    report.insert("record".into(), record_path);
    report.insert(
        "tip".into(),
        json!({
            "state": state,
            "utc": tip.get("utc").cloned().unwrap_or(Value::Null),
            "source": tip.get("source").cloned().unwrap_or(Value::Null),
            "pen_tip_offset_m": tcp_vals,
            "touchoff": section.get("touchoff").cloned().unwrap_or(Value::Null),
        }),
    );
    report.insert(
        "station_touch".into(),
        json!({
            "tool_id": touch.get("tool_id").cloned().unwrap_or(Value::Null),
            "measured_utc": touch.get("measured_utc").cloned().unwrap_or(Value::Null),
            "height_source": height_source,
            "before_fit": before_fit,
            "not_carried": not_carried,
        }),
    );
    report.insert("gauges".into(), Value::Object(gauges));
    if let Some(us) = ultrasound {
        report.insert("ultrasound".into(), us);
    }
    report.insert("contact_model".into(), model);
    report.insert("next".into(), json!(todo));
    Ok(Value::Object(report))
}

pub(super) fn status_report(r: &mut Runner, t: &Target) -> Result<Value> {
    let Some(files) = Files::fetch(r, t, "cartridge", STATUS_INPUTS)? else {
        return Ok(Value::Null);
    };
    status_from_files(&files)
}

fn render(r: &mut Runner, report: &Value) {
    let tip = &report["tip"];
    let touch = &tip["touchoff"];
    let instance = report["instance"]
        .as_str()
        .filter(|v| !v.is_empty())
        .map(|s| format!(" ({s})"))
        .unwrap_or_default();
    let fitted = report["fitted_utc"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("before the record");
    r.say(&format!(
        "{}: {}{instance}, fitted {fitted}",
        show(&report["arm"]),
        show(&report["tool_id"])
    ));
    let offsets = tip["pen_tip_offset_m"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_f64)
        .map(|x| format!("{:.3}", x * 1000.))
        .collect::<Vec<_>>()
        .join(", ");
    let details = if touch["session"].as_str().is_some_and(|s| !s.is_empty()) {
        format!(
            ", {} ({}); {}",
            show(&touch["method"]),
            show(&touch["session"]),
            show(&touch["note"])
        )
    } else {
        String::new()
    };
    r.say(&format!(
        "  tip ({offsets}) mm: {}{details}",
        show(&tip["state"])
    ));
    let station = &report["station_touch"];
    if let Some(tool) = station["tool_id"].as_str().filter(|s| !s.is_empty()) {
        let how = station["height_source"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("from the touches alone");
        let before = if station["before_fit"] == true {
            "; before this cartridge was fitted"
        } else {
            ""
        };
        r.say(&format!(
            "  station touch: {tool}, {}, height {how}{before}",
            show(&station["measured_utc"])
        ));
    }
    for (task, detail) in report["ultrasound"].as_object().into_iter().flatten() {
        r.say(&format!("  {task}: {}", show(detail)));
    }
    for (role, gauge) in report["gauges"].as_object().into_iter().flatten() {
        let derived = gauge["derived"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| format!("; derived from the tip of {s}"))
            .unwrap_or_default();
        let current = if gauge["current"] == true {
            ""
        } else {
            "; not measured with this cartridge"
        };
        r.say(&format!(
            "  wrist gauge {role}: {}, {}{derived}{current}",
            show(&gauge["measured_with"]),
            show(&gauge["utc"])
        ));
    }
    for (file, why) in report["gauges_left_out"].as_object().into_iter().flatten() {
        r.say(&format!(
            "  stored {}: not put back, {}",
            file.trim_end_matches(".json"),
            show(why)
        ));
    }
    for line in report["next"].as_array().into_iter().flatten() {
        r.say(&format!("  next: {}", show(line)));
    }
}

fn modules(r: &mut Runner, report: &Value) {
    let expected = report["expected_module"].as_str().unwrap_or("none");
    r.say(&format!(
        "Recorded tool {}, expected module {expected}",
        show(&report["tool_id"])
    ));
    let seen = report["visible_tags"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|tag| {
            format!(
                "{} ({} #{})",
                show(&tag["hub_module"]),
                show(&tag["family"]),
                show(&tag["id"])
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    r.say(&format!(
        "Visible in overhead frame: {}",
        if seen.is_empty() {
            "no module tag detected"
        } else {
            &seen
        }
    ));
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let tool = ns["tool"].as_str().unwrap_or_default();
    let instance = ns["instance"].as_str().unwrap_or_default();
    let action = ns["action"].as_str().unwrap_or("status");
    let mut args = vec![action.into()];
    match action {
        "observe" if !tool.is_empty() || !instance.is_empty() => {
            return Err((
                EXIT_USAGE,
                "cartridge observe takes no tool or instance".into(),
            ));
        }
        "fit" => {
            if tool.is_empty() {
                return Err((
                    EXIT_USAGE,
                    "cartridge fit needs the cartridge's datasheet id (tatbot tool list)".into(),
                ));
            }
            if !r.ctx.dry_run {
                session::busy(r, t, "")?;
            }
            args.push(tool.into());
            if !instance.is_empty() {
                args.extend(["--instance".into(), instance.into()]);
            }
        }
        _ => {}
    }
    let report = if action == "status" {
        status_report(r, t)?
    } else {
        owner::report(r, t, "cartridge", &args)?
    };
    if action == "fit" {
        let state = &report["palette"];
        if !palette::swapped(
            r,
            state["before"].as_str().unwrap_or_default(),
            state["after"].as_str().unwrap_or_default(),
        )? {
            if report["changed"] != false {
                palette::reload(r, t, "the stack plans with the cartridge it started with")?;
            } else {
                r.say(&format!("# {tool} is the type the stack started with, at its type's tip: the stack keeps running"));
            }
        }
    }
    if !report.is_null() {
        if r.ctx.json {
            r.say(&report.to_string());
        } else if action == "observe" {
            modules(r, &report);
        } else {
            render(r, &report);
        }
    }
    Ok(0)
}
