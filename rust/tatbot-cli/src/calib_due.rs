use chrono::DateTime;
use serde_json::{Map, Value, json};

pub const PARTS: &[&str] = &["overhead", "wrist", "tool"];
pub const MAX_AGE_DAYS: f64 = 7.0;
pub const MAX_SPREAD_M: f64 = 0.005;
pub const MOVED_SIGHTINGS: usize = 3;
pub const MINUTES_OVERHEAD: i64 = 8;
pub const MINUTES_WRIST: i64 = 7;
pub const MINUTES_TOOL: i64 = 6;
pub const PROBE_MINUTES: i64 = 10;
pub const TOUCH_MINUTES: i64 = 10;

#[derive(Debug, Clone)]
pub struct CameraInfo {
    pub role: String,
    pub serial: String,
}

fn parse_utc_secs(utc: &str) -> Result<f64, String> {
    let dt = DateTime::parse_from_rfc3339(utc)
        .map_err(|e| format!("invalid UTC timestamp '{utc}': {e}"))?;
    Ok(dt.timestamp() as f64 + (dt.timestamp_subsec_nanos() as f64) * 1e-9)
}

pub fn age_secs(utc: &str, now_s: f64) -> Result<f64, String> {
    Ok(now_s - parse_utc_secs(utc)?)
}

pub fn ago(utc: &str, now_s: f64) -> Result<String, String> {
    let hours = age_secs(utc, now_s)? / 3600.0;
    if hours < 1.0 {
        return Ok("less than an hour ago".to_string());
    }
    let (count, unit) = if hours < 48.0 {
        (hours as i64, "hour")
    } else {
        ((hours / 24.0) as i64, "day")
    };
    let plural = if count == 1 { "" } else { "s" };
    Ok(format!("{count} {unit}{plural} ago"))
}

fn by_age(utc: Option<&str>, now_s: f64) -> Result<(&'static str, String), String> {
    let Some(stamp) = utc.filter(|s| !s.is_empty()) else {
        return Ok(("due", "it was never measured".to_string()));
    };
    let old = age_secs(stamp, now_s)? > MAX_AGE_DAYS * 86_400.0;
    let rel = ago(stamp, now_s)?;
    if old {
        Ok(("due", format!("it was last measured {rel}")))
    } else {
        Ok(("current", format!("it was measured {rel}")))
    }
}

fn format_general(v: f64) -> String {
    if (v - v.round()).abs() < 1e-12 && v.abs() < 1e6 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub fn overhead(read: Option<&Value>, now_s: f64) -> Result<Value, String> {
    let utc = read
        .and_then(|r| r.get("utc"))
        .and_then(Value::as_str);
    let (mut state, mut why) = by_age(utc, now_s)?;

    let seen: Vec<f64> = read
        .and_then(|r| r.get("sightings_px"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).filter(|v| v.is_finite()).collect())
        .unwrap_or_default();
    let limit = read
        .and_then(|r| r.get("limit_px"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0);

    let (Some(limit_px), false) = (limit, seen.is_empty()) else {
        return Ok(json!({
            "state": state,
            "utc": utc,
            "why": why,
        }));
    };

    let tail_start = seen.len().saturating_sub(MOVED_SIGHTINGS);
    let tail_min = seen[tail_start..]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let off = median(&seen).max(tail_min);
    let moved = off > limit_px;
    if moved {
        state = "due";
        let rel = match utc {
            Some(u) => ago(u, now_s)?,
            None => "unknown".to_string(),
        };
        why = format!("the camera or the arm has moved a little since it was measured {rel}");
    }
    Ok(json!({
        "state": state,
        "utc": utc,
        "why": why,
        "moved": moved,
        "detail": format!("{off:.2} px off, limit {}", format_general(limit_px)),
    }))
}

pub fn wrist(read: &Value, cameras: &[CameraInfo], kind: &str, now_s: f64) -> Result<Value, String> {
    let key = if kind == "ultrasound_probe" {
        "hand_eye"
    } else {
        "gauge"
    };
    let records = read.get(key).and_then(Value::as_object);
    let mut dates: Vec<Option<&str>> = Vec::with_capacity(cameras.len());
    let mut replaced = false;
    let mut unsettled: Vec<String> = Vec::new();

    for cam in cameras {
        let rec = records
            .and_then(|m| m.get(&cam.role))
            .and_then(Value::as_object);
        let rec_utc = rec.and_then(|r| r.get("utc")).and_then(Value::as_str);
        dates.push(rec_utc);
        if let Some(rec_serial) = rec.and_then(|r| r.get("serial")).and_then(Value::as_str)
            && rec_serial != cam.serial
        {
            replaced = true;
        }
        let spread = rec
            .and_then(|r| r.get("spread_m"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if spread > MAX_SPREAD_M {
            let short = cam
                .role
                .rsplit_once('_')
                .map_or(cam.role.as_str(), |(_, tail)| tail);
            unsettled.push(short.to_string());
        }
    }

    let min_date = dates.iter().filter_map(|d| *d).min();
    if replaced {
        return Ok(json!({
            "state": "due",
            "utc": min_date,
            "why": "a camera was replaced since",
        }));
    }
    if !unsettled.is_empty() {
        return Ok(json!({
            "state": "due",
            "utc": min_date,
            "why": format!(
                "wrist camera {} did not come out right the last time: its views of the palette disagreed, as they do when the palette or the arm's stand moves meanwhile",
                unsettled.join(" and ")
            ),
        }));
    }
    let utc = if !dates.is_empty() && dates.iter().all(Option::is_some) {
        min_date
    } else {
        None
    };
    let (state, why) = by_age(utc, now_s)?;
    Ok(json!({
        "state": state,
        "utc": utc,
        "why": why.replace("it was", "they were"),
    }))
}

/// How `ros cartridge status` asks for a wrist camera's look at the fitted tool.
const WRIST_STEP: &str = "calib wristcam --camera";

pub fn tool(cartridge: &Value, kind: &str, blocked: &str, now_s: f64) -> Result<Value, String> {
    let tip = cartridge.get("tip").and_then(Value::as_object);
    let contact_model = cartridge
        .get("contact_model")
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut blocked_msg = blocked.to_string();

    let fresh = if kind == "ultrasound_probe" {
        let st = tip.and_then(|t| t.get("state")).and_then(Value::as_str);
        let ok = matches!(st, Some("measured") | Some("restored"));
        if !ok && contact_model == "convex_lens" {
            blocked_msg = "a curved probe's first measurement is the operator's to run".to_string();
        }
        ok
    } else {
        let asked_any = cartridge
            .get("next")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .any(|line| kind != "marker" || !(line.contains("--station-only") || line.contains(WRIST_STEP)))
            })
            .unwrap_or(false);
        !asked_any
    };

    let utc = if fresh {
        tip.and_then(|t| t.get("utc")).and_then(Value::as_str)
    } else {
        None
    };

    let (mut state, mut why) = if fresh && (utc.is_none() || contact_model == "convex_lens") {
        let w = match utc {
            Some(u) => format!("it was measured {}", ago(u, now_s)?),
            None => "it was measured, nobody noted when".to_string(),
        };
        ("current", w)
    } else {
        by_age(utc, now_s)?
    };
    if !fresh {
        why = "it has not been measured since it was fitted".to_string();
    }
    if state == "due" && !blocked_msg.is_empty() {
        state = "blocked";
        why = blocked_msg;
    }
    Ok(json!({
        "state": state,
        "utc": utc,
        "why": why,
    }))
}

pub fn overview(
    read: &Value,
    cartridge: &Value,
    kind: &str,
    cameras: &[CameraInfo],
    blocked: &str,
    now_s: f64,
    by_touch: bool,
) -> Result<Vec<Value>, String> {
    let tool_word = match kind {
        "ultrasound_probe" => "ultrasound probe",
        "marker" => "marker",
        _ => "pen",
    };
    let ov_val = overhead(read.get("overhead"), now_s)?;
    let empty_obj = json!({});
    let mut wr_val = wrist(read.get("wrist").unwrap_or(&empty_obj), cameras, kind, now_s)?;
    // A marker's tip can be measured and its cameras not yet: that is the cameras' row, not the marker's.
    let unseen = cartridge.get("next").and_then(Value::as_array).is_some_and(|steps| {
        steps.iter().filter_map(Value::as_str).any(|step| step.contains(WRIST_STEP))
    });
    if kind == "marker" && unseen && wr_val["state"] == "current" {
        wr_val["state"] = json!("due");
        wr_val["why"] = json!("they have not looked at this marker since it was fitted");
    }
    let tl_val = tool(cartridge, kind, blocked, now_s)?;

    let wrist_due = wr_val.get("state").and_then(Value::as_str) == Some("due");
    let tool_minutes = if by_touch {
        TOUCH_MINUTES + if wrist_due { 0 } else { MINUTES_WRIST }
    } else if kind == "ultrasound_probe" {
        PROBE_MINUTES
    } else {
        MINUTES_TOOL
    };
    let tool_touches = by_touch || kind == "ultrasound_probe";

    let build_row = |part: &str, name: &str, minutes: i64, base: Value, touches: Option<bool>| {
        let mut map = Map::new();
        map.insert("part".into(), json!(part));
        map.insert("name".into(), json!(name));
        map.insert("minutes".into(), json!(minutes));
        if let Value::Object(extra) = base {
            for (k, v) in extra {
                map.insert(k, v);
            }
        }
        if let Some(t) = touches {
            map.insert("touches".into(), json!(t));
        }
        Value::Object(map)
    };

    Ok(vec![
        build_row("overhead", "overhead camera", MINUTES_OVERHEAD, ov_val, None),
        build_row("wrist", "wrist cameras", MINUTES_WRIST, wr_val, None),
        build_row("tool", tool_word, tool_minutes, tl_val, Some(tool_touches)),
    ])
}
