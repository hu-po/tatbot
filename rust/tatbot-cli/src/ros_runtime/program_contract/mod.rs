//! Native Rust implementation of the compiled `tatbot-program` v2 execution
//! contract (`tatbot_contracts.{canonical,dip,ros_program}`) for the
//! no-transform `tatbot ros draw` path.
//!
//! `scripts/lib/tatbot_cli/program_contract.py` remains untouched as the
//! differential oracle and for draw-time geometry/rehearsal transforms.

mod canonical;
#[cfg(test)]
mod tests;

use canonical::{JsonVal, parse_json, program_sha256, py_repr_float};

use serde_json::Value;
use std::collections::{HashMap, HashSet};

pub const FORMAT: &str = "tatbot-program";
pub const VERSION: i64 = 2;

const OPS: &[&str] = &["tool_change", "dip", "stroke", "stipple", "probe_fan"];
const PROBE_FAN_MOTIONS: &[&str] = &["sweep", "roll", "wobble"];
const ARMS: &[&str] = &["xarm"];
const DIAGNOSTIC: &str = "native-diagnostic-to-ros/2";
const PAGE_KINDS: &[&str] = &["constellation"];
const COMPLIANCE_PROFILES: &[&str] = &["rigid", "scalp_rigid", "forearm_medium", "abdomen_spongy"];
const PAD_M: (f64, f64) = (0.010, 0.040);
const SPOT_M: (f64, f64) = (0.2, 0.06);
const ENDS: &[&str] = &["stop", "fly"];
const PACE_MODES: &[&str] = &["fast", "balanced", "strict"];
const WORKS_ON: &[&str] = &["person", "practice"];
const HOVER_M: (f64, f64) = (0.003, 0.020);
const NEEDLELESS_HOVER_M: (f64, f64) = (0.0005, 0.020);

const DIP_POSITIVE: &[&str] = &["hover_m", "speed_m_s", "mm_per_dip"];
const DIP_NONNEGATIVE: &[&str] = &["above_ink_m", "dwell_s", "wall_margin_m"];
const DRAIN: &[&str] = &["drain_s", "drain_above_rim_m"];
const RINSE: &[&str] = &["method", "slot", "ink_id", "dwell_s", "above_ink_m"];
const RINSE_OPTIONAL: &[&str] = &["first_dip_dwell_s", "drain_s", "drain_above_rim_m"];

/// Draw-time contract transforms matching `scripts/lib/tatbot_cli/program_contract.py::TRANSFORMS`.
#[derive(Debug, Clone)]
pub(super) enum Transform {
    Rehearse {
        height_m: Option<f64>,
        dip_slot: Option<String>,
        real_dips: bool,
    },
    TrimM(f64),
    DepthHold,
    RinseFirst,
    Ends(String),
    Pace(String),
    WorksOn(String),
    Site(String),
}

impl Transform {
    fn flag(&self) -> &'static str {
        match self {
            Self::Rehearse { .. } => "rehearse",
            Self::TrimM(_) => "--trim-mm",
            Self::DepthHold => "--depth-hold",
            Self::RinseFirst => "--rinse-first",
            Self::Ends(_) => "--ends",
            Self::Pace(_) => "--pace",
            Self::WorksOn(_) => "--works-on",
            Self::Site(_) => "--site",
        }
    }
}

/// Parse, validate, and apply draw-time transforms natively, matching
/// `scripts/lib/tatbot_cli/program_contract.py`:
/// - strict JSON in UTF-8 (`canonical.rs`: no duplicate keys, no `-0`, no whole
///   number of 2^53 or more);
/// - root must be a JSON object;
/// - if `format == "tatbot-program"`, run `validate_for_execution` and then
///   each transform in order (wrapping transform errors as `<flag>: <error>`);
/// - non-program JSON objects (e.g. acquired artwork) are returned as-is for
///   compilation.
pub(super) fn prepare(bytes: &[u8], transforms: &[Transform]) -> Result<Value, String> {
    let mut doc = parse_json(bytes).map_err(|e| e.to_string())?;
    if doc.as_object().is_none() {
        return Err("expected a JSON object".into());
    }
    if doc.obj_get("format").and_then(JsonVal::as_str) == Some(FORMAT) {
        validate_for_execution(&doc)?;
        for step in transforms {
            doc = apply_transform(&doc, step).map_err(|err| format!("{}: {err}", step.flag()))?;
        }
    }
    Ok(doc.to_serde_value())
}

fn apply_transform(program: &JsonVal, step: &Transform) -> Result<JsonVal, String> {
    match step {
        Transform::Rehearse {
            height_m,
            dip_slot,
            real_dips,
        } => rehearsal(program, *height_m, dip_slot.as_deref(), *real_dips),
        Transform::TrimM(trim_m) => started_at(program, *trim_m),
        Transform::DepthHold => held_first(program),
        Transform::RinseFirst => rinsed_first(program),
        Transform::Ends(ends) => ends_drawn(program, ends),
        Transform::Pace(pace) => with_pace(program, pace),
        Transform::WorksOn(what) => working_on(program, what),
        Transform::Site(site) => placed_at_site(program, site),
    }
}

fn with_field(program: &JsonVal, key: &str, value: JsonVal) -> Result<JsonVal, String> {
    let mut out = program.clone();
    out.obj_set(key, value);
    validate_for_execution(&out)?;
    Ok(out)
}

fn started_at(program: &JsonVal, trim_m: f64) -> Result<JsonVal, String> {
    with_field(program, "start_trim_m", JsonVal::Float(trim_m))
}

fn held_first(program: &JsonVal) -> Result<JsonVal, String> {
    with_field(program, "depth_hold", JsonVal::Bool(true))
}

fn rinsed_first(program: &JsonVal) -> Result<JsonVal, String> {
    with_field(program, "rinse_first", JsonVal::Bool(true))
}

fn ends_drawn(program: &JsonVal, ends: &str) -> Result<JsonVal, String> {
    with_field(program, "draw_ends", JsonVal::Str(ends.to_owned()))
}

fn with_pace(program: &JsonVal, pace: &str) -> Result<JsonVal, String> {
    if !PACE_MODES.contains(&pace) {
        return Err(format!("draw_pace must be one of {}", PACE_MODES.join(", ")));
    }
    with_field(program, "draw_pace", JsonVal::Str(pace.to_owned()))
}

fn working_on(program: &JsonVal, what: &str) -> Result<JsonVal, String> {
    if !WORKS_ON.contains(&what) {
        return Err(format!("works_on must be one of {}", WORKS_ON.join(", ")));
    }
    with_field(program, "works_on", JsonVal::Str(what.to_owned()))
}

fn placed_at_site(program: &JsonVal, site: &str) -> Result<JsonVal, String> {
    let trimmed = site.trim();
    if trimmed.is_empty() {
        return Err("placement.site must be a non-empty string".into());
    }
    let mut placement = match program.obj_get("placement") {
        Some(p @ JsonVal::Object(_)) => p.clone(),
        _ => JsonVal::Object(Vec::new()),
    };
    placement.obj_set("site", JsonVal::Str(trimmed.to_owned()));
    with_field(program, "placement", placement)
}

fn hover_resource(resource: &mut JsonVal, height_m: Option<f64>) {
    resource.obj_set("pen_mode", JsonVal::Str("hover".into()));
    resource.obj_remove("ride_fraction");
    match height_m {
        None => {
            resource.obj_remove("hover_height_m");
        }
        Some(h) => {
            resource.obj_set("hover_height_m", JsonVal::Float(h));
        }
    }
}

fn without_ink(
    resource: &mut JsonVal,
    first_ink: &mut HashMap<String, JsonVal>,
    dip_slot: Option<&str>,
) -> Result<(), String> {
    let has_dip = resource.obj_get("dip").is_some_and(|v| !v.is_null());
    let dry = dip_slot.is_some() && has_dip;
    resource.obj_remove("dip_in_cap");
    resource.obj_set(
        "slot",
        if dry {
            JsonVal::Str(dip_slot.unwrap().to_owned())
        } else {
            JsonVal::Null
        },
    );
    if !dry {
        resource.obj_set("dip", JsonVal::Null);
    }
    if activation_method(resource)? == Some("rinse") {
        let mut new_act = JsonVal::Object(vec![("method".into(), JsonVal::Str("manual".into()))]);
        let tool = req_field(resource, "tool")?;
        if let Some(ca) = tool.obj_get("cartridge_activation") {
            let pairs = req_obj(ca, "cartridge_activation")?;
            for (k, v) in pairs {
                new_act.obj_set(k, v.clone());
            }
        } else {
            new_act.obj_set("action", JsonVal::Str("exchange".into()));
        }
        resource.obj_set("activation", new_act);
    }
    let tool_id = req_field(req_field(resource, "tool")?, "id")?
        .as_str()
        .ok_or_else(|| malformed("TypeError: tool.id must be a string"))?
        .to_owned();
    let ink = req_field(resource, "ink_id")?.clone();
    let kept = first_ink.entry(tool_id).or_insert(ink).clone();
    resource.obj_set("ink_id", kept);
    Ok(())
}

fn rehearsal_ops(
    ops: &JsonVal,
    resources: &JsonVal,
    dip_slot: Option<&str>,
    real_dips: bool,
) -> Result<JsonVal, String> {
    let res_list = resources
        .as_array()
        .ok_or_else(|| malformed("TypeError: resources must be a list"))?;
    let mut by_id: HashMap<&str, &JsonVal> = HashMap::with_capacity(res_list.len());
    for r in res_list {
        let rid = req_field(r, "id")?
            .as_str()
            .ok_or_else(|| malformed("TypeError: resource.id must be a string"))?;
        by_id.insert(rid, r);
    }
    let op_list = ops
        .as_array()
        .ok_or_else(|| malformed("TypeError: ops must be a list"))?;
    let mut out_ops = Vec::with_capacity(op_list.len());
    for orig in op_list {
        let kind = req_field(orig, "op")?.as_str().unwrap_or_default();
        if !real_dips && kind == "dip" && dip_slot.is_none() {
            continue;
        }
        let mut op = orig.clone();
        let rid = req_field(&op, "resource_id")?
            .as_str()
            .ok_or_else(|| malformed("TypeError: op.resource_id must be a string"))?
            .to_owned();
        let res = by_id
            .get(rid.as_str())
            .copied()
            .ok_or_else(|| malformed(format!("KeyError: '{rid}'")))?;
        if !real_dips {
            if kind == "dip" {
                op.obj_set("slot", JsonVal::Str(dip_slot.unwrap().to_owned()));
            }
            op.obj_remove("wipe");
            if kind == "stroke" && op.obj_contains("ink") {
                op.obj_set("ink", req_field(res, "ink_id")?.clone());
            }
        }
        if kind == "tool_change" && op.obj_contains("activation") {
            op.obj_set("activation", req_field(res, "activation")?.clone());
        }
        out_ops.push(op);
    }
    Ok(JsonVal::Array(out_ops))
}

fn rehearsal(
    program: &JsonVal,
    height_m: Option<f64>,
    dip_slot: Option<&str>,
    real_dips: bool,
) -> Result<JsonVal, String> {
    if real_dips && dip_slot.is_some() {
        return Err("a rehearsal dips dry at one cap or into each resource's own, not both".into());
    }
    validate_for_execution(program)?;
    let of_digest = program_sha256(program)?;
    let mut out = program.clone();
    let mut first_ink: HashMap<String, JsonVal> = HashMap::new();
    if let Some(resources) = out
        .as_object()
        .is_some()
        .then(|| {
            if let JsonVal::Object(pairs) = &mut out {
                pairs
                    .iter_mut()
                    .find(|(k, _)| k == "resources")
                    .and_then(|(_, v)| v.as_array_mut())
            } else {
                None
            }
        })
        .flatten()
    {
        for resource in resources.iter_mut() {
            hover_resource(resource, height_m);
            if real_dips {
                let has_dip = resource.obj_get("dip").is_some_and(|v| !v.is_null());
                resource.obj_set("dip_in_cap", JsonVal::Bool(has_dip));
            } else {
                without_ink(resource, &mut first_ink, dip_slot)?;
            }
        }
    }
    if !real_dips {
        out.obj_remove("rinse_first");
    }
    out.obj_remove("depth_hold");
    let new_ops = rehearsal_ops(
        req_field(&out, "ops")?,
        req_field(&out, "resources")?,
        dip_slot,
        real_dips,
    )?;
    let dip_count = new_ops
        .as_array()
        .unwrap()
        .iter()
        .filter(|op| op.obj_get("op").and_then(JsonVal::as_str) == Some("dip"))
        .count() as i64;
    out.obj_set("ops", new_ops);
    if let Some(stats @ JsonVal::Object(_)) = out.obj_get("stats").cloned() {
        let mut updated = stats;
        updated.obj_set("dips", JsonVal::Int(dip_count));
        out.obj_set("stats", updated);
    }
    let mut meta = vec![
        ("of".into(), JsonVal::Str(of_digest)),
        (
            "height_m".into(),
            match height_m {
                None => JsonVal::Null,
                Some(h) => JsonVal::Float(h),
            },
        ),
    ];
    if let Some(slot) = dip_slot {
        meta.push(("dip_slot".into(), JsonVal::Str(slot.to_owned())));
    }
    if real_dips {
        meta.push(("real_dips".into(), JsonVal::Bool(true)));
    }
    out.obj_set("rehearsal", JsonVal::Object(meta));
    validate_for_execution(&out)?;
    Ok(out)
}

/// Validate a parsed `tatbot-program` v2 document against all execution rules in
/// `tatbot_contracts.ros_program.validate_for_execution` and `dip.py`.
pub fn validate_for_execution(program: &JsonVal) -> Result<(), String> {
    if program.as_object().is_none()
        || program.obj_get("format").and_then(JsonVal::as_str) != Some(FORMAT)
    {
        return Err("expected a tatbot-program".into());
    }
    let version = program.obj_get("version");
    if version.and_then(JsonVal::as_int) != Some(VERSION) {
        return Err(format!(
            "unsupported tatbot-program version {}; this stack executes version {VERSION}: prepare it again",
            py_repr_opt(version)
        ));
    }
    validate_program(program)
}

fn malformed(detail: impl std::fmt::Display) -> String {
    format!("malformed program ({detail})")
}

fn req_obj<'a>(val: &'a JsonVal, ctx: &str) -> Result<&'a [(String, JsonVal)], String> {
    val.as_object()
        .ok_or_else(|| malformed(format!("TypeError: {ctx} is not an object")))
}

fn req_field<'a>(val: &'a JsonVal, key: &str) -> Result<&'a JsonVal, String> {
    let pairs = req_obj(val, key)?;
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .ok_or_else(|| malformed(format!("KeyError: '{key}'")))
}

fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(quote);
            }
            c if (c as u32) < 0x20 || c == '\x7f' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn py_repr_opt(val: Option<&JsonVal>) -> String {
    match val {
        None | Some(JsonVal::Null) => "None".into(),
        Some(JsonVal::Bool(true)) => "True".into(),
        Some(JsonVal::Bool(false)) => "False".into(),
        Some(JsonVal::Int(n)) => n.to_string(),
        Some(JsonVal::Float(f)) => py_repr_float(*f),
        Some(JsonVal::Str(s)) => py_repr_str(s),
        Some(JsonVal::Array(items)) => {
            let parts: Vec<String> = items.iter().map(|v| py_repr_opt(Some(v))).collect();
            format!("[{}]", parts.join(", "))
        }
        Some(JsonVal::Object(pairs)) => {
            let parts: Vec<String> = pairs
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr_opt(Some(v))))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn py_str(val: &JsonVal) -> String {
    match val {
        JsonVal::Str(s) => s.clone(),
        other => py_repr_opt(Some(other)),
    }
}

fn format_g(value: f64) -> String {
    crate::ros_plans::general(value)
}

fn number(value: &JsonVal, name: &str) -> Result<f64, String> {
    match value.as_num() {
        Some(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("{name} must be a finite positive number")),
    }
}

fn finite(value: &JsonVal, name: &str) -> Result<f64, String> {
    match value.as_num() {
        Some(v) if v.is_finite() => Ok(v),
        _ => Err(format!("{name} must be a finite number")),
    }
}

fn check_id<'a>(value: &'a JsonVal, name: &str) -> Result<&'a str, String> {
    let Some(s) = value.as_str() else {
        return Err(format!("{name} must be an identifier"));
    };
    let bytes = s.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 100
        || !bytes[0].is_ascii_alphanumeric()
        || !bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!("{name} must be an identifier"));
    }
    Ok(s)
}

fn is_canonical_nonneg_int_str(s: &str) -> bool {
    if s == "0" {
        return true;
    }
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && matches!(bytes[0], b'1'..=b'9')
        && bytes.iter().all(u8::is_ascii_digit)
}

fn activation_method(resource: &JsonVal) -> Result<Option<&str>, String> {
    let Some(act) = resource.obj_get("activation") else {
        return Ok(None);
    };
    if !act.is_truthy() {
        return Ok(None);
    }
    let _ = req_obj(act, "activation")?;
    Ok(act.obj_get("method").and_then(JsonVal::as_str))
}

fn check_matrix_4x4(matrix: &JsonVal, name: &str) -> Result<(), String> {
    let Some(rows) = matrix.as_array() else {
        return Err(format!("{name} must be a 4x4 matrix of finite numbers"));
    };
    if rows.len() != 4 || rows.iter().any(|r| r.as_array().is_none_or(|a| a.len() != 4)) {
        return Err(format!("{name} must be a 4x4 matrix of finite numbers"));
    }
    for row in rows {
        for val in row.as_array().unwrap() {
            finite(val, name)?;
        }
    }
    Ok(())
}

fn check_corners_4x3(corners: &JsonVal, name: &str) -> Result<(), String> {
    let Some(rows) = corners.as_array() else {
        return Err(format!("{name} must be 4x3 finite corner coordinates"));
    };
    if rows.len() != 4 || rows.iter().any(|r| r.as_array().is_none_or(|a| a.len() != 3)) {
        return Err(format!("{name} must be 4x3 finite corner coordinates"));
    }
    for row in rows {
        for val in row.as_array().unwrap() {
            finite(val, name)?;
        }
    }
    Ok(())
}

fn check_marker_corners_map(mapping: &JsonVal, name: &str, non_empty: bool) -> Result<(), String> {
    let Some(pairs) = mapping.as_object() else {
        let kind = if non_empty { "non-empty dict" } else { "dict" };
        return Err(format!("{name} must be a {kind} of marker corners"));
    };
    if non_empty && pairs.is_empty() {
        return Err(format!("{name} must be a non-empty dict of marker corners"));
    }
    for (key, corners) in pairs {
        let repr = py_repr_str(key);
        if !is_canonical_nonneg_int_str(key) {
            return Err(format!(
                "{name} marker id {repr} must be a canonical non-negative integer"
            ));
        }
        check_corners_4x3(corners, &format!("{name}[{repr}]"))?;
    }
    Ok(())
}

fn check_constellation_reference(reference: &JsonVal) -> Result<(), String> {
    let Some(pairs) = reference.as_object() else {
        return Err("page.constellation.reference must be a dict with corners_base and optional overhead_bias".into());
    };
    let has_base = pairs.iter().any(|(k, _)| k == "corners_base");
    let valid_keys = pairs
        .iter()
        .all(|(k, _)| matches!(k.as_str(), "corners_base" | "overhead_bias"));
    if !has_base || !valid_keys {
        return Err("page.constellation.reference must be a dict with corners_base and optional overhead_bias".into());
    }
    check_marker_corners_map(
        reference.obj_get("corners_base").unwrap(),
        "page.constellation.reference.corners_base",
        true,
    )?;
    if let Some(bias) = reference.obj_get("overhead_bias") {
        check_marker_corners_map(bias, "page.constellation.reference.overhead_bias", false)?;
    }
    Ok(())
}

fn check_limb_spot(cfg: &JsonVal) -> Result<(), String> {
    let Some(spot) = cfg.obj_get("spot").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let Some(pairs) = spot.as_object() else {
        return Err("page.constellation.spot must be {'toward': sticker ids, 'along_m': metres, 'across_m': metres}".into());
    };
    if pairs.len() != 3
        || !spot.obj_contains("toward")
        || !spot.obj_contains("along_m")
        || !spot.obj_contains("across_m")
    {
        return Err("page.constellation.spot must be {'toward': sticker ids, 'along_m': metres, 'across_m': metres}".into());
    }
    let toward = spot.obj_get("toward").unwrap();
    let Some(ids) = toward.as_array() else {
        return Err("page.constellation.spot.toward must be the sticker ids of one end of the limb".into());
    };
    if ids.is_empty() || ids.iter().any(|m| m.as_int().is_none_or(|n| n < 0)) {
        return Err("page.constellation.spot.toward must be the sticker ids of one end of the limb".into());
    }
    for (key, most) in [("along_m", SPOT_M.0), ("across_m", SPOT_M.1)] {
        let val = spot.obj_get(key).unwrap();
        if val
            .as_num()
            .is_none_or(|v| !v.is_finite() || v.abs() > most)
        {
            return Err(format!(
                "page.constellation.spot.{key} must be within {} mm of the middle",
                format_g(most * 1e3)
            ));
        }
    }
    if cfg.obj_contains("frame") || cfg.obj_contains("reference") {
        return Err("page.constellation.spot is on the limb as measured: it goes with no frame or reference".into());
    }
    Ok(())
}

fn check_constellation_page(cfg: &JsonVal) -> Result<(), String> {
    let Some(pairs) = cfg.as_object() else {
        return Err("page.constellation must be a dict with optional frame, reference, profile, pad and spot".into());
    };
    if !pairs
        .iter()
        .all(|(k, _)| matches!(k.as_str(), "frame" | "reference" | "profile" | "pad" | "spot"))
    {
        return Err("page.constellation must be a dict with optional frame, reference, profile, pad and spot".into());
    }
    if cfg.obj_get("spot").is_some_and(|v| !v.is_null()) {
        check_limb_spot(cfg)?;
    }
    if let Some(profile) = cfg.obj_get("profile")
        && profile
            .as_str()
            .is_none_or(|s| !COMPLIANCE_PROFILES.contains(&s))
    {
        return Err(format!(
            "page.constellation.profile must be one of {}",
            COMPLIANCE_PROFILES.join(", ")
        ));
    }
    if let Some(frame) = cfg.obj_get("frame") {
        check_matrix_4x4(frame, "page.constellation.frame")?;
    }
    if let Some(reference) = cfg.obj_get("reference") {
        check_constellation_reference(reference)?;
    }
    Ok(())
}

fn check_page(page: &JsonVal) -> Result<[f64; 2], String> {
    let _ = req_obj(page, "page")?;
    if let Some(angle) = page.obj_get("heading_deg")
        && angle.as_num().is_none_or(|v| !v.is_finite())
    {
        return Err("page.heading_deg must be a finite angle in degrees".into());
    }
    if let Some(turn) = page.obj_get("heading_tolerance_deg")
        && (!page.obj_contains("heading_deg")
            || turn.as_num().is_none_or(|v| !(0.0..=90.0).contains(&v)))
    {
        return Err("page.heading_tolerance_deg must be 0 to 90 degrees about a page.heading_deg".into());
    }
    let clear = req_field(page, "clear_m")?;
    let size = req_field(page, "size_m")?;
    let kind = req_field(page, "kind")?;
    let (Some(clear_arr), Some(size_arr)) = (clear.as_array(), size.as_array()) else {
        return Err("the page must be a constellation with its clear area inside it: prepare it again".into());
    };
    if kind.as_str().is_none_or(|k| !PAGE_KINDS.contains(&k))
        || clear_arr.len() != 2
        || size_arr.len() != 2
    {
        return Err("the page must be a constellation with its clear area inside it: prepare it again".into());
    }
    let c0 = number(&clear_arr[0], "page extent")?;
    let c1 = number(&clear_arr[1], "page extent")?;
    let s0 = number(&size_arr[0], "page extent")?;
    let s1 = number(&size_arr[1], "page extent")?;
    if c0 > s0 || c1 > s1 {
        return Err("the page must be a constellation with its clear area inside it: prepare it again".into());
    }
    if let Some(cfg) = page.obj_get("constellation").filter(|v| !v.is_null()) {
        check_constellation_page(cfg)?;
    }
    Ok([c0, c1])
}

fn check_placement(program: &JsonVal) -> Result<(), String> {
    let Some(placement) = program.obj_get("placement").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    if placement.as_object().is_none() {
        return Err("placement must be a dict".into());
    }
    if let Some(site) = placement.obj_get("site").filter(|v| !v.is_null())
        && site.as_str().is_none_or(|s| s.trim().is_empty())
    {
        return Err("placement.site must be a non-empty string".into());
    }
    Ok(())
}

/// Validate a resource's dip block, matching `tatbot_contracts.dip.validate_dip`.
pub fn validate_dip(settings: &JsonVal) -> Result<(), String> {
    let pairs = settings.as_object();
    let mut missing: Vec<&str> = DIP_POSITIVE
        .iter()
        .chain(DIP_NONNEGATIVE.iter())
        .copied()
        .filter(|&k| pairs.is_none_or(|p| !p.iter().any(|(pk, _)| pk == k)))
        .collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        return Err(format!("dip settings need {}", missing.join(", ")));
    }
    let drain: Vec<&str> = DRAIN
        .iter()
        .copied()
        .filter(|&k| settings.obj_contains(k))
        .collect();
    for &key in DIP_POSITIVE
        .iter()
        .chain(DIP_NONNEGATIVE.iter())
        .chain(drain.iter())
    {
        let positive = DIP_POSITIVE.contains(&key);
        let value = settings.obj_get(key).unwrap();
        let bad = value
            .as_num()
            .is_none_or(|v| !v.is_finite() || v < 0.0 || (positive && v == 0.0));
        if bad {
            let kind = if positive { "positive" } else { "nonnegative" };
            return Err(format!("dip {key} must be a finite {kind} number"));
        }
    }
    if drain.is_empty() {
        return Ok(());
    }
    let drain_s = settings.obj_get("drain_s").and_then(JsonVal::as_num);
    if drain.len() != DRAIN.len() || drain_s == Some(0.0) {
        return Err("a dip that drains has a positive drain_s and its drain_above_rim_m; one that does not has neither".into());
    }
    let above_rim = settings
        .obj_get("drain_above_rim_m")
        .and_then(JsonVal::as_num)
        .unwrap();
    let hover = settings
        .obj_get("hover_m")
        .and_then(JsonVal::as_num)
        .unwrap();
    if above_rim > hover {
        return Err("dip drain_above_rim_m is at most hover_m: the drain holds between the rim and the hover".into());
    }
    Ok(())
}

/// Validate a rinse activation block, matching `tatbot_contracts.dip.validate_rinse`.
pub fn validate_rinse(activation: &JsonVal) -> Result<(), String> {
    let Some(pairs) = activation.as_object() else {
        return Err(format!(
            "a rinse activation has exactly {}, and may have {}",
            RINSE.join(", "),
            RINSE_OPTIONAL.join(", ")
        ));
    };
    let has_required = RINSE.iter().all(|&k| activation.obj_contains(k));
    let only_allowed = pairs
        .iter()
        .all(|(k, _)| RINSE.contains(&k.as_str()) || RINSE_OPTIONAL.contains(&k.as_str()));
    let is_rinse = activation.obj_get("method").and_then(JsonVal::as_str) == Some("rinse");
    if !has_required || !only_allowed || !is_rinse {
        return Err(format!(
            "a rinse activation has exactly {}, and may have {}",
            RINSE.join(", "),
            RINSE_OPTIONAL.join(", ")
        ));
    }
    for key in ["slot", "ink_id"] {
        if activation
            .obj_get(key)
            .and_then(JsonVal::as_str)
            .is_none_or(str::is_empty)
        {
            return Err(format!("a rinse names its {key}"));
        }
    }
    for key in ["dwell_s", "above_ink_m"] {
        let positive = key == "dwell_s";
        let value = activation.obj_get(key).unwrap();
        let bad = value
            .as_num()
            .is_none_or(|v| !v.is_finite() || v < 0.0 || (positive && v == 0.0));
        if bad {
            let kind = if positive { "positive" } else { "nonnegative" };
            return Err(format!(
                "rinse {key} must be a finite {kind} number (the datasheet dip: rinse_{key})"
            ));
        }
    }
    if let Some(first) = activation
        .obj_get("first_dip_dwell_s")
        .filter(|v| !v.is_null())
        && first.as_num().is_none_or(|v| !v.is_finite() || v <= 0.0)
    {
        return Err("rinse first_dip_dwell_s must be a finite positive number (the datasheet dip: rinse_first_dip_dwell_x times its dwell_s)".into());
    }
    let drain: Vec<&str> = DRAIN
        .iter()
        .copied()
        .filter(|&k| activation.obj_contains(k))
        .collect();
    if drain.is_empty() {
        return Ok(());
    }
    let drain_s = activation.obj_get("drain_s").and_then(JsonVal::as_num);
    let drain_above = activation
        .obj_get("drain_above_rim_m")
        .and_then(JsonVal::as_num);
    if drain.len() != DRAIN.len()
        || drain_s.is_none_or(|v| !v.is_finite() || v <= 0.0)
        || drain_above.is_none_or(|v| !v.is_finite() || v < 0.0)
    {
        return Err("a rinse that states its drain has a positive drain_s and a nonnegative drain_above_rim_m".into());
    }
    Ok(())
}

fn check_resource_ink(resource: &JsonVal, rid: &str, tool: &JsonVal) -> Result<(), String> {
    let tool_ink = req_field(tool, "ink")?;
    let slot = req_field(resource, "slot")?;
    let dip = req_field(resource, "dip")?;
    if tool_ink.as_str() == Some("dip") && (!slot.is_null() || !dip.is_null()) {
        check_id(slot, &format!("{rid}: palette slot"))?;
        validate_dip(dip)?;
    } else if !slot.is_null() || !dip.is_null() {
        return Err(format!(
            "{rid}: only a dipping tool takes a palette slot and profile"
        ));
    }
    if activation_method(resource)? == Some("rinse") {
        if dip.is_null() {
            return Err(format!("{rid}: only a resource that dips can rinse into it"));
        }
        validate_rinse(resource.obj_get("activation").unwrap())?;
    }
    Ok(())
}

fn check_resource(resource: &JsonVal, rid: &str) -> Result<(), String> {
    let tool = req_field(resource, "tool")?;
    let _ = req_obj(tool, "tool")?;
    check_id(req_field(tool, "id")?, "tool id")?;
    if let Some(lw) = tool.obj_get("line_width_m").filter(|v| !v.is_null()) {
        number(lw, &format!("{rid}: tool line_width_m"))?;
    }
    let pen_mode = req_field(resource, "pen_mode")?;
    let Some(mode) = pen_mode
        .as_str()
        .filter(|m| matches!(*m, "press" | "ride" | "hover"))
    else {
        return Err(format!("{rid}: pen_mode must be press, ride or hover"));
    };
    if mode == "ride" {
        let keys: &[&str] = if tool.obj_get("contact_reference").and_then(JsonVal::as_str)
            == Some("tube_end")
        {
            &["stroke_mm"]
        } else {
            &["stroke_mm", "tip_out_at_top_mm"]
        };
        for &key in keys {
            number(
                req_field(tool, key)?,
                &format!("{rid}: a riding tool's {key}"),
            )?;
        }
    }
    if let Some(rf) = resource.obj_get("ride_fraction") {
        let v = number(rf, "ride_fraction")?;
        if !(v > 0.0 && v < 2.0) {
            return Err(format!("{rid}: ride_fraction must be in (0, 2)"));
        }
    }
    let needleless = resource.obj_get("needleless").is_some_and(JsonVal::is_truthy)
        || tool.obj_get("needleless").is_some_and(JsonVal::is_truthy);
    let hover_span = if needleless {
        NEEDLELESS_HOVER_M
    } else {
        HOVER_M
    };
    if let Some(height) = resource.obj_get("hover_height_m") {
        if mode != "hover" {
            return Err(format!(
                "{rid}: hover_height_m is a hover resource's, {}-{} mm",
                format_g(hover_span.0 * 1e3),
                format_g(hover_span.1 * 1e3)
            ));
        }
        let h = number(height, "hover_height_m")?;
        if !(hover_span.0 <= h && h <= hover_span.1) {
            return Err(format!(
                "{rid}: hover_height_m is a hover resource's, {}-{} mm",
                format_g(hover_span.0 * 1e3),
                format_g(hover_span.1 * 1e3)
            ));
        }
    }
    check_resource_ink(resource, rid, tool)
}

fn check_resources(items: &JsonVal) -> Result<HashMap<&str, &JsonVal>, String> {
    let list = match items {
        JsonVal::Array(list) => list.as_slice(),
        // Python's `for resource in items:` yields nothing for empty "" or {}.
        JsonVal::Str(s) if s.is_empty() => &[],
        JsonVal::Object(pairs) if pairs.is_empty() => &[],
        _ => return Err(malformed("TypeError: resources must be a list")),
    };
    let mut resources = HashMap::with_capacity(list.len());
    for resource in list {
        let _ = req_obj(resource, "resource")?;
        let rid = check_id(req_field(resource, "id")?, "resource id")?;
        if resources.contains_key(rid) {
            return Err(format!("resource {rid} is declared twice"));
        }
        check_resource(resource, rid)?;
        resources.insert(rid, resource);
    }
    Ok(resources)
}

fn check_rinse_first(
    program: &JsonVal,
    resources: &HashMap<&str, &JsonVal>,
) -> Result<(), String> {
    let Some(rf) = program.obj_get("rinse_first") else {
        return Ok(());
    };
    if rf.as_bool() != Some(true) {
        return Err("rinse_first is true or absent".into());
    }
    let ops_val = req_field(program, "ops")?;
    let first = match ops_val {
        JsonVal::Array(ops) => ops.iter().find(|op| {
            op.as_object().is_some()
                && op.obj_get("op").and_then(JsonVal::as_str) == Some("tool_change")
        }),
        // Python iterates strings and dicts yielding str elements, none of which are dicts.
        JsonVal::Str(_) | JsonVal::Object(_) => None,
        _ => return Err(malformed("TypeError: ops must be iterable")),
    };
    let resource = match first.and_then(|op| op.obj_get("resource_id")) {
        Some(v) if v.is_unhashable() => return Err(malformed("TypeError: unhashable resource_id")),
        Some(v) => v.as_str().and_then(|id| resources.get(id).copied()),
        None => None,
    };
    if resource.is_none() || activation_method(resource.unwrap())? != Some("rinse") {
        return Err("rinse_first needs the run's first resource to be activated by a rinse".into());
    }
    Ok(())
}

fn check_wipe(
    op: &JsonVal,
    op_id: &str,
    resource: &JsonVal,
    previous: Option<&JsonVal>,
) -> Result<(), String> {
    let Some(wipe) = op.obj_get("wipe") else {
        return Ok(());
    };
    let lands = if let Some(prev) = previous
        && activation_method(resource)? == Some("manual")
    {
        let prev_tool = req_field(req_field(prev, "tool")?, "id")?;
        let prev_ink = req_field(prev, "ink_id")?;
        let cur_tool = req_field(req_field(resource, "tool")?, "id")?;
        let cur_ink = req_field(resource, "ink_id")?;
        !prev_tool.py_eq(cur_tool) || !prev_ink.py_eq(cur_ink)
    } else {
        false
    };
    if wipe.as_bool() != Some(true) || !lands {
        return Err(format!(
            "tool change {op_id}: a wipe is `wipe: true` on a manual exchange to another tool or ink, where the arm lands"
        ));
    }
    Ok(())
}

fn line_width(resource: &JsonVal) -> f64 {
    resource
        .obj_get("tool")
        .and_then(|t| t.obj_get("line_width_m"))
        .and_then(|v| if v.is_truthy() { v.as_num() } else { None })
        .unwrap_or(0.0)
}

fn points_leave_clear(points: &[JsonVal], radius: f64, clear: [f64; 2]) -> bool {
    for p in points {
        let coords = p.as_array().unwrap();
        let x = coords[0].as_num().unwrap();
        let y = coords[1].as_num().unwrap();
        if x.abs() + radius > clear[0] / 2.0 + 1e-9 || y.abs() + radius > clear[1] / 2.0 + 1e-9 {
            return true;
        }
    }
    false
}

fn check_stipple(
    op: &JsonVal,
    op_id: &str,
    resource: &JsonVal,
    clear: [f64; 2],
) -> Result<(), String> {
    let Some(points) = op.obj_get("points_m").and_then(JsonVal::as_array) else {
        return Err(format!("stipple {op_id} needs at least one finite 2D point"));
    };
    let bad_pts = points.is_empty()
        || points.iter().any(|p| {
            p.as_array().is_none_or(|coords| {
                coords.len() != 2
                    || coords
                        .iter()
                        .any(|v| v.as_num().is_none_or(|n| !n.is_finite()))
            })
        });
    if bad_pts {
        return Err(format!("stipple {op_id} needs at least one finite 2D point"));
    }
    let dwell = match op.obj_get("dwell_s") {
        Some(v) => v.as_num(),
        None => Some(0.06),
    };
    if dwell.is_none_or(|v| !(0.01..=1.0).contains(&v)) {
        return Err(format!("stipple {op_id}: dwell_s must be in [0.01, 1.0]"));
    }
    let hop = match op.obj_get("hop_m") {
        Some(v) => v.as_num(),
        None => Some(0.003),
    };
    if hop.is_none_or(|v| !(0.001..=0.015).contains(&v)) {
        return Err(format!("stipple {op_id}: hop_m must be in [0.001, 0.015]"));
    }
    let width = match op.obj_get("generation_width_m") {
        Some(v) => number(v, &format!("stipple {op_id}: generation_width_m"))?,
        None => 0.0,
    };
    let radius = line_width(resource).max(width) / 2.0;
    if points_leave_clear(points, radius, clear) {
        return Err(format!(
            "stipple {op_id}: a dot leaves the page's clear area"
        ));
    }
    Ok(())
}

fn check_angle_pair(raw: &JsonVal, name: &str, limit_deg: f64) -> Result<(f64, f64), String> {
    let Some(arr) = raw.as_array() else {
        return Err(format!(
            "{name} must be a 2-element finite angle list [lo_deg, hi_deg]"
        ));
    };
    if arr.len() != 2 {
        return Err(format!(
            "{name} must be a 2-element finite angle list [lo_deg, hi_deg]"
        ));
    }
    let (Some(lo), Some(hi)) = (arr[0].as_num(), arr[1].as_num()) else {
        return Err(format!(
            "{name} must be a 2-element finite angle list [lo_deg, hi_deg]"
        ));
    };
    if !lo.is_finite() || !hi.is_finite() {
        return Err(format!(
            "{name} must be a 2-element finite angle list [lo_deg, hi_deg]"
        ));
    }
    if !(-limit_deg <= lo && lo <= hi && hi <= limit_deg) {
        let lim = format_g(limit_deg);
        return Err(format!("{name} must satisfy -{lim} <= lo <= hi <= {lim}"));
    }
    Ok((lo, hi))
}

fn tilt_spans(op: &JsonVal) -> Result<(f64, f64), String> {
    let span_of = |key: &str, default: [f64; 2]| -> Result<f64, String> {
        let Some(val) = op.obj_get(key) else {
            return Ok(default[1] - default[0]);
        };
        let len = match val {
            JsonVal::Array(a) => a.len(),
            JsonVal::Str(s) => s.chars().count(),
            JsonVal::Object(pairs) => pairs.len(),
            _ => return Err(malformed(format!("TypeError: invalid {key}"))),
        };
        if len > 2 {
            return Err("too many values to unpack (expected 2)".into());
        }
        if len < 2 {
            return Err(format!("not enough values to unpack (expected 2, got {len})"));
        }
        let Some(arr) = val.as_array() else {
            return Err(malformed(format!("TypeError: non-numeric {key}")));
        };
        let lo = arr[0]
            .as_num()
            .ok_or_else(|| malformed(format!("TypeError: non-numeric {key}")))?;
        let hi = arr[1]
            .as_num()
            .ok_or_else(|| malformed(format!("TypeError: non-numeric {key}")))?;
        Ok(hi - lo)
    };
    Ok((
        span_of("rock_deg", [0.0, 0.0])?,
        span_of("fan_deg", [-20.0, 20.0])?,
    ))
}

fn check_probe_fan(
    op: &JsonVal,
    op_id: &str,
    resource: &JsonVal,
    clear: [f64; 2],
) -> Result<(), String> {
    let Some(points) = op.obj_get("points_m").and_then(JsonVal::as_array) else {
        return Err(format!(
            "probe_fan {op_id} needs at least one finite 2D station"
        ));
    };
    let bad_pts = points.is_empty()
        || points.iter().any(|p| {
            p.as_array().is_none_or(|coords| {
                coords.len() != 2
                    || coords
                        .iter()
                        .any(|v| v.as_num().is_none_or(|n| !n.is_finite()))
            })
        });
    if bad_pts {
        return Err(format!(
            "probe_fan {op_id} needs at least one finite 2D station"
        ));
    }
    let press = match op.obj_get("press_m") {
        Some(v) => v.as_num(),
        None => Some(0.002),
    };
    if press.is_none_or(|v| !(0.0..=0.005).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: press_m must be in [0.0, 0.005]"
        ));
    }
    let default_fan = JsonVal::Array(vec![JsonVal::Float(-20.0), JsonVal::Float(20.0)]);
    let default_rock = JsonVal::Array(vec![JsonVal::Float(0.0), JsonVal::Float(0.0)]);
    let (fan_lo, fan_hi) = check_angle_pair(
        op.obj_get("fan_deg").unwrap_or(&default_fan),
        &format!("probe_fan {op_id}: fan_deg"),
        45.0,
    )?;
    let (rock_lo, rock_hi) = check_angle_pair(
        op.obj_get("rock_deg").unwrap_or(&default_rock),
        &format!("probe_fan {op_id}: rock_deg"),
        30.0,
    )?;
    let speed = match op.obj_get("angular_speed_deg_s") {
        Some(v) => v.as_num(),
        None => Some(12.0),
    };
    if speed.is_none_or(|v| !(1.0..=45.0).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: angular_speed_deg_s must be in [1.0, 45.0]"
        ));
    }
    let pivot = match op.obj_get("pivot_radius_m") {
        Some(v) => v.as_num(),
        None => Some(0.045),
    };
    if pivot.is_none_or(|v| !(0.0..=0.15).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: pivot_radius_m must be in [0.0, 0.15]"
        ));
    }
    let motion = match op.obj_get("motion") {
        Some(v) => v.as_str(),
        None => Some("sweep"),
    };
    if motion.is_none_or(|m| !PROBE_FAN_MOTIONS.contains(&m)) {
        return Err(format!(
            "probe_fan {op_id}: motion must be one of {}",
            PROBE_FAN_MOTIONS.join(", ")
        ));
    }
    let lens = match op.obj_get("lens_radius_m") {
        Some(v) => v.as_num(),
        None => Some(0.045),
    };
    if lens.is_none_or(|v| !(0.01..=0.15).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: lens_radius_m must be in [0.01, 0.15]"
        ));
    }
    // _cross_plane
    let cross_plane = match op.obj_get("cross_plane") {
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("probe_fan {op_id}: cross_plane must be boolean"))?,
        None => false,
    };
    if cross_plane
        && (op.obj_get("aim_from").is_some_and(JsonVal::is_truthy)
            || !(fan_lo <= 0.0 && 0.0 <= fan_hi)
            || !(rock_lo <= 0.0 && 0.0 <= rock_hi))
    {
        return Err(format!(
            "probe_fan {op_id}: cross_plane requires a level station"
        ));
    }
    // _find_band
    if let Some(band) = op.obj_get("find_band_mm").filter(|v| !v.is_null()) {
        let valid_band = band.as_str() == Some("auto")
            || band.as_array().is_some_and(|arr| {
                arr.len() == 2
                    && arr[0]
                        .as_num()
                        .zip(arr[1].as_num())
                        .is_some_and(|(a, b)| 0.0 <= a && a < b && b <= 300.0)
            });
        if !valid_band {
            return Err(format!(
                "probe_fan {op_id}: find_band_mm must be 'auto' or two depths, 0 <= from < to <= 300"
            ));
        }
        if (rock_hi - rock_lo).max(fan_hi - fan_lo) < 5.0 {
            return Err(format!(
                "probe_fan {op_id}: find_band_mm needs a rock_deg or fan_deg of 5 deg or more to look through"
            ));
        }
    }
    let dwell = match op.obj_get("dwell_s") {
        Some(v) => v.as_num(),
        None => Some(0.3),
    };
    if dwell.is_none_or(|v| !(0.0..=5.0).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: dwell_s must be in [0.0, 5.0]"
        ));
    }
    let hop = match op.obj_get("hop_m") {
        Some(v) => v.as_num(),
        None => Some(0.015),
    };
    if hop.is_none_or(|v| !(0.003..=0.040).contains(&v)) {
        return Err(format!(
            "probe_fan {op_id}: hop_m must be in [0.003, 0.040]"
        ));
    }
    let width = match op.obj_get("generation_width_m") {
        Some(v) => number(v, &format!("probe_fan {op_id}: generation_width_m"))?,
        None => 0.0,
    };
    let radius = line_width(resource).max(width) / 2.0;
    if points_leave_clear(points, radius, clear) {
        return Err(format!(
            "probe_fan {op_id}: a station leaves the page's clear area"
        ));
    }
    Ok(())
}

fn check_stroke(
    op: &JsonVal,
    op_id: &str,
    resource: &JsonVal,
    rid: &str,
    clear: [f64; 2],
) -> Result<(), String> {
    let points_val = req_field(op, "points_m")?;
    let points = match points_val {
        JsonVal::Array(list) => list,
        // Python str/dict support len() and iteration, failing the polyline check
        // rather than raising TypeError.
        JsonVal::Str(_) | JsonVal::Object(_) => {
            return Err(format!("stroke {op_id} needs a finite 2D polyline"));
        }
        _ => return Err(malformed("TypeError: points_m must be a list")),
    };
    if points.len() < 2 {
        return Err(format!("stroke {op_id} needs a finite 2D polyline"));
    }
    for p in points {
        let coords = match p {
            JsonVal::Array(coords) => coords,
            JsonVal::Str(_) | JsonVal::Object(_) => {
                return Err(format!("stroke {op_id} needs a finite 2D polyline"));
            }
            _ => return Err(malformed("TypeError: stroke point must be a 2D list")),
        };
        if coords.len() != 2
            || coords
                .iter()
                .any(|v| v.as_num().is_none_or(|n| !n.is_finite()))
        {
            return Err(format!("stroke {op_id} needs a finite 2D polyline"));
        }
    }
    if let Some(shares) = op.obj_get("deposition") {
        let valid = shares.as_array().is_some_and(|arr| {
            arr.len() == points.len()
                && arr
                    .iter()
                    .all(|v| v.as_num().is_some_and(|n| (0.0..=1.0).contains(&n)))
        });
        if !valid {
            return Err(format!(
                "stroke {op_id} needs one deposition in [0, 1] per point"
            ));
        }
        let lift = resource
            .obj_get("tool")
            .and_then(|t| t.obj_get("fade_lift_mm"))
            .unwrap_or(&JsonVal::Null);
        number(
            lift,
            &format!("{rid}: the fade_lift_mm of a tool drawing deposition"),
        )?;
    }
    let width = number(
        req_field(op, "generation_width_m")?,
        &format!("stroke {op_id}: generation_width_m"),
    )?;
    let radius = line_width(resource).max(width) / 2.0;
    if points_leave_clear(points, radius, clear) {
        return Err(format!(
            "stroke {op_id}: its line leaves the page's clear area"
        ));
    }
    Ok(())
}

fn check_aim_from<'a>(
    op: &'a JsonVal,
    op_id: &'a str,
    finders: &mut HashMap<&'a str, bool>,
) -> Result<(), String> {
    if let Some(source) = op.obj_get("aim_from").filter(|v| !v.is_null()) {
        if source.is_unhashable() {
            return Err(malformed("TypeError: unhashable aim_from"));
        }
        let Some(src_id) = source.as_str().filter(|id| finders.contains_key(id)) else {
            return Err(format!(
                "probe_fan {op_id}: aim_from must name an earlier probe_fan with find_band_mm"
            ));
        };
        if finders.get(src_id) == Some(&true) {
            let (rock_span, fan_span) = tilt_spans(op)?;
            if op.obj_get("motion").and_then(JsonVal::as_str) != Some("roll")
                || rock_span != 0.0
                || fan_span != 0.0
            {
                return Err(format!(
                    "probe_fan {op_id}: aim_from {src_id}, which looks sideways, needs motion roll and one angle each in rock_deg and fan_deg"
                ));
            }
        }
    }
    if op.obj_get("find_band_mm").is_some_and(|v| !v.is_null()) {
        let (_, fan_span) = tilt_spans(op)?;
        finders.insert(op_id, fan_span > 0.0);
    }
    Ok(())
}

fn check_ops(
    ops_val: &JsonVal,
    resources: &HashMap<&str, &JsonVal>,
    clear: [f64; 2],
) -> Result<(), String> {
    // Python checks `if not ops:` before indexing ops[0].
    if !ops_val.is_truthy() {
        return Err("a program starts with its initial tool change".into());
    }
    let Some(ops) = ops_val.as_array() else {
        return Err(malformed("TypeError: ops must be a list"));
    };
    let first = &ops[0];
    let _ = req_obj(first, "ops[0]")?;
    if req_field(first, "op")?.as_str() != Some("tool_change")
        || !first.obj_get("initial").is_some_and(JsonVal::is_truthy)
    {
        return Err("a program starts with its initial tool change".into());
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(ops.len());
    let mut finders: HashMap<&str, bool> = HashMap::new();
    let mut fitted: Option<&str> = None;
    for op in ops {
        let _ = req_obj(op, "op")?;
        let op_id = check_id(req_field(op, "id")?, "op id")?;
        if !seen.insert(op_id) {
            return Err(format!("op {op_id} appears twice"));
        }
        let op_kind_val = req_field(op, "op")?;
        let Some(op_kind) = op_kind_val.as_str().filter(|k| OPS.contains(k)) else {
            return Err(format!(
                "op {op_id}: version 2 executes only {} operations",
                OPS.join(", ")
            ));
        };
        let rid_val = req_field(op, "resource_id")?;
        if rid_val.is_unhashable() {
            return Err(malformed("TypeError: unhashable resource_id"));
        }
        let Some(rid) = rid_val.as_str().filter(|id| resources.contains_key(id)) else {
            return Err(format!("op {op_id} names no resource of the program"));
        };
        let resource = resources[rid];
        if op_kind == "tool_change" {
            let prev = fitted.map(|f| resources[f]);
            check_wipe(op, op_id, resource, prev)?;
            fitted = Some(rid);
        } else if Some(rid) != fitted {
            return Err(format!(
                "op {op_id} uses {rid}, but its tool change fitted {}",
                fitted.unwrap_or("None")
            ));
        } else {
            match op_kind {
                "dip" => {
                    let op_slot = req_field(op, "slot")?;
                    let res_dip = req_field(resource, "dip")?;
                    let res_slot = req_field(resource, "slot")?;
                    if res_dip.is_null() || !op_slot.py_eq(res_slot) {
                        return Err(format!(
                            "dip {op_id}: {rid} dips at no cap or not at {}",
                            py_str(op_slot)
                        ));
                    }
                }
                "stipple" => check_stipple(op, op_id, resource, clear)?,
                "probe_fan" => check_probe_fan(op, op_id, resource, clear)?,
                "stroke" => check_stroke(op, op_id, resource, rid, clear)?,
                _ => unreachable!(),
            }
            check_aim_from(op, op_id, &mut finders)?;
        }
    }
    Ok(())
}

fn check_pad(program: &JsonVal, resources: &HashMap<&str, &JsonVal>) -> Result<(), String> {
    let pad = program
        .obj_get("page")
        .and_then(|p| p.obj_get("constellation"))
        .and_then(|c| c.obj_get("pad"))
        .filter(|v| !v.is_null());
    let Some(pad) = pad else {
        return Ok(());
    };
    let Some(pairs) = pad.as_object() else {
        return Err("page.constellation.pad must be {'on': 'skin', 'thickness_m': metres}".into());
    };
    if pairs.len() != 2 || !pad.obj_contains("on") || !pad.obj_contains("thickness_m") {
        return Err("page.constellation.pad must be {'on': 'skin', 'thickness_m': metres}".into());
    }
    let on = pad.obj_get("on").unwrap();
    if on.as_str() == Some("probe") {
        return Err("a pad fixed to the probe is not supported: its picture looks the same in the air as on the skin, and the arm does not know the probe is that much longer. Lay the pad on the skin".into());
    }
    if on.as_str() != Some("skin") {
        return Err("page.constellation.pad.on must be 'skin'".into());
    }
    let thickness = number(pad.obj_get("thickness_m").unwrap(), "pad thickness_m")?;
    if !(PAD_M.0 <= thickness && thickness <= PAD_M.1) {
        return Err(format!(
            "a pad is {} to {} mm thick, not {}",
            format_g(PAD_M.0 * 1e3),
            format_g(PAD_M.1 * 1e3),
            format_g(thickness * 1e3)
        ));
    }
    for resource in resources.values() {
        let tool_id = req_field(req_field(resource, "tool")?, "id")?
            .as_str()
            .unwrap();
        if !tool_id.starts_with("eagleview-") {
            return Err("a pad on the skin is for the ultrasound probe alone".into());
        }
    }
    let ops = req_field(program, "ops")?.as_array().unwrap();
    if ops
        .iter()
        .any(|op| !matches!(op.obj_get("op").and_then(JsonVal::as_str), Some("tool_change" | "probe_fan")))
    {
        return Err("a pad on the skin takes probe taps alone: a stroke would drag it".into());
    }
    Ok(())
}

fn edge(start: &JsonVal, end: &JsonVal) -> (f64, f64) {
    let a = start.as_array().unwrap();
    let b = end.as_array().unwrap();
    (
        b[0].as_num().unwrap() - a[0].as_num().unwrap(),
        b[1].as_num().unwrap() - a[1].as_num().unwrap(),
    )
}

fn perpendicular(first: (f64, f64), second: (f64, f64), first_len: f64, second_len: f64) -> bool {
    (first.0 * second.0 + first.1 * second.1).abs() <= 1e-9 * first_len * second_len
}

fn is_open_segments(strokes: &[&JsonVal]) -> Result<bool, String> {
    for op in strokes {
        let pts = op.obj_get("points_m").unwrap().as_array().unwrap();
        if pts.len() != 2 {
            return Ok(false);
        }
        if req_field(op, "closed")?.is_truthy() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn is_ladder(strokes: &[&JsonVal]) -> Result<bool, String> {
    if strokes.len() <= 2 || !is_open_segments(strokes)? {
        return Ok(false);
    }
    let edges: Vec<(f64, f64)> = strokes
        .iter()
        .map(|op| {
            let pts = op.obj_get("points_m").unwrap().as_array().unwrap();
            edge(&pts[0], &pts[1])
        })
        .collect();
    let length = edges[0].0.hypot(edges[0].1);
    Ok(length > 0.0
        && edges.iter().all(|e| {
            (e.0.hypot(e.1) - length).abs() <= 1e-9
                && (e.0 * edges[0].1 - e.1 * edges[0].0).abs() <= 1e-9 * length * length
        }))
}

fn is_square(strokes: &[&JsonVal]) -> bool {
    if strokes.len() != 1 {
        return false;
    }
    let pts = strokes[0].obj_get("points_m").unwrap().as_array().unwrap();
    if pts.len() != 5 || !pts[0].py_eq(&pts[4]) {
        return false;
    }
    let edges = [
        edge(&pts[0], &pts[1]),
        edge(&pts[1], &pts[2]),
        edge(&pts[2], &pts[3]),
        edge(&pts[3], &pts[4]),
    ];
    let lengths = [
        edges[0].0.hypot(edges[0].1),
        edges[1].0.hypot(edges[1].1),
        edges[2].0.hypot(edges[2].1),
        edges[3].0.hypot(edges[3].1),
    ];
    lengths[0] > 0.0
        && lengths.iter().all(|&l| (l - lengths[0]).abs() <= 1e-9)
        && (0..4).all(|i| perpendicular(edges[i], edges[(i + 1) % 4], lengths[i], lengths[(i + 1) % 4]))
}

fn is_cross(strokes: &[&JsonVal]) -> Result<bool, String> {
    if strokes.len() != 2 || !is_open_segments(strokes)? {
        return Ok(false);
    }
    let pts0 = strokes[0].obj_get("points_m").unwrap().as_array().unwrap();
    let pts1 = strokes[1].obj_get("points_m").unwrap().as_array().unwrap();
    let centre = |pts: &[JsonVal]| -> (f64, f64) {
        let a = pts[0].as_array().unwrap();
        let b = pts[1].as_array().unwrap();
        (
            (a[0].as_num().unwrap() + b[0].as_num().unwrap()) / 2.0,
            (a[1].as_num().unwrap() + b[1].as_num().unwrap()) / 2.0,
        )
    };
    let c0 = centre(pts0);
    let c1 = centre(pts1);
    let e0 = edge(&pts0[0], &pts0[1]);
    let e1 = edge(&pts1[0], &pts1[1]);
    let l0 = e0.0.hypot(e0.1);
    let l1 = e1.0.hypot(e1.1);
    Ok(l0 > 0.0
        && l1 > 0.0
        && (c0.0 - c1.0).abs() < 1e-9
        && (c0.1 - c1.1).abs() < 1e-9
        && perpendicular(e0, e1, l0, l1))
}

fn check_diagnostic(program: &JsonVal, resources: &HashMap<&str, &JsonVal>) -> Result<(), String> {
    let prep = req_field(program, "preparation")?;
    let adapter = req_field(prep, "adapter")?;
    if adapter.as_str() != Some(DIAGNOSTIC) {
        return Ok(());
    }
    let ops = req_field(program, "ops")?.as_array().unwrap();
    let first_rid = ops[0].obj_get("resource_id").unwrap().as_str().unwrap();
    let first = resources[first_rid];
    let exp_tool = req_field(req_field(first, "tool")?, "id")?;
    let exp_ink = req_field(first, "ink_id")?;
    for op in ops {
        let kind = op.obj_get("op").unwrap().as_str().unwrap();
        let res = resources[op.obj_get("resource_id").unwrap().as_str().unwrap()];
        let res_tool = req_field(req_field(res, "tool")?, "id")?;
        let res_ink = req_field(res, "ink_id")?;
        if !matches!(kind, "tool_change" | "stroke")
            || !res_tool.py_eq(exp_tool)
            || !res_ink.py_eq(exp_ink)
        {
            return Err("a native diagnostic is the fitted tool and ink, and strokes only".into());
        }
    }
    let strokes: Vec<&JsonVal> = ops
        .iter()
        .filter(|op| op.obj_get("op").and_then(JsonVal::as_str) == Some("stroke"))
        .collect();
    let is_line = strokes.len() == 1 && is_open_segments(&strokes)?;
    if is_line || is_ladder(&strokes)? || is_square(&strokes) || is_cross(&strokes)? {
        return Ok(());
    }
    Err("native diagnostic accepts only an analytic square, cross, line or ladder; acquire finished artwork with DBV3".into())
}

fn validate_program(program: &JsonVal) -> Result<(), String> {
    let arm = req_field(program, "arm")?;
    if arm.as_str().is_none_or(|a| !ARMS.contains(&a)) {
        return Err("the program names no drawing arm".into());
    }
    number(req_field(program, "draw_speed_m_s")?, "draw_speed_m_s")?;
    let page = req_field(program, "page")?;
    let clear = check_page(page)?;
    check_placement(program)?;
    let resources = check_resources(req_field(program, "resources")?)?;
    if let Some(start) = program.obj_get("start_trim_m")
        && start.as_num().is_none_or(|v| !v.is_finite())
    {
        return Err("start_trim_m must be a finite number".into());
    }
    check_rinse_first(program, &resources)?;
    if let Some(dh) = program.obj_get("depth_hold")
        && dh.as_bool() != Some(true)
    {
        return Err("depth_hold is true or absent".into());
    }
    if let Some(ends) = program.obj_get("draw_ends")
        && ends.as_str().is_none_or(|e| !ENDS.contains(&e))
    {
        return Err(format!("draw_ends must be one of {}", ENDS.join(", ")));
    }
    if let Some(wo) = program.obj_get("works_on")
        && wo.as_str().is_none_or(|w| !WORKS_ON.contains(&w))
    {
        return Err(format!("works_on must be one of {}", WORKS_ON.join(", ")));
    }
    if let Some(pace) = program.obj_get("draw_pace").filter(|v| !v.is_null())
        && pace.as_str().is_none_or(|p| !PACE_MODES.contains(&p))
    {
        return Err(format!(
            "draw_pace must be one of {}",
            PACE_MODES.join(", ")
        ));
    }
    let ops = req_field(program, "ops")?;
    check_ops(ops, &resources, clear)?;
    check_pad(program, &resources)?;
    check_diagnostic(program, &resources)?;
    Ok(())
}
