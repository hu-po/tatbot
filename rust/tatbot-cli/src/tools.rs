use std::fs;
use std::io::Write;
use std::path::Path;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::gates;
use crate::{Ctx, EXIT_OK, EXIT_USAGE, emit_error};

/// A datasheet or one of the owner's records. A repeated key is refused, and so are `.inf` and `.nan`: JSON has neither,
/// so they would read as "not stated" and take the default.
pub fn parse_yaml(text: &str) -> Result<Map<String, Value>, String> {
    fn finite(value: &serde_yaml::Value) -> bool {
        match value {
            serde_yaml::Value::Number(n) => n.is_finite(),
            serde_yaml::Value::Sequence(items) => items.iter().all(finite),
            serde_yaml::Value::Mapping(rows) => rows.values().all(finite),
            _ => true,
        }
    }
    let doc: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    if !finite(&doc) {
        return Err("a number is not finite".to_owned());
    }
    // From the text again, not from `doc`: a key such as 7 stays text.
    serde_yaml::from_str(text).map_err(|e| e.to_string())
}

pub struct ToolSummary {
    pub tool_id: String,
    pub kind: String,
    pub display_name: String,
    pub profile: Vec<[f64; 2]>,
    pub mount: Option<String>,
    pub mass_kg: Option<f64>,
    pub tip_z_m: f64,
    pub tcp_z_m: f64,
    pub contact: bool,
    pub measured_status: String,
    pub tip_tolerance_m: f64,
    pub seat_tolerance_deg: f64,
    pub seat_residual_m: f64,
    pub body: Option<Value>,
    pub face_kind: Option<Value>,
    pub sha256: String,
}

impl ToolSummary {
    pub fn verified(&self) -> bool {
        self.measured_status == "measured"
    }

    pub fn summary(&self) -> String {
        let radius = self.profile.iter().map(|p| p[1]).fold(0.0_f64, f64::max);
        let standoff = if self.contact {
            String::new()
        } else {
            format!(
                " ({:.0} mm standoff, non-contact)",
                (self.tcp_z_m - self.tip_z_m) * 1000.0
            )
        };
        let verified = if self.verified() { "" } else { "  [UNVERIFIED]" };
        format!(
            "{} ({}): {:.0} mm protrusion, {:.0} mm body{standoff}{verified}",
            self.tool_id,
            self.display_name,
            self.tcp_z_m * 1000.0,
            radius * 2000.0,
        )
    }
}

fn required<'a>(data: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    data.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("expected nonempty text for {key}"))
}

fn number(data: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    match data.get(key) {
        Some(Value::Null) | None => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("expected a number for {key}")),
    }
}

// Match the schema-2 limits in scripts/lib/tool_spec.py. Never discard one
// invalid row and present the remaining profile as a different physical tool.
fn validate_measurements(data: &Map<String, Value>) -> Result<(), String> {
    for key in [
        "grip_diameter_m",
        "grip_rest_m",
        "grip_force_n",
        "grip_rest_tolerance_m",
        "grip_slop_m",
    ] {
        if data.contains_key(key) {
            return Err(format!("{key} is a schema-1 field"));
        }
    }
    for key in [
        "mass_kg",
        "tip_tolerance_m",
        "seat_tolerance_deg",
        "stroke_mm",
        "fade_lift_mm",
    ] {
        if number(data, key)?.is_some_and(|n| n <= 0.0) {
            return Err(format!("{key} must be positive"));
        }
    }
    if number(data, "seat_tolerance_deg")?.is_some_and(|n| n >= 45.0)
        || number(data, "seat_residual_m")?.is_some_and(|n| !(0.0..0.02).contains(&n))
    {
        return Err("seat tolerance or residual outside the mount limits".to_owned());
    }
    if number(data, "stroke_mm")?.is_some_and(|n| n > 6.0)
        || number(data, "tip_out_at_top_mm")?.is_some_and(|n| n.abs() > 6.0)
        || number(data, "fade_lift_mm")?.is_some_and(|n| n > 4.0)
    {
        return Err("stroke, tip or fade lift outside tool limits".to_owned());
    }
    if let Some(line) = data.get("line").filter(|v| !v.is_null()) {
        let line = line.as_object().ok_or("line must be a mapping")?;
        if !line.is_empty() {
            for key in ["utc", "method", "substrate"] {
                required(line, key)?;
            }
            if !matches!(required(line, "status")?, "measured" | "assumed")
                || !number(line, "width_mm")?.is_some_and(|n| n > 0.05 && n <= 2.0)
            {
                return Err("invalid line status or width_mm".to_owned());
            }
        }
    }
    Ok(())
}

pub(crate) fn read_sheet(tool_id: &str, text: &str) -> Result<ToolSummary, String> {
    let mut data = parse_yaml(text)?;
    if data.get("schema_version").and_then(Value::as_i64) != Some(2) {
        return Err("expected schema_version 2".to_owned());
    }
    if required(&data, "tool_id")? != tool_id {
        return Err("tool_id does not match filename".to_owned());
    }
    required(&data, "prompt_phrase")?;
    validate_measurements(&data)?;
    let profile: Vec<[f64; 2]> = serde_json::from_value(data.remove("profile").unwrap_or_default())
        .map_err(|_| "expected a profile of [z, radius] pairs")?;
    if profile.len() < 2
        || profile.windows(2).any(|p| p[1][0] <= p[0][0])
        || profile.iter().any(|p| p[1] <= 0.0)
    {
        return Err(
            "profile needs increasing z and positive radii at two or more points".to_owned(),
        );
    }
    if let Some(colors) = data.get("segment_colors").filter(|v| !v.is_null()) {
        let colors = colors.as_array().ok_or("segment_colors must be an array")?;
        if !colors.is_empty() && colors.len() != profile.len() - 1 {
            return Err("segment_colors does not match the profile".to_owned());
        }
    }
    let tip_z_m = profile[profile.len() - 1][0];
    let tcp_z_m = number(&data, "tcp_z_m")?.unwrap_or(tip_z_m);
    let contact = match data.get("contact") {
        None => true,
        Some(v) => v.as_bool().ok_or("expected a boolean for contact")?,
    };
    if tcp_z_m <= 0.0 || tcp_z_m < tip_z_m || (contact && tcp_z_m != tip_z_m) {
        return Err("invalid working point for tool profile and contact mode".to_owned());
    }
    if number(&data, "contact_radius_m")?.is_some_and(|r| !contact || r <= 0.0 || r >= 0.01) {
        return Err("invalid contact_radius_m for this tool".to_owned());
    }
    let mount = match data.get("mount") {
        None => Some("tool_mount".to_owned()),
        Some(Value::Null) => None,
        Some(Value::String(s))
            if s.is_empty() || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("null") =>
        {
            None
        }
        Some(Value::String(s)) => Some(s.clone()),
        _ => return Err("invalid mount".to_owned()),
    };
    Ok(ToolSummary {
        tool_id: tool_id.to_owned(),
        kind: required(&data, "kind")?.to_owned(),
        display_name: required(&data, "display_name")?.to_owned(),
        profile,
        mount,
        mass_kg: number(&data, "mass_kg")?,
        tip_z_m,
        tcp_z_m,
        contact,
        measured_status: data
            .get("measured")
            .and_then(|m| m.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("absent")
            .to_owned(),
        tip_tolerance_m: number(&data, "tip_tolerance_m")?.unwrap_or(0.015),
        seat_tolerance_deg: number(&data, "seat_tolerance_deg")?.unwrap_or(5.0),
        seat_residual_m: number(&data, "seat_residual_m")?.unwrap_or(0.0),
        body: data.get("body").cloned(),
        face_kind: data
            .get("calibration")
            .and_then(Value::as_object)
            .and_then(|c| c.get("face_kind"))
            .cloned(),
        sha256: hex::encode(Sha256::digest(text.as_bytes())),
    })
}

pub fn load_tool(repo: &Path, tool_id: &str) -> Result<ToolSummary, String> {
    let path = repo
        .join("config")
        .join("tools")
        .join(format!("{tool_id}.yaml"));
    let text = fs::read_to_string(&path)
        .map_err(|_| format!("unknown tool {tool_id:?} (expected {})", path.display()))?;
    read_sheet(tool_id, &text).map_err(|e| format!("{tool_id}: {e}"))
}

pub fn exec_tool_show(
    ctx: &Ctx,
    verb_args: &[String],
    passthrough: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let mut names: Vec<String> = verb_args.to_vec();
    names.extend(passthrough.iter().cloned());
    if names.is_empty() {
        names = gates::known_tools(&ctx.repo);
    }
    let mut loaded = Vec::new();
    for id in &names {
        match load_tool(&ctx.repo, id) {
            Ok(spec) => loaded.push(spec),
            Err(err) => {
                return emit_error(ctx.json, EXIT_USAGE, None, &err, None, stderr);
            }
        }
    }
    for t in &loaded {
        let _ = writeln!(stdout, "{}", t.summary());
        let _ = writeln!(stdout, "  profile   {:?}", t.profile);
        let _ = writeln!(
            stdout,
            "  mount     {}",
            t.mount.as_deref().unwrap_or("NONE — cannot be fitted")
        );
        let mass = t
            .mass_kg
            .map_or_else(|| "None".to_owned(), |kg| format!("{kg:?}"));
        let _ = writeln!(stdout, "  mass      {mass} kg");
        let _ = writeln!(stdout, "  sha256    {}", &t.sha256[..16]);
    }
    EXIT_OK
}
