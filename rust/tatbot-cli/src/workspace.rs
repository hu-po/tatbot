//! Resolve the fitted cartridge and its tip together, as in scripts/lib/cartridge_fit.py.
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde_json::{Map, Value};

use crate::tools::parse_yaml;

// The ROS owner's measured state lives beside the deployed checkout. A
// developer's source tree must never pick up another checkout's calibration.
pub fn record(repo: &Path, name: &str) -> Result<Option<Value>, String> {
    let repo = repo.canonicalize().map_err(|e| e.to_string())?;
    let path = repo
        .parent()
        .ok_or("missing workspace parent")?
        .join("calib")
        .join(name);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Default)]
pub struct FittedTool {
    pub id: Option<String>,
    pub measured: Option<[f64; 3]>,
    pub touchoff: Value,
}

fn offsets(section: &Map<String, Value>) -> Option<[f64; 3]> {
    Some([
        section.get("pen_tip_offset_x")?.as_f64()?,
        section.get("pen_tip_offset_y")?.as_f64()?,
        section.get("pen_tip_offset_z")?.as_f64()?,
    ])
}

fn fitted(record: &Value) -> Result<(&str, &Map<String, Value>), String> {
    if record["schema"] != "tatbot.cartridge-fit/1" || record["arm"] != "xarm" {
        return Err("not a tatbot.cartridge-fit/1 record for xarm".into());
    }
    let id = record["tool_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("missing tool_id")?;
    let tips = record["tips"].as_object().ok_or("missing tips")?;
    for (name, tip) in tips {
        if tip["section"].as_object().and_then(offsets).is_none() {
            return Err(format!("{name}'s tip is not three finite numbers"));
        }
    }
    let section = tips
        .get(id)
        .and_then(|t| t["section"].as_object())
        .ok_or_else(|| format!("no tip for fitted tool {id:?}"))?;
    Ok((id, section))
}

pub fn read(repo: &Path) -> Result<Option<FittedTool>, String> {
    let text = match fs::read_to_string(repo.join("config/workspace.yaml")) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("config/workspace.yaml: {e}")),
    };
    let workspace = parse_yaml(&text).map_err(|e| format!("config/workspace.yaml: {e}"))?;
    let cartridge = record(repo, "cartridge-xarm.json")?;
    resolve(&workspace, cartridge.as_ref()).map(Some)
}

pub(crate) fn resolve(
    workspace: &Map<String, Value>,
    cartridge: Option<&Value>,
) -> Result<FittedTool, String> {
    let Some(seed) = workspace.get("xarm").and_then(Value::as_object) else {
        return Ok(FittedTool::default());
    };
    let (id, tip) = match cartridge {
        Some(r) => {
            let (id, section) = fitted(r).map_err(|e| format!("cartridge-xarm.json: {e}"))?;
            (Some(id), section)
        }
        None => (
            seed.get("tool_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty()),
            seed,
        ),
    };
    let measured = if seed.get("tip_frame").and_then(Value::as_str) == Some("xarm/tool_mount")
        && tip
            .get("tool_fit")
            .and_then(|fit| fit.get("status"))
            .and_then(Value::as_str)
            != Some("nominal")
    {
        offsets(tip)
    } else {
        None
    };
    Ok(FittedTool {
        id: id.map(str::to_owned),
        measured,
        touchoff: tip.get("touchoff").cloned().unwrap_or_default(),
    })
}
