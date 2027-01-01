//! Plan a wrist capture from the same deployment registry as the camera backend.
//! Reading the owner must not open a device or depend on a running vision daemon.
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::profiles;

pub(crate) fn capture_args(args: &[String]) -> Result<Vec<String>, String> {
    let mut positional = Vec::new();
    let mut fake = false;
    for arg in args {
        match arg.as_str() {
            "--fake" => fake = true,
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(format!(
                    "unknown capture argument {flag}, backend flags go after --"
                ));
            }
            _ => positional.push(arg.clone()),
        }
    }
    if positional.len() != 2 || positional[0] != "once" {
        return Err("expected vision capture once DIR [--fake]".into());
    }
    if fake {
        positional.push("--fake".into());
    }
    Ok(positional)
}

fn field<'a>(camera: &'a toml::Value, key: &str) -> Result<&'a str, String> {
    camera
        .get(key)
        .and_then(toml::Value::as_str)
        .filter(|s| {
            !s.is_empty()
                && (key == "serial"
                    || s.bytes()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_')))
        })
        .ok_or_else(|| format!("missing or invalid D405 {key} in the vision registry"))
}

pub(crate) fn capture_owner(repo: &Path) -> Result<String, String> {
    let dir = repo.join("rust/visiond/config");
    let deployed = dir.join("vision.toml");
    let path = if deployed.is_file() {
        deployed
    } else {
        dir.join("vision.example.toml")
    };
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let registry: toml::Table =
        toml::from_str(&text).map_err(|_| format!("invalid TOML in {}", path.display()))?;
    let cameras = registry
        .get("cameras")
        .and_then(|v| v.get("realsense"))
        .and_then(toml::Value::as_array)
        .ok_or("missing RealSense cameras in the vision registry")?;
    let arms = profiles::arm_registry(repo)?;
    let mut seen = BTreeSet::new();
    let mut owners = BTreeSet::new();
    for camera in cameras {
        if camera.get("group").and_then(toml::Value::as_str) != Some("d405") {
            continue;
        }
        // Names, serials and roles must each be unique across all D405s,
        // including cameras that are currently unmounted.
        for key in ["name", "serial", "role"] {
            if !seen.insert((key, field(camera, key)?)) {
                return Err(format!("duplicate D405 {key} in the vision registry"));
            }
        }
        let owner = field(camera, "owner_role")?;
        if let Some(arm) = camera.get("arm") {
            let id = arm.as_str().ok_or("invalid D405 arm")?;
            if arms["arms"].get(id).is_none() {
                return Err("D405 camera arm is not configured".into());
            }
            if id == "xarm" {
                owners.insert(owner);
            }
        }
    }
    if owners.len() != 1 {
        return Err(
            "the xarm wrist cameras have no single capture owner in the vision registry".into(),
        );
    }
    Ok(owners.first().unwrap().to_string())
}

pub(crate) fn mounted_for_arm(
    repo: &Path,
    arm: &str,
) -> Result<Vec<crate::calib_due::CameraInfo>, String> {
    let dir = repo.join("rust/visiond/config");
    let deployed = dir.join("vision.toml");
    let path = if deployed.is_file() {
        deployed
    } else {
        dir.join("vision.example.toml")
    };
    let arms = profiles::arm_registry(repo)?;
    if arms["arms"].get(arm).is_none() {
        return Err(format!("physical camera arm '{arm}' is not configured"));
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let registry: toml::Table =
        toml::from_str(&text).map_err(|_| format!("invalid TOML in {}", path.display()))?;
    let cameras = registry
        .get("cameras")
        .and_then(|v| v.get("realsense"))
        .and_then(toml::Value::as_array)
        .ok_or("missing RealSense cameras in the vision registry")?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for camera in cameras {
        if camera.get("group").and_then(toml::Value::as_str) != Some("d405") {
            continue;
        }
        for key in ["name", "serial", "role"] {
            if !seen.insert((key, field(camera, key)?)) {
                return Err(format!("duplicate D405 {key} in the vision registry"));
            }
        }
        let _ = field(camera, "owner_role")?;
        let Some(cam_arm) = camera.get("arm").and_then(toml::Value::as_str) else {
            return Err(
                "D405 physical-arm assignment is incomplete; identify the moved camera before recording"
                    .into(),
            );
        };
        if arms["arms"].get(cam_arm).is_none() {
            return Err("D405 camera arm is not configured".into());
        }
        if cam_arm == arm {
            out.push(crate::calib_due::CameraInfo {
                role: field(camera, "role")?.to_owned(),
                serial: field(camera, "serial")?.to_owned(),
            });
        }
    }
    Ok(out)
}
