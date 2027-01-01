use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::gates::expand_tilde;

pub const SCHEMA: i64 = 1;
pub const ENV_VAR: &str = "TATBOT_PROFILE";
pub const DEFAULT_NAME: &str = "tatbot";

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub raw: Value,
}

pub fn profiles_dir(repo: &Path) -> PathBuf {
    repo.join("config").join("profiles")
}

pub fn available(repo: &Path) -> Vec<String> {
    let dir = profiles_dir(repo);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json")
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            out.push(stem.to_string());
        }
    }
    out.sort();
    out
}

pub fn resolve_name(repo: &Path, stated: Option<&str>) -> Option<String> {
    if let Some(s) = stated
        && !s.is_empty()
    {
        return Some(s.to_string());
    }
    if let Ok(env_val) = env::var(ENV_VAR) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if profiles_dir(repo).join(format!("{DEFAULT_NAME}.json")).is_file() {
        return Some(DEFAULT_NAME.to_string());
    }
    None
}

pub fn load_profile(repo: &Path, stated: Option<&str>) -> Result<HardwareProfile, String> {
    let Some(name) = resolve_name(repo, stated) else {
        let known = available(repo);
        let known_str = if known.is_empty() {
            "none found".to_string()
        } else {
            known.join(", ")
        };
        return Err(format!(
            "no hardware profile stated: pass --profile <name> or set {ENV_VAR}. Known profiles: {known_str}. Synthetic work can use 'example'; driving an arm needs a completed hardware profile."
        ));
    };

    let candidate = expand_tilde(&name);
    let path = if candidate.extension().and_then(|s| s.to_str()) == Some("json") && candidate.is_file() {
        candidate
    } else {
        profiles_dir(repo).join(format!("{name}.json"))
    };
    if !path.is_file() {
        let known = available(repo);
        let known_str = if known.is_empty() {
            "none found".to_string()
        } else {
            known.join(", ")
        };
        return Err(format!(
            "profile '{name}' not found at {}. Known: {known_str}",
            path.display()
        ));
    }

    let raw_bytes = fs::read(&path)
        .map_err(|e| format!("profile {} unreadable: {e}", path.display()))?;
    let mut doc: Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| format!("profile {} unreadable: {e}", path.display()))?;
    let Some(obj) = doc.as_object_mut() else {
        return Err(format!("profile {}: expected JSON object", path.display()));
    };
    if obj.get("schema").and_then(Value::as_i64) != Some(SCHEMA) {
        return Err(format!(
            "profile {}: unsupported schema {:?}",
            path.display(),
            obj.get("schema")
        ));
    }
    let Some(prof_name) = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return Err(format!("profile {}: missing name", path.display()));
    };
    let resolved_path = fs::canonicalize(&path).unwrap_or(path);
    let sha = hex::encode(Sha256::digest(&raw_bytes));
    obj.insert(
        "_path".to_string(),
        Value::String(resolved_path.to_string_lossy().into_owned()),
    );
    obj.insert("_sha256".to_string(), Value::String(sha.clone()));

    Ok(HardwareProfile {
        name: prof_name,
        path: resolved_path,
        sha256: sha,
        raw: doc,
    })
}

pub(crate) fn arm_registry(repo: &Path) -> Result<Value, String> {
    let path = repo.join("config").join("arms.json");
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("config/arms.json: cannot resolve xarm controller binding ({e})"))?;
    let doc: Value = serde_json::from_str(&text)
        .map_err(|e| format!("config/arms.json: cannot resolve xarm controller binding ({e})"))?;
    if doc.get("schema").and_then(Value::as_str) != Some("tatbot.arms/2") {
        return Err("config/arms.json: arm registry requires tatbot.arms/2".to_string());
    }
    Ok(doc)
}

pub fn drawing_controller_field(repo: &Path) -> Result<String, String> {
    arm_registry(repo)?.get("arms")
        .and_then(|a| a.get("xarm"))
        .and_then(|x| x.get("profile_ip_field"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| "config/arms.json: cannot resolve xarm controller binding".to_string())
}

pub fn hardware_errors(repo: &Path, profile: &HardwareProfile) -> Vec<String> {
    let controller_field = match drawing_controller_field(repo) {
        Ok(f) => f,
        Err(e) => return vec![e],
    };
    let mut errs = Vec::new();
    let Some(obj) = profile.raw.as_object() else {
        errs.push("profile is not a JSON object".to_string());
        return errs;
    };
    if obj.get("hardware").and_then(Value::as_bool) != Some(true) {
        errs.push("profile is not a hardware profile (hardware != true)".to_string());
    }
    let Some(driver) = obj.get("driver").and_then(Value::as_object) else {
        errs.push("no driver stanza".to_string());
        return errs;
    };
    if !nonempty_str(driver, "backend") {
        errs.push("driver.backend missing".to_string());
    }
    for field in [controller_field.as_str(), "estop_device"] {
        if !nonempty_str(driver, field) {
            errs.push(format!(
                "driver.{field} not stated — complete the profile with your deployment's value"
            ));
        }
    }
    let arm = obj.get("arm").and_then(Value::as_object);
    let limits_source = arm
        .and_then(|a| a.get("limits"))
        .and_then(Value::as_object)
        .is_some_and(|l| nonempty_str(l, "source"));
    if !limits_source {
        errs.push("arm.limits.source missing (e.g. 'controller')".to_string());
    }
    if !arm.is_some_and(|a| nonempty_str(a, "provenance")) {
        errs.push("arm.provenance missing — state where the values came from".to_string());
    }
    errs
}

fn nonempty_str(map: &Map<String, Value>, key: &str) -> bool {
    map.get(key)
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
}

pub fn env_exports(profile: &HardwareProfile) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    out.insert(ENV_VAR.to_string(), profile.name.clone());
    out.insert(
        "TATBOT_PROFILE_PATH".to_string(),
        profile.path.to_string_lossy().into_owned(),
    );
    out.insert("TATBOT_PROFILE_SHA256".to_string(), profile.sha256.clone());
    if let Some(estop) = profile
        .raw
        .get("driver")
        .and_then(|d| d.get("estop_device"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.insert("TATBOT_ESTOP_DEVICE".to_string(), estop.to_string());
    }
    out
}
