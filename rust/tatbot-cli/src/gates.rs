use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const FLAG_HINT: &str = "state it with --ee-tool <id>; `tatbot tool list` names them";

pub fn tool_source_label(source: &str) -> &str {
    match source {
        "flag" => "--ee-tool",
        "environment" => "TATBOT_EE_TOOL",
        "configured" => "the configured fitted tool",
        other => other,
    }
}

pub fn estop_overrides(verb: &crate::registry::Verb, args: &[String]) -> Vec<String> {
    // Setup owns one source selection before the passthrough boundary.
    // A disabled, repeated, or backend-only selection is still an override.
    let mut can_select = (verb.noun, verb.verb) == ("ros", "setup");
    let mut bad = Vec::new();
    for (i, arg) in args.iter().enumerate() {
        let (key, inline) = arg.split_once('=').map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
        match key {
            "--" => can_select = false,
            "--no-estop" => bad.push(arg.clone()),
            "--estop" => {
                let source = inline.or_else(|| args.get(i + 1).map(String::as_str));
                if !can_select || !matches!(source, Some("udp" | "serial")) {
                    bad.push(arg.clone());
                }
                can_select = false;
            }
            _ => {}
        }
    }
    bad
}

pub fn known_tools(repo: &Path) -> Vec<String> {
    let dir = repo.join("config").join("tools");
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("yaml")
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            out.push(stem.to_string());
        }
    }
    out.sort();
    out
}

pub fn read_workspace_tools(repo: &Path) -> Result<Option<BTreeMap<String, String>>, String> {
    Ok(crate::workspace::read(repo)?.map(|tool| {
        tool.id.into_iter().map(|id| ("xarm".to_owned(), id)).collect()
    }))
}

pub fn configured_tool(repo: &Path) -> Result<Option<String>, String> {
    Ok(crate::workspace::read(repo)?.and_then(|tool| tool.id))
}

pub fn resolve_tool(repo: &Path, stated: Option<&str>) -> Result<(String, String), String> {
    let known = known_tools(repo);
    let listing = if known.is_empty() {
        "none".to_string()
    } else {
        known.join(", ")
    };
    let env_val = env::var("TATBOT_EE_TOOL").ok().filter(|s| !s.is_empty());
    for (cand, source) in [(stated, "flag"), (env_val.as_deref(), "environment")] {
        if let Some(val) = cand {
            if !known.iter().any(|k| k == val) {
                return Err(format!(
                    "unknown tool '{val}' from {} (known: {listing})",
                    tool_source_label(source)
                ));
            }
            return Ok((val.to_string(), source.to_string()));
        }
    }
    match configured_tool(repo) {
        Err(problem) => Err(format!(
            "the fitted-tool pointer is unreadable ({problem}); {FLAG_HINT}"
        )),
        Ok(None) => Err(format!(
            "no tool stated and no fitted tool is configured; {FLAG_HINT} (known: {listing})"
        )),
        Ok(Some(conf)) => {
            if !known.iter().any(|k| k == &conf) {
                Err(format!(
                    "the configured fitted tool '{conf}' has no datasheet in config/tools/ (known: {listing}); {FLAG_HINT}"
                ))
            } else {
                Ok((conf, "configured".to_string()))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct RigSleepState {
    pub state: String,
    pub since: String,
    pub by: String,
    pub run_id: String,
    pub nodes: Vec<String>,
}

pub fn rig_marker_path() -> PathBuf {
    if let Ok(raw) = env::var("TATBOT_RIG_STATE")
        && !raw.is_empty()
    {
        return expand_tilde(&raw);
    }
    expand_tilde("~/tatbot-logs/rig/state.json")
}

pub fn expand_tilde(path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    // Strip a path component so repeated separators never replace HOME.
    if let Ok(rest) = path.strip_prefix("~")
        && let Some(home) = env::home_dir()
    {
        return if rest.as_os_str().is_empty() { home } else { home.join(rest) };
    }
    path.to_owned()
}

pub fn read_rig_state() -> Result<Option<RigSleepState>, String> {
    let path = rig_marker_path();
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let Some(obj) = doc.as_object() else {
        return Err(format!("unsupported rig state in {}", path.display()));
    };
    if obj.get("schema").and_then(Value::as_str) != Some("tatbot.rig-state/1") {
        return Err(format!("unsupported rig state in {}", path.display()));
    }
    let state = obj
        .get("state")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("invalid rig state in {}", path.display()))?;
    if state != "asleep" && state != "awake" {
        return Err(format!("invalid rig state '{state}' in {}", path.display()));
    }
    let mut nodes: Vec<String> = obj
        .get("nodes")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    nodes.sort();
    Ok(Some(RigSleepState {
        state: state.to_string(),
        since: obj
            .get("since")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        by: obj
            .get("by")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        run_id: obj
            .get("run_id")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        nodes,
    }))
}

pub fn rig_asleep() -> Option<RigSleepState> {
    match read_rig_state() {
        Ok(Some(st)) if st.state == "asleep" => Some(st),
        _ => None,
    }
}
