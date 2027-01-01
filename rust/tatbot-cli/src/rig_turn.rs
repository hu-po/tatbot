use std::env;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::DateTime;
use serde_json::{Value, json};

pub const ENV: &str = "TATBOT_RIG_TURN";

fn valid_session_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'@' | b'-'))
}

/// Resolve the caller's session name on the rig: explicit `--as`, `TATBOT_RIG_TURN`,
/// or `CLAUDE_CODE_SESSION_ID` (`claude-<first 8>`). Matches `rig_turn.who`.
pub fn who(named: Option<&str>) -> Result<Option<String>, String> {
    let mut name = named.unwrap_or("").to_string();
    if name.is_empty()
        && let Ok(env_val) = env::var(ENV)
    {
        name = env_val;
    }
    if name.is_empty()
        && let Ok(cid) = env::var("CLAUDE_CODE_SESSION_ID")
        && !cid.is_empty()
    {
        let prefix: String = cid.chars().take(8).collect();
        name = format!("claude-{prefix}");
    }
    if name.is_empty() {
        return Ok(None);
    }
    if !valid_session_name(&name) {
        return Err(format!(
            "a session's name on the rig is letters, digits and _ . : @ -, at most 64: not '{name}'"
        ));
    }
    Ok(Some(name))
}

/// Check if a JSON turn object is live at `now_s`. Matches `rig_turn.live`.
pub fn live_from_value(turn: Option<&Value>, now_s: f64) -> Option<&Value> {
    let obj = turn?.as_object()?;
    let holder = obj.get("holder").and_then(Value::as_str)?;
    if holder.is_empty() {
        return None;
    }
    let until_s = obj.get("until_s").and_then(Value::as_f64)?;
    if !until_s.is_finite() || until_s <= now_s {
        return None;
    }
    turn
}

fn read_live_turn(path: &Path, now_s: f64) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    if live_from_value(Some(&parsed), now_s).is_some() {
        Some(parsed)
    } else {
        None
    }
}

/// One-line human description of a rig turn. Matches `rig_turn.describe`.
pub fn describe(turn: Option<&Value>, now_s: f64) -> String {
    let Some(t) = live_from_value(turn, now_s) else {
        return "free".to_string();
    };
    let holder = t.get("holder").and_then(Value::as_str).unwrap_or("");
    let until_s = t.get("until_s").and_then(Value::as_f64).unwrap_or(now_s);
    let secs = until_s.floor() as i64;
    let nanos = ((until_s - until_s.floor()) * 1e9).clamp(0.0, 999_999_999.0) as u32;
    let until_str = DateTime::from_timestamp(secs, nanos)
        .map(|dt| dt.format("%H:%M:%SZ").to_string())
        .unwrap_or_else(|| "00:00:00Z".to_string());
    let left_min = ((until_s - now_s).max(0.0) / 60.0).round_ties_even() as i64;
    let mut parts: Vec<String> = Vec::new();
    if let Some(why) = t.get("why").and_then(Value::as_str)
        && !why.is_empty()
    {
        parts.push(why.to_string());
    }
    if let Some(last) = t.get("last").and_then(Value::as_str)
        && !last.is_empty()
    {
        parts.push(format!("its last arm verb: {last}"));
    }
    if let Some(ov) = t
        .get("over")
        .and_then(|v| v.get("holder"))
        .and_then(Value::as_str)
        && !ov.is_empty()
    {
        parts.push(format!("taken over from {ov}"));
    }
    let suffix = if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join("; "))
    };
    format!("{holder}'s until {until_str}, {left_min} min from now{suffix}")
}

// The same transaction is used under a local file lock and over the SSH
// transport. Only the locked owner's timestamp governs expiration.
pub(crate) fn apply(old: Option<&Value>, ask: &Value, now: f64) -> Value {
    let previous = live_from_value(old, now);
    let mut result = json!({"now_s":now,"turn":previous,"refused":false});
    if ask["do"] == "read" {
        return result;
    }
    let theirs = previous.is_some_and(|held| held["holder"] != ask["holder"]);
    if theirs && ask["over"] != true {
        result["refused"] = json!(true);
        return result;
    }
    if ask["do"] == "release" {
        result["was"] = json!(previous);
        result["turn"] = Value::Null;
        return result;
    }
    if ask["holder"].as_str().is_none_or(|s| s.is_empty()) {
        return result;
    }
    let mine = previous.filter(|_| !theirs);
    let text = |key: &str| {
        ask[key]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| mine?[key].as_str())
            .unwrap_or_default()
    };
    let mut until = now + ask["seconds"].as_f64().unwrap_or_default();
    if ask["do"] == "use"
        && let Some(prior) = mine
    {
        until = until.max(prior["until_s"].as_f64().unwrap_or_default())
    }
    let mut updated = json!({"holder":ask["holder"],"why":text("why"),"last":text("last"),"by":ask["by"].as_str().unwrap_or_default(),"taken_s":mine.and_then(|v|v["taken_s"].as_f64()).unwrap_or(now),"until_s":until});
    if theirs {
        let old = previous.unwrap();
        updated["over"] =
            json!({"holder":old["holder"],"why":old["why"].as_str().unwrap_or_default()});
    } else if let Some(over) = mine.and_then(|t| t.get("over")) {
        updated["over"] = over.clone()
    }
    result["turn"] = updated;
    result["started"] = json!(mine.is_none());
    result["was"] = json!(previous.filter(|_| theirs));
    result
}

pub(crate) fn change(ask: &Value, result: &Value) -> Option<String> {
    if result["refused"] == true || result["missing"] == true {
        return None;
    }
    match ask["do"].as_str()? {
        "take" | "use" if ask["holder"].as_str().is_some_and(|s| !s.is_empty()) => {
            Some(result["turn"].to_string())
        }
        "release" if !result["was"].is_null() => Some("release".into()),
        _ => None,
    }
}

pub(crate) fn local(ask: &Value) -> Result<Value, String> {
    let dir = env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or("no absolute HOME for the turn file")?
        .join("tatbot-ros");
    let lock = if dir.is_dir() {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("turn.json.lock"))
            .map_err(|e| format!("cannot open turn lock: {e}"))?;
        file.lock()
            .map_err(|e| format!("cannot lock turn file: {e}"))?;
        Some(file)
    } else {
        None
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs_f64();
    let Some(_lock) = lock else {
        return Ok(json!({"missing":true,"now_s":now,"turn":null,"refused":false}));
    };
    let path = dir.join("turn.json");
    let turn = read_live_turn(&path, now);
    let answer = apply(turn.as_ref(), ask, now);
    if let Some(update) = change(ask, &answer) {
        if update == "release" {
            fs::remove_file(path)
        } else {
            crate::runlog::replace(&path, &answer["turn"])
        }
        .map_err(|e| format!("cannot update turn file: {e}"))?;
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn take_takeover_release_and_corrupt_turn_file_state_machine() {
        // Explicit take sets exact duration; renewal preserves why; shorter re-take preserves taken_s.
        let took = apply(None, &json!({"do":"take","holder":"a","seconds":1800.0,"why":"eleven hovers","over":false}), 1000.0);
        assert_eq!(took["started"], true);
        assert_eq!(took["turn"]["until_s"], 2800.0);
        let renewed = apply(Some(&took["turn"]), &json!({"do":"use","holder":"a","seconds":300.0,"last":"draw"}), 1100.0);
        assert_eq!(renewed["turn"]["until_s"], 2800.0);
        assert_eq!(renewed["turn"]["why"], "eleven hovers");
        assert_eq!(renewed["turn"]["last"], "draw");
        let extended = apply(Some(&renewed["turn"]), &json!({"do":"use","holder":"a","seconds":300.0,"last":"draw"}), 2700.0);
        assert_eq!(extended["turn"]["until_s"], 3000.0);
        let shorter = apply(Some(&extended["turn"]), &json!({"do":"take","holder":"a","seconds":60.0,"why":"eleven hovers","over":false}), 2710.0);
        assert_eq!(shorter["turn"]["until_s"], 2770.0);
        assert_eq!(shorter["turn"]["taken_s"], 1000.0);

        // Takeover and release require --over for non-holders, recording previous owner.
        let active = apply(None, &json!({"do":"use","holder":"a","seconds":300.0,"last":"draw"}), 1000.0)["turn"].clone();
        assert_eq!(apply(Some(&active), &json!({"do":"take","holder":"b","seconds":600.0,"why":"mine","over":false}), 1010.0)["refused"], true);
        assert_eq!(apply(Some(&active), &json!({"do":"release","holder":"b","over":false}), 1010.0)["refused"], true);
        assert_eq!(apply(Some(&active), &json!({"do":"release","holder":null,"over":false}), 1010.0)["refused"], true);
        let over = apply(Some(&active), &json!({"do":"take","holder":"b","seconds":600.0,"why":"handed over","over":true}), 1020.0);
        assert_eq!(over["started"], true);
        assert_eq!(over["was"]["holder"], "a");
        assert_eq!(over["turn"]["over"], json!({"holder":"a","why":""}));
        assert_eq!(apply(Some(&over["turn"]), &json!({"do":"use","holder":"a","seconds":300.0}), 1030.0)["refused"], true);
        let kept_over = apply(Some(&over["turn"]), &json!({"do":"use","holder":"b","seconds":300.0}), 1040.0);
        assert_eq!(kept_over["turn"]["over"], json!({"holder":"a","why":""}));

        let ended = apply(Some(&kept_over["turn"]), &json!({"do":"release","holder":"b","over":false}), 1050.0);
        assert!(ended["turn"].is_null());
        assert_eq!(ended["was"]["holder"], "b");
        let empty_rel = apply(None, &json!({"do":"release","holder":"a","over":false}), 1060.0);
        assert_eq!(empty_rel, json!({"now_s":1060.0,"turn":null,"refused":false,"was":null}));
        let force_rel = apply(Some(&active), &json!({"do":"release","holder":null,"over":true}), 1080.0);
        assert_eq!(force_rel["was"]["holder"], "a");

        // Corrupt or incomplete turn files never lock out the rig.
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("turn.json");
        for broken in ["{not json", "[]", r#"{"holder":"","until_s":9e9}"#, r#"{"holder":"a"}"#] {
            fs::write(&file, broken).unwrap();
            assert!(read_live_turn(&file, 1000.0).is_none(), "{broken}");
        }
    }
}
