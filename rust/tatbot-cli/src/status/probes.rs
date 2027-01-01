//! Read-only observations. A failed ping is a negative fact. A missing probe
//! or an invalid response is unknown, never a claim of health or readiness.
use super::{Deadline, NodeMap, Probe, nodes};
use serde_json::{Value, json};
use std::{
    fs,
    net::{Ipv4Addr, UdpSocket},
    path::Path,
    process::Command,
};

pub(super) fn address<'a>(map: &'a NodeMap, role: &str) -> Result<&'a str, String> {
    let names = nodes::nodes_with(map, role);
    let [name] = names.as_slice() else {
        return Err(format!("expected one {role} node in config/nodes.json"));
    };
    map[name]
        .lan
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{role} node has no lan address"))
}

pub(super) fn ping(ip: &str, deadline: Deadline) -> Probe {
    if ip.is_empty() || ip.starts_with('-') {
        return Err("invalid ping address".into());
    }
    let out = deadline
        .cap(1.5)
        .output(Command::new("ping").args(["-c", "1", "-W", "1", ip]))?;
    match out.status.code() {
        Some(code @ (0 | 1)) => Ok(json!(code == 0)),
        _ => Err(super::failure("ping", &out)),
    }
}

pub(super) fn estop(device: &str, map: &NodeMap, deadline: Deadline) -> Probe {
    if !device.starts_with("udp://") {
        return Path::new(device)
            .try_exists()
            .map(Value::Bool)
            .map_err(|e| e.to_string());
    }
    let source = device
        .split_once('?')
        .into_iter()
        .flat_map(|(_, s)| s.split('&'))
        .find_map(|s| s.strip_prefix("from="))
        .ok_or("no e-stop relay source")?;
    let ip = match source.parse::<Ipv4Addr>() {
        Ok(ip) => ip,
        Err(_) => address(map, source)?
            .parse()
            .map_err(|_| "invalid e-stop relay address")?,
    };
    ping(&ip.to_string(), deadline)
}

pub(super) fn heartbeat(report: &Value) -> Result<(&'static str, Value, Option<String>), String> {
    let arm = report["arm"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("no drawing arm")?;
    let stack = &report["stack"];
    if let Some(error) = stack.get("error") {
        return Err(error
            .as_str()
            .unwrap_or("invalid stack")
            .chars()
            .take(120)
            .collect());
    }
    let row = &stack["safety"][arm];
    if !row.is_object() {
        return Err(format!("no SafetyState for {arm}"));
    }
    let source = match row["estop_source"].as_u64() {
        Some(0) => "none",
        Some(1) => "serial",
        Some(2) => "udp",
        _ => return Err("invalid estop_source".into()),
    };
    let ok = row["estop_ok"]
        .as_bool()
        .ok_or("missing or invalid estop_ok")?;
    let latched = row["latched"]
        .as_bool()
        .ok_or("missing or invalid latched")?;
    let age = row["estop_age_s"]
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or("invalid estop_age_s")?;
    let heard = source != "none" && age >= 0.;
    let latch = row["latch_reason"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("none");
    let (status, state, reason) = if !ok {
        let why = if latched {
            format!("e-stop not ok; arm latched ({latch})")
        } else if !heard {
            "no e-stop frame heard".into()
        } else {
            format!("e-stop not ok (age {age:.3} s)")
        };
        ("failed", "stopped", Some(why))
    } else if latched {
        ("failed", "latched", Some(format!("arm latched ({latch})")))
    } else if source == "none" {
        (
            "unknown",
            "none",
            Some("stack runs with estop=none: e-stop unknown".into()),
        )
    } else if !heard {
        (
            "unknown",
            "unknown",
            Some("no e-stop frame heard yet".into()),
        )
    } else {
        ("ok", "ok", None)
    };
    Ok((
        status,
        json!({"arm":arm,"source":source,"heard":heard,"estop_ok":ok,"estop_age_s":(age*1000.).round()/1000.,"latched":latched,"latch_reason":latch,"state":state}),
        reason,
    ))
}

pub(super) fn inkgen(deadline: Deadline) -> Probe {
    let out = deadline.cap(2.).output(Command::new("curl").args([
        "-q",
        "--noproxy",
        "*",
        "-fsS",
        "--max-filesize",
        "1048576",
        "http://127.0.0.1:8600/api/health",
    ]))?;
    if out.status.code() == Some(7) {
        return Ok(Value::Null);
    }
    if !out.status.success() {
        return Err(super::failure("inkgen", &out));
    }
    let doc: Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    if doc["ok"] != true {
        return Err("Inkgen health response is missing ok: true".into());
    }
    let mut result = json!({"running":true});
    for key in [
        "model",
        "device",
        "idle_stop_s",
        "idle_stop_in_s",
        "last_request_unix",
        "requests_in_flight",
    ] {
        result[key] = doc[key].clone();
    }
    Ok(result)
}

pub(super) fn lights(
    path: &Path,
    roles: &[String],
    deadline: Deadline,
) -> Result<Option<Value>, String> {
    let config: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let port = config["service"]["port"]
        .as_u64()
        .filter(|v| *v > 0 && *v <= 65535)
        .ok_or("invalid service port")?;
    let lamps = config["lamps"]
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or("no lamps in configuration")?;
    let mut names = vec![];
    for (name, lamp) in lamps {
        if name.starts_with("//") || lamp.get("rules").is_none() {
            continue;
        }
        let role = lamp["role"].as_str().ok_or("lamp missing role")?;
        if roles.iter().any(|r| r == role) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return Ok(None);
    }
    let ask = || -> std::io::Result<Value> {
        let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))?;
        socket.connect((Ipv4Addr::LOCALHOST, port as u16))?;
        socket.set_read_timeout(Some(
            deadline
                .cap(2.)
                .remaining()
                .map_err(std::io::Error::other)?,
        ))?;
        socket.send(br#"{"schema":"tatbot.light/1","op":"status"}"#)?;
        let mut data = [0u8; 65535];
        let count = socket.recv(&mut data)?;
        Ok(serde_json::from_slice(&data[..count])?)
    };
    let reply = ask().map_err(|e| {
        format!("no light service answers on 127.0.0.1:{port} (tatbot-light.service): {e}")
    })?;
    if !reply.is_object() {
        return Err("invalid light service response".into());
    }
    let mut result = json!({});
    for name in names {
        let lamp = &reply["lamps"][name];
        if lamp.is_null() {
            result[name] = Value::Null;
            continue;
        }
        for key in ["look", "layer", "link"] {
            if lamp.get(key).is_none() {
                return Err(format!("{name}: missing {key}"));
            }
        }
        result[name] = json!({"look":lamp["look"],"layer":lamp["layer"],"link":lamp["link"],"claim":lamp["claim"]["look"]});
    }
    Ok(Some(result))
}
