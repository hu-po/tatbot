//! Fleet observations use each node's installed launcher, without synchronizing
//! repositories. All collectors, including the local one, share one deadline.
use super::{Ctx, Deadline, NodeMap, Probe, SCHEMA, nodes, now};
use chrono::{DateTime, Utc};
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, process::Command, thread};

pub(super) fn service_discovery(ctx: &Ctx, map: &NodeMap, deadline: Deadline) -> Probe {
    let host = super::probes::address(map, "bus-router")?;
    let path = ctx.repo.join("rust/target/release/fleetctl");
    if !path.is_file() {
        return Err("fleetctl is not deployed on this node".into());
    }
    let reply = deadline.cap(5.).text(Command::new(path).args([
        "--connect",
        &format!("tcp/{host}:7447"),
        "services",
    ]))?;
    let v: Value = serde_json::from_str(&reply).map_err(|e| e.to_string())?;
    if v["schema"] != "tatbot.services/1" {
        return Err("invalid service discovery schema".into());
    }
    Ok(v)
}

fn stamp(report: &Value) -> Result<i64, String> {
    DateTime::parse_from_rfc3339(report["checked_at"].as_str().ok_or("missing checked_at")?)
        .map(|dt| dt.timestamp_millis())
        .map_err(|e| format!("invalid checked_at: {e}"))
}

fn validate(report: &Value, node: &str, success: bool) -> Result<i64, String> {
    if report.get("schema").is_none() && report.get("node").is_some() {
        return Err("remote CLI returned legacy status; update the idle node's CLI to status schema 2, then retry (status does not deploy or sync)".into());
    }
    if report["schema"] != SCHEMA || report["scope"] != "local" {
        return Err("collector must return a version-2 local status report".into());
    }
    if report["node"] != node || report["vantage_node"] != node || !report["roles"].is_array() {
        return Err("collector identity/vantage/roles mismatch".into());
    }
    if report["complete"] != success {
        return Err("collector exit code disagrees with completeness".into());
    }
    let rows = report["observations"]
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or("collector returned no observations")?;
    for row in rows.values() {
        if row["node"] != node
            || row["vantage_node"] != node
            || !matches!(
                row["status"].as_str(),
                Some("ok" | "unknown" | "failed" | "not_applicable")
            )
        {
            return Err("invalid observation identity/state".into());
        }
        if !row["required"].is_boolean()
            || row.get("value").is_none()
            || row.get("reason").is_none()
        {
            return Err("invalid observation value/reason/required".into());
        }
        if success && row["required"] == true && row["status"] == "unknown" {
            return Err("complete report contains required unknown observations".into());
        }
        stamp(row)?;
    }
    stamp(report)
}

fn collect_node(ctx: &Ctx, map: &NodeMap, node: &str, cams: bool, deadline: Deadline) -> Probe {
    let seconds = deadline.remaining()?.as_secs_f64();
    let mut args = vec![
        "--json".into(),
        "status".into(),
        "--schema-version".into(),
        "2".into(),
        "--timeout-s".into(),
        seconds.to_string(),
        "--no-service-discovery".into(),
    ];
    if cams {
        args.push("--cams".into());
    }
    let command = if node == ctx.node {
        let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        cmd.env("TATBOT_REPO", &ctx.repo)
            .env("TATBOT_NODE", node)
            .args(args);
        cmd
    } else {
        let argv = nodes::hop_argv(map, node, &args, false, false)?;
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]);
        cmd
    };
    let reply = deadline.output(&command)?;
    if !matches!(reply.status.code(), Some(0 | 1)) {
        return Err(format!(
            "collector exit {}: {}",
            reply.status,
            String::from_utf8_lossy(&reply.stderr)
                .trim()
                .chars()
                .take(300)
                .collect::<String>()
        ));
    }
    let mut report: Value = serde_json::from_slice(&reply.stdout).map_err(|e| e.to_string())?;
    let stamp = validate(&report, node, reply.status.success())?;
    report["transport"] = json!({"vantage_node":ctx.node,"received_at":now(),"status":"ok","reported_clock_offset_s":(stamp-Utc::now().timestamp_millis()) as f64/1000.});
    Ok(report)
}

fn observe(ctx: &Ctx, map: &NodeMap, node: &str, cams: bool, deadline: Deadline) -> Value {
    let roles = nodes::roles_of(map, node);
    if node != ctx.node {
        if map[node].checkout_explicit_null {
            return json!({"node":node,"vantage_node":ctx.node,"checked_at":now(),"status":"not_applicable","reason":"no configured checkout","complete":true});
        }
        if roles.is_empty() {
            return json!({"node":node,"vantage_node":ctx.node,"checked_at":now(),"roles":[],"status":"retired","reason":"no roles in config/nodes.json: not collected","complete":true});
        }
    }
    collect_node(ctx,map,node,cams,deadline).unwrap_or_else(|reason|json!({"node":node,"vantage_node":ctx.node,"checked_at":now(),"roles":roles,"status":"unknown","reason":reason,"complete":false}))
}

pub(super) fn collect(ctx: &Ctx, map: &NodeMap, cams: bool, timeout: f64) -> Value {
    let deadline = Deadline::new(timeout);
    let mut targets = map.keys().collect::<BTreeSet<_>>();
    targets.insert(&ctx.node);
    let services = match service_discovery(ctx, map, deadline.cap(2.)) {
        Ok(value) => {
            json!({"status":"ok","value":value,"vantage_node":ctx.node,"checked_at":now(),"reason":null})
        }
        Err(reason) => {
            json!({"status":"unknown","value":null,"vantage_node":ctx.node,"checked_at":now(),"reason":reason})
        }
    };
    let queue = std::sync::Mutex::new(targets.into_iter());
    let rows: Map<_, _> = thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    loop {
                        let Some(node) = queue.lock().unwrap().next() else {
                            break;
                        };
                        results.push((node.clone(), observe(ctx, map, node, cams, deadline)));
                    }
                    results
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let complete = rows.values().all(|v| v["complete"] == true);
    json!({"schema":SCHEMA,"schema_version":2,"scope":"fleet","node":ctx.node,"vantage_node":ctx.node,"checked_at":now(),"timeout_s":timeout,"complete":complete,"nodes":rows,"fleet_services":services})
}
