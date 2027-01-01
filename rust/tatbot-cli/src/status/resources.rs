//! Bounded, informational host probes.
use super::{Deadline, Probe, elapsed, logs};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::{Duration, Instant},
};

pub(super) fn memory_usage() -> Result<Value, String> {
    let text = fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some((k, rest)) = line.split_once(':') {
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
            match k {
                "MemTotal" => total = kb.map(|v| v * 1024),
                "MemAvailable" => avail = kb.map(|v| v * 1024),
                _ => {}
            }
        }
    }
    let (Some(tot), Some(av)) = (total, avail) else {
        return Err("missing MemTotal/MemAvailable".to_string());
    };
    if tot == 0 || av > tot {
        return Err("invalid memory counters".to_string());
    }
    Ok(json!({
        "total_bytes": tot,
        "available_bytes": av,
        "used_bytes": tot - av,
    }))
}

fn cpu_counters() -> Result<(u64, u64), String> {
    let text = fs::read_to_string("/proc/stat").map_err(|e| e.to_string())?;
    let mut fields = text.lines().next().unwrap_or_default().split_whitespace();
    if fields.next() != Some("cpu") {
        return Err("aggregate CPU counters unavailable".into());
    }
    // Guest time is included in user/nice.
    let row = fields
        .take(8)
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if row.len() != 8 {
        return Err("incomplete CPU counters".into());
    }
    Ok((row.iter().sum(), row[3] + row[4]))
}

fn cpu(deadline: Deadline) -> Probe {
    let interval = Duration::from_millis(200);
    if deadline.remaining()? < interval {
        return Err("insufficient time for a CPU sample".into());
    }
    let (before, idle) = cpu_counters()?;
    let started = Instant::now();
    std::thread::sleep(interval);
    let (now, now_idle) = cpu_counters()?;
    let total = now.saturating_sub(before);
    if total == 0 || now_idle < idle || now_idle - idle > total {
        return Err("CPU counters reset or did not advance".into());
    }
    let busy = total - (now_idle - idle);
    Ok(
        json!({"busy_percent":(10000.0 * busy as f64/total as f64).round()/100.0, "denominator":"all host CPU capacity","sample_s":elapsed(started)}),
    )
}

fn disk(path: &Path, deadline: Deadline) -> Probe {
    let nearest = path
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let output = deadline.text(
        std::process::Command::new("df")
            .args(["-B1", "--output=size,used,avail", "--"])
            .arg(&nearest),
    )?;
    let fields = output
        .lines()
        .last()
        .unwrap_or_default()
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let [total, used, free] = fields.as_slice() else {
        return Err("unexpected disk usage output".into());
    };
    Ok(
        json!({"path":path,"sampled_path":nearest,"total_bytes":total,"used_bytes":used,"free_bytes":free}),
    )
}

pub(super) fn resources(repo: &Path, deadline: Deadline) -> Probe {
    let cpu = cpu(deadline)?;
    let mut disks = vec![disk(repo, deadline)?];
    let root = logs::log_root(repo);
    if root != repo {
        disks.push(disk(&root, deadline)?);
    }
    Ok(json!({"cpu":cpu,"memory":memory_usage()?,"disks":disks}))
}

fn services(scope: &str, deadline: Deadline) -> Probe {
    let systemctl = |args: &[&str]| {
        let mut cmd = std::process::Command::new("systemctl");
        cmd.arg(format!("--{scope}")).args(args);
        cmd
    };
    let listed: Value = serde_json::from_str(&deadline.text(&systemctl(&[
        "list-units",
        "--all",
        "--no-pager",
        "--output=json",
        "tatbot*.service",
    ]))?)
    .map_err(|e| e.to_string())?;
    let mut units = BTreeSet::new();
    let valid = regex::Regex::new(r"^tatbot[-\w@.]+\.service$").unwrap();
    for row in listed.as_array().ok_or("invalid unit list")? {
        units.insert(
            row["unit"]
                .as_str()
                .filter(|s| valid.is_match(s))
                .ok_or("unexpected service unit identity")?,
        );
    }
    let mut services = vec![];
    if !units.is_empty() {
        let details = deadline.text(
            systemctl(&[
                "show",
                "--no-pager",
                "--property=Id,LoadState,ActiveState,SubState,NRestarts",
            ])
            .args(&units),
        )?;
        for block in details.trim().split("\n\n") {
            let fields: BTreeMap<_, _> = block.lines().filter_map(|s| s.split_once('=')).collect();
            let field = |k: &str| fields.get(k).copied().unwrap_or("unknown");
            let unit = field("Id");
            if !units.remove(unit) {
                return Err("service observation identity missing".into());
            }
            let restarts = fields
                .get("NRestarts")
                .filter(|v| !v.is_empty())
                .map(|v| v.parse::<u64>())
                .transpose()
                .map_err(|e| e.to_string())?;
            services.push(json!({"unit":unit,"load":field("LoadState"),"active":field("ActiveState"),"sub":field("SubState"),"restarts":restarts}));
        }
        if !units.is_empty() {
            return Err("service observations incomplete".into());
        }
    }
    Ok(
        json!({"status":"ok","services":services,"coverage":"loaded tatbot services; absence does not establish expected service readiness"}),
    )
}

pub(super) fn systemd(deadline: Deadline) -> Value {
    let deadline = deadline.cap(3.0);
    let observe = |scope| {
        services(scope, deadline)
            .unwrap_or_else(|e| json!({"status":"unknown","services":null,"reason":e}))
    };
    json!({"system":observe("system"),"user":observe("user")})
}
