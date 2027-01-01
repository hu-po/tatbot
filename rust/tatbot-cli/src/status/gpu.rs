//! Observe the GPU lease under the same admission lock as producers. Never
//! create locks or remove stale tickets from an observation-only command.
use super::{Deadline, Probe, resources};
use crate::gates::expand_tilde;
use serde_json::{Value, json};
use std::{
    env,
    fs::TryLockError,
    fs::{self, File},
    io::ErrorKind,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

fn directory() -> PathBuf {
    if let Ok(dir) = env::var("TATBOT_GPU_LEASE_DIR")
        && !dir.trim().is_empty()
    {
        return expand_tilde(dir.trim());
    }
    env::var("XDG_STATE_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
        .unwrap_or_else(|| expand_tilde("~/.local/state"))
        .join("tatbot/gpu-lease")
}

fn open(path: &Path) -> Result<Option<File>, String> {
    match File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(f) if f.metadata().is_ok_and(|m| m.is_file()) => Ok(Some(f)),
        Ok(_) => Err(format!("not a regular lock file: {}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn held(path: &Path) -> Result<bool, String> {
    let Some(file) = open(path)? else {
        return Ok(false);
    };
    match file.try_lock() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(e) => Err(e.to_string()),
    }
}

fn holder(path: &Path) -> Value {
    fs::read(path)
        .ok()
        .and_then(|s| serde_json::from_slice::<Value>(&s).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({}))
}

fn occupancy(
    dir: &Path,
    slots: u64,
    deadline: Deadline,
) -> Result<(Vec<Value>, Vec<Value>), String> {
    let Some(lock) = open(&dir.join("admit.lock"))? else {
        return Ok((vec![], vec![]));
    };
    loop {
        deadline.remaining()?;
        match lock.try_lock() {
            Ok(()) => break,
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => return Err(e.to_string()),
        }
    }
    let mut holders = vec![];
    for slot in 0..slots {
        deadline.remaining()?;
        if held(&dir.join(format!("slot-{slot}.lock")))? {
            let mut row = holder(&dir.join(format!("slot-{slot}.json")));
            row["slot"] = json!(slot);
            holders.push(row);
        }
    }
    let mut waiters = vec![];
    match fs::read_dir(dir.join("queue")) {
        Ok(files) => {
            let mut paths = files
                .map(|e| e.map(|entry| entry.path()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            paths.sort();
            for path in paths {
                deadline.remaining()?;
                if path.extension().is_some_and(|s| s == "json") && held(&path)? {
                    waiters.push(holder(&path));
                }
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    Ok((holders, waiters))
}

fn memory(unified: bool, deadline: Deadline) -> Result<(u64, u64, &'static str), String> {
    if unified {
        let mem = resources::memory_usage()?;
        return Ok((
            mem["total_bytes"].as_u64().unwrap() >> 20,
            mem["available_bytes"].as_u64().unwrap() >> 20,
            "meminfo",
        ));
    }
    let reply = deadline.output(Command::new("nvidia-smi").args([
        "--query-gpu=memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]))?;
    if !reply.status.success() {
        let mut reason = super::failure("nvidia-smi", &reply);
        if reply.status.code() == Some(18) {
            reason.push_str(" (driver/library mismatch: reboot the node)");
        }
        return Err(reason);
    }
    let text = String::from_utf8_lossy(&reply.stdout);
    let (total, free) = text
        .lines()
        .find(|s| !s.trim().is_empty())
        .and_then(|s| s.split_once(','))
        .ok_or("nvidia-smi reports no memory figures")?;
    Ok((
        total.trim().parse().map_err(|_| "invalid total memory")?,
        free.trim().parse().map_err(|_| "invalid free memory")?,
        "nvidia-smi",
    ))
}

pub(super) fn observe(record: &Value, deadline: Deadline) -> Probe {
    let gpu = record.as_object().ok_or("a gpu record is an object")?;
    if let Some(key) = gpu.keys().find(|k| {
        !k.starts_with("//") && !matches!(k.as_str(), "slots" | "reserve_mib" | "unified")
    }) {
        return Err(format!("unknown gpu record key: {key}"));
    }
    let slots = record["slots"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or("gpu.slots must be a positive integer")?;
    let reserve = record
        .get("reserve_mib")
        .unwrap_or(&json!(0))
        .as_u64()
        .ok_or("invalid gpu.reserve_mib")?;
    let unified = record
        .get("unified")
        .unwrap_or(&Value::Bool(false))
        .as_bool()
        .ok_or("invalid gpu.unified")?;
    let dir = directory();
    let deadline = deadline.cap(5.);
    let (held, queued) = occupancy(&dir, slots, deadline)?;
    let (total, available, source) =
        memory(unified, deadline).map_err(|e| format!("host GPU unavailable: {e}"))?;
    let granted = held
        .iter()
        .try_fold(0u64, |acc, row| {
            acc.checked_add(row.get("mib").unwrap_or(&json!(0)).as_u64()?)
        })
        .ok_or("invalid GPU reservation")?;
    let free = slots - held.len() as u64;
    let grantable = if free > queued.len() as u64 {
        available.min(total.saturating_sub(reserve).saturating_sub(granted))
    } else {
        0
    };
    Ok(
        json!({"dir":dir,"slots":slots,"reserve_mib":reserve,"unified":unified,"free_slots":free,"held":held,"queued":queued,"memory":{"total_mib":total,"free_mib":available,"source":source},"granted_mib":granted,"grantable_mib":grantable}),
    )
}
