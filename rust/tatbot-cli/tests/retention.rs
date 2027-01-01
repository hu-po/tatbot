//! Retention must leave data in place whenever ownership is uncertain. These
//! tests create isolated trees, including links to data outside the log root.
#![cfg(target_os = "linux")]
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::TempDir;

fn fixture(config: Value) -> TempDir {
    let fx = TempDir::new().unwrap();
    let root = fx.path();
    for dir in ["config", "scripts/lib", "logs/demo"] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    for file in [
        "scripts/tatbot-logs",
        "scripts/tatbot",
        "scripts/lib/tatbot_runlog.py",
    ] {
        fs::write(root.join(file), "").unwrap()
    }
    fs::write(root.join("config/runlog.json"), config.to_string()).unwrap();
    fx
}
fn id(i: u32) -> String {
    format!("20200101T1200{i:02}Z-local-{i:04x}")
}
fn run(root: &Path, i: u32) -> PathBuf {
    let dir = root.join("logs/demo").join(id(i));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("meta.json"),json!({"workflow":"demo","run_id":id(i),"node":{"hostname":"local","pid":999999999},"status":"ok","started_at":"2020-01-01T12:00:00Z","ended_at":"2020-01-01T12:00:10Z"}).to_string()).unwrap();
    fs::write(dir.join("console.log"), "evidence").unwrap();
    dir
}
fn change(path: &Path, key: &str, v: Value) {
    let file = path.join("meta.json");
    let mut row: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    row[key] = v;
    fs::write(file, row.to_string()).unwrap();
}
fn cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tatbot-cli"));
    cmd.env("HOME", root)
        .env("TATBOT_REPO", root)
        .env("TATBOT_LOG_ROOT", root.join("logs"))
        .env("TATBOT_NODE", "local")
        .env_remove("TATBOT_RUN_ID")
        .env("PATH", root)
        .arg("logs");
    cmd
}

#[test]
fn retention_preserves_current_pinned_active_adopted_and_unreadable_runs() {
    let fx = fixture(
        json!({"default":{"keep_days":1,"keep_runs":1},"workflows":{"adopted":{"keep_runs":1}}}),
    );
    let root = fx.path();
    let runs = (0..12).map(|i| run(root, i)).collect::<Vec<_>>();
    fs::write(runs[1].join("KEEP"), "").unwrap();
    change(&runs[2], "keep", json!(true));
    change(&runs[3], "status", json!("running"));
    change(
        &runs[3],
        "node",
        json!({"hostname":"local","pid":std::process::id()}),
    );
    fs::write(runs[4].join("meta.json"), "{").unwrap();
    for i in [5, 11] {
        fs::write(runs[i].join("ADOPTED"), "").unwrap();
    }
    change(&runs[6], "ended_at", json!("2126-01-01T00:00:00Z"));
    let lock = fs::File::open(&runs[7]).unwrap();
    lock.lock().unwrap();
    let outside = run(root, 30);
    fs::rename(&outside, root.join("outside")).unwrap();
    symlink(root.join("outside"), &outside).unwrap();
    let prune = || {
        let mut c = cli(root);
        c.env("TATBOT_RUN_ID", id(8)).args(["prune", "demo"]);
        c
    };
    let dry = prune().output().unwrap();
    assert!(dry.status.success(), "{dry:?}");
    assert!(runs.iter().all(|r| r.is_dir()));
    assert!(String::from_utf8_lossy(&dry.stderr).contains("WOULD remove"));
    assert!(!root.join("logs/index.jsonl").exists());
    let bad = prune().arg("--y").output().unwrap();
    assert_eq!(bad.status.code(), Some(2), "{bad:?}");
    let yes = prune().arg("--yes").output().unwrap();
    assert!(yes.status.success(), "{yes:?}");
    for (i, path) in runs.iter().enumerate() {
        assert_eq!(path.is_dir(), ![0, 5, 9].contains(&i), "{i}: {yes:?}")
    }
    assert!(outside.join("console.log").is_file());
    let index = fs::read_to_string(root.join("logs/index.jsonl")).unwrap();
    assert_eq!(index.lines().count(), 3);
    let shown = cli(root).args(["show", &id(0)]).output().unwrap();
    let text = String::from_utf8_lossy(&shown.stdout);
    assert!(
        text.contains("retention") && text.contains("started_at"),
        "{shown:?}"
    );
}
