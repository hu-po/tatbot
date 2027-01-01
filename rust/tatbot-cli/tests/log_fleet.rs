//! Read fixtures behind fake SSH, with no Python interpreter or active fleet.
#![cfg(target_os = "linux")]
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::Path,
    process::Command,
};
use tempfile::TempDir;

fn fixture() -> TempDir {
    let fx = TempDir::new().unwrap();
    let root = fx.path();
    fs::create_dir_all(root.join("config")).unwrap();
    fs::create_dir_all(root.join("scripts/lib")).unwrap();
    for file in [
        "scripts/tatbot-logs",
        "scripts/lib/tatbot_runlog.py",
        "scripts/tatbot",
    ] {
        fs::write(root.join(file), "").unwrap()
    }
    fs::write(
        root.join("config/nodes.json"),
        r#"{
 "local":{"roles":["lab"]},
 "second":{"roles":["ros"],"ssh":"arm-test","checkout":"~/a checkout"},
 "first":{"roles":["compute"],"ssh":"test-agent"},
 "retired":{"roles":[],"ssh":"off"}
 }"#,
    )
    .unwrap();
    fs::create_dir_all(root.join("logs")).unwrap();
    fs::write(root.join("logs/index.jsonl"),r#"{"node":"local","run_id":"20260101T120001Z-local-abcd","workflow":"ros-cli","status":"ok"}
"#).unwrap();
    for name in ["timeout", "tail"] {
        symlink(format!("/usr/bin/{name}"), root.join(name)).unwrap()
    }
    for (name, script) in [
        (
            "ssh",
            r#"#!/bin/sh
echo "$*" >> "$HOME/transports"
case "$8" in
  off) exit 42 ;;
  arm-test) node=second ;;
  test-agent) node=first; [ -z "$FAIL" ] || exit "$FAIL" ;;
  *) exit 47 ;;
esac
case "$9" in
  *"scripts/tatbot logs root"*) echo /overlay/logs ;;
  *"scripts/tatbot logs show"*) echo "$node remote record" ;;
  *"scripts/tatbot logs list"*"--json"*) echo "[{\"node\":\"$node\"}]" ;;
  *"scripts/tatbot logs list"*) echo "$node remote runs" ;;
  *) exit 40 ;;
esac
"#,
        ),
        (
            "rsync",
            r#"#!/bin/sh
echo "$*" > "$HOME/copy"
"#,
        ),
    ] {
        let path = root.join(name);
        fs::write(&path, script).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fx
}
fn logs(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tatbot-cli"));
    cmd.env("HOME", root)
        .env("TATBOT_REPO", root)
        .env("TATBOT_LOG_ROOT", root.join("logs"))
        .env("TATBOT_NODE", "local")
        .env_remove("TATBOT_LOG_LOCAL")
        .env_remove("TATBOT_NODES")
        .env_remove("FAIL")
        .env("PATH", root)
        .arg("logs");
    cmd
}

#[test]
fn show_and_fetch_use_the_owner_until_its_copy_is_local() {
    let fx = fixture();
    let root = fx.path();
    let id = "20260101T120001Z-second-abcd";
    let p = logs(root).args(["show", id]).output().unwrap();
    assert_eq!(p.stdout, b"second remote record\n", "{p:?}");
    let p = logs(root).args(["fetch", id]).output().unwrap();
    assert!(p.status.success(), "{p:?}");
    let cmd = fs::read_to_string(root.join("copy")).unwrap();
    assert!(cmd.contains("--bwlimit=5000") && cmd.contains("--exclude=*.rrd"));
    assert!(cmd.contains(&format!("arm-test:/overlay/logs/*/{id}*/")));
    fs::remove_file(root.join("transports")).unwrap();
    let dir = root.join("logs/.remote/second").join(id);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("console.log"), "one\ntwo\n").unwrap();
    let p = logs(root)
        .args(["show", id, "--tail", "1"])
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&p.stdout).ends_with("\ntwo\n"),
        "{p:?}"
    );
    let p = logs(root).args(["tail", id, "-n", "1"]).output().unwrap();
    assert_eq!(p.stdout, b"two\n");
    assert!(!root.join("transports").exists());
}
