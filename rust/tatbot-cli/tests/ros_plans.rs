//! ROS plan and launch parity against a recorder in a checkout without the Python CLI.
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

const WORKER: &str = "scripts/lib/tatbot_cli/tatbot_ros.py";

fn fixture() -> TempDir {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    for verb in tatbot_cli::registry::all_verbs() {
        if matches!(verb.noun, "ros" | "logs") {
            for rel in verb.wraps {
                let file = root.join(rel);
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(file, "").unwrap();
            }
        }
    }
    fs::create_dir_all(root.join("config/profiles")).unwrap();
    fs::write(root.join("config/profiles/lab.json"),json!({"schema":1,"name":"lab","hardware":true,"driver":{"backend":"xarm","xarm_ip":"192.0.2.99","estop_device":"/dev/ttyACM0"},"arm":{"model":"xarm7","dof":7,"limits":{"source":"controller"},"provenance":"synthetic test fixture"}}).to_string()).unwrap();
    fs::write(
        root.join("config/arms.json"),
        serde_json::to_string_pretty(&json!({
            "schema": "tatbot.arms/2",
            "arms": {
                "xarm": {
                    "model": "xarm7",
                    "control_role": "ros",
                    "profile_ip_field": "xarm_ip",
                    "workspace_section": "xarm",
                    "urdf_prefix": "xarm"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::create_dir_all(root.join("config/tools")).unwrap();
    fs::write(root.join("config/tools/example.yaml"), "tool_id: example\n").unwrap();
    fs::write(
        root.join("config/workspace.yaml"),
        "xarm:\n  tool_id: example\n",
    )
    .unwrap();
    fs::create_dir_all(root.join(WORKER).parent().unwrap()).unwrap();
    fs::write(
        root.join(WORKER),
        r#"import json, sys
print(json.dumps(sys.argv[1:]))
if sys.argv[1] == "--dry-run":
    print("worker diagnostic", file=sys.stderr)
    sys.exit(3)
"#,
    )
    .unwrap();
    dir
}

#[cfg(unix)]
fn mock_ssh(root: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(
        root.join("config/nodes.json"),
        json!({
            "mock":{"roles":["ros"],"ssh":"arm-fixture"},
            "other":{"roles":["ros-sim"],"ssh":"sim-fixture"},
            "fixture":{"roles":[]}
        })
        .to_string(),
    )
    .unwrap();
    let stack = root.join("ros/tatbot_bringup/config/stack.yaml");
    fs::create_dir_all(stack.parent().unwrap()).unwrap();
    fs::write(stack, "arms: [xarm]\n").unwrap();
    let ssh = root.join("ssh");
    fs::write(&ssh,r#"#!/bin/sh
printf '%s\n' "$*" >> "$HOME/ssh.log"
if [ -n "$FAIL" ]; then echo "unavailable" >&2; exit "$FAIL"; fi
case "$6" in
  true) exit 0 ;;
  *"client status"*) printf '%s\n' 'unit:stack=active' 'client={"safety":{"xarm":{"controller_error":1.0}}}' 'turn={"holder":"mine","until_s":61}' 'now_s=60' 'registration_watch={"updated_ns":56000000000}' ;;
  *"--reported"*) printf '%s\n' '{"stop":true}' ;;
  *"tatbot_calib chain"*) echo 'diagnostic' >&2; echo '{"ok":false}' ;;
  *) echo "received $6" ;;
esac
"#).unwrap();
    fs::set_permissions(ssh, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(root.join(WORKER), "raise AssertionError()").unwrap();
    fs::copy(
        root.join("config/profiles/lab.json"),
        root.join("config/profiles/tatbot.json"),
    )
    .unwrap();
    fs::write(root.join("scripts/lib/tatbot_cli/arm_stop.py"), "").unwrap();
}

#[cfg(unix)]
fn remote(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tatbot-cli"));
    cmd.env("HOME", root)
        .env("TATBOT_REPO", root)
        .env("TATBOT_NODE", "fixture")
        .env("TATBOT_PROFILE", "lab")
        .env("TATBOT_ROS_NODE", "mock")
        .env_remove("TATBOT_ROS_LANE")
        .env_remove("TATBOT_ROS_ROOT")
        .env("TATBOT_LOG_ROOT", root.join("logs"))
        .env("PATH", root)
        .env_remove("FAIL");
    cmd
}

#[cfg(unix)]
#[test]
fn sim_lane_cannot_fall_back_to_the_live_owner() {
    let fx = fixture();
    let root = fx.path();
    mock_ssh(root);
    let cancel = || {
        let mut cmd = remote(root);
        cmd.args(["ros", "cancel"]);
        cmd
    };
    assert_eq!(
        cancel()
            .env("TATBOT_ROS_LANE", "40")
            .status()
            .unwrap()
            .code(),
        Some(2)
    );
    assert_eq!(
        cancel()
            .env("TATBOT_ROS_LANE", "1")
            .status()
            .unwrap()
            .code(),
        Some(4)
    );
    assert!(!root.join("ssh.log").exists());
    let result = cancel()
        .env_remove("TATBOT_ROS_NODE")
        .env("TATBOT_ROS_LANE", "1")
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let calls = fs::read_to_string(root.join("ssh.log")).unwrap();
    assert!(calls.contains("sim-fixture true"));
    assert!(calls.contains("tatbot-ros-sim/1/repo/containers/ros-sim/run.sh exec"));
    assert!(calls.contains("client cancel"));
    assert!(!calls.contains("arm-fixture"));
    let failed = cancel().env("FAIL", "1").output().unwrap();
    assert_eq!(failed.status.code(), Some(5));
}

#[cfg(target_os = "linux")]
#[test]
fn two_clients_competing_on_one_remote_turn_get_one_owner() {
    let fx = fixture();
    let root = fx.path();
    mock_ssh(root);
    fs::write(
        root.join("ssh"),
        "#!/bin/sh\n[ \"$5\" = arm-fixture ] || exit 255\nexec /bin/sh -c \"$6\"\n",
    )
    .unwrap();
    fs::create_dir_all(root.join("tatbot-ros")).unwrap();
    let session = |name: &str| {
        let mut cmd = remote(root);
        cmd.env("PATH", format!("{}:/usr/bin:/bin", root.display()))
            .env("TATBOT_LOG_ROOT", root.join("logs"))
            .args([
                "--json",
                "ros",
                "turn",
                "take",
                "it's a test\n$HOME; > file",
                "--as",
                name,
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    };
    let mut clients =
        [session("first"), session("second")].map(|child| child.wait_with_output().unwrap());
    clients.sort_by_key(|r| r.status.code());
    assert_eq!(clients[0].status.code(), Some(0), "{clients:?}");
    assert_eq!(clients[1].status.code(), Some(6), "{clients:?}");
    let correct: Value =
        serde_json::from_slice(&fs::read(root.join("tatbot-ros/turn.json")).unwrap()).unwrap();
    assert_eq!(correct["why"], "it's a test\n$HOME; > file");
    assert_eq!(correct["by"], "fixture");
    for result in clients {
        let row: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(row["turn"], correct);
    }
}

#[cfg(target_os = "linux")]
fn motion_fixture() -> TempDir {
    let fx = fixture();
    let root = fx.path();
    mock_ssh(root);
    fs::create_dir_all(root.join("tatbot-ros")).unwrap();
    for bin in [
        "timeout", "date", "mktemp", "flock", "mv", "tr", "sleep", "rm",
    ] {
        std::os::unix::fs::symlink(format!("/usr/bin/{bin}"), root.join(bin)).unwrap();
    }
    fs::write(root.join("ssh"),r#"#!/bin/sh
[ "$5" = arm-fixture ] || exit 255
case "$6" in
  *"flock -x 9"*) exec /bin/sh -c "$6" ;;
  true) exit 0 ;;
esac
printf '%s\n' "$6" >> "$HOME/steps"
case "$6" in
  *"client touch"*) if [ -n "$WAIT" ]; then while [ ! -f "$HOME/cancelled" ]; do sleep 0.05; done; fi ;;
  *"client cancel"*) echo yes > "$HOME/cancelled"; exit "${CANCEL_CODE:-0}" ;;
  *"client land"*) exit "${LAND_CODE:-0}" ;;
  *"lslocks"*)
    if [ -n "$DEAF_ONCE" ] && [ ! -f "$HOME/asked" ]; then : > "$HOME/asked"; SAFETY="client status exit 124: Error closing session"; fi
    printf '%s\n' 'effective=hardware=real page=fixed' 'driver_lock=held' "client=$SAFETY" ;;
  *"in-cap-"*) echo "$CAP" ;;
  *"client wake"*) echo '{"ok":true,"woken":true}' ;;
esac
"#).unwrap();
    fx
}

#[cfg(target_os = "linux")]
#[test]
fn motion_uses_a_named_turn_and_owner_arguments() {
    let fx = motion_fixture();
    let root = fx.path();
    let cmd = |args: &[&str], name: &str| {
        remote(root)
            .env("TATBOT_RIG_TURN", name)
            .arg("ros")
            .args(args)
            .output()
            .unwrap()
    };
    let held = cmd(&["turn", "take", "testing"], "owner");
    assert!(held.status.success(), "{held:?}");
    let refused = cmd(&["touch"], "other");
    assert_eq!(refused.status.code(), Some(6), "{refused:?}");
    assert!(!root.join("steps").exists());
    for (args, expected) in [
        (
            &["touch", "--start", "1", "-0.00000001", "0"][..],
            "client touch --start 1.0 -0.00000001 0.0",
        ),
        (&["inspect", "--depth-only"], "client inspect --depth-only"),
        (
            &[
                "views",
                "--no-wrist",
                "--overhead",
                "--label",
                "test",
                "--points=-4,0;2,9",
                "--hover-mm=5",
            ],
            "views --out ~/tatbot-logs/ros-views/test --points='-4,0;2,9' --overhead --no-wrist --hover=0.005",
        ),
    ] {
        let result = cmd(args, "owner");
        assert!(result.status.success(), "{result:?}");
        let calls = fs::read_to_string(root.join("steps")).unwrap();
        assert!(calls.contains(expected), "{calls}");
    }
    let invalid = cmd(&["views", "--label", "a b"], "owner");
    assert_eq!(invalid.status.code(), Some(2));
    assert!(root.join("tatbot-ros/turn.json").is_file());
}

#[cfg(target_os = "linux")]
#[test]
fn a_stop_asks_again_when_the_first_question_goes_unanswered() {
    let fx = motion_fixture();
    let root = fx.path();
    let stopped = remote(root)
        .env("TATBOT_RIG_TURN", "fixture")
        .env("DEAF_ONCE", "1")
        .env("SAFETY", r#"{"safety":{"xarm":{"landed":false,"controller_error":false}}}"#)
        .args(["ros", "down"])
        .output()
        .unwrap();
    assert!(stopped.status.success(), "{stopped:?}");
    let calls = fs::read_to_string(root.join("steps")).unwrap();
    assert_eq!(calls.matches("lslocks").count(), 2, "{calls}");
    assert!(calls.find("client land").unwrap() < calls.find("systemctl stop").unwrap());
}

#[cfg(target_os = "linux")]
#[test]
fn stop_checks_the_driver_lock_cap_and_landing_before_stopping() {
    let fx = motion_fixture();
    let root = fx.path();
    let stop = |hold: bool, safety: &str, cap: &str, land: &str| {
        let mut cmd = remote(root);
        cmd.env("TATBOT_RIG_TURN", "fixture")
            .env("SAFETY", safety)
            .env("CAP", cap)
            .env("LAND_CODE", land)
            .args(["ros", "down", "--router"]);
        if hold {
            cmd.arg("--hold");
        }
        cmd.output().unwrap()
    };
    let awake = r#"{"safety":{"xarm":{"landed":false,"controller_error":false}}}"#;
    let fault = r#"{"safety":{"xarm":{"landed":false,"controller_error":true}}}"#;
    assert_eq!(stop(false, "{}", "", "0").status.code(), Some(3));
    assert_eq!(
        stop(true, awake, "in-cap-xarm.json", "0").status.code(),
        Some(3)
    );
    assert_eq!(
        stop(false, fault, "in-cap-xarm.json", "0").status.code(),
        Some(3)
    );
    assert_eq!(stop(false, awake, "", "3").status.code(), Some(1));
    assert!(
        !fs::read_to_string(root.join("steps"))
            .unwrap()
            .contains("systemctl stop")
    );
    let stopped = stop(false, awake, "", "0");
    assert!(stopped.status.success(), "{stopped:?}");
    let calls = fs::read_to_string(root.join("steps")).unwrap();
    assert!(
        calls.rfind("client land").unwrap()
            < calls
                .find("systemctl stop tatbot-ros.service tatbot-ros-router.service")
                .unwrap()
    );
    let log = fs::read_to_string(root.join("logs/ros-cli/latest/console.log")).unwrap();
    assert!(log.contains("client land"));
}

#[cfg(target_os = "linux")]
#[test]
fn interrupted_touch_cancels_the_remote_goal_and_waits() {
    use std::{
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };
    for (signal, code, expected) in [("-TERM", "0", 130), ("-INT", "1", 1)] {
        let fx = motion_fixture();
        let root = fx.path();
        let child = remote(root)
            .env("TATBOT_RIG_TURN", "test")
            .env("WAIT", "1")
            .env("CANCEL_CODE", code)
            .args(["ros", "touch"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let started = Instant::now();
        let touches = || fs::read_to_string(root.join("steps")).is_ok_and(|s| s.contains("client touch"));
        while !touches() && started.elapsed() < Duration::from_secs(4) {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            Command::new("kill")
                .args([signal, &child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        let result = child.wait_with_output().unwrap();
        assert_eq!(result.status.code(), Some(expected), "{result:?}");
        assert!(root.join("cancelled").exists());
    }
}

#[cfg(target_os = "linux")]
fn draw_fixture() -> TempDir {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let fx = motion_fixture();
    let root = fx.path();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let bridge = "scripts/lib/tatbot_cli/program_contract.py";
    let _ = fs::remove_file(root.join(bridge));
    symlink(repo.join(bridge), root.join(bridge)).unwrap();
    let python3 = std::env::var_os("PATH")
        .and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join("python3"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/bin/python3"));
    symlink(python3, root.join("python3")).unwrap();
    let program = Command::new("python3")
        .env(
            "PYTHONPATH",
            format!(
                "{}/scripts/tests:{}/python/tatbot_contracts/src",
                repo.display(),
                repo.display()
            ),
        )
        .args([
            "-B",
            "-c",
            "import json,ros_program_fixtures; print(json.dumps(ros_program_fixtures.program()))",
        ])
        .output()
        .unwrap();
    assert!(program.status.success(), "{program:?}");
    fs::write(root.join("drawing file.json"), program.stdout).unwrap();
    fs::create_dir_all(root.join("test-ros/repo/config/tools")).unwrap();
    fs::create_dir_all(root.join("test-ros/calib")).unwrap();
    fs::write(
        root.join("test-ros/repo/config/workspace.yaml"),
        "xarm:\n  tool_id: example\n  pen_tip_offset_x: 0.0\n  pen_tip_offset_y: 0.0\n  pen_tip_offset_z: 0.07\n",
    )
    .unwrap();
    fs::write(
        root.join("test-ros/repo/config/tools/replacement.yaml"),
        "schema_version: 2\ntool_id: replacement\nkind: pen\ndisplay_name: Replacement\nprompt_phrase: replacement\nprofile: [[0.0, 0.01], [0.07, 0.001]]\n",
    )
    .unwrap();
    fs::write(
        root.join("test-ros/calib/cartridge-xarm.json"),
        json!({
            "schema": "tatbot.cartridge-fit/1",
            "arm": "xarm",
            "tool_id": "replacement",
            "instance": "box 1",
            "fitted_utc": "2026-12-29T10:00:00Z",
            "tips": {
                "replacement": {
                    "utc": "2026-12-28T10:00:00Z",
                    "source": "fixture",
                    "restored_utc": "2026-12-29T10:00:00Z",
                    "section": {
                        "pen_tip_offset_x": 0.0,
                        "pen_tip_offset_y": 0.0,
                        "pen_tip_offset_z": 0.07
                    }
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        root.join("test-ros/calib/station-touch-xarm.json"),
        json!({
            "tool_id": "replacement",
            "tcp_m": [0.0, 0.0, 0.07],
            "measured_utc": "2026-12-29T10:00:00Z",
            "height_source": "camera"
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        root.join("test-ros/env.sh"),
        "export TATBOT_REPO=\"$HOME/test-ros/repo\"",
    )
    .unwrap();
    for (name, script) in [
        (
            "ssh",
            r#"#!/bin/sh
[ "$5" = arm-fixture ] || exit 255
case "$6" in
    *"flock -x 9"*) exec /bin/sh -c "$6" ;;
    *"swap.json"*) echo '{"tool":"replacement","op":"s0002","run_id":"fixture-owner-id"}'; exit 0 ;;
    *"tatbot.records/1"*)
        [ "$TATBOT_REPO" = "$HOME" ] && [ "$TATBOT_NODE" = fixture ] && [ "$TATBOT_PROFILE" = lab ] && [ "$TATBOT_EE_TOOL" = replacement ] || exit 49
        echo "$6" >> "$HOME/calls"
        PATH=/usr/bin:/bin exec /bin/bash -c "$6" ;;
    *"tatbot_cli.ros_cartridge "*)
        [ "$TATBOT_REPO" = "$HOME" ] && [ "$TATBOT_NODE" = fixture ] && [ "$TATBOT_PROFILE" = lab ] && [ "$TATBOT_EE_TOOL" = replacement ] || exit 49
        echo "$6" >> "$HOME/calls"
        echo '{"ok":true,"changed":false,"tip":{"state":"restored","source":"fixture"}}'; exit 0 ;;
    *"pgrep -af"*) echo "$BUSY"; exit 0 ;;
    *"lslocks"*) echo "effective=hardware=real page=fixed"; echo 'client={"safety":{"xarm":{"landed":true}}}'; exit 0 ;;
    *"client "*|*"mkdir -p"*|true) exec /bin/bash -c "$6" ;;
esac
exit 44
"#,
        ),
        (
            "scp",
            r#"#!/bin/sh
[ "$3" = BatchMode=yes ] || exit 45
/bin/cp "$4" "$HOME/${5#arm-fixture:}"
"#,
        ),
        (
            "test-ros/install/tatbot_session/lib/tatbot_session/client",
            r#"#!/bin/sh
echo "client $*" >> "$HOME/calls"
case "$1" in
  wake) echo '{"ok":true,"woken":true}' ;;
  draw) [ -f "$2" ] || exit 47
    echo "run_start  fixture-owner-id 1 ops"
    if [ "$MOCK_SWAP" = yes ] && [ ! -e "$HOME/swapped" ]; then
        : > "$HOME/swapped"
        exit 10
    fi
    echo "[arm] op_done s0003"
    echo "run_end  fixture-owner-id: complete"
    exit "${DRAW_CODE:-0}" ;;
  land) echo '{"ok": true, "landed": ["xarm"]}' ;;
  inspect) exit 0 ;;
  *) exit 48 ;;
esac
"#,
        ),
    ] {
        let file = root.join(name);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, script).unwrap();
        fs::set_permissions(file, fs::Permissions::from_mode(0o755)).unwrap();
    }
    symlink("/usr/bin/mkdir", root.join("mkdir")).unwrap();
    fx
}

#[cfg(target_os = "linux")]
fn draw(root: &Path) -> Command {
    let mut cmd = remote(root);
    cmd.env("TATBOT_RIG_TURN", "draw-fixture")
        .env("TATBOT_ROS_ROOT", "~/test-ros")
        .env_remove("BUSY")
        .env_remove("DRAW_CODE")
        .current_dir(root)
        .args(["ros", "draw", "drawing file.json"]);
    cmd
}

#[cfg(target_os = "linux")]
#[test]
fn draw_records_a_swap_and_resumes_the_same_owner_run() {
    let fx = draw_fixture();
    let root = fx.path();
    fs::write(
        root.join("config/tools/replacement.yaml"),
        "tool_id: replacement\n",
    )
    .unwrap();
    let p = draw(root)
        .args(["--no-hop", "--ee-tool", "example"])
        .env("MOCK_SWAP", "yes")
        .output()
        .unwrap();
    assert!(p.status.success(), "{p:?}");
    let calls = fs::read_to_string(root.join("calls")).unwrap();
    assert!(
        calls.contains("tatbot_cli.ros_cartridge fit replacement"),
        "{calls}"
    );
    assert!(calls.contains("tatbot.records/1"), "{calls}");
    assert!(!calls.contains("tatbot_cli.ros_cartridge status"), "{calls}");
    assert!(calls.contains("--run-id fixture-owner-id"), "{calls}");
    assert_eq!(calls.matches("client draw ").count(), 2);
    assert_eq!(calls.matches("client land").count(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn draw_follows_its_session_and_lands_on_failure() {
    let fx = draw_fixture();
    let root = fx.path();
    let busy = draw(root)
        .env("BUSY", "123 tatbot_session client touch")
        .output()
        .unwrap();
    assert_eq!(busy.status.code(), Some(6), "{busy:?}");
    assert!(!root.join("logs").exists());
    let first = draw(root)
        .args(["--rehearse", "--standoff-mm", "5"])
        .output()
        .unwrap();
    assert!(first.status.success(), "{first:?}");
    let log = fs::read_to_string(root.join("logs/ros-cli/latest/console.log")).unwrap();
    assert!(log.contains("run_start  fixture-owner-id 1 ops"), "{log}");
    let calls = fs::read_to_string(root.join("calls")).unwrap();
    assert!(calls.contains("client wake"));
    assert!(!calls.contains("client inspect"));
    assert!(calls.ends_with("client land\n"));
    let path = root.join("logs/ros-cli/latest");
    let record: Value = serde_json::from_slice(&fs::read(path.join("meta.json")).unwrap()).unwrap();
    let staged: Value =
        serde_json::from_slice(&fs::read(path.join("program.json")).unwrap()).unwrap();
    assert_eq!(staged["resources"][0]["pen_mode"], "hover");
    assert_eq!(staged["resources"][0]["hover_height_m"], 0.005);
    assert_eq!(record["status"], "ok");
    assert_eq!(record["cmd"]["argv"][2], "--child");
    let second = draw(root)
        .env("DRAW_CODE", "3")
        .args(["--resume", record["run_id"].as_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(3), "{second:?}");
    let calls = fs::read_to_string(root.join("calls")).unwrap();
    assert!(calls.contains("--run-id fixture-owner-id"));
    assert_eq!(calls.matches("client land").count(), 2);
    assert!(!calls.contains("client inspect"));
}

#[cfg(target_os = "linux")]
#[test]
fn invalid_program_never_reaches_an_owner_and_dry_runs_do_not_stage() {
    let fx = draw_fixture();
    let root = fx.path();
    let preview = draw(root)
        .args(["--dry-run", "--json", "--trim-mm=-1", "--ends", "stop"])
        .output()
        .unwrap();
    assert!(preview.status.success(), "{preview:?}");
    let report: Value = serde_json::from_slice(&preview.stdout).unwrap();
    let notes = report["notes"].to_string();
    assert!(
        notes.contains("client draw")
            && notes.contains("client land")
            && notes.contains("-1.00 mm"),
        "{notes}"
    );
    assert!(!root.join("logs").exists());
    assert!(!root.join("tatbot-ros/turn.json").exists());
    fs::write(
        root.join("drawing file.json"),
        r#"{"format":"tatbot-program","version":2,"version":2}"#,
    )
    .unwrap();
    let result = draw(root).output().unwrap();
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert!(
        String::from_utf8_lossy(&result.stdout).contains("duplicate"),
        "{result:?}"
    );
    assert!(!root.join("test-ros/inbox").exists());
    assert!(!root.join("calls").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn human_substrate_skips_inspection_by_default_and_hold_is_explicit() {
    let fx = draw_fixture();
    let root = fx.path();
    let path = root.join("drawing file.json");
    let mut doc: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    doc["substrate"] = json!("human_skin");
    fs::write(&path, doc.to_string()).unwrap();
    let result = draw(root).args(["--no-wake", "--detach"]).output().unwrap();
    assert!(result.status.success(), "{result:?}");
    let ended = remote(root)
        .args(["ros", "draw", "--wait=5"])
        .output()
        .unwrap();
    assert!(ended.status.success(), "{ended:?}");
    let calls = fs::read_to_string(root.join("calls")).unwrap();
    assert!(calls.ends_with("client land\n"));
    assert!(!calls.contains("client wake") && !calls.contains("client inspect"));
    let next = draw(root).args(["--inspect", "--hold"]).output().unwrap();
    assert!(next.status.success(), "{next:?}");
    let calls = fs::read_to_string(root.join("calls")).unwrap();
    assert_eq!(calls.matches("client land").count(), 1);
    assert!(calls.ends_with("client inspect --no-rest\n"));
}

#[cfg(target_os = "linux")]
fn deploy_fixture() -> TempDir {
    use std::os::unix::fs::PermissionsExt;
    let fx = motion_fixture();
    let root = fx.path();
    for (name, content) in [
        (
            "ros/tatbot_bringup/scripts/env.sh.in",
            "root=\"@ROOT@\" domain=@DOMAIN@ port=\"@PORT@\"",
        ),
        ("ros/tatbot_session/package.xml", ""),
        ("ros/tatbot_interfaces/package.xml", ""),
        ("config/palette_load.yaml", ""),
        ("tatbot-logs/vision/arm-registration-demo-current.json", ""),
        ("tatbot-logs/vision/arm-registration-unadopted.json", ""),
    ] {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }
    for (name, script) in [
        (
            "git",
            r#"#!/bin/sh
case "$3" in
  ls-files) printf 'ros/tatbot_session/package.xml\0config/palette_load.yaml\0' ;;
  rev-parse) echo abcd ;;
esac
"#,
        ),
        (
            "rsync",
            r#"#!/bin/sh
echo "$*" >> "$HOME/sync"
case "$*" in
  *"--itemize-changes"*) echo ">f+++++++++ ros/tatbot_session/client.py" ;;
esac
"#,
        ),
        (
            "ssh",
            r#"#!/bin/sh
[ "$5" = arm-fixture ] || exit 255
case "$6" in
  *"flock -x 9"*) exec /bin/sh -c "$6" ;;
esac
printf '%s\n' "$6" >> "$HOME/steps"
/bin/bash -n -c "$6" || exit 42
case "$6" in
  *"cat > "*"/env.sh") /bin/cat > "$HOME/env" ;;
  *"cat > "*"/repo/REVISION") /bin/cat > "$HOME/revision" ;;
  *"CMakeCache.txt"*) echo "installed $PENDING" ;;
  *"pgrep -af"*) echo "$BUSY" ;;
  *"colcon build"*) exit "${BUILD_CODE:-0}" ;;
esac
"#,
        ),
    ] {
        let path = root.join(name);
        fs::write(&path, script).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fx
}

#[cfg(target_os = "linux")]
#[test]
fn deploy_preserves_owner_files_and_resumes_interrupted_builds() {
    let fx = deploy_fixture();
    let root = fx.path();
    let deploy = || {
        let mut cmd = remote(root);
        cmd.env("TATBOT_RIG_TURN", "test")
            .env("PENDING", "tatbot_driver")
            .args(["ros", "deploy"]);
        cmd
    };
    let preview = deploy().arg("--dry-run").output().unwrap();
    assert!(preview.status.success(), "{preview:?}");
    assert!(!root.join("steps").exists());
    let synced = deploy().arg("--no-build").output().unwrap();
    assert!(synced.status.success(), "{synced:?}");
    let sync = fs::read_to_string(root.join("sync")).unwrap();
    assert!(
        sync.contains("--filter=P /config/palette_load.yaml --exclude=/config/palette_load.yaml")
    );
    assert!(sync.contains("--ignore-existing"));
    assert!(sync.contains("--update") && sync.contains("demo-current.json"));
    assert!(!sync.contains("unadopted"));
    assert_eq!(
        fs::read_to_string(root.join("revision")).unwrap(),
        "abcd\ndirty=0\n"
    );
    assert!(!fs::read_to_string(root.join("env")).unwrap().contains('@'));
    let steps = || fs::read_to_string(root.join("steps")).unwrap();
    assert!(steps().contains(".build-pending"));
    assert!(!steps().contains("colcon build"));
    let fail = deploy().env("BUILD_CODE", "1").output().unwrap();
    assert!(!fail.status.success(), "{fail:?}");
    let built = deploy().output().unwrap();
    assert!(built.status.success(), "{built:?}");
    let lines = steps();
    let build = lines.lines().find(|s| s.contains("colcon build")).unwrap();
    assert!(build.contains("echo tatbot_driver tatbot_session > "));
    assert!(build.contains("--packages-above tatbot_driver tatbot_session"));
    assert!(build.ends_with(".build-pending") && build.contains("&& rm -f"));
    // Once, after the build that passed: neither --no-build nor a failed build reaches it.
    let prune: Vec<_> = lines.lines().filter(|s| s.contains("-xtype l -print -delete")).collect();
    assert_eq!(prune.len(), 1, "{lines}");
    assert!(prune[0].contains("tatbot-ros/install") && lines.rfind(prune[0]) > lines.rfind(build));
}

#[cfg(target_os = "linux")]
#[test]
fn deploy_refuses_to_replace_install_under_active_arm_client() {
    let fx = deploy_fixture();
    let root = fx.path();
    for pending in ["tatbot_interfaces", "migrated:tatbot_driver", "ALL"] {
        let result = remote(root)
            .env("TATBOT_RIG_TURN", "test")
            .env("PENDING", pending)
            .env("BUSY", "23 tatbot_session client draw")
            .args(["ros", "deploy"])
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(6), "{result:?}");
    }
    let steps = fs::read_to_string(root.join("steps")).unwrap();
    assert!(!steps.contains("systemctl stop") && !steps.contains("colcon build"));
}

#[cfg(target_os = "linux")]
fn start_fixture() -> TempDir {
    let fx = motion_fixture();
    let root = fx.path();
    fs::write(
        root.join("config/nodes.json"),
        json!({
           "mock":{"roles":["ros"],"ssh":"arm-fixture"},
           "other":{"roles":["ros-sim"],"ssh":"sim-fixture"},
           "relay":{"roles":["relay"],"lan":"relay.example"},
           "desk":{"roles":["station"],"lan":"desk.example"},
           "fixture":{"roles":[]}
        })
        .to_string(),
    )
    .unwrap();
    fs::write(root.join("ros/tatbot_bringup/config/stack.yaml"),"arms: [xarm]\nhardware: mock\nestop: {source: udp}\npage: {source: fixed}\nmachine: {switch: sim}\non_rig: {machine: {switch: pi}}\nkeypad: {port: 3}").unwrap();
    fs::write(
        root.join("config/tools/example.yaml"),
        "tool_id: example\nkind: marker\n",
    )
    .unwrap();
    fs::write(root.join("config/palette_geometry.json"),json!({"palettes":{
 "seed":{"serves":["marker"],"relay":{"role":"unknown","estop":"usb","probe":"usb","probe_touched":"low"}},
 "owner":{"serves":["pen"],"relay":{"role":"relay","estop":"usb","probe":"usb","probe_touched":"low","machine":"gpio"}}
 }}).to_string()).unwrap();
    let ws = root.join("tatbot-ros");
    fs::create_dir_all(ws.join("calib")).unwrap();
    fs::write(root.join("config/palette.yaml"),"sizes:\n  small:\n    diameter_m: 0.01\n    height_m: 0.01\n    wall_m: 0.001\n    capacity_ul: 452.4\nslots:\n  inkcap_small_1:\n    size: small\n").unwrap();
    fs::write(
        root.join("config/palette_load.yaml"),
        "# test\nschema_version: 1\nslots: {}\n",
    )
    .unwrap();
    fs::write(root.join("config/inks.yaml"), "red:\n  rgb: [255,0,0]\n").unwrap();
    fs::write(
        ws.join("calib/palette.json"),
        json!({"schema":"tatbot.palette-fit/1","revision":"owner","fitted_utc":"test"}).to_string(),
    )
    .unwrap();
    fs::create_dir_all(ws.join("repo")).unwrap();
    std::os::unix::fs::symlink(root.join("config"), ws.join("repo/config")).unwrap();
    fs::write(
        ws.join("env.sh"),
        "export TATBOT_REPO=$HOME/tatbot-ros/repo",
    )
    .unwrap();
    fs::write(
        root.join("ssh"),
        r#"#!/bin/sh
case "$6" in *"flock -x 9"*) exec /bin/sh -c "$6" ;; esac
echo "$5 $6" >> "$HOME/steps"
/bin/bash -n -c "$6" || exit 42
case "$6" in
 *"tatbot.records/1"*|*"stage="*) PATH=/usr/bin:/bin exec /bin/bash -c "$6" ;;
 *"pgrep -af"*) echo "$BUSY" ;;
 "python3 - "*) /bin/cat >/dev/null; echo "{\"stop\":\"$STOP\"}" ;;
 *"lslocks"*) echo "effective=hardware=real"; echo "driver_lock=held"; echo "client=$SAFETY" ;;
 *"cat > "*"/stack.env") /bin/cat > "$HOME/stack.env" ;;
 *"client status"*) if [ -z "$REASON" ];then echo '{"safety":{"xarm":{"landed":true}}}';fi ;;
 *"journalctl"*) echo "exited=$REASON" ;;
 *"tatbot-ci-job"*) echo "$LANE" ;;
esac
"#,
    )
    .unwrap();
    fx
}

#[cfg(target_os = "linux")]
#[test]
fn startup_keeps_stop_and_busy_refusals_and_reads_the_owner_palette() {
    let fx = start_fixture();
    let root = fx.path();
    let start = || {
        let mut cmd = remote(root);
        cmd.env("TATBOT_RIG_TURN", "test")
            .env("STOP", "released")
            .env("BUSY", "")
            .env("REASON", "")
            .env("SAFETY", r#"{"safety":{"xarm":{"landed":false}}}"#)
            .args(["ros", "up", "--hardware", "real", "--probe"]);
        cmd
    };
    let busy = start()
        .env(
            "BUSY",
            "27 /install/tatbot_session/lib/tatbot_session/client touch",
        )
        .arg("--hold")
        .output()
        .unwrap();
    assert_eq!(busy.status.code(), Some(6), "{busy:?}");
    let stopped = start().env("STOP", "pressed").output().unwrap();
    assert_eq!(stopped.status.code(), Some(3), "{stopped:?}");
    assert!(String::from_utf8_lossy(&stopped.stdout).contains("red button"));
    let missing = start().env("SAFETY", "").output().unwrap();
    assert_eq!(missing.status.code(), Some(3), "{missing:?}");
    assert!(!root.join("stack.env").exists());
    let started = start().output().unwrap();
    assert!(started.status.success(), "{started:?}");
    let data = fs::read_to_string(root.join("stack.env")).unwrap();
    assert_eq!(
        data,
        "TATBOT_ROS_ARGS=hardware:=real estop_relay_addr:=relay.example probe:=true probe_relay_addr:=relay.example machine_addr:=relay.example keypad_from:=desk.example\nTATBOT_ROS_EFFECTIVE=hardware=real estop=udp page=fixed\n"
    );
    let steps = fs::read_to_string(root.join("steps")).unwrap();
    assert!(steps.find("client land").unwrap() < steps.find("systemctl restart").unwrap());
    let stopped = start().env("REASON", "emergency stop").output().unwrap();
    assert_eq!(stopped.status.code(), Some(3), "{stopped:?}");
    let fault = start()
        .env("REASON", "driver unavailable")
        .output()
        .unwrap();
    assert_eq!(fault.status.code(), Some(1), "{fault:?}");
    assert!(String::from_utf8_lossy(&fault.stdout).contains("driver unavailable"));
}

#[cfg(target_os = "linux")]
#[test]
fn sim_start_rejects_wrong_target_and_respects_ci() {
    let fx = start_fixture();
    let root = fx.path();
    let start = |lane: &str, hardware: &str| {
        let mut cmd = remote(root);
        cmd.env_remove("TATBOT_ROS_NODE")
            .env("TATBOT_ROS_LANE", lane)
            .env("LANE", "")
            .args([
                "ros",
                "up",
                "--hardware",
                hardware,
                "--config",
                "/tmp/sim/stack.yaml",
            ]);
        cmd
    };
    for (lane, hardware) in [("", "sim"), ("1", "real"), ("41", "sim")] {
        let p = start(lane, hardware).output().unwrap();
        assert_eq!(p.status.code(), Some(2), "{p:?}");
    }
    assert!(!root.join("steps").exists());
    for (reply, code) in [("busy=ci", 6), ("missing=1", 1), ("", 0)] {
        let p = start("2", "sim").env("LANE", reply).output().unwrap();
        assert_eq!(p.status.code(), Some(code), "{p:?}");
        assert_eq!(root.join("stack.env").exists(), code == 0);
    }
    let data = fs::read_to_string(root.join("stack.env")).unwrap();
    assert!(data.contains(
        "hardware:=sim config:=/tmp/sim/stack.yaml sim_endpoint:=tcp://127.0.0.1:7654 rerun:=false"
    ));
    let steps = fs::read_to_string(root.join("steps")).unwrap();
    assert!(!steps.contains("arm-fixture"));
    assert!(steps.contains("run.sh up") && steps.contains("--mount /tmp/sim"));
}

#[cfg(target_os = "linux")]
#[test]
fn supply_bench_refuses_a_live_stack_and_releases_the_hold_after_a_failed_sweep() {
    let fx = start_fixture();
    let root = fx.path();
    fs::write(
        root.join("config/nodes.json"),
        json!({
            "mock":{"roles":["ros"],"ssh":"arm-fixture"},
            "relay":{"roles":["relay"],"ssh":"relay-fixture","lan":"relay.example"}
        })
        .to_string(),
    )
    .unwrap();
    fs::write(root.join("ssh"),r#"#!/bin/sh
case "$6" in
  *"flock -x 9"*) exec /bin/sh -c "$6" ;;
  true) exit 0 ;;
  *"stack=up"*) echo "stack=$STACK" ;;
  *"machine_hold "*) [ "$5" = arm-fixture ] || exit 41
     echo powered
     read -r text
     echo released >> "$HOME/releases"
     echo off ;;
  *"supply sweep"*) [ "$5" = relay-fixture ] || exit 42
     echo '{"step":{"set_volts":6,"volts_mean":6,"volts_min":5.9,"amps_mean":0.2,"amps_max":0.3,"limited":0,"readings":100,"ripple":null}}'
     exit "$SUPPLY_EXIT" ;;
  *) exit 43 ;;
esac
"#).unwrap();
    let bench = |stack, code| {
        remote(root)
            .env("STACK", stack)
            .env("SUPPLY_EXIT", code)
            .env("TATBOT_RIG_TURN", "bench")
            .args(["ros", "supply", "bench", "--volts", "6"])
            .output()
            .unwrap()
    };
    let busy = bench("up", "0");
    assert_eq!(busy.status.code(), Some(tatbot_cli::EXIT_BUSY), "{busy:?}");
    assert!(!root.join("releases").exists());
    let failed = bench("down", "17");
    assert_eq!(failed.status.code(), Some(17), "{failed:?}");
    assert_eq!(
        fs::read_to_string(root.join("releases")).unwrap(),
        "released\n"
    );
    let ok = bench("down", "0");
    assert!(ok.status.success(), "{ok:?}");
    assert!(String::from_utf8_lossy(&ok.stdout).contains("5.900"));
    assert_eq!(
        fs::read_to_string(root.join("releases")).unwrap(),
        "released\nreleased\n"
    );
    let recorded = fs::read_dir(root.join("logs/ros-cli"))
        .unwrap()
        .flatten()
        .any(|run| run.path().join("bench.jsonl").is_file());
    assert!(recorded);
}
