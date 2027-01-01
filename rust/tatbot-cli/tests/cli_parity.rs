use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;

use serde_json::{Value, json};
use tempfile::TempDir;

static ENV_LOCK: Mutex<()> = Mutex::new(());

use tatbot_cli::{
    EXIT_GATE_REFUSED, EXIT_HW_UNREACHABLE, EXIT_OK, EXIT_WRONG_NODE, run_with_io,
};

fn make_fixture_repo() -> TempDir {
    let dir = TempDir::new().expect("tempdir");
    write_fixture(dir.path());
    dir
}

fn write_fixture(root: &Path) {
    fs::create_dir_all(root.join("config/profiles")).unwrap();
    fs::create_dir_all(root.join("config/tools")).unwrap();
    fs::create_dir_all(root.join("scripts/lib")).unwrap();
    fs::create_dir_all(root.join("ros/tatbot_ink/tatbot_ink")).unwrap();
    fs::write(root.join("scripts/tatbot"), "#!/usr/bin/env bash\n").unwrap();
    fs::write(root.join("scripts/check"), "#!/usr/bin/env bash\n").unwrap();
    fs::write(root.join("scripts/estop_check.py"), "").unwrap();
    fs::write(root.join("scripts/check_tool_sync.py"), "").unwrap();
    fs::write(root.join("scripts/ink.py"), "").unwrap();
    fs::write(root.join("scripts/lib/ink_spec.py"), "").unwrap();
    fs::write(root.join("scripts/lib/tool_spec.py"), "").unwrap();
    fs::write(root.join("ros/tatbot_ink/tatbot_ink/__main__.py"), "").unwrap();
    for rel in [
        "ros/tatbot_bringup/scripts/env.sh.in",
        "scripts/lib/tatbot_cli/arm_stop.py",
        "scripts/lib/tatbot_cli/calib_read.py",
        "scripts/lib/tatbot_cli/program_contract.py",
        "scripts/lib/drawing_python.sh",
        "scripts/lib/drawing_python.py",
    ] {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "").unwrap();
    }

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

    fs::write(
        root.join("config/nodes.json"),
        serde_json::to_string_pretty(&json!({
            "node-ros": {
                "ssh": "user@192.0.2.10",
                "lan": "192.0.2.10",
                "arch": "aarch64",
                "checkout": "~/tatbot",
                "roles": ["ros", "estop"]
            },
            "node-dev": {
                "ssh": "user@192.0.2.20",
                "lan": "192.0.2.20",
                "arch": "x86_64",
                "checkout": "~/tatbot",
                "roles": ["track"]
            },
            "node-bare": {
                "ssh": "user@192.0.2.30",
                "arch": "aarch64",
                "checkout": null,
                "note": "no checkout here",
                "roles": []
            }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        root.join("config/profiles/example.json"),
        serde_json::to_string_pretty(&json!({
            "schema": 1,
            "name": "example",
            "hardware": false,
            "arm": { "model": "xarm7", "dof": 7 }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        root.join("config/profiles/lab.json"),
        serde_json::to_string_pretty(&json!({
            "schema": 1,
            "name": "lab",
            "hardware": true,
            "driver": {
                "backend": "xarm",
                "xarm_ip": "192.0.2.99",
                "estop_device": "/dev/ttyACM0"
            },
            "arm": {
                "model": "xarm7",
                "dof": 7,
                "limits": { "source": "controller" },
                "provenance": "synthetic test fixture"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        root.join("config/tools/test-pen.yaml"),
        "schema_version: 2\ntool_id: test-pen\nprompt_phrase: a test pen\nkind: marker\ndisplay_name: \"Test Marker\"\nprofile: [[0.0, 0.008], [0.095, 0.002]]\nmount: custom-mount\nmass_kg: 0.042\n",
    )
    .unwrap();
    fs::write(
        root.join("config/workspace.yaml"),
        "xarm:\n  tool_id: test-pen\n",
    )
    .unwrap();
    fs::write(
        root.join(".tatbot-deploy.json"),
        serde_json::to_string(&json!({
            "source_commit": "0123456789abcdef0123456789abcdef01234567"
        }))
        .unwrap(),
    )
    .unwrap();
}

fn invoke(repo: &Path, args: &[&str]) -> (i32, String, String) {
    let argv: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(&argv, repo, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).unwrap(),
        String::from_utf8(err).unwrap(),
    )
}

#[test]
fn safety_gates_and_routing_exit_codes() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = make_fixture_repo();
    unsafe {
        std::env::set_var("TATBOT_NODE", "node-ros");
        std::env::set_var("TATBOT_PROFILE", "lab");
    }

    // Exit 3: e-stop override refused
    let (code, _, err) = invoke(
        fx.path(),
        &["ros", "draw", "--json", "--", "--no-estop"],
    );
    assert_eq!(code, EXIT_GATE_REFUSED);
    let doc: Value = serde_json::from_str(err.trim()).unwrap();
    assert_eq!(doc["gate"], "estop_guard");

    // Exit 3: unknown --ee-tool refused
    let (code, _, err) = invoke(
        fx.path(),
        &["ros", "draw", "--ee-tool", "bogus-pen", "--dry-run", "--json"],
    );
    assert_eq!(code, EXIT_GATE_REFUSED);
    let doc: Value = serde_json::from_str(err.trim()).unwrap();
    assert_eq!(doc["gate"], "ee_tool");

    // Exit 3: incomplete hardware profile refused by `profile check`
    let (code, _, _) = invoke(fx.path(), &["profile", "check", "example"]);
    assert_eq!(code, EXIT_GATE_REFUSED);

    // Exit 0: complete hardware profile passes `profile check --json`
    let (code, out, _) = invoke(fx.path(), &["profile", "check", "lab", "--json"]);
    assert_eq!(code, EXIT_OK);
    let doc: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(doc["schema"], "tatbot.profile-check/1");
    assert_eq!(doc["complete"], true);

    // Exit 4: wrong node with --no-hop (both execution and dry-run when fleet is configured)
    unsafe {
        std::env::set_var("TATBOT_NODE", "node-dev");
    }
    for argv in [
        &["ros", "status", "--no-hop", "--json"][..],
        &["ros", "status", "--no-hop", "--dry-run", "--json"][..],
        &["ros", "draw", "my drawings/marker.json", "--ee-tool", "test-pen", "--no-hop", "--dry-run", "--json"][..],
    ] {
        let (code, _, err) = invoke(fx.path(), argv);
        assert_eq!(code, EXIT_WRONG_NODE, "{argv:?}");
        let doc: Value = serde_json::from_str(err.trim()).unwrap();
        assert_eq!(doc["gate"], "node", "{argv:?}");
    }

    // Missing/empty config/nodes.json: non-dry-run --no-hop and explicit --on still refuse exit 4,
    // while --no-hop --dry-run plans locally (public checkout selfcheck parity).
    let empty_fx = make_fixture_repo();
    fs::remove_file(empty_fx.path().join("config/nodes.json")).unwrap();
    for argv in [
        &["ros", "status", "--no-hop", "--json"][..],
        &["ros", "draw", "my drawings/marker.json", "--ee-tool", "test-pen", "--no-hop", "--json"][..],
        &["ros", "status", "--on", "other", "--dry-run", "--json"][..],
    ] {
        let (code, _, err) = invoke(empty_fx.path(), argv);
        assert_eq!(code, EXIT_WRONG_NODE, "empty nodes.json {argv:?}");
        let doc: Value = serde_json::from_str(err.trim()).unwrap();
        assert_eq!(doc["gate"], "node", "empty nodes.json {argv:?}");
    }
    for argv in [
        &["ros", "status", "--no-hop", "--dry-run", "--json"][..],
        &["ros", "draw", "my drawings/marker.json", "--ee-tool", "test-pen", "--no-hop", "--dry-run", "--json"][..],
    ] {
        let (code, out, err) = invoke(empty_fx.path(), argv);
        assert_eq!(code, EXIT_OK, "empty nodes.json dry-run {argv:?}: {err}");
        let plan: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(plan["schema"], "tatbot.cli-plan/2");
    }

    // The backend stages a caller-local file and resolves the ROS target itself.
    let (code, out, _) = invoke(
        fx.path(), &["ros", "draw", "my drawings/marker.json", "--ee-tool", "test-pen", "--dry-run", "--json"],
    );
    assert_eq!(code, EXIT_OK);
    let plan: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(plan["schema"], "tatbot.cli-plan/2");
    assert!(plan["hop"].is_null());
    assert!(plan["cwd"].is_null());
    assert_eq!(plan["kind"], "native");
    assert!(plan["notes"].as_array().unwrap().iter().any(|v| v.as_str().unwrap().contains("arm verb")));
    assert_eq!(plan["tool"]["id"], "test-pen");
    assert_eq!(plan["launch_id"], Value::Null);

    // Exit 5: rig asleep marker refuses motion verbs on local node
    let marker = fx.path().join("rig-state.json");
    fs::write(
        &marker,
        serde_json::to_string(&json!({
            "schema": "tatbot.rig-state/1",
            "state": "asleep",
            "since": "2026-12-28T00:00:00Z",
            "by": "operator",
            "run_id": "test-run"
        }))
        .unwrap(),
    )
    .unwrap();
    unsafe {
        std::env::set_var("TATBOT_NODE", "node-ros");
        std::env::set_var("TATBOT_RIG_STATE", &marker);
    }
    let (code, _, err) = invoke(fx.path(), &["ros", "draw", "--json"]);
    assert_eq!(code, EXIT_HW_UNREACHABLE);
    let doc: Value = serde_json::from_str(err.trim()).unwrap();
    assert_eq!(doc["gate"], "rig");

    unsafe {
        std::env::remove_var("TATBOT_RIG_STATE");
        std::env::remove_var("TATBOT_PROFILE");
        std::env::remove_var("TATBOT_NODE");
    }
}

#[test]
fn setup_selects_an_active_estop_source_without_allowing_overrides() {
    let fx = make_fixture_repo();
    let stack = fx.path().join("ros/tatbot_bringup/config/stack.yaml");
    fs::create_dir_all(stack.parent().unwrap()).unwrap();
    fs::write(
        &stack,
        "arms: [xarm]\nhardware: mock\nestop:\n  source: udp\npage:\n  source: fixed\n",
    )
    .unwrap();
    fs::create_dir_all(fx.path().join("scripts/lib/tatbot_cli")).unwrap();
    fs::write(fx.path().join("scripts/lib/tatbot_cli/arm_stop.py"), "").unwrap();
    fs::write(
        fx.path().join("config/tools/test-pen.yaml"),
        "tool_id: test-pen\nkind: rotary_pen\n",
    )
    .unwrap();
    fs::write(
        fx.path().join("config/palette_geometry.json"),
        json!({
            "palettes": {
                "stock": {
                    "serves": ["rotary_pen"],
                    "relay": {
                        "role": "estop",
                        "estop": "usb",
                        "probe": "usb",
                        "probe_touched": "low",
                        "camera": true
                    }
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    let plan = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tatbot-cli"))
            .env("TATBOT_REPO", fx.path())
            .env("HOME", fx.path())
            .env("TATBOT_NODE", "node-dev")
            .env("TATBOT_PROFILE", "lab")
            .args(["--dry-run", "--json", "ros"])
            .args(args)
            .output().unwrap()
    };
    for args in [
        &["setup", "--no-estop"][..], &["setup", "--estop", "none"],
        &["setup", "--estop=off"], &["setup", "--estop"], &["setup", "--estop="],
        &["setup", "--estop=udp", "--estop", "serial"],
        &["setup", "--estop", "udp", "--no-estop"],
        &["setup", "--", "--estop=udp"], &["draw", "--estop", "udp"],
    ] {
        let out = plan(args);
        assert_eq!(out.status.code(), Some(EXIT_GATE_REFUSED), "{args:?}: {out:?}");
        let err: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(err["gate"], "estop_guard");
    }
    for args in [
        &["setup", "--hardware", "real", "--estop", "udp"][..],
        &["setup", "--estop=serial"],
    ] {
        let out = plan(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
        let selected = args.last().unwrap().rsplit('=').next().unwrap();
        assert_eq!(doc["kind"], "native", "{doc}");
        let notes = doc["notes"].to_string();
        assert!(notes.contains(&format!("estop_source:={selected}")), "{notes}");
        assert!(doc["gates"].as_array().unwrap().contains(&json!(tatbot_cli::registry::GATE_ESTOP)));
    }
}
