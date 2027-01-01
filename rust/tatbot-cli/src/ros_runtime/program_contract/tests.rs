//! Unit-level differential parity tests against `tatbot_contracts.canonical`
//! and `scripts/lib/tatbot_cli/program_contract.py`.
//!
//! Scoped inside `ros_runtime::program_contract` so no internal parser or
//! validator API needs to be exposed from the `tatbot_cli` library crate.

use super::*;
use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_python_canonical_batch(script: &str, stdin: &[u8]) -> Value {
    let repo = repo_root();
    let contracts = repo.join("python/tatbot_contracts/src");
    let mut child = Command::new("python3")
        .args(["-I", "-B", "-c", script, contracts.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 canonical oracle");
    child.stdin.as_mut().unwrap().write_all(stdin).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "python oracle failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("oracle json")
}

fn curved_program() -> Value {
    let points: Vec<Value> = (0..17)
        .map(|i| {
            let x = (i as f64 - 8.0) * 0.001;
            let raw_y =
                (0.004 * (((i as f64 - 8.0) * std::f64::consts::PI / 8.0).sin()) * 1e6).round()
                    / 1e6;
            let y = if raw_y == 0.0 { 0.0 } else { raw_y };
            json!([x, y])
        })
        .collect();
    let mut arc = 0.0_f64;
    for pair in points.windows(2) {
        let dx = pair[1][0].as_f64().unwrap() - pair[0][0].as_f64().unwrap();
        let dy = pair[1][1].as_f64().unwrap() - pair[0][1].as_f64().unwrap();
        arc += dx.hypot(dy);
    }
    let artwork_sha = "c".repeat(64);
    json!({
        "format": "tatbot-program",
        "version": 2,
        "arm": "xarm",
        "substrate": "silicon_skin",
        "page": {
            "kind": "constellation",
            "size_m": [0.1, 0.15],
            "clear_m": [0.062, 0.112]
        },
        "placement": {"site": "forearm:left"},
        "resources": [{
            "id": "fitted",
            "tool": {
                "id": "refill",
                "ink": "cartridge",
                "datasheet_sha256": "a".repeat(64),
                "line_width_m": 0.0005,
                "line_width_status": "measured",
                "substrates": ["silicon_skin"],
                "stroke_mm": null,
                "tip_out_at_top_mm": null,
                "cartridge_activation": {"action": "exchange"}
            },
            "ink_id": "fitted",
            "rgb": null,
            "pen_mode": "press",
            "activation": {"method": "manual", "action": "exchange"},
            "slot": null,
            "dip": null
        }],
        "draw_speed_m_s": 0.002,
        "preparation": {
            "schema": "tatbot-preparation/2",
            "adapter": "dbv3-paths-to-ros/2",
            "motion_sha256": "b".repeat(64),
            "max_chunk_s": 60,
            "ink_binding": {"mode": "owner_fitted", "file_sha256": null, "substrate": null},
            "pen_bindings": [{"artwork_sha256": artwork_sha, "pen_id": "pen", "resource_id": "fitted"}]
        },
        "design": {"name": "s-curve"},
        "ops": [
            {
                "op": "tool_change",
                "id": "t0000",
                "initial": true,
                "activation": {"method": "manual", "action": "exchange"},
                "resource_id": "fitted"
            },
            {
                "op": "stroke",
                "id": "s0001",
                "resource_id": "fitted",
                "ink": "fitted",
                "closed": false,
                "continues": false,
                "generation_width_m": 0.0005,
                "planned_drawing_s": 9.5,
                "points_m": points,
                "src": {
                    "placement": "p",
                    "artwork_sha256": artwork_sha,
                    "program_sha256": "d".repeat(64),
                    "layer": "layer-0",
                    "path": "e",
                    "pen": "pen",
                    "closed": false,
                    "arc_m": [0.0, arc]
                }
            }
        ]
    })
}

fn base_program() -> Value {
    let mut doc = curved_program();
    doc["substrate"] = Value::Null;
    doc.as_object_mut().unwrap().remove("placement");
    doc["draw_speed_m_s"] = json!(0.0035);
    doc["ops"][1]["points_m"] = json!([[0.0, 0.0], [0.005, 0.0]]);
    doc
}

fn valid_dip() -> Value {
    json!({
        "above_ink_m": 0.0005,
        "dwell_s": 1.5,
        "hover_m": 0.008,
        "speed_m_s": 0.01,
        "wall_margin_m": 0.0015,
        "mm_per_dip": 40.0
    })
}

fn valid_rinse() -> Value {
    json!({
        "method": "rinse",
        "slot": "rinse_cup",
        "ink_id": "water",
        "dwell_s": 10.0,
        "above_ink_m": 0.0
    })
}

fn probe_program() -> Value {
    let mut doc = base_program();
    doc["substrate"] = json!("silicon_skin");
    doc["resources"][0]["tool"]["id"] = json!("eagleview-dual-linear");
    doc["resources"][0]["pen_mode"] = json!("press");
    doc["ops"][1] = json!({
        "op": "probe_fan",
        "id": "p0001",
        "resource_id": "fitted",
        "points_m": [[0.0, 0.0]],
        "motion": "roll",
        "cross_plane": true,
        "press_m": 0,
        "dwell_s": 5,
        "fan_deg": [0, 0],
        "rock_deg": [0, 0]
    });
    doc
}

fn two_ink_rinse_program() -> Value {
    let mut doc = base_program();
    let mut dip_with_drain = valid_dip();
    dip_with_drain["drain_s"] = json!(4.0);
    dip_with_drain["drain_above_rim_m"] = json!(0.003);
    let mut rinse_full = valid_rinse();
    rinse_full["first_dip_dwell_s"] = json!(3.0);
    rinse_full["drain_s"] = json!(10.0);
    rinse_full["drain_above_rim_m"] = json!(0.003);

    let mut r0 = doc["resources"][0].clone();
    r0["id"] = json!("black");
    r0["ink_id"] = json!("black");
    r0["tool"]["id"] = json!("needles");
    r0["tool"]["ink"] = json!("dip");
    r0["tool"]["stroke_mm"] = json!(4.0);
    r0["tool"]["contact_reference"] = json!("tube_end");
    r0["tool"]["cartridge_activation"] = json!({"action": "exchange"});
    r0["pen_mode"] = json!("ride");
    r0["ride_fraction"] = json!(0.9);
    r0["slot"] = json!("cap1");
    r0["dip"] = dip_with_drain;
    r0["activation"] = rinse_full;

    let mut r1 = base_program()["resources"][0].clone();
    r1["id"] = json!("red");
    r1["ink_id"] = json!("red");
    r1["tool"]["id"] = json!("liner_b");
    let mut r2 = r1.clone();
    r2["id"] = json!("blue");
    r2["ink_id"] = json!("blue");

    doc["resources"] = json!([r0, r1, r2]);
    doc["rinse_first"] = json!(true);
    doc["depth_hold"] = json!(true);
    doc["stats"] = json!({"dips": 1, "strokes": 3});
    let st = doc["ops"][1].clone();
    let mut s1 = st.clone();
    s1["id"] = json!("s0001");
    s1["resource_id"] = json!("black");
    s1["ink"] = json!("black");
    let mut s2 = st.clone();
    s2["id"] = json!("s0002");
    s2["resource_id"] = json!("red");
    s2["ink"] = json!("red");
    let mut s3 = st;
    s3["id"] = json!("s0003");
    s3["resource_id"] = json!("blue");
    s3["ink"] = json!("blue");
    doc["ops"] = json!([
        {"op": "tool_change", "id": "t0000", "initial": true, "resource_id": "black", "activation": doc["resources"][0]["activation"]},
        {"op": "dip", "id": "d0001", "resource_id": "black", "slot": "cap1"},
        s1,
        {"op": "tool_change", "id": "t0002", "initial": false, "resource_id": "red", "activation": doc["resources"][1]["activation"], "wipe": true},
        s2,
        {"op": "tool_change", "id": "t0003", "initial": false, "resource_id": "blue", "activation": doc["resources"][2]["activation"], "wipe": true},
        s3
    ]);
    doc
}

#[test]
fn program_sha256_matches_python_oracle() {
    let mut unicode_doc = curved_program();
    unicode_doc["design"]["name"] = json!("é—퟿\u{E000}😀\"\\/\x00\x08\x0c\n\r\t\x1f\x7f");
    unicode_doc["\u{E000}"] = json!(1e-5);
    unicode_doc["\u{10000}"] = json!(1e15);
    unicode_doc["nums"] = json!([0, 0.0, 1, 1.0, 1e-4, 1e-5, 1e15, 5e-324]);

    let cases: Vec<(&str, Value)> = vec![
        ("curved", curved_program()),
        ("base", base_program()),
        ("two_ink_rinse", two_ink_rinse_program()),
        ("probe", probe_program()),
        ("unicode_and_floats", unicode_doc),
    ];
    let payload = serde_json::to_vec(
        &cases
            .iter()
            .map(|(n, v)| json!({"name": n, "hex": hex::encode(serde_json::to_vec(v).unwrap())}))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let py_digests = run_python_canonical_batch(
        r#"
import json, sys
sys.path.insert(0, sys.argv[1])
from tatbot_contracts.canonical import parse_json
from tatbot_contracts.ros_program import program_sha256
out = {}
for row in json.loads(sys.stdin.read()):
    doc = parse_json(bytes.fromhex(row["hex"]))
    out[row["name"]] = program_sha256(doc)
print(json.dumps(out))
"#,
        &payload,
    );
    for (name, doc) in &cases {
        let parsed = parse_json(&serde_json::to_vec(doc).unwrap()).unwrap();
        assert_eq!(
            program_sha256(&parsed).unwrap(),
            py_digests[*name].as_str().unwrap(),
            "program_sha256 mismatch on {name}"
        );
    }

    // Negative zero float produced by started_at(-0.0) also hashes identically to Python.
    let parsed_base = parse_json(&serde_json::to_vec(&base_program()).unwrap()).unwrap();
    let neg_zero_doc = started_at(&parsed_base, -0.0).unwrap();
    let py_neg_zero = run_python_canonical_batch(
        r#"
import json, sys
sys.path.insert(0, sys.argv[1])
from tatbot_contracts.canonical import parse_json
from tatbot_contracts.ros_program import program_sha256, started_at
doc = parse_json(sys.stdin.buffer.read())
print(json.dumps({"sha": program_sha256(started_at(doc, -0.0))}))
"#,
        &serde_json::to_vec(&base_program()).unwrap(),
    );
    assert_eq!(
        program_sha256(&neg_zero_doc).unwrap(),
        py_neg_zero["sha"].as_str().unwrap()
    );
}

#[test]
fn the_validator_refuses_unsafe_programs() {
    let mut pressed = probe_program();
    pressed["ops"][1]["press_m"] = json!(0.005);
    type Change = fn(&mut Value);
    let cases: [(&str, Value, Change, &str); 5] = [
        ("probe pressed over the depth limit", pressed,
            |d| d["ops"][1]["press_m"] = json!(0.0051), "press_m must be in [0.0, 0.005]"),
        ("needle ridden past its stroke", two_ink_rinse_program(),
            |d| d["resources"][0]["ride_fraction"] = json!(2.0), "ride_fraction must be in (0, 2)"),
        ("stroke off the page", base_program(),
            |d| d["ops"][1]["points_m"][1] = json!([0.05, 0.0]), "leaves the page's clear area"),
        ("stroke with a tool that is not fitted", two_ink_rinse_program(),
            |d| d["ops"][2]["resource_id"] = json!("red"), "its tool change fitted black"),
        ("another program version", base_program(),
            |d| d["version"] = json!(1), "unsupported tatbot-program version 1"),
    ];
    let refusal = |doc: &Value| prepare(&serde_json::to_vec(doc).unwrap(), &[]).err();
    let digest = |doc: &Value| {
        program_sha256(&parse_json(&serde_json::to_vec(doc).unwrap()).unwrap()).unwrap()
    };
    for (name, mut doc, change, reason) in cases {
        assert_eq!(refusal(&doc), None, "{name}: refused before the change");
        // A resume compares this digest with the saved run's, so no change may keep it.
        let saved = digest(&doc);
        change(&mut doc);
        assert_ne!(digest(&doc), saved, "{name}");
        let error = refusal(&doc).unwrap_or_else(|| panic!("{name} was accepted"));
        assert!(error.contains(reason), "{name}: {error}");
    }
}
