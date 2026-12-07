use anyhow::{Result, ensure};
use tatbot_bus::{Envelope, Producer, Stamp};
use trackd::worker::finite_rows;

pub const SCHEMA: &str = "tatbot.body-pose/2";
const MAX_JOINTS: usize = 128;

fn unit_quaternion(value: &serde_json::Value) -> bool {
    let Ok(q) = serde_json::from_value::<[f64; 4]>(value.clone()) else {
        return false;
    };
    (q.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() <= 1e-5
}

/// The skeleton's joint names and each joint's parent (-1 for none), checked.
fn skeleton(reply: &serde_json::Value) -> Result<usize> {
    let names = reply["joint_names"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("estimator reply lacks joint names"))?;
    let count = names.len();
    ensure!(
        (1..=MAX_JOINTS).contains(&count) && names.iter().all(serde_json::Value::is_string),
        "invalid joint names"
    );
    let parents_valid = reply["parents"].as_array().is_some_and(|parents| {
        parents.len() == count
            && parents.iter().all(|parent| {
                parent
                    .as_i64()
                    .is_some_and(|index| (-1..count as i64).contains(&index))
            })
    });
    ensure!(parents_valid, "invalid joint parents");
    Ok(count)
}

/// The estimator's reply as the `tatbot.body-pose/2` payload, with the
/// exposure a measured body was seen in. A malformed body refuses the turn:
/// a consumer never sees a skeleton whose shape the observer did not check.
fn publication(
    reply: &serde_json::Value,
    bundle_id: &str,
) -> Result<(serde_json::Value, Option<u64>)> {
    ensure!(
        reply["motion_authority"] == false,
        "estimator reply claims motion authority"
    );
    ensure!(
        reply["schema"] == "tatbot.body-observer-turn/2",
        "unknown estimator schema"
    );
    let count = skeleton(reply)?;
    let body = &reply["body"];
    let source = body["source"].as_str().unwrap_or("");
    let capture_ns = match source {
        "measured" => {
            let visible_valid = body["visible"].as_array().is_some_and(|flags| {
                flags.len() == count && flags.iter().all(serde_json::Value::is_boolean)
            });
            ensure!(
                finite_rows(&body["joints_m"], count, 3)
                    && finite_rows(&body["pixels"], count, 2)
                    && visible_valid,
                "measured body lacks finite joints, pixels or visibility for every joint"
            );
            let rotations = body["joint_rotations_camera_xyzw"].as_array();
            ensure!(
                rotations.is_some_and(|rows| rows.len() == count
                    && rows.iter().all(|q| q.is_null() || unit_quaternion(q)))
                    && unit_quaternion(&body["world_from_camera_xyzw"]),
                "invalid model rotations or camera frame"
            );
            Some(
                body["capture_ns"]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("measured body without a capture time"))?,
            )
        }
        "lost" => {
            ensure!(body["joints_m"].is_null(), "a lost body carries no joints");
            ensure!(
                body["joint_rotations_camera_xyzw"].is_null()
                    && body["world_from_camera_xyzw"].is_null(),
                "a lost body carries no rotations"
            );
            None
        }
        _ => anyhow::bail!("body source must be measured or lost"),
    };
    let mut payload = serde_json::json!({
        "body_id": "overhead", "frame": "world", "source": source,
        "skeleton": reply["skeleton"], "joint_names": reply["joint_names"], "parents": reply["parents"],
        "joints_m": body["joints_m"], "pixels": body["pixels"], "visible": body["visible"],
        "visible_count": body["visible_count"], "scale": body["scale"], "reason": body["reason"],
        "on_arm_count": body["on_arm_count"],
        "camera": reply["camera"], "calibration_id": bundle_id, "model": reply["model"],
        "observer_epoch": reply["observer_epoch"], "motion_authority": false,
    });
    if capture_ns.is_some() {
        payload["joint_rotations_camera_xyzw"] = body["joint_rotations_camera_xyzw"].clone();
        payload["world_from_camera_xyzw"] = body["world_from_camera_xyzw"].clone();
    }
    Ok((payload, capture_ns))
}

pub fn envelope(
    reply: &serde_json::Value,
    bundle_id: &str,
    producer: &Producer,
    seq: u64,
    set_ns: i128,
    basis: &str,
) -> Result<Envelope<serde_json::Value>> {
    let (payload, capture_ns) = publication(reply, bundle_id)?;
    Ok(Envelope {
        schema: SCHEMA.into(),
        producer: producer.clone(),
        stamp: Stamp {
            mono_ns: 0,
            wall_ns: match capture_ns {
                Some(ns) => ns,
                None => u64::try_from(set_ns)?,
            },
            basis: basis.into(),
        },
        seq,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(body: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "schema": "tatbot.body-observer-turn/2", "frame": "root", "motion_authority": false,
            "camera": "overhead_depth_color", "skeleton": "soma77",
            "joint_names": ["Hips", "LeftArm", "LeftForeArm"], "parents": [-1, -1, 1],
            "observer_epoch": "1-2", "model": "gem-x-v1", "body": body,
        })
    }

    fn measured() -> serde_json::Value {
        serde_json::json!({
            "source": "measured", "capture_ns": 1_000_000_000_u64, "scale": 0.95, "visible_count": 2,
            "on_arm_count": 0,
            "joints_m": [[0.0, 0.0, 0.9], [0.1, 0.0, 0.7], [0.2, 0.0, 0.7]],
            "pixels": [[-50.0, 300.0], [400.0, 300.0], [500.0, 300.0]],
            "visible": [false, true, true],
            "joint_rotations_camera_xyzw": [null, [0, 0, 1, 0], [0, 1, 0, 0]],
            "world_from_camera_xyzw": [1, 0, 0, 0],
        })
    }

    #[test]
    fn publishes_the_envelope_read_by_the_surface_contract_test() {
        let expected: Envelope<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../../scripts/tests/fixtures/body_pose_v2.json"
        ))
        .unwrap();
        let payload = &expected.payload;
        let mut body = measured();
        for key in [
            "joints_m",
            "visible",
            "pixels",
            "scale",
            "visible_count",
            "on_arm_count",
            "joint_rotations_camera_xyzw",
            "world_from_camera_xyzw",
        ] {
            body[key] = payload[key].clone();
        }
        body["capture_ns"] = expected.stamp.wall_ns.into();
        let mut turn = reply(body);
        turn["joint_names"] = payload["joint_names"].clone();
        turn["parents"] = payload["parents"].clone();
        let envelope = envelope(
            &turn,
            "fixture",
            &expected.producer,
            7,
            42,
            "normalized_unix_ns",
        )
        .unwrap();
        assert_eq!(envelope, expected);
    }

    #[test]
    fn a_measured_body_is_published_with_its_exposure_and_no_authority() {
        let (payload, capture_ns) = publication(&reply(measured()), "bundle").unwrap();
        assert_eq!(capture_ns, Some(1_000_000_000));
        assert_eq!(
            payload["joint_rotations_camera_xyzw"],
            measured()["joint_rotations_camera_xyzw"]
        );
        assert_eq!(
            payload["world_from_camera_xyzw"],
            measured()["world_from_camera_xyzw"]
        );
        assert_eq!(payload["source"], "measured");
        assert_eq!(payload["frame"], "world");
        assert_eq!(payload["calibration_id"], "bundle");
        assert_eq!(payload["motion_authority"], false);
        assert_eq!(payload["visible"], serde_json::json!([false, true, true]));
        assert_eq!(payload["parents"], serde_json::json!([-1, -1, 1]));
    }

    #[test]
    fn a_lost_body_is_published_with_its_reason_and_no_joints() {
        let lost = serde_json::json!({"source": "lost", "reason": "no person detected"});
        let (payload, capture_ns) = publication(&reply(lost), "bundle").unwrap();
        assert_eq!(capture_ns, None);
        assert_eq!(payload["reason"], "no person detected");
        assert!(payload["joints_m"].is_null());
        assert!(payload.get("joint_rotations_camera_xyzw").is_none());
        let mut with_joints = measured();
        with_joints["source"] = "lost".into();
        assert!(publication(&reply(with_joints), "bundle").is_err());
    }

    #[test]
    fn a_malformed_body_refuses_the_turn() {
        for q in [
            serde_json::json!([0, 0, 0, 2]),
            serde_json::json!([0, 0, 1]),
        ] {
            let mut invalid = measured();
            invalid["joint_rotations_camera_xyzw"][0] = q;
            assert!(publication(&reply(invalid), "bundle").is_err());
        }
        let mut short = measured();
        short["visible"] = serde_json::json!([true, true]);
        assert!(publication(&reply(short), "bundle").is_err());
        let mut flat = measured();
        flat["joints_m"][1] = serde_json::json!([0.1, 0.0]);
        assert!(publication(&reply(flat), "bundle").is_err());
        let mut unknown = measured();
        unknown["source"] = "guessed".into();
        assert!(publication(&reply(unknown), "bundle").is_err());
        let mut parents = reply(measured());
        parents["parents"] = serde_json::json!([-1, 3, 1]);
        assert!(publication(&parents, "bundle").is_err());
        let mut authority = reply(measured());
        authority["motion_authority"] = true.into();
        assert!(publication(&authority, "bundle").is_err());
    }
}
