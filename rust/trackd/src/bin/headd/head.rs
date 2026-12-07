use anyhow::{Result, ensure};
use tatbot_bus::{Envelope, Producer, Stamp};
use trackd::worker::finite_rows;

pub const SCHEMA: &str = "tatbot.head-pose/1";
const TURN_SCHEMA: &str = "tatbot.head-observer-turn/1";
const MAX_LANDMARKS: usize = 64;

fn valid_se3(value: &serde_json::Value) -> bool {
    let Ok(m) = serde_json::from_value::<[[f64; 4]; 4]>(value.clone()) else {
        return false;
    };
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    let bottom = m[3];
    if (bottom[0]).abs() > 1e-5
        || (bottom[1]).abs() > 1e-5
        || (bottom[2]).abs() > 1e-5
        || (bottom[3] - 1.0).abs() > 1e-5
    {
        return false;
    }
    // Check R^T R ≈ I and det(R) ≈ +1.
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| m[k][i] * m[k][j]).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            if (dot - target).abs() > 1e-3 {
                return false;
            }
        }
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    (det - 1.0).abs() <= 1e-3
}

fn finite_positive(value: &serde_json::Value) -> bool {
    value
        .as_f64()
        .is_some_and(|v| v.is_finite() && v > 0.0)
}

/// Validate the estimator's reply and construct the `tatbot.head-pose/1` payload
/// together with the capture exposure timestamp when measured.
fn publication(
    reply: &serde_json::Value,
    bundle_id: &str,
) -> Result<(serde_json::Value, Option<u64>)> {
    ensure!(
        reply["motion_authority"] == false,
        "estimator reply claims motion authority"
    );
    ensure!(reply["schema"] == TURN_SCHEMA, "unknown estimator schema");
    let head = &reply["head"];
    let source = head["source"].as_str().unwrap_or("");
    let capture_ns = match source {
        "measured" => {
            ensure!(
                valid_se3(&head["world_from_head"]),
                "measured head lacks valid SE(3) world_from_head"
            );
            let count = head["landmark_count"]
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("measured head lacks landmark_count"))?
                as usize;
            ensure!(
                (1..=MAX_LANDMARKS).contains(&count),
                "measured head landmark_count out of range"
            );
            ensure!(
                finite_rows(&head["landmarks_3d_m"], count, 3)
                    && finite_rows(&head["pixels"], count, 2),
                "measured head lacks finite 3D landmarks or pixels"
            );
            ensure!(
                finite_positive(&head["translation_sigma_m"])
                    && finite_positive(&head["rotation_sigma_rad"]),
                "measured head lacks positive sigmas"
            );
            Some(
                head["capture_ns"]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("measured head without a capture time"))?,
            )
        }
        "lost" => {
            ensure!(
                head["world_from_head"].is_null(),
                "a lost head carries no world_from_head"
            );
            None
        }
        _ => anyhow::bail!("head source must be measured or lost"),
    };
    let payload = serde_json::json!({
        "head_id": "overhead",
        "frame": "world",
        "source": source,
        "world_from_head": head["world_from_head"],
        "translation_sigma_m": head["translation_sigma_m"],
        "rotation_sigma_rad": head["rotation_sigma_rad"],
        "fit_rms_m": head["fit_rms_m"],
        "landmark_count": head["landmark_count"],
        "on_arm_count": head["on_arm_count"],
        "landmarks_3d_m": head["landmarks_3d_m"],
        "pixels": head["pixels"],
        "reason": head["reason"],
        "camera": reply["camera"],
        "calibration_id": bundle_id,
        "model": reply["model"],
        "observer_epoch": reply["observer_epoch"],
        "motion_authority": false,
    });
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

    fn reply(head: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "schema": TURN_SCHEMA,
            "frame": "root",
            "motion_authority": false,
            "camera": "overhead_depth_color",
            "observer_epoch": "1-2",
            "model": "mediapipe-face-v1",
            "head": head,
        })
    }

    fn measured() -> serde_json::Value {
        serde_json::json!({
            "source": "measured",
            "capture_ns": 1_000_000_000_u64,
            "world_from_head": [
                [1.0, 0.0, 0.0, 0.05],
                [0.0, 1.0, 0.0, -0.02],
                [0.0, 0.0, 1.0, 0.62],
                [0.0, 0.0, 0.0, 1.0]
            ],
            "translation_sigma_m": 0.0012,
            "rotation_sigma_rad": 0.009,
            "fit_rms_m": 0.0008,
            "landmark_count": 3,
            "on_arm_count": 0,
            "landmarks_3d_m": [[0.05, -0.02, 0.62], [0.02, -0.05, 0.64], [0.08, -0.05, 0.64]],
            "pixels": [[640.0, 360.0], [600.0, 330.0], [680.0, 330.0]],
        })
    }

    #[test]
    fn publishes_the_envelope_read_by_the_fixture_contract() {
        let expected: Envelope<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../../scripts/tests/fixtures/head_pose_v1.json"
        ))
        .unwrap();
        let payload = &expected.payload;
        let mut head = measured();
        for key in [
            "world_from_head",
            "translation_sigma_m",
            "rotation_sigma_rad",
            "fit_rms_m",
            "landmark_count",
            "on_arm_count",
            "landmarks_3d_m",
            "pixels",
        ] {
            head[key] = payload[key].clone();
        }
        head["capture_ns"] = expected.stamp.wall_ns.into();
        let env = envelope(
            &reply(head),
            "fixture",
            &expected.producer,
            7,
            42,
            "normalized_unix_ns",
        )
        .unwrap();
        assert_eq!(env, expected);
    }

    #[test]
    fn measured_head_preserves_capture_stamp_and_no_authority() {
        let (payload, capture_ns) = publication(&reply(measured()), "bundle").unwrap();
        assert_eq!(capture_ns, Some(1_000_000_000));
        assert_eq!(payload["motion_authority"], false);
        assert_eq!(payload["source"], "measured");
        assert_eq!(payload["landmark_count"], 3);
    }

    #[test]
    fn lost_head_is_accepted_without_pose_and_rejects_malformed_measured() {
        let lost = serde_json::json!({
            "source": "lost",
            "reason": "no face detected",
            "landmark_count": 0,
            "on_arm_count": 0,
        });
        let (payload, capture_ns) = publication(&reply(lost), "bundle").unwrap();
        assert_eq!(capture_ns, None);
        assert_eq!(payload["source"], "lost");

        let mut bad = measured();
        bad["world_from_head"] = serde_json::json!([[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
        assert!(publication(&reply(bad), "bundle").is_err());

        let mut auth = reply(measured());
        auth["motion_authority"] = serde_json::json!(true);
        assert!(publication(&auth, "bundle").is_err());
    }
}
