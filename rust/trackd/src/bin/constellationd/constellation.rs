use anyhow::{Result, ensure};
use serde_json::{Map, Value};
use tatbot_bus::{Envelope, Producer, Stamp};
use trackd::worker::finite_rows;

pub const SCHEMA: &str = "tatbot.overhead-corners/1";
const TURN_SCHEMA: &str = "tatbot.constellation-observer-turn/1";
const MAX_MARKERS: usize = 128;
const MAX_TAG_ID: u16 = 586;
const DEFAULT_SIGMA_M: f64 = 0.0012;

fn canonical_tag_id(id_str: &str) -> bool {
    (id_str == "0" || (!id_str.starts_with('0') && !id_str.is_empty()))
        && id_str.bytes().all(|b| b.is_ascii_digit())
        && id_str.parse::<u16>().is_ok_and(|id| id <= MAX_TAG_ID)
}

fn finite_positive(value: &Value) -> bool {
    value
        .as_f64()
        .is_some_and(|v| v.is_finite() && v > 0.0)
}

fn validate_measured(obs: &Value) -> Result<(Value, usize, Value, u64, f64)> {
    let corners_obj = obs["corners_world"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("measured constellation lacks corners_world object"))?;
    ensure!(
        (1..=MAX_MARKERS).contains(&corners_obj.len()),
        "measured constellation corners_world count out of range"
    );
    for (id_str, corners) in corners_obj {
        ensure!(
            canonical_tag_id(id_str),
            "measured constellation invalid marker id {id_str}"
        );
        ensure!(
            finite_rows(corners, 4, 3),
            "measured constellation marker {id_str} lacks finite 4x3 corners"
        );
    }
    if !obs["marker_count"].is_null() {
        ensure!(
            obs["marker_count"].as_u64() == Some(corners_obj.len() as u64),
            "measured constellation marker_count mismatches corners_world"
        );
    }
    let pixels = if obs["pixels"].is_null() {
        Value::Object(Map::new())
    } else {
        let px_obj = obs["pixels"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("measured constellation pixels must be object or null"))?;
        ensure!(
            px_obj.len() == corners_obj.len(),
            "measured constellation pixels keys mismatch corners_world"
        );
        for (id_str, px) in px_obj {
            ensure!(
                corners_obj.contains_key(id_str) && finite_rows(px, 4, 2),
                "measured constellation pixels invalid for {id_str}"
            );
        }
        Value::Object(px_obj.clone())
    };
    let sigma_m = if obs["sigma_m"].is_null() {
        DEFAULT_SIGMA_M
    } else {
        ensure!(
            finite_positive(&obs["sigma_m"]),
            "measured constellation sigma_m must be finite positive"
        );
        obs["sigma_m"].as_f64().unwrap_or(DEFAULT_SIGMA_M)
    };
    let capture_ns = obs["capture_ns"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("measured constellation lacks capture_ns"))?;
    Ok((
        Value::Object(corners_obj.clone()),
        corners_obj.len(),
        pixels,
        capture_ns,
        sigma_m,
    ))
}

/// The curved-sticker model's readings, each with the time of the picture it came from.
fn validate_curved(curved: &Value) -> Result<()> {
    let readings = curved
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("curved readings must be an object"))?;
    ensure!(
        readings.len() <= MAX_MARKERS,
        "too many curved readings"
    );
    for (id_str, reading) in readings {
        ensure!(
            canonical_tag_id(id_str)
                && finite_rows(&reading["corners_world"], 4, 3)
                && reading["capture_ns"].is_u64(),
            "curved reading {id_str} lacks a valid id, finite 4x3 corners or its capture_ns"
        );
    }
    Ok(())
}

fn validate_lost(obs: &Value) -> Result<(Value, Value, Option<u64>, f64)> {
    let corners = &obs["corners_world"];
    ensure!(
        corners.is_null() || corners.as_object().is_some_and(Map::is_empty),
        "a lost constellation carries no corners_world"
    );
    let pixels = &obs["pixels"];
    ensure!(
        pixels.is_null() || pixels.as_object().is_some_and(Map::is_empty),
        "a lost constellation carries no pixels"
    );
    let capture_ns = if obs["capture_ns"].is_null() {
        None
    } else {
        Some(
            obs["capture_ns"]
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("lost constellation capture_ns must be u64 or null"))?,
        )
    };
    Ok((
        Value::Object(Map::new()),
        Value::Object(Map::new()),
        capture_ns,
        DEFAULT_SIGMA_M,
    ))
}

/// Validate the estimator's reply and construct the `tatbot.overhead-corners/1` payload
/// together with the capture exposure timestamp when present.
pub fn publication(reply: &Value, bundle_id: &str) -> Result<(Value, Option<u64>)> {
    ensure!(
        reply["motion_authority"] == false,
        "estimator reply claims motion authority"
    );
    ensure!(reply["schema"] == TURN_SCHEMA, "unknown estimator schema");
    let obs = &reply["constellation"];
    let source = obs["source"].as_str().unwrap_or("");
    let (corners_world, marker_count, pixels, capture_ns, sigma_m) = match source {
        "measured" => {
            let (cw, count, px, ns, sig) = validate_measured(obs)?;
            (cw, count, px, Some(ns), sig)
        }
        "lost" => {
            let (cw, px, ns, sig) = validate_lost(obs)?;
            (cw, 0, px, ns, sig)
        }
        _ => anyhow::bail!("constellation source must be measured or lost"),
    };
    let mut payload = serde_json::json!({
        "frame": "world",
        "source": source,
        "capture_ns": capture_ns,
        "corners_world": corners_world,
        "marker_count": marker_count,
        "sigma_m": sigma_m,
        "pixels": pixels,
        "on_arm_count": obs["on_arm_count"],
        "reason": obs["reason"],
        "camera": reply["camera"],
        "calibration_id": bundle_id,
        "observer_epoch": reply["observer_epoch"],
        "motion_authority": false,
    });
    if let Some(rejected) = obs["rejected"].as_object() {
        payload["rejected"] = Value::Object(rejected.clone());
    }
    if source == "measured" && !obs["curved"].is_null() {
        validate_curved(&obs["curved"])?;
        payload["curved"] = obs["curved"].clone();
    }
    Ok((payload, capture_ns))
}

pub fn envelope(
    reply: &Value,
    bundle_id: &str,
    producer: &Producer,
    seq: u64,
    set_ns: i128,
    basis: &str,
) -> Result<Envelope<Value>> {
    let (mut payload, capture_ns) = publication(reply, bundle_id)?;
    let wall_ns = match capture_ns {
        Some(ns) => ns,
        None => u64::try_from(set_ns)?,
    };
    if payload["capture_ns"].is_null() {
        payload["capture_ns"] = serde_json::json!(wall_ns);
    }
    Ok(Envelope {
        schema: SCHEMA.into(),
        producer: producer.clone(),
        stamp: Stamp {
            mono_ns: 0,
            wall_ns,
            basis: basis.into(),
        },
        seq,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(constellation: Value) -> Value {
        serde_json::json!({
            "schema": TURN_SCHEMA,
            "frame": "root",
            "motion_authority": false,
            "camera": "overhead_depth_color",
            "observer_epoch": "1-2",
            "constellation": constellation,
        })
    }

    fn measured() -> Value {
        serde_json::json!({
            "source": "measured",
            "capture_ns": 1_000_000_000_u64,
            "marker_count": 2,
            "sigma_m": 0.0012,
            "on_arm_count": 0,
            "rejected": {"nonplanar": 2},
            "corners_world": {
                "104": [
                    [0.30, -0.05, 0.01],
                    [0.312, -0.05, 0.01],
                    [0.312, -0.038, 0.01],
                    [0.30, -0.038, 0.01]
                ],
                "105": [
                    [0.35, 0.04, 0.01],
                    [0.362, 0.04, 0.01],
                    [0.362, 0.052, 0.01],
                    [0.35, 0.052, 0.01]
                ]
            },
            "pixels": {
                "104": [[600.0, 340.0], [612.0, 340.0], [612.0, 352.0], [600.0, 352.0]],
                "105": [[650.0, 380.0], [662.0, 380.0], [662.0, 392.0], [650.0, 392.0]]
            }
        })
    }

    #[test]
    fn measured_constellation_preserves_corners_stamp_and_no_authority() {
        let producer = Producer::this_process("cam", "constellationd");
        let env = envelope(
            &reply(measured()),
            "bundle-1",
            &producer,
            7,
            42,
            "normalized_unix_ns",
        )
        .unwrap();
        assert_eq!(env.schema, SCHEMA);
        assert_eq!(env.stamp.wall_ns, 1_000_000_000);
        assert_eq!(env.seq, 7);
        assert_eq!(env.payload["motion_authority"], false);
        assert_eq!(env.payload["source"], "measured");
        assert_eq!(env.payload["frame"], "world");
        assert_eq!(env.payload["marker_count"], 2);
        assert_eq!(env.payload["rejected"], serde_json::json!({"nonplanar": 2}));
        assert_eq!(env.payload["calibration_id"], "bundle-1");
        assert_eq!(env.payload["corners_world"]["104"][1][0], 0.312);
    }

    #[test]
    fn curved_readings_ride_beside_the_detectors_and_malformed_ones_are_refused() {
        let reading = serde_json::json!({
            "capture_ns": 900_000_000_u64,
            "corners_world": [[0.4, 0.0, 0.1], [0.415, 0.0, 0.1], [0.415, 0.015, 0.1], [0.4, 0.015, 0.1]],
            "kappa_per_m": [-21.0, -1.5],
        });
        let mut obs = measured();
        obs["curved"] = serde_json::json!({"207": reading});
        let (payload, _) = publication(&reply(obs.clone()), "b").unwrap();
        assert_eq!(payload["curved"]["207"], reading);
        assert_eq!(payload["marker_count"], 2);
        assert!(publication(&reply(measured()), "b").unwrap().0.get("curved").is_none());

        for (id, key, bad) in [
            ("0207", "capture_ns", serde_json::json!(1)),
            ("207", "capture_ns", Value::Null),
            ("207", "corners_world", serde_json::json!([[0.0, 0.0, 0.0]])),
        ] {
            let mut wrong = reading.clone();
            wrong[key] = bad;
            obs["curved"] = serde_json::json!({ id: wrong });
            assert!(publication(&reply(obs.clone()), "b").is_err());
        }
    }

    #[test]
    fn lost_constellation_accepts_empty_or_null_corners_and_falls_back_to_set_ns() {
        let producer = Producer::this_process("cam", "constellationd");
        let lost_null = serde_json::json!({
            "source": "lost",
            "reason": "all detected markers occluded by arm",
            "corners_world": null,
            "on_arm_count": 1,
            "rejected": {"on_arm": 1},
        });
        let env = envelope(
            &reply(lost_null),
            "bundle-1",
            &producer,
            9,
            99_000,
            "normalized_unix_ns",
        )
        .unwrap();
        assert_eq!(env.stamp.wall_ns, 99_000);
        assert_eq!(env.payload["source"], "lost");
        assert_eq!(env.payload["rejected"], serde_json::json!({"on_arm": 1}));
        assert_eq!(env.payload["marker_count"], 0);
        assert_eq!(env.payload["corners_world"], serde_json::json!({}));
        assert_eq!(env.payload["capture_ns"], 99_000);

        let lost_empty = serde_json::json!({
            "source": "lost",
            "capture_ns": 88_000_u64,
            "corners_world": {},
            "pixels": {},
        });
        let (payload, capture_ns) = publication(&reply(lost_empty), "bundle-1").unwrap();
        assert_eq!(capture_ns, Some(88_000));
        assert!(payload.get("rejected").is_none());
        assert_eq!(payload["corners_world"], serde_json::json!({}));
    }

    #[test]
    fn rejects_authority_claim_wrong_schema_and_malformed_corners() {
        let mut auth = reply(measured());
        auth["motion_authority"] = serde_json::json!(true);
        assert!(publication(&auth, "b").is_err());

        let mut wrong_schema = reply(measured());
        wrong_schema["schema"] = serde_json::json!("tatbot.other/1");
        assert!(publication(&wrong_schema, "b").is_err());

        let mut empty_measured = measured();
        empty_measured["corners_world"] = serde_json::json!({});
        assert!(publication(&reply(empty_measured), "b").is_err());

        let mut missing_capture = measured();
        missing_capture.as_object_mut().unwrap().remove("capture_ns");
        assert!(publication(&reply(missing_capture), "b").is_err());

        for bad_id in ["abc", "587", "0100", "-1"] {
            let mut bad = measured();
            bad["corners_world"] = serde_json::json!({
                bad_id: [[0.0, 0.0, 0.1], [0.01, 0.0, 0.1], [0.01, 0.01, 0.1], [0.0, 0.01, 0.1]]
            });
            bad["marker_count"] = serde_json::json!(1);
            bad["pixels"] = serde_json::Value::Null;
            assert!(publication(&reply(bad), "b").is_err(), "accepted {bad_id}");
        }

        let mut bad_shape = measured();
        bad_shape["corners_world"]["104"] = serde_json::json!([[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]]);
        assert!(publication(&reply(bad_shape), "b").is_err());

        let mut bad_count = measured();
        bad_count["marker_count"] = serde_json::json!(1);
        assert!(publication(&reply(bad_count), "b").is_err());

        let mut bad_pixels = measured();
        bad_pixels["pixels"] = serde_json::json!({"104": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]});
        assert!(publication(&reply(bad_pixels), "b").is_err());

        let mut bad_sigma = measured();
        bad_sigma["sigma_m"] = serde_json::json!(0.0);
        assert!(publication(&reply(bad_sigma), "b").is_err());

        let lost_with_corners = serde_json::json!({
            "source": "lost",
            "corners_world": {"104": [[0.0, 0.0, 0.1], [0.01, 0.0, 0.1], [0.01, 0.01, 0.1], [0.0, 0.01, 0.1]]},
        });
        assert!(publication(&reply(lost_with_corners), "b").is_err());
    }
}
