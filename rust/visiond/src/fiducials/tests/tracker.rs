use super::*;

#[test]
fn final_gate_rejection_predicts_from_the_last_accepted_motion() {
    let calibration = synthetic_stereo_bundle();
    let (mut tracker, layout) = two_tag_wrist_tracker(&calibration);
    let observations = |x, timestamp_ns| {
        project_layout_tags(
            &calibration,
            &layout,
            &Isometry3::translation(x, 0.0, 1.1),
            &[3, 6],
            timestamp_ns,
        )
    };
    for (seq, time, x) in [(1, 1_000_000_000, 0.0), (2, 1_050_000_000, 0.05)] {
        let estimate = tracker.update_constrained(
            seq,
            time,
            0,
            observations(x, time),
            0.0,
            0.0,
            Instant::now(),
            0,
        );
        assert_eq!(estimate.status, "measured", "{:?}", estimate.reason);
    }
    let last_pose = tracker.last_pose;
    let last_twist = tracker.twist;

    // This measurement disagrees with extrapolation. One noisy corner gives
    // nonzero RMSE and uncertainty while keeping both tags in source consensus.
    let time = 1_100_000_000;
    let mut detections = observations(0.025, time);
    detections[0].corners_px[0][0] += 1.0;
    let measured = tracker.estimate(&detections, time, 0).unwrap();
    assert_eq!(measured.detections.len(), detections.len());
    let rmse = measured.rmse;
    let condition = measured.condition;
    let mm = measured.translation_sigma_mm;
    let deg = measured.rotation_sigma_deg;
    assert!(rmse > 0.0 && condition > 1.0 && mm > 0.0 && deg > 0.0);

    // Relax the gates in order. Equality permits the next gate to decide.
    for (rmse_limit, condition_limit, mm_limit, deg_limit, reason) in [
        (
            0.0,
            1.0,
            0.0,
            0.0,
            format!("reprojection RMSE {rmse:.2} px exceeds gate"),
        ),
        (
            rmse,
            1.0,
            0.0,
            0.0,
            format!("pose condition {condition:.1} exceeds gate"),
        ),
        (
            rmse,
            condition,
            0.0,
            deg,
            format!(
                "pose uncertainty {mm:.2} mm / {deg:.2} deg exceeds 0.00 mm / {deg:.2} deg gate"
            ),
        ),
        (
            rmse,
            condition,
            mm,
            0.0,
            format!(
                "pose uncertainty {mm:.2} mm / {deg:.2} deg exceeds {mm:.2} mm / 0.00 deg gate"
            ),
        ),
    ] {
        tracker.config.max_total_rmse_px = rmse_limit;
        tracker.config.max_condition = condition_limit;
        tracker.config.max_translation_sigma_mm = mm_limit;
        tracker.config.max_rotation_sigma_deg = deg_limit;
        let rejected =
            tracker.update_constrained(3, time, 0, detections.clone(), 0.0, 0.0, Instant::now(), 0);
        assert_eq!(rejected.reason.as_deref(), Some(reason.as_str()));
        assert_eq!(rejected.status, "predicted");
        let predicted = isometry_from_array(rejected.world_from_ee.unwrap()).unwrap();
        let expected = Isometry3::translation(0.10, 0.0, 1.1);
        assert!((predicted.to_homogeneous() - expected.to_homogeneous()).norm() < 1e-6);
        assert_eq!(rejected.twist, Some(last_twist));
        assert_eq!(tracker.last_pose, last_pose);
        assert_eq!(tracker.twist, last_twist);
    }
    tracker.config.max_rotation_sigma_deg = deg;
    let accepted = tracker.update_constrained(3, time, 0, detections, 0.0, 0.0, Instant::now(), 0);
    assert_eq!(accepted.status, "measured", "{:?}", accepted.reason);
}

#[test]
fn unobservable_rotation_reports_singular_covariance() {
    let calibration = synthetic_stereo_bundle();
    let (mut tracker, _) = two_tag_wrist_tracker(&calibration);
    // Collapse all model corners onto the EE origin. Translation remains
    // observable in stereo, but the rotational Jacobian columns are zero.
    tracker.layout.edge_m = 0.0;
    tracker
        .layout
        .ee_from_tag
        .values_mut()
        .for_each(|tag| *tag = Isometry3::identity());
    tracker.config.max_condition = 1.0;
    let time = 1_000_000_000;
    let pose = Isometry3::translation(0.0, 0.0, 1.1);
    let detections = project_layout_tags(&calibration, &tracker.layout, &pose, &[3, 6], time);
    let result = tracker.update_constrained(1, time, 0, detections, 0.0, 0.0, Instant::now(), 0);
    assert_eq!(
        result.reason.as_deref(),
        Some("fiducial covariance matrix is singular")
    );
    assert_eq!(result.status, "unavailable");
}

#[test]
fn prediction_and_active_twist_include_both_horizon_endpoints() {
    let (mut tracker, _) = two_tag_wrist_tracker(&synthetic_stereo_bundle());
    let last_ns = 1_000_000_000;
    tracker.last_pose = Some((last_ns, Isometry3::translation(1.0, 2.0, 3.0)));
    tracker.twist = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    tracker.config.prediction_horizon_ms = 125.0;
    for (age_ns, expected_x) in [
        (-1, None),
        (0, Some(1.0)),
        (125_000_000, Some(1.25)),
        (125_000_001, None),
    ] {
        let time = last_ns + age_ns;
        assert_eq!(
            tracker.predict_pose(time),
            expected_x.map(|x| Isometry3::translation(x, 2.0, 3.0)),
            "age {age_ns}"
        );
        assert_eq!(
            tracker.active_twist(time),
            if expected_x.is_some() {
                tracker.twist
            } else {
                [0.0; 6]
            },
            "age {age_ns}"
        );
    }
}
