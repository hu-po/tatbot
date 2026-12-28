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

#[test]
fn one_camera_continues_an_active_track_on_one_sticker_and_never_starts_one() {
    let mut calibration = synthetic_stereo_bundle();
    let kept = calibration.cameras.keys().next().unwrap().clone();
    calibration.cameras.retain(|name, _| *name == kept);
    let (mut tracker, layout) = two_tag_wrist_tracker(&calibration);
    let camera = CameraModel::new(&calibration.cameras[&kept]).unwrap();
    // A turned end effector, so neither sticker faces the camera.
    let pose = |x: f64| {
        Isometry3::from_parts(
            Translation3::new(x, 0.0, 1.1),
            UnitQuaternion::from_euler_angles(0.3, -0.2, 0.1),
        )
    };
    // What the detector reports: each sticker's corners and its planar pose's two solutions, here the mirror one
    // (29 degrees off) listed first.
    let seen = |pose: &Isometry3<f64>, tag_ids: &[usize], timestamp_ns| {
        let mut detections = project_layout_tags(&calibration, &layout, pose, tag_ids, timestamp_ns);
        for detection in &mut detections {
            let truth = camera.world_from_camera.inverse() * pose * layout.ee_from_tag[&detection.tag_id];
            let mirror = truth * Isometry3::rotation(Vector3::x() * 0.5);
            detection.camera_from_tag_candidates = vec![mirror, truth];
        }
        detections
    };
    let update = |tracker: &mut RustEeTracker, sequence, timestamp_ns, detections| {
        tracker.update_constrained(sequence, timestamp_ns, 0, detections, 0.0, 0.0, Instant::now(), 0)
    };

    let alone = update(&mut tracker, 1, 1_000_000_000, seen(&pose(0.0), &[3], 1_000_000_000));
    assert_eq!(alone.status, "unavailable");
    assert!(alone.reason.as_deref().unwrap().contains("acquisition needs 2 tag ids"));
    let pair = update(&mut tracker, 2, 1_000_000_000, seen(&pose(0.0), &[3, 6], 1_000_000_000));
    assert_eq!(pair.status, "measured", "{:?}", pair.reason);

    // 50 ms on, 10 mm along: the one sticker continues the track, on the solution nearest it.
    let moved = pose(0.01);
    let single = update(&mut tracker, 3, 1_050_000_000, seen(&moved, &[3], 1_050_000_000));
    assert_eq!(single.status, "measured", "{:?}", single.reason);
    assert_eq!(single.used_tags, [3]);
    let measured = isometry_from_array(single.world_from_ee.unwrap()).unwrap();
    assert!((measured.translation.vector - moved.translation.vector).norm() < 1e-6);
    assert!((moved.rotation.inverse() * measured.rotation).angle() < 1e-6);

    // A frame the detector computed no planar poses for continues from the prediction.
    let further = pose(0.02);
    let mut bare = seen(&further, &[3], 1_100_000_000);
    bare[0].camera_from_tag_candidates.clear();
    let continued = update(&mut tracker, 4, 1_100_000_000, bare);
    assert_eq!(continued.status, "measured", "{:?}", continued.reason);
    let measured = isometry_from_array(continued.world_from_ee.unwrap()).unwrap();
    assert!((measured.translation.vector - further.translation.vector).norm() < 1e-6);

    // Once the track has aged past its horizon, one sticker starts nothing.
    let expired = update(&mut tracker, 5, 1_450_000_000, seen(&further, &[3], 1_450_000_000));
    assert_eq!(expired.status, "unavailable");
    assert!(expired.reason.as_deref().unwrap().contains("without an active track"));
}

/// One rigid body carrying a 19.5 mm tag (20) and a 15 mm one (21): its inventory target and its layout.
fn two_edge_target() -> (FiducialInventory, WristLayout) {
    let target: TargetSpec = serde_json::from_value(serde_json::json!({
        "family": "apriltag_36h11",
        "role": "rigid_ee",
        "ids": [20, 21],
        "edge_m": 0.0195,
        "edge_m_by_id": {"21": 0.015},
        "parent_frame": "xarm/end_effector",
        "minimum_acquisition_ids": 2,
    }))
    .unwrap();
    let inventory = FiducialInventory {
        detector: BTreeMap::new(),
        targets: BTreeMap::from([("hub".into(), target)]),
        inventory_hash: "synthetic-inventory".into(),
        source: PathBuf::from("synthetic"),
    };
    let layout = WristLayout {
        family: "apriltag_36h11".into(),
        require_family_ids: BTreeSet::new(),
        calibration_status: "calibrated".into(),
        edge_m: 0.0195,
        edge_m_by_id: BTreeMap::from([(21, 0.015)]),
        ee_from_tag: BTreeMap::from([
            (20, Isometry3::translation(-0.035, 0.0, 0.0)),
            (
                21,
                Isometry3::from_parts(
                    Translation3::new(0.035, 0.01, 0.01),
                    UnitQuaternion::from_euler_angles(0.08, -0.12, 0.15),
                ),
            ),
        ]),
        parent_frame: "xarm/end_effector".into(),
        layout_hash: "synthetic-layout".into(),
        inventory_hash: "synthetic-inventory".into(),
    };
    (inventory, layout)
}

fn ungated() -> EstimatorConfig {
    EstimatorConfig {
        max_condition: f64::INFINITY,
        max_translation_sigma_mm: f64::INFINITY,
        max_rotation_sigma_deg: f64::INFINITY,
        ..EstimatorConfig::default()
    }
}

#[test]
fn a_19_5_mm_and_a_15_mm_tag_give_the_pose_each_modelled_at_its_own_edge() {
    let calibration = synthetic_stereo_bundle();
    let (inventory, layout) = two_edge_target();
    let truth = Isometry3::from_parts(
        Translation3::new(0.03, -0.02, 1.1),
        UnitQuaternion::from_euler_angles(0.12, -0.16, 0.08),
    );
    // The corners each printed tag shows, drawn from its edge here rather than from the layout under test.
    let mut detections = Vec::new();
    for (name, camera) in &calibration.cameras {
        let camera = CameraModel::new(camera).unwrap();
        for (tag_id, edge_m) in [(20, 0.0195), (21, 0.015)] {
            let corners_px = CORNER_SIGNS.map(|[x, y]| {
                let corner = Point3::new(x * edge_m / 2.0, y * edge_m / 2.0, 0.0);
                let pixel = camera.project(&(truth * layout.ee_from_tag[&tag_id] * corner)).unwrap();
                [pixel.x, pixel.y]
            });
            detections.push(FiducialDetection {
                family: Some(layout.family.clone()),
                camera: name.clone(),
                tag_id,
                corners_px,
                timestamp_ns: 1_000_000_000,
                side_px: 40.0,
                decision_margin: 100.0,
                hamming: 0,
                camera_from_tag_candidates: Vec::new(),
            });
        }
    }
    let solve = |layout: WristLayout| {
        let mut tracker = RustEeTracker::new(&calibration, &inventory, layout, ungated()).unwrap();
        tracker.update_constrained(1, 1_000_000_000, 0, detections.clone(), 0.0, 0.0, Instant::now(), 0)
    };

    let estimate = solve(layout.clone());
    assert_eq!(estimate.status, "measured", "{:?}", estimate.reason);
    assert_eq!(estimate.used_tags, [20, 21]);
    assert!(estimate.reprojection_rmse_px.unwrap() < 1e-5);
    let measured = isometry_from_array(estimate.world_from_ee.unwrap()).unwrap();
    assert!((measured.translation.vector - truth.translation.vector).norm() < 1e-6);
    assert!((measured.rotation.inverse() * truth.rotation).angle() < 1e-6);

    // The same corners with the 15 mm tag modelled at the target's 19.5 mm fit no pose: the best is a pixel off.
    let mut one_edge = layout;
    one_edge.edge_m_by_id.clear();
    let missed = solve(one_edge);
    assert!(
        missed.reprojection_rmse_px.is_none_or(|rmse| rmse > 0.5),
        "{} {:?} {:?}",
        missed.status,
        missed.reason,
        missed.reprojection_rmse_px
    );
}

#[test]
fn a_lone_tag_continuing_a_track_is_held_to_its_own_edges_condition_limit() {
    let mut calibration = synthetic_stereo_bundle();
    let kept = calibration.cameras.keys().next().unwrap().clone();
    calibration.cameras.retain(|name, _| *name == kept);
    let (inventory, layout) = two_edge_target();
    let camera = CameraModel::new(&calibration.cameras[&kept]).unwrap();
    let pose = |x: f64| {
        Isometry3::from_parts(
            Translation3::new(x, 0.0, 1.1),
            UnitQuaternion::from_euler_angles(0.3, -0.2, 0.1),
        )
    };
    // What the detector reports: each tag's corners and its planar pose.
    let seen = |pose: &Isometry3<f64>, tag_ids: &[usize], timestamp_ns| {
        let mut detections = project_layout_tags(&calibration, &layout, pose, tag_ids, timestamp_ns);
        for detection in &mut detections {
            detection.camera_from_tag_candidates =
                vec![camera.world_from_camera.inverse() * pose * layout.ee_from_tag[&detection.tag_id]];
        }
        detections
    };
    let mut tracker = RustEeTracker::new(&calibration, &inventory, layout.clone(), ungated()).unwrap();
    let pair = tracker.update_constrained(
        1, 1_000_000_000, 0, seen(&pose(0.0), &[20, 21], 1_000_000_000), 0.0, 0.0, Instant::now(), 0,
    );
    assert_eq!(pair.status, "measured", "{:?}", pair.reason);

    // The lone 15 mm tag's condition: inside its own edge's limit, past the target's 19.5 mm edge's.
    let time = 1_050_000_000;
    let lone = seen(&pose(0.01), &[21], time);
    let condition = tracker.estimate(&lone, time, 0).unwrap().condition;
    tracker.config = EstimatorConfig {
        max_condition: condition,
        condition_edge_m: 0.015,
        ..ungated()
    };
    assert!(tracker.config.max_condition_for(0.0195) < condition);
    let continued = tracker.update_constrained(2, time, 0, lone, 0.0, 0.0, Instant::now(), 0);
    assert_eq!(continued.status, "measured", "{:?}", continued.reason);
    assert_eq!(continued.used_tags, [21]);

    // The lone 19.5 mm tag's: past its own edge's limit, inside the 15 mm tag's.
    let time = 1_100_000_000;
    let lone = seen(&pose(0.02), &[20], time);
    tracker.config = ungated();
    let condition = tracker.estimate(&lone, time, 0).unwrap().condition;
    tracker.config = EstimatorConfig {
        max_condition: 0.99 * condition,
        condition_edge_m: 0.0195,
        ..ungated()
    };
    assert!(tracker.config.max_condition_for(0.015) > condition);
    let refused = tracker.update_constrained(3, time, 0, lone, 0.0, 0.0, Instant::now(), 0);
    assert_eq!(refused.status, "predicted");
    assert_eq!(
        refused.reason,
        Some(format!("pose condition {condition:.1} exceeds gate"))
    );
}
