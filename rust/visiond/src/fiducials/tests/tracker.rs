use super::*;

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
