use super::*;

fn detector() -> AprilTagDetector {
    let mut file = inventory::inventory_file();
    file["targets"]["marker"]["ids"] = serde_json::json!([3, 5]);
    let inventory = inventory::load(&file).unwrap();
    AprilTagDetectorFactory::new(&inventory, None, Some(0.5))
        .unwrap()
        .build(1)
        .unwrap()
}

fn gray_frame(width: u32, height: u32, bytes: Vec<u8>) -> (CameraCalibration, crate::FrameRecord) {
    let mut camera = synthetic_stereo_bundle()
        .cameras
        .remove("cam_left")
        .unwrap();
    camera.profile.width = width;
    camera.profile.height = height;
    camera.profile.format = PixelFormat::Y8;
    camera.intrinsics.width = width;
    camera.intrinsics.height = height;
    camera.intrinsics.cx = f64::from(width) / 2.0;
    camera.intrinsics.cy = f64::from(height) / 2.0;
    let frame = crate::FrameRecord {
        metadata: crate::FrameMetadata {
            sensor_name: camera.sensor_name.clone(),
            sensor_kind: crate::SensorKind::RealSense,
            sequence: 1,
            profile: camera.profile.clone(),
            timestamps: crate::FrameTimestamps {
                normalized_unix_ns: Some(300),
                source_ns: Some(200),
                host_unix_ns: 100,
                source_domain: crate::TimestampDomain::HostUnix,
                rtp_timestamp: None,
                pipeline_pts_ns: None,
                pipeline_dts_ns: None,
                host_monotonic_ns: 0,
            },
            dropped_before: 0,
            calibration_id: None,
            flags: Vec::new(),
            attributes: BTreeMap::new(),
        },
        payload: RecordedPayload::Video {
            format: PixelFormat::Y8,
            width,
            height,
            bytes,
        },
    };
    (camera, frame)
}

#[test]
fn each_tag_of_a_two_edge_target_gets_a_planar_pose_at_its_own_edge() {
    let mut file = inventory::inventory_file();
    file["targets"]["marker"]["ids"] = serde_json::json!([3, 5]);
    file["targets"]["marker"]["edge_m_by_id"] = serde_json::json!({"5": 0.015});
    let inventory = inventory::load(&file).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/tests/fixtures/fiducials/mixed.png");
    let image = image::open(path).unwrap().to_luma8();
    let (camera, frame) = gray_frame(image.width(), image.height(), image.into_raw());
    let mut detector = AprilTagDetectorFactory::new(&inventory, None, Some(1.0))
        .unwrap()
        .build(1)
        .unwrap();
    let found = detector.detect_frame(&camera, &frame).unwrap();
    assert_eq!(
        found.iter().map(|d| d.tag_id).collect::<BTreeSet<_>>(),
        BTreeSet::from([3, 5])
    );
    for detection in found {
        // Each tag spans 240 px at fx 900: its planar pose stands 900 * edge / 240 away.
        let edge = inventory.target("marker").unwrap().edge_of(detection.tag_id);
        assert!(
            detection
                .camera_from_tag_candidates
                .iter()
                .any(|pose| (pose.translation.z - 900.0 * edge / 240.0).abs() < 0.002),
            "tag {} at {edge} m",
            detection.tag_id
        );
    }
}

#[test]
fn invalid_byte_count_precedes_invalid_roi_and_valid_payload_checks_each_axis() {
    let mut detector = detector();
    let (camera, mut frame) = gray_frame(16, 12, vec![0; 191]);
    let reversed = DetectionRoi {
        x0: 9,
        y0: 1,
        x1: 8,
        y1: 12,
    };
    let error = detector
        .detect_frame_profiled(&camera, &frame, Some(reversed), false)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Y8 frame 16x12 carries 191 bytes, expected 192"
    );

    let RecordedPayload::Video { bytes, .. } = &mut frame.payload else {
        unreachable!()
    };
    bytes.push(0);
    for [x0, y0, x1, y1] in [[9, 1, 8, 12], [1, 9, 16, 8], [0, 0, 17, 12], [0, 0, 16, 13]] {
        let roi = DetectionRoi { x0, y0, x1, y1 };
        let error = detector
            .detect_frame_profiled(&camera, &frame, Some(roi), false)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("invalid detector ROI [{x0}, {y0}, {x1}, {y1}] for 16x12")
        );
    }
}

#[test]
fn cropped_tag_keeps_full_frame_corners_at_the_size_limit_and_falls_back_through_timestamps() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/tests/fixtures/fiducials/mixed.png");
    let image = image::open(path).unwrap().to_luma8();
    let (camera, mut frame) = gray_frame(image.width(), image.height(), image.into_raw());
    let mut detector = detector();
    // Enclose the last tile's tag 5 and exclude the other configured tag (3).
    let roi = Some(DetectionRoi {
        x0: 970,
        y0: 16,
        x1: 1270,
        y1: 305,
    });
    let reference = detector
        .detect_frame_profiled(&camera, &frame, roi, true)
        .unwrap();
    let [tag] = reference.detections.as_slice() else {
        panic!("expected one tag")
    };
    assert!(!tag.camera_from_tag_candidates.is_empty());
    let measured_side = tag.side_px;
    assert!((measured_side - 240.0).abs() < 2.0);
    detector.min_side_px = measured_side;
    for (normalized, source, expected_time) in [
        (Some(300), Some(200), 300),
        (None, Some(200), 200),
        (None, None, 100),
    ] {
        frame.metadata.timestamps.normalized_unix_ns = normalized;
        frame.metadata.timestamps.source_ns = source;
        let result = detector
            .detect_frame_profiled(&camera, &frame, roi, false)
            .unwrap();
        assert_eq!(result.roi_camera_count, 1);
        let [tag] = result.detections.as_slice() else {
            panic!("expected tag at size limit")
        };
        assert_eq!(tag.tag_id, 5);
        assert!(tag.camera_from_tag_candidates.is_empty());
        assert_eq!(tag.timestamp_ns, expected_time);
        let expected_corners = [[1000., 40.], [1240., 40.], [1240., 280.], [1000., 280.]];
        for (actual, [x, y]) in tag.corners_px.iter().zip(expected_corners) {
            assert!(
                (actual[0] - x).hypot(actual[1] - y) < 2.0,
                "corner {actual:?}"
            );
        }
    }
    detector.min_side_px = measured_side + 1e-6;
    assert!(
        detector
            .detect_frame_profiled(&camera, &frame, roi, false)
            .unwrap()
            .detections
            .is_empty()
    );
}
