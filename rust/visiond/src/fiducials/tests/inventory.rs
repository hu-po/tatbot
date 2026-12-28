use super::*;
use serde_json::{Value, json};

pub(super) fn inventory_file() -> Value {
    json!({
        "schema_version": 2,
        "family": "apriltag_16h5",
        "detector": {"calibration": {}, "live": {}},
        "targets": {"marker": {
            "family": "apriltag_36h11", "role": "test", "ids": [5], "edge_m": 0.05
        }}
    })
}

pub(super) fn load(file: &Value) -> Result<FiducialInventory> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fiducials.json");
    fs::write(&path, serde_json::to_vec(file)?)?;
    FiducialInventory::load(path)
}

fn assert_error(file: &Value, expected: &str) {
    assert_eq!(load(file).unwrap_err().to_string(), expected, "{file}");
}

#[test]
fn only_schema_one_inherits_an_omitted_family() {
    let mut file = inventory_file();
    file["targets"]["marker"]
        .as_object_mut()
        .unwrap()
        .remove("family");
    assert_error(
        &file,
        "target marker must explicitly name a supported family",
    );

    file["schema_version"] = json!(1);
    assert_eq!(
        load(&file).unwrap().targets["marker"].family,
        "apriltag_16h5"
    );
}

#[test]
fn target_family_sets_id_capacity_before_profile_validation() {
    for (family, capacity) in [("apriltag_16h5", 30), ("apriltag_36h11", 587)] {
        let mut file = inventory_file();
        file["targets"]["marker"]["family"] = json!(family);
        file["targets"]["marker"]["ids"] = json!([capacity - 1]);
        load(&file).unwrap();
        file["targets"]["marker"]["ids"] = json!([capacity]);
        file["detector"] = json!({});
        assert_error(&file, "target marker ids exceed family capacity");
    }
}

#[test]
fn both_detector_profiles_are_required_and_their_numeric_limits_are_checked() {
    for name in ["calibration", "live"] {
        let mut file = inventory_file();
        file["detector"].as_object_mut().unwrap().remove(name);
        assert_error(
            &file,
            &format!("fiducial inventory has no detector profile {name}"),
        );
        for invalid in [
            json!({"scale": 0}),
            json!({"scale": 1.01}),
            json!({"min_side_px": 0}),
            json!({"quad_decimate": 0}),
        ] {
            file["detector"][name] = invalid;
            assert_error(&file, &format!("invalid fiducial detector profile {name}"));
        }
    }
}

#[test]
fn target_limits_report_the_field_group_that_failed() {
    let invalid = "invalid fiducial target marker";
    let count = "invalid minimum acquisition count for marker";
    let quality = "invalid calibration quality gate for marker";
    for (field, value, reason) in [
        ("ids", json!([]), invalid),
        ("ids", json!([5, 5]), invalid),
        ("edge_m", json!(0), invalid),
        ("parent_frame", json!(" "), invalid),
        (
            "role",
            json!("rigid_ee"),
            "fiducial target marker has no parent_frame",
        ),
        ("minimum_acquisition_ids", json!(0), count),
        ("minimum_acquisition_ids", json!(2), count),
        ("minimum_calibration_observations", json!(3), quality),
        ("minimum_calibration_poses_per_id", json!(1), quality),
        ("max_calibration_corner_px", json!(0), quality),
        ("max_calibration_residual_mm", json!(0), quality),
        ("max_calibration_parent_distance_mm", json!(0), quality),
        (
            "edge_m_by_id",
            json!({"6": 0.015}),
            "edge_m_by_id of marker names 6, which is not one of its ids",
        ),
        (
            "edge_m_by_id",
            json!({"5": 0}),
            "edge_m_by_id of marker gives 5 an edge that is not a positive length",
        ),
        (
            "edge_m_by_id",
            json!({"5": -0.015}),
            "edge_m_by_id of marker gives 5 an edge that is not a positive length",
        ),
    ] {
        let mut file = inventory_file();
        file["targets"]["marker"][field] = value;
        assert_error(&file, reason);
    }
}

#[test]
fn edge_m_by_id_gives_its_decimal_ids_their_own_edge() {
    let mut file = inventory_file();
    file["targets"]["marker"]["ids"] = json!([5, 6]);
    file["targets"]["marker"]["edge_m_by_id"] = json!({"6": 0.015});
    let inventory = load(&file).unwrap();
    let marker = inventory.target("marker").unwrap();
    assert_eq!((marker.edge_of(5), marker.edge_of(6)), (0.05, 0.015));
    // A key the Python loader refuses as no decimal id fails to parse here.
    for key in ["six", "6.0", "-6", "06", "+6", " 6", ""] {
        file["targets"]["marker"]["edge_m_by_id"] = json!({key: 0.015});
        let error = load(&file).unwrap_err();
        assert!(format!("{error:#}").starts_with("parsing "), "{key:?}: {error:#}");
    }
    for edge in [json!("0.015"), json!(true), json!(null)] {
        file["targets"]["marker"]["edge_m_by_id"] = json!({"6": edge});
        assert!(load(&file).is_err(), "{edge}");
    }
}

#[test]
fn only_same_family_duplicate_ids_need_one_explicit_group() {
    let mut file = inventory_file();
    file["targets"]["other"] = file["targets"]["marker"].clone();
    let reason = "id 5 is duplicated without one ambiguity_group";
    assert_error(&file, reason);
    file["targets"]["marker"]["ambiguity_group"] = json!("shared");
    assert_error(&file, reason);
    file["targets"]["other"]["ambiguity_group"] = json!("different");
    assert_error(&file, reason);

    file["targets"]["other"]["ambiguity_group"] = json!("shared");
    load(&file).unwrap();
    file["targets"]["other"]["family"] = json!("apriltag_16h5");
    file["targets"]["other"]
        .as_object_mut()
        .unwrap()
        .remove("ambiguity_group");
    load(&file).unwrap();
}

#[test]
fn spares_use_top_level_capacity_and_cannot_repeat_or_overlap_a_mounted_id() {
    let mut file = inventory_file();
    file["printing"] = json!({"spare_ids": [29]});
    load(&file).unwrap();
    for ids in [json!([30]), json!([29, 29]), json!([5])] {
        file["printing"]["spare_ids"] = ids;
        assert_error(
            &file,
            "spare fiducial ids overlap mounted targets or each other",
        );
    }
}
