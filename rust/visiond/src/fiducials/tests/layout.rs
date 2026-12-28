use super::*;
use serde_json::{Value, json};

/// A target whose tag 20 has a 19.5 mm black edge and tag 21 a 15 mm one, and its layout as
/// scripts/vision/export_wrist_tags.py writes it (scripts/tests/test_fiducial_inventory.py holds the
/// exporter to this file).
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/tests/fixtures/fiducials")
        .join(name)
}

#[test]
fn a_layout_the_python_exporter_wrote_keeps_each_tags_own_edge() {
    let inventory = FiducialInventory::load(fixture("two-edge-inventory.json")).unwrap();
    let target = inventory.target("two_edges").unwrap();
    assert_eq!((target.edge_of(20), target.edge_of(21)), (0.0195, 0.015));
    let layout = WristLayout::load(fixture("two-edge-layout.json"), &inventory, false).unwrap();
    assert_eq!((layout.edge_of(20), layout.edge_of(21)), (0.0195, 0.015));
    assert_eq!(layout.smallest_edge_m(), 0.015);
    for id in [20, 21] {
        let corners = layout.corners_ee(id).unwrap();
        assert!(((corners[1] - corners[0]).norm() - layout.edge_of(id)).abs() < 1e-12);
    }
}

#[test]
fn a_layout_tag_whose_edge_is_not_the_inventorys_is_refused() {
    let inventory = FiducialInventory::load(fixture("two-edge-inventory.json")).unwrap();
    let written: Value =
        serde_json::from_slice(&fs::read(fixture("two-edge-layout.json")).unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let refusal = |change: &dyn Fn(&mut Value)| {
        let mut layout = written.clone();
        change(&mut layout);
        let path = dir.path().join("layout.json");
        fs::write(&path, serde_json::to_vec(&layout).unwrap()).unwrap();
        let error = WristLayout::load_target(&path, &inventory, "two_edges", false).unwrap_err();
        error.to_string()
    };
    // Without its own edge, tag 21 reads at the layout's 19.5 mm.
    assert_eq!(
        refusal(&|layout| {
            layout["tags"]["21"].as_object_mut().unwrap().remove("edge_m");
        }),
        "wrist layout edge of tag 21 differs from inventory"
    );
    assert_eq!(
        refusal(&|layout| layout["tags"]["20"]["edge_m"] = json!(0.015)),
        "wrist layout edge of tag 20 differs from inventory"
    );
    assert_eq!(
        refusal(&|layout| layout["edge_m"] = json!(0.015)),
        "wrist layout edge differs from inventory"
    );
}
