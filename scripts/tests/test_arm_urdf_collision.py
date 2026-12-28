"""urdf/xarm7.urdf's end-effector collision (scripts/gen_arm_urdf.py): each part on the flange (the hub and what its
ports carry) as its own mesh where its visual stands, each camera's case as its mesh, its body as a box and its cable
as a cylinder out of the case's connector shroud."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "lib"))
import gen_arm_urdf as gen  # noqa: E402
import hub_layout  # noqa: E402
import stl_extent  # noqa: E402

URDF = ET.parse(REPO / "urdf" / "xarm7.urdf").getroot()


def _collisions(link: str, shape: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(centre, sizes) of each of a link's collision primitives of one shape: a box's sides, a cylinder's (radius,
    length)."""
    out = []
    for collision in URDF.find(f"link[@name='{link}']").findall("collision"):
        geometry = collision.find(f"geometry/{shape}")
        if geometry is not None:
            sizes = geometry.get("size", f"{geometry.get('radius')} {geometry.get('length')}")
            out.append((np.array(collision.find("origin").get("xyz").split(), float), np.array(sizes.split(), float)))
    return out


def _vertices(mesh: Path, scale: float, frame) -> np.ndarray:
    return np.array(stl_extent.moved(frame, [p for triangle in stl_extent.triangles(mesh, scale) for p in triangle]))


def _placed(element: ET.Element) -> tuple[str, str, str, str]:
    origin, mesh = element.find("origin"), element.find("geometry/mesh")
    return mesh.get("filename"), mesh.get("scale"), origin.get("xyz"), origin.get("rpy")


def test_each_part_on_the_flange_collides_as_its_own_mesh_where_its_visual_stands():
    link = URDF.find("link[@name='xarm/end_effector']")
    visuals = [_placed(visual) for visual in link.findall("visual")]
    collisions = [_placed(collision) for collision in link.findall("collision")]
    assert collisions == visuals
    parts = [name for name, *_ in gen.end_effector_parts()]
    assert parts[0] == "hub" and len(parts) == len(collisions)
    for port, fitted in gen.FITTED.items():
        expected = () if fitted == "tool" else gen.MODULE_PARTS.get(fitted, gen.MODULE_PARTS["camera"])
        assert [name for name in parts if name.endswith(port)] == [f"{part}{port}" for part in expected]


@pytest.mark.parametrize("module", hub_layout.TOOL_MODULES)
def test_a_tools_module_sits_on_the_tool_port_as_the_hubs_parts_turn_onto_theirs(module):
    """The tool block's module (tool_urdf.module_lines) stands where end_effector_parts would put its parts on the
    tool port: the same mesh, the same rotation, at the flange centre."""
    link7_from_cad = gen._frame(((0, 0, 0), (0, 0, 0)), gen.LINK7_FROM_CAD)
    parts = gen._hub()["parts"]
    for name, mesh, rpy in hub_layout.tool_module_parts(module):
        built = name.removesuffix(hub_layout.TOOL_PORT)
        assert mesh == gen.HUB / parts[built]["file"] and (REPO / "urdf" / mesh).is_file()
        turn = gen.port_turn(gen.PORT_AZIMUTH_DEG[hub_layout.TOOL_PORT] - gen.PORT_AZIMUTH_DEG[parts[built]["built_on"]])
        assert np.allclose(gen._frame(((0, 0, 0), rpy)), gen._matmul(link7_from_cad, turn), atol=1e-9)


def test_the_probe_modules_tags_are_its_inventory_targets_and_turn_with_it():
    """Each tag stands out along its own face, TAG_LIFT_M off the CAD's centre turned onto the tool port."""
    target = json.loads((REPO / "config/fiducials.json").read_text())["targets"]["probe"]
    tags = {tag: (mesh, gen._frame((xyz, rpy))) for tag, mesh, xyz, rpy in hub_layout.module_tags("probe")}
    assert set(tags) == set(target["ids"])
    record = gen._hub()["parts"]["probe-module"]
    turn = np.array(gen.port_turn(gen.PORT_AZIMUTH_DEG[hub_layout.TOOL_PORT] - gen.PORT_AZIMUTH_DEG[record["built_on"]]))
    about_tool = np.array(gen.LINK7_FROM_CAD) @ turn[:3, :3] @ np.array(gen.LINK7_FROM_CAD).T
    for tag, (centre, face, top) in hub_layout.MODULE_TAGS["probe"].items():
        mesh, frame = tags[tag]
        frame = np.array(frame)
        assert (REPO / "urdf" / mesh).is_file()
        assert np.allclose(frame[:3, 2], about_tool @ face, atol=1e-4)
        assert np.allclose(frame[:3, 1], about_tool @ top, atol=1e-4)
        assert np.allclose(frame[:3, 3], about_tool @ (np.array(centre) / 1000 + hub_layout.TAG_LIFT_M * np.array(face)),
                           atol=1e-6)
    assert hub_layout.module_tags("marker") == []


@pytest.mark.parametrize(("part", "port", "azimuth_deg"), [("camera-module", "+y", 90.0), ("v8-frame", "-y", -90.0),
                                                          ("light-module", "-x", 180.0)])
def test_a_part_turns_about_the_tool_axis_onto_its_port(part, port, azimuth_deg):
    """A part built on one port lands on another turned about link 7's z by the ports' azimuths apart, its height
    along the tool unchanged."""
    record = gen._hub()["parts"][part]
    link7_from_cad = gen._frame(((0, 0, 0), (0, 0, 0)), gen.LINK7_FROM_CAD)
    built = gen.PORT_AZIMUTH_DEG[record["built_on"]]
    turn = gen.port_turn(gen.PORT_AZIMUTH_DEG[port] - built)
    mesh = REPO / "urdf" / gen.HUB / record["file"]
    at_build = _vertices(mesh, 0.001, link7_from_cad)
    on_port = _vertices(mesh, 0.001, gen._matmul(link7_from_cad, turn))
    a = np.radians(azimuth_deg - built)
    expected = at_build @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(on_port, expected, atol=1e-9)


@pytest.mark.parametrize("camera", sorted(gen.camera_ports()))
def test_a_cameras_case_is_its_mesh_its_body_a_box_and_its_cable_leaves_the_shroud(camera):
    """The camera case uses its mesh with no margin: a box about it refused dips the arm makes every draw."""
    case_mesh = URDF.find(f"link[@name='xarm/{camera}_mount_d405']/collision/geometry/mesh")
    assert case_mesh.get("filename") == "meshes/wxai/camera_mount_d405.stl" and case_mesh.get("scale") is None
    (centre, size), = _collisions(f"xarm/{camera}_link", "box")
    body = _vertices(REPO / "urdf" / "meshes" / "cameras" / "d405.stl", 0.001, gen._frame(gen.CAMERA_TO_BODY))
    assert np.min(size / 2 - np.abs(body - centre), axis=1).min() > -1e-6   # the box holds every point of the body
    assert sorted(size) == pytest.approx([0.023, 0.042, 0.042], abs=0.0005)   # the D405's published case
    camera_from_case = gen._inverse(gen._matmul(gen._frame(gen.CASE_TO_SCREW), gen._frame(gen.SCREW_TO_CAMERA)))
    case = _vertices(REPO / "urdf" / "meshes" / "wxai" / "camera_mount_d405.stl", 1.0, camera_from_case)
    (at, (radius, length)), = _collisions(f"xarm/{camera}_link", "cylinder")
    assert radius == pytest.approx(gen.CABLE_RADIUS_M + gen.COLLISION_MARGIN_M)
    assert at[1] - length / 2 == pytest.approx(case[:, 1].max() - gen.COLLISION_MARGIN_M, abs=1e-5)   # from the case's +y end
    assert at[1] + length / 2 == pytest.approx(case[:, 1].max() + gen.CABLE_REACH_M + gen.COLLISION_MARGIN_M, abs=1e-5)
    shroud = case[case[:, 1] > body[:, 1].max() + 0.005]   # the case past the camera's own +y face
    assert shroud[:, 0].min() < at[0] < shroud[:, 0].max() and shroud[:, 2].min() < at[2] < shroud[:, 2].max()


def test_each_camera_rides_the_module_on_its_port():
    """A camera's case stands out from the tool on its module's side: its link 7 azimuth within 15 deg of the port's."""
    from urdf_kinematics import UrdfChain

    sys.path.insert(0, str(REPO / "scripts" / "vision"))
    chain = UrdfChain(REPO / "urdf" / "xarm7.urdf")
    link7 = np.linalg.inv(chain.link_pose("xarm/link7", {}))
    for camera, port in gen.camera_ports().items():
        x, y, _ = (link7 @ chain.link_pose(f"xarm/{camera}_link", {}))[:3, 3]
        off = (np.degrees(np.arctan2(y, x)) - gen.PORT_AZIMUTH_DEG[port] + 180.0) % 360.0 - 180.0
        assert abs(off) < 15.0 and np.hypot(x, y) > 0.08, (camera, port, off)
