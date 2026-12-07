"""Position limits of the generated XS1305 arm, including the fitted wrist bracket."""
import math
import xml.etree.ElementTree as ET

import arm_model
import gen_arm_urdf as gen
import pytest


def upstream_joint(index, lower, upper):
    return ET.fromstring(f"""<joint name="xarm/joint{index}" type="revolute">
        <parent link="a"/><child link="b"/><limit lower="{lower}" upper="{upper}"/></joint>""")


@pytest.mark.parametrize("joint, lower_deg, upper_deg", [
    (1, -178.2, 178.2), (2, -117, 116), (3, -178.2, 178.2), (4, -6, 178.2),
    (5, -178.2, 178.2), (6, -97, 178.2), (7, -108, 108),
])
def test_shipped_joint_travel(joint, lower_deg, upper_deg):
    limit = ET.parse(gen.OUT).find(f"joint[@name='xarm/joint{joint}']/limit")
    bounds = tuple(math.degrees(float(limit.attrib[key])) for key in ("lower", "upper"))
    assert bounds == pytest.approx((lower_deg, upper_deg), rel=0, abs=0.00001)
    # Supply the xacro's wide rotation window so each tighter endpoint must come from the generator.
    source = upstream_joint(joint, -0.99 * math.pi, 0.99 * math.pi)
    assert gen._joint(source, set())
    for key in ("lower", "upper"):
        assert float(source.find("limit").attrib[key]) == float(limit.attrib[key])


@pytest.mark.parametrize("index", [2, 4, 6, 7])
def test_generator_keeps_narrower_upstream_limits(index):
    joint = upstream_joint(index, -0.05, 0.05)
    assert gen._joint(joint, set())
    assert joint.find("limit").attrib == {"lower": "-0.05", "upper": "0.05"}


def test_inspect_wrist_windows_fit_inside_the_urdf():
    model = arm_model.for_arm("xarm", gen.REPO)
    urdf = ET.parse(gen.OUT)
    for index, (lower, upper) in zip(model.wrist, model.wrist_range_rad, strict=True):
        name = model.joint_names("xarm")[index]
        limit = urdf.find(f"joint[@name='{name}']/limit")
        assert float(limit.attrib["lower"]) <= lower < upper <= float(limit.attrib["upper"]), name
