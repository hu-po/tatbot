"""What calibration, the art pipeline and the simulator ask of the planner; no ROS imports.
Frames are <arm>/base_link <- X in metres, with seven revolute joints in radians. The loaded TCP's +z points along the tool.
"""
from __future__ import annotations

from pathlib import Path

from tatbot_motion import _kernels
from tatbot_motion.clik import Kinematics, PlanError
from tatbot_motion.plan import Trajectory, plan_travel, probe_travel_m

__all__ = ["Kinematics", "PlanError", "Trajectory", "load_motion", "motion_path", "plan_travel", "probe_travel_m"]


def motion_path() -> Path:
    """The motion.yaml load_motion reads by default: the source tree's, else the installed share's."""
    path = Path(__file__).resolve().parents[1] / "config" / "motion.yaml"
    if not path.is_file():
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory("tatbot_motion")) / "config" / "motion.yaml"
    return path


def load_motion(path: str | Path | None = None) -> dict:
    """motion.yaml (format tatbot-motion, version 1): the source tree's config/motion.yaml by default."""
    import yaml

    path = Path(path) if path else motion_path()
    motion = yaml.safe_load(path.read_text())
    # Validate exactly the mapping returned to the planner. Raw YAML can give
    # different results in yaml-cpp and PyYAML (duplicate keys, aliases, types).
    normalized = yaml.dump(motion, Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper))
    _kernels.native.validate_motion_yaml(normalized, str(path))
    return motion
