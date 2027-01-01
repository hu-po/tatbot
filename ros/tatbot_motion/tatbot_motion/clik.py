"""URDF kinematics and damped-least-squares CLIK for the ROS drawing stack."""
from __future__ import annotations

import numpy as np
from tatbot_description import arm_model, repo_root, robot_description

from . import _kernels


class PlanError(RuntimeError):
    """The planner cannot produce the motion: a joint limit on the way, or a tip it cannot follow."""


class Kinematics:
    """The arm in controller joint order; a pose is <base> <- <arm>/tcp."""

    def __init__(self, urdf_xml: str, arm: str = "xarm", *, base: str | None = None, repo=None):
        """Express poses in the named URDF frame, defaulting to the arm's base link."""
        root = repo_root(repo)
        self.arm = arm
        self.urdf_xml = urdf_xml
        self.arm_model = arm_model.for_arm(arm, root)
        self.joint_names = self.arm_model.joint_names(arm)
        self.n = self.arm_model.n
        self.revolute = self.arm_model.arm_index
        self._native = _kernels.models().NativeKinematics(str(root), arm, urdf_xml, base or "")
        self.lower = self._native.lower.copy()
        self.upper = self._native.upper.copy()

    @classmethod
    def from_repo(cls, repo=None, arm: str = "xarm") -> "Kinematics":
        root = repo_root(repo)
        return cls(robot_description(root, arms=(arm,)), arm, repo=root)

    def fk(self, q) -> np.ndarray:
        return self._native.fk(np.asarray(q, float))

    def frame(self, q, name: str) -> np.ndarray:
        return self._native.frame(np.asarray(q, float), str(name))
