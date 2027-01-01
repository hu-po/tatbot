"""How close the arm comes to itself and to fixed parts, for a calibration's ways: the arm and its tool as convex bodies
in the overhead camera's world, placed by its registration (tatbot_description robot_description). Each link is its URDF
collision: a mesh's convex hull or a primitive (on the xArm the hub's parts and the wrist D405s' cases among them,
and their cables as cylinders). The fitted tool is a chain of capsules along its datasheet profile
(config/tools). Distances come from pinocchio's geometry model on
coal, the library the stack's kinematics already load. A hull encloses its mesh and a capsule its profile, so a
clearance is never overstated. The native scene handles all distance queries without ROS.
"""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
from tatbot_contracts.overhead import SCENE as RIG_KEEPOUTS
from tatbot_description import arm_model, registrations, repo_root, robot_description, tool_spec
from tatbot_description.names import base_frame

from . import _kernels


@dataclass(frozen=True)
class Gap:
    """The tightest pair of bodies: the distance left between them once a floor or pad is taken off (m; negative
    inside), which two, where along a path (its row) if a path was checked, and the bodies' own distance."""
    distance_m: float
    body_a: str
    body_b: str
    row: int | None = None
    raw_m: float = float("nan")


def keepouts_spec(stack: dict) -> str | None:
    """The obstacle spec whose keep-outs a stack's guard keeps the arm out of, or None. stack.yaml `keepouts` when
    the key is there: a path, or empty, null, false or "none" for none. Without the key, on hardware real, the room the
    rig stands in (`on_rig.keepouts`, else the calibrated rig's, RIG_KEEPOUTS), and none on mock, fake or sim, whose
    scenes are not the rig's. A value neither a path nor none (true, a number, a list): ValueError."""
    if "keepouts" not in stack and stack.get("hardware") != "real":
        return None
    spec = stack["keepouts"] if "keepouts" in stack else (stack.get("on_rig") or {}).get("keepouts", RIG_KEEPOUTS)
    if spec is None or spec is False or (isinstance(spec, str) and spec.strip().lower() in ("", "none")):
        return None
    if not isinstance(spec, str):
        raise ValueError(f"stack.yaml keepouts {spec!r} is not a path, nor empty, null, false or none")
    return spec


def load_keepouts(path, *, inflate: bool = False, repo=None, base_from_optical=None) -> tuple[str, list]:
    """The workspace's fixed keep-outs from a calibrated obstacle spec (as
    config/sim2/rig-scene-obstacles.yaml): (the arm whose base they are given in, its `frame`; the parts in that
    base, a "box" or a "post" each). As measured: the guard keeps its own obstacle
    clearance off them. `inflate` grows each by its spec's `safety_margin_m` (12-40 mm), which on the rig refuses
    its own rinse at its touch heading. A size, radius or height not positive and finite, a margin negative or not
    finite, two ids alike or a kind not a box or a cylinder: ValueError."""
    from tatbot_contracts.overhead import read_scene

    root = repo_root(repo)
    spec = read_scene(root, path)
    return _scene_arm(path, spec), _scene_keepouts(root, path, spec, inflate, base_from_optical).descriptors()


def _scene_arm(path, spec):
    frame = str(spec.get("frame", ""))
    if not frame.endswith("/base_link"):
        raise ValueError(f"{path}: its frame {frame!r} is not an arm's base_link")
    return frame.removesuffix("/base_link")


def camera_housing(repo, base_from_optical) -> list:
    """The overhead camera's own housing with its lens at `base_from_optical`, as load_keepouts gives parts, without the
    allowance a scene's estimated camera carries: for a camera measured where it stands."""
    from tatbot_contracts.overhead import resolve_scene

    rows = resolve_scene(repo, None, base_from_optical)
    return _kernels.native.ObstacleBatch.keepouts(rows, False, "the overhead camera", measured_housing=True).descriptors()


def _scene_keepouts(root, path, spec, inflate, base_from_optical):
    from tatbot_contracts.overhead import resolve_scene

    rows = resolve_scene(root, spec, base_from_optical)
    return _kernels.native.ObstacleBatch.keepouts(rows, inflate, str(path))


PALETTE_BODY_MARGIN_M = 0.010


class Scene:
    """The arm's bodies in one model, from URDF text with the arm placed. `tools` maps an arm to its fitted tool's
    profile ((z, r), ..., the tip last, along the z axis of <arm>/tattoo_pen). Joints are each arm's controlled ones in
    controller order from the arm's model."""

    def __init__(self, urdf_xml: str, tools: dict | None = None, *, repo=None):
        self._native = _kernels.models().NativeCollisionScene.from_urdf(
            urdf_xml, [(arm, list(profile)) for arm, profile in (tools or {}).items()])
        joints = ElementTree.fromstring(urdf_xml).findall("joint")
        self.arms = sorted({joint.get("name").split("/")[0] for joint in joints if joint.get("type") != "fixed"})
        self._rest, self._joints, self.self_pairs = {}, {}, {}
        for arm in self.arms:
            model = arm_model.for_arm(arm, repo)
            self._rest[arm], self._joints[arm] = np.array(model.rest), model.n
            self._native.configure_arm(arm, model.joint_names(arm), model.arm)
            self.self_pairs[arm] = self._native.self_pairs(arm)

    def self_gaps(self, arm: str, q) -> np.ndarray:
        """The distance of each of `arm`'s self_pairs at joints q (m, negative inside), no bubbles."""
        return np.asarray(self._native.self_gaps(arm, np.asarray(q, float)[:self._joints[arm]]), float)

    def self_clearance(self, arm: str, q, floors=None) -> Gap:
        """The tightest two of `arm`'s own bodies at joints q: each pair's distance less its floor (none: 0),
        the pair's own distance as raw_m."""
        gaps = self.self_gaps(arm, q)
        if len(gaps) == 0:
            return Gap(float("inf"), "", "")
        left = gaps - (0.0 if floors is None else floors)
        k = int(np.argmin(left))
        i, j = self.self_pairs[arm][k]
        return Gap(float(left[k]), self._native.body_name(i), self._native.body_name(j), None,
                   float(gaps[k]))

    def parts_clearance(self, arm: str, rows, parts, pads: dict | None = None, skip=("tool",),
                        max_step_rad: float = 0.01) -> Gap:
        """The closest approach of `arm`'s bodies moving through `rows` to fixed parts of the table: `parts` as
        (name, "sphere" or "post", centre (3, world), radius, and for a post its height below the centre along
        `up` (3, world): it stands from there up to the centre), or a box or ellipsoid. A body named with a prefix of `pads` (after "<arm>/") is taken that much larger; bodies with a
        prefix in `skip` are left out (the tool, whose own approach to the station is checked by its halo). Rows
        are checked where some joint has moved max_step_rad since the last checked one, and the last row always."""
        gaps = self.parts_clearances(arm, rows, parts, pads, skip, max_step_rad)
        return min(gaps.values(), key=lambda gap: gap.distance_m, default=Gap(float("inf"), "", ""))

    def parts_clearances(self, arm: str, rows, parts, pads: dict | None = None, skip=("tool",),
                         max_step_rad: float = 0.01) -> dict[str, Gap]:
        """parts_clearance for each part on its own: {part name: its closest approach} (parts of one name are one
        part). A body and a part whose bounding spheres stand farther apart than that part's nearest body so far
        are not measured: the answer is the same, and a scene of many parts stays cheap."""
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        native = self._native
        if len(rows) == 0 or not parts:
            return {}
        n_parts = native.compile_parts(_kernels.native.ObstacleBatch(parts))
        pad_items = [(str(k), float(v)) for k, v in (pads or {}).items()]
        skip_list = [str(s) for s in skip]
        res = native.parts_clearances(arm, rows, n_parts, pad_items, skip_list, float(max_step_rad))
        return {
            r.body_b: Gap(float(r.distance_m), r.body_a, r.body_b, None if r.row < 0 else int(r.row), float(r.raw_m))
            for r in res if r.row >= 0
        }

    @classmethod
    def from_repo(cls, repo=None, arms=("xarm",), registrations: dict | None = None) -> Scene:
        """The checkout's arm placed by `registrations` ({arm: registration path or world_from_arm_base}), with its
        fitted tool (config/workspace.yaml `tool_id`, its datasheet's profile)."""
        root = repo_root(repo)
        workspace = tool_spec.read_workspace(root)   # with the owner's cartridge over it
        tools = {}
        for arm in arms:
            if tool_id := tool_spec.active_tool_id(root, arm, workspace):
                tools[arm] = tool_spec.load_tool(tool_id, root).profile
        xml = robot_description(root, arms=tuple(arms), registrations=registrations)
        return cls(xml, tools, repo=root)

    def base_pose(self, arm):
        """Fixed arm registration in this loaded scene, independent of later file edits."""
        return self._native.frame_pose(base_frame(arm))


SELF_SLACK_M = 0.001    # a way near itself may come this much nearer than it starts (the model's own jitter)
FIXED_BODIES = ("base_link",)   # bolted to the desk: it cannot move toward or away from a fixed part, so it is no
#                                 obstacle check's (and one it stands in must not set where any other check starts)


class Guard:
    """Whether a planned way keeps the arm off itself, off the workspace's fixed keep-outs and off the station's parts:
    every way a calibration sends passes it. A way that never brings two of its bodies nearer than it starts is never
    refused, so an arm already folded can always unfold; so with each part on its own, so a way out of one is never
    refused, and starting near one never excuses another."""

    def __init__(self, scene: Scene, rest: dict, step_rad: float = 0.01, self_margin_m: float = 0.010,
                 obstacle_margin_m: float = 0.010):
        self.scene, self.rest, self.step_rad = scene, rest, float(step_rad)
        self.self_margin_m = float(self_margin_m)
        self.obstacle_margin_m = float(obstacle_margin_m)
        self._inputs: dict[tuple[str, bool], object] = {}

    def _set(self, slot: str, parts, arm: str | None = None) -> int:
        """Put `parts` (an ObstacleBatch or its descriptors, in `arm`'s base or the scene's world) in a slot."""
        batch_type = _kernels.native.ObstacleBatch
        batch = parts if isinstance(parts, batch_type) else batch_type(parts)
        if arm is not None:
            batch = batch.placed(self.scene.base_pose(arm))
        self.scene._native.replace_slot(slot, batch)
        self._inputs.clear()
        return len(batch.descriptors())

    def restore_station(self, repo, arm: str) -> str:
        """The station's parts where the newest overhead reading put them, before anything moves; the log's words."""
        from tatbot_motion import station

        try:
            fix = station.load_guard_fix(arm)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            return f"station guard stand-in unavailable ({error}); no station parts"
        root = repo_root(repo)
        parts = station.fix_world_parts(root, fix, self.scene.base_pose(arm), station.guard_loads(root))
        return f"station guard stand-in: {self._set('station', parts)} parts at the overhead fix from {fix.measured_utc}"

    @classmethod
    def from_stack(cls, repo, stack: dict, motion: dict, *, inflate: bool = False) -> tuple[Guard | None, str]:
        """(the guard, a line for the log), or (None, why not): the arms the stack drives (stack.yaml `arms`) that it
        registers (`registration`), placed by their registrations, each one's rest its landed pose (its model's
        `rest`), kept out of the workspace keep-outs keepouts_spec names (`inflate`: each grown by its safety margin,
        load_keepouts). Unlisted registrations on the node are not this stack's."""
        spec = keepouts_spec(stack)   # first: a stack.yaml keepouts that names nothing usable stops it either way
        placed = registrations(stack)
        if not placed:
            return None, "arm clearance not checked: no arm registration"
        guard = cls.from_registrations(repo, placed, motion)
        text = f"arm clearance: the {', '.join(placed)} arm kept off itself"
        if spec is not None:
            text += guard.keep_out_of(repo, spec, placed, inflate=inflate)
        elif stack.get("hardware") == "real":
            text += " (no workspace keep-outs: stack.yaml keepouts says none)"
        if stack.get("hardware") == "real":
            text += "; " + guard.restore_station(repo, next(iter(placed)))
        return guard, text

    def keep_out_of(self, repo, spec, placed, *, inflate: bool = False) -> str:
        """Set the keep-outs of the obstacle spec at `spec` (stack.yaml `keepouts`: a path, the checkout's when
        relative) in the arm base it names, which `placed` must hold, each grown by its safety margin when `inflate`
        (load_keepouts); the log's words for them. A spec that is named but does not load raises: the stack runs with
        the keep-outs it was given or not at all."""
        from pathlib import Path

        from tatbot_contracts.overhead import read_scene

        root = repo_root(repo)
        path = root / Path(str(spec)).expanduser()
        scene_spec = read_scene(root, path)
        arm = _scene_arm(path, scene_spec)
        if arm not in placed:
            raise ValueError(f"{path}: its keep-outs stand in the {arm} arm's base, which no registration places")
        base = self.scene.base_pose(arm)
        optical = None if np.allclose(base, np.eye(4)) else np.linalg.inv(base)
        batch = _scene_keepouts(root, path, scene_spec, inflate, optical)
        count = self._set("keepouts", batch, arm)
        grown = ", each grown by its safety margin" if inflate else ""
        return f" and {count} workspace keep-outs ({path.name}{grown})"

    @classmethod
    def from_registrations(cls, repo, registrations: dict, motion: dict, rest: dict | None = None) -> Guard:
        """The arm placed by `registrations` ({arm: path or world_from_arm_base}), with motion.yaml `collision`'s
        step and self margin, and `rest` ({arm: joints}) its landed pose (default from the same model as the scene)."""
        cfg = motion["collision"]
        scene = Scene.from_repo(repo, tuple(registrations), registrations)
        return cls(scene, scene._rest if rest is None else rest, cfg["step_rad"], cfg.get("self_m", 0.010))

    def _native_inputs(self, arm: str, check_tool: bool = False):
        key = arm, bool(check_tool)
        if key not in self._inputs:
            self._inputs[key] = _kernels.models().CollisionGuard.from_rest(
                self.scene._native, arm, np.asarray(self.rest[arm], float), self.step_rad,
                self.self_margin_m, self.obstacle_margin_m, bool(check_tool), SELF_SLACK_M)
        return self._inputs[key]

    def refusal(self, arm: str, rows, *, check_tool: bool = False) -> str | None:
        """Why the way must not be sent, or None. Extra channels after the arm joints are ignored."""
        return self._native_inputs(arm, check_tool).refusal_for_path(rows)

    def self_gap(self, arm: str, q) -> float:
        """How far the arm at joints q stands from coming onto itself: its tightest self pair's distance less that
        pair's floor (_self_floors), m; negative inside. For a single pose (a view to choose), no way needed."""
        return self.scene.self_clearance(arm, q, self._self_floors(arm)).distance_m

    def pose_clearance_m(self, arm: str, q, *, check_tool: bool = False) -> float:
        """Signed clearance margin (m) of a single pose `q` against all self pairs and workspace keep-outs/obstacles/
        station parts (`>= 0.0` clears `obstacle_margin_m`; `< 0.0` violates a floor)."""
        row = np.ascontiguousarray(q, dtype=np.float64)
        return float(self.scene._native.pose_clearance_m(arm, row, self._self_floors(arm), self.obstacle_margin_m,
                                                         check_tool))

    def _self_floors(self, arm: str) -> np.ndarray:
        """Each pair’s floor is the smaller of self_margin_m and its rest gap minus 1 mm (SELF_SLACK_M).
        In the checkout xArm model every self pair stands over 100 mm apart at rest, so self_margin_m (10 mm)
        sets every floor."""
        return self._native_inputs(arm).self_floors
