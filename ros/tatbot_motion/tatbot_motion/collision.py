"""How close the drawing arm comes to itself and to the station's parts: the arm and its tool as convex bodies in the
overhead camera's world, placed by its registration (tatbot_description robot_description). Each link is its URDF
collision: a mesh's convex hull or a primitive (the wrist D405s' cases among them, and on the xArm their cables as
cylinders and their bracket as boxes). The fitted tool is a chain of capsules along its datasheet profile
(config/tools), and the wrist tag cube a box solved from its tags. Distances come from pinocchio's geometry model on
coal, the library the stack's kinematics already load. A hull encloses its mesh and a capsule its profile, so a
clearance is never overstated. Pure numpy on pinocchio
and coal; no ROS import.
"""
from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gap:
    """The tightest pair of bodies: the distance left between them once a floor or pad is taken off (m; negative
    inside), which two, where along a path (its row) if a path was checked, and the bodies' own distance."""
    distance_m: float
    body_a: str
    body_b: str
    row: int | None = None
    raw_m: float = float("nan")


def _arm(name: str) -> str:
    return name.split("/", 1)[0]


def _capsules(profile, tip_z_m: float | None = None) -> list[tuple[float, float, float]]:
    """(centre z, full cylinder length, radius) for each axial segment of the datasheet profile.
    The cylinder spans both z samples at the wider end's radius, with z measured from the mount's bore face."""
    ordered = sorted(((float(z), float(r)) for z, r in profile), key=lambda p: p[0])
    points: list[tuple[float, float]] = []
    for z, r in ordered:
        if points and z - points[-1][0] <= 1e-9:
            points[-1] = (points[-1][0], max(points[-1][1], r))
        else:
            points.append((z, r))
    if tip_z_m is not None:
        clamped: list[tuple[float, float]] = []
        for z, r in points:
            if z <= tip_z_m + 1e-9:
                clamped.append((z, r))
                continue
            if clamped and clamped[-1][0] < tip_z_m - 1e-9:
                z0, r0 = clamped[-1]
                clamped.append((float(tip_z_m), r0 + (tip_z_m - z0) / (z - z0) * (r - r0)))
            break
        points = clamped
    return [((z0 + z1) / 2.0, z1 - z0, max(r0, r1)) for (z0, r0), (z1, r1) in zip(points, points[1:], strict=False)]


def _hull(points: np.ndarray):
    """coal's convex polyhedron over `points`, by scipy (the ROS build of coal has no qhull to build it itself)."""
    import coal
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    index = {int(k): i for i, k in enumerate(hull.vertices)}
    vertices, triangles = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
    for k in hull.vertices:
        vertices.append(points[k])
    for a, b, c in hull.simplices:
        triangles.append(coal.Triangle(index[int(a)], index[int(b)], index[int(c)]))
    return coal.Convex(vertices, triangles)


def _coal_shape(part):
    """Build a `(name, coal.Shape, coal.Transform3s)` tuple from a scene part descriptor."""
    import coal

    name, kind, centre, radius, *extra = part
    centre = np.asarray(centre, float)
    if kind == "post":
        height, up = float(extra[0]), np.asarray(extra[1], float)
        z = up / np.linalg.norm(up)
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        rotation = np.column_stack([x, np.cross(z, x), z])
        return name, coal.Cylinder(float(radius), height), coal.Transform3s(rotation, centre - z * height / 2.0)
    if kind == "ellipsoid":
        rx, ry, rz = (float(v) for v in radius)
        rotation = np.asarray(extra[0], float) if extra else np.eye(3)
        return name, coal.Ellipsoid(rx, ry, rz), coal.Transform3s(rotation, centre)
    if kind == "box":
        lx, ly, lz = (float(v) for v in radius)
        rotation = np.asarray(extra[0], float) if extra else np.eye(3)
        return name, coal.Box(lx, ly, lz), coal.Transform3s(rotation, centre)
    return name, coal.Sphere(float(radius)), coal.Transform3s(np.eye(3), centre)


def _bound(shape, where) -> tuple[np.ndarray, float]:
    """A sphere enclosing `shape` placed at `where`: its local bounding box's centre placed, and that box's radius."""
    shape.computeLocalAABB()
    centre = np.asarray(where.getRotation(), float) @ np.asarray(shape.aabb_center, float) + np.asarray(
        where.getTranslation(), float)
    return centre, float(shape.aabb_radius)


def _placed(part, world_from_base) -> tuple:
    """A part given in an arm's base, as _coal_shape takes it, placed in the scene's world by `world_from_base`."""
    world = np.asarray(world_from_base, float)
    name, kind, centre, size, *extra = part
    centre = (world @ np.append(np.asarray(centre, float), 1.0))[:3]
    if kind == "post":
        return name, kind, centre, size, extra[0], world[:3, :3] @ np.asarray(extra[1], float)
    if kind in ("box", "ellipsoid"):
        return name, kind, centre, size, world[:3, :3] @ (np.asarray(extra[0], float) if extra else np.eye(3))
    return name, kind, centre, size


KEEPOUTS_SCHEMA = "tatbot.sim-scene-obstacles/1"
RIG_KEEPOUTS = "config/sim2/rig-scene-obstacles.yaml"   # the calibrated rig's keep-outs: a real arm's by default


def keepouts_spec(stack: dict) -> str | None:
    """The obstacle spec whose keep-outs a stack's guard keeps the arm out of, or None. stack.yaml `keepouts` when
    the key is there: a path, or empty, null, false or "none" for none. Without the key, the calibrated rig's
    (RIG_KEEPOUTS) on hardware real and none on mock, fake or sim, whose scenes are not the rig's. A value neither
    a path nor none (true, a number, a list): ValueError."""
    if "keepouts" not in stack:
        return RIG_KEEPOUTS if stack.get("hardware") == "real" else None
    spec = stack["keepouts"]
    if spec is None or spec is False or (isinstance(spec, str) and spec.strip().lower() in ("", "none")):
        return None
    if not isinstance(spec, str):
        raise ValueError(f"stack.yaml keepouts {spec!r} is not a path, nor empty, null, false or none")
    return spec


def load_keepouts(path, *, inflate: bool = False) -> tuple[str, list]:
    """The workspace's fixed keep-outs from a calibrated obstacle spec (`KEEPOUTS_SCHEMA`, as
    config/sim2/rig-scene-obstacles.yaml): (the arm whose base they are given in, its `frame`; the parts in that
    base, a "box" or a "post" each as _coal_shape takes them). As measured: the guard keeps its own obstacle
    clearance off them. `inflate` grows each by its spec's `safety_margin_m` (12-40 mm), which on the rig refuses
    its own rinse at its touch heading. A size, radius or height not positive and finite, a margin negative or not
    finite, two ids alike or a kind not a box or a cylinder: ValueError."""
    import yaml
    from tatbot_description.transforms import rpy_matrix

    with open(path, encoding="utf-8") as stream:
        spec = yaml.safe_load(stream) or {}
    if spec.get("schema") != KEEPOUTS_SCHEMA:
        raise ValueError(f"{path}: not a {KEEPOUTS_SCHEMA} obstacle spec")
    frame = str(spec.get("frame", ""))
    if not frame.endswith("/base_link"):
        raise ValueError(f"{path}: its frame {frame!r} is not an arm's base_link")
    parts = []
    for row in spec.get("obstacles") or ():
        margin = _spec_number(path, row, "safety_margin_m", row.get("safety_margin_m", 0.0), positive=False)
        margin = margin if inflate else 0.0
        pose = rpy_matrix(row["center_m"], row["rpy_rad"])
        if row["kind"] == "box":
            size = row.get("size_m")
            if not isinstance(size, (list, tuple)) or len(size) != 3:
                raise ValueError(f"{path}: obstacle {row.get('id')!r} has size_m {size!r}, not three lengths")
            lengths = tuple(_spec_number(path, row, "size_m", v) + 2.0 * margin for v in size)
            parts.append((row["id"], "box", pose[:3, 3], lengths, pose[:3, :3]))
        elif row["kind"] == "cylinder":   # a post stands from its height under its centre up to the centre
            height = _spec_number(path, row, "height_m", row.get("height_m")) + 2.0 * margin
            radius, up = _spec_number(path, row, "radius_m", row.get("radius_m")) + margin, pose[:3, 2]
            parts.append((row["id"], "post", pose[:3, 3] + 0.5 * height * up, radius, height, up))
        else:
            raise ValueError(f"{path}: obstacle {row.get('id')!r} is a {row['kind']!r}, not a box or a cylinder")
    if len({part[0] for part in parts}) != len(parts):
        raise ValueError(f"{path}: two obstacles share an id")
    return frame.split("/", 1)[0], parts


def _spec_number(path, row, key: str, value, *, positive: bool = True) -> float:
    """A keep-out spec's dimension (positive) or margin (not negative), finite; ValueError naming it otherwise."""
    number = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float("nan")
    if not np.isfinite(number) or (number <= 0.0 if positive else number < 0.0):
        raise ValueError(f"{path}: obstacle {row.get('id')!r} has {key} {value!r}, not a finite "
                         f"{'positive' if positive else 'non-negative'} number")
    return number


PALETTE_BODY_MARGIN_M = 0.010


class Scene:
    """The arm's bodies in one model, from URDF text with the arm placed. `tools` maps an arm to its fitted tool's
    profile ((z, r), ..., the tip last, along the z axis of <arm>/tattoo_pen). Joints are each arm's controlled ones in
    controller order (tatbot_description.names.joint_names, from the arm's model)."""

    def __init__(self, urdf_xml: str, tools: dict | None = None):
        import pinocchio as pin
        from tatbot_description import arm_model, names

        self._pin = pin
        xml = re.sub(r'filename="file:(//)?', 'filename="', urdf_xml)   # coal opens plain paths
        self.model = pin.buildModelFromXML(xml)
        self.data = self.model.createData()
        self.geom = pin.buildGeomFromUrdfString(self.model, xml, pin.GeometryType.COLLISION)
        for body in self.geom.geometryObjects:   # a mesh's convex hull: 350x faster, and it encloses the mesh
            if hasattr(body.geometry, "vertices"):
                body.geometry = _hull(np.array(body.geometry.vertices(), float))
        self.arms = sorted({_arm(self.model.names[j]) for j in range(1, self.model.njoints)})
        for arm, profile in (tools or {}).items():
            self._add_tool(arm, profile)
        for arm in self.arms:
            self._add_cube(arm)
        self.self_pairs = {arm: self._self_pairs(arm) for arm in self.arms}
        self.gdata = pin.GeometryData(self.geom)
        self._iq = {arm: np.array([self.model.idx_qs[self.model.getJointId(n)] for n in names.joint_names(arm)])
                    for arm in self.arms}
        self._revolute = {arm: arm_model.for_arm(arm).arm_index for arm in self.arms}
        self._q = pin.neutral(self.model)

    def _add_cube(self, arm: str) -> None:
        """The wrist tag cube as a box, which the URDF gives no collision (its tags are visuals): solved from the
        tags' calibrated frames (the generated wrist fiducials), each face's tag at the cube's centre plus its half
        size along the tag's normal."""
        import coal

        pin = self._pin
        tags = [frame for frame in self.model.frames if re.fullmatch(rf"{arm}/wrist_tag\d+", frame.name)]
        if len(tags) != 3 or len({frame.parentJoint for frame in tags}) != 1:
            return
        normals = np.array([np.asarray(frame.placement.rotation)[:, 2] for frame in tags])
        points = np.array([np.asarray(frame.placement.translation) for frame in tags])
        a = np.vstack([np.hstack([np.eye(3), n[:, None]]) for n in normals])
        solution = np.linalg.lstsq(a, points.ravel(), rcond=None)[0]
        centre, half = solution[:3], float(solution[3])
        u, _, vt = np.linalg.svd(normals.T)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            rotation[:, 2] *= -1.0
        placement = pin.SE3(rotation, centre)
        self.geom.addGeometryObject(pin.GeometryObject(f"{arm}/wrist_cube", tags[0].parentJoint, tags[0].parentFrame,
                                                       placement, coal.Box(2 * half, 2 * half, 2 * half)))

    def _self_pairs(self, arm: str) -> list[tuple[int, int]]:
        """The pairs of one arm's bodies checked against each other: every two whose joints stand more than two
        apart along the chain (links within two joints stay a few millimetres apart in every pose, their hulls
        overlapping about the compact wrist); and the wrist cube against every upstream link it can fold onto,
        but not the parts it rides with."""
        bodies, parents = self.geom.geometryObjects, self.model.parents

        def chain(j):
            out = [j]
            while j > 0:
                j = parents[j]
                out.append(j)
            return out

        def apart(a, b):
            up_a, up_b = chain(a), chain(b)
            common = next(j for j in up_a if j in up_b)
            return up_a.index(common) + up_b.index(common)

        mine = [i for i, body in enumerate(bodies) if _arm(body.name) == arm]
        cubes = [i for i in mine if bodies[i].name.endswith("wrist_cube")]
        above = set(chain(parents[parents[bodies[cubes[0]].parentJoint]])) if cubes else set()
        pairs = []
        for k, i in enumerate(mine):
            for j in mine[k + 1:]:
                if i in cubes or j in cubes:
                    other = bodies[j if i in cubes else i].parentJoint
                    keep = other in above
                else:
                    keep = apart(bodies[i].parentJoint, bodies[j].parentJoint) > 2
                if keep:
                    pairs.append((i, j))
        return pairs

    def self_gaps(self, arm: str, q) -> np.ndarray:
        """The distance of each of `arm`'s self_pairs at joints q (m, negative inside), no bubbles."""
        import coal

        pin = self._pin
        self._q[self._iq[arm]] = np.asarray(q, float)[: len(self._iq[arm])]
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, self._q)
        bodies, out = self.geom.geometryObjects, []
        for i, j in self.self_pairs[arm]:
            mi, mj = self.gdata.oMg[i], self.gdata.oMg[j]
            out.append(coal.distance(bodies[i].geometry, coal.Transform3s(mi.rotation, mi.translation),
                                     bodies[j].geometry, coal.Transform3s(mj.rotation, mj.translation),
                                     coal.DistanceRequest(), coal.DistanceResult()))
        return np.array(out, float)

    def self_clearance(self, arm: str, q, floors=None) -> Gap:
        """The tightest two of `arm`'s own bodies at joints q: each pair's distance less its floor (none: 0),
        the pair's own distance as raw_m."""
        gaps = self.self_gaps(arm, q)
        if len(gaps) == 0:
            return Gap(float("inf"), "", "")
        left = gaps - (0.0 if floors is None else floors)
        k = int(np.argmin(left))
        i, j = self.self_pairs[arm][k]
        return Gap(float(left[k]), self.geom.geometryObjects[i].name, self.geom.geometryObjects[j].name, None,
                   float(gaps[k]))

    def path_self_clearance(self, arm: str, rows, max_step_rad: float = 0.01, floors=None) -> Gap:
        """The closest `arm` comes to itself through `rows` (joints, row by row). Rows are checked where some joint
        has moved max_step_rad since the last checked row (10 mrad is at most 7 mm at the arm's reach), and the last
        row always."""
        rows = np.asarray(rows, float)
        revolute = self._revolute[arm]
        worst, last = None, None
        for k, row in enumerate(rows):
            if last is not None and k < len(rows) - 1 and np.max(np.abs(row[revolute] - last[revolute])) < max_step_rad:
                continue
            last = row
            gap = self.self_clearance(arm, row, floors)
            if worst is None or gap.distance_m < worst.distance_m:
                worst = Gap(gap.distance_m, gap.body_a, gap.body_b, k, gap.raw_m)
        return worst if worst is not None else Gap(float("inf"), "", "")

    def parts_clearance(self, arm: str, rows, parts, pads: dict | None = None, skip=("tool",),
                        max_step_rad: float = 0.01) -> Gap:
        """The closest approach of `arm`'s bodies moving through `rows` to fixed parts of the table: `parts` as
        (name, "sphere" or "post", centre (3, world), radius, and for a post its height below the centre along
        `up` (3, world): it stands from there up to the centre), or the other kinds _coal_shape builds (box,
        ellipsoid). A body named with a prefix of `pads` (after "<arm>/") is taken that much larger; bodies with a
        prefix in `skip` are left out (the tool, whose own approach to the station is checked by its halo). Rows
        are checked as in path_self_clearance."""
        gaps = self.parts_clearances(arm, rows, parts, pads, skip, max_step_rad)
        return min(gaps.values(), key=lambda gap: gap.distance_m, default=Gap(float("inf"), "", ""))

    def parts_clearances(self, arm: str, rows, parts, pads: dict | None = None, skip=("tool",),
                         max_step_rad: float = 0.01) -> dict[str, Gap]:
        """parts_clearance for each part on its own: {part name: its closest approach} (parts of one name are one
        part). A body and a part whose bounding spheres stand farther apart than that part's nearest body so far
        are not measured: the answer is the same, and a scene of many parts stays cheap."""
        import coal

        pin = self._pin
        shapes = []
        for part in parts:
            name, shape, where = _coal_shape(part)
            shapes.append((name, shape, where, *_bound(shape, where)))
        pads = pads or {}
        bodies = []
        for i, body in enumerate(self.geom.geometryObjects):
            short = body.name.split("/", 1)[-1]
            if _arm(body.name) != arm or short.startswith(tuple(skip)):
                continue
            body.geometry.computeLocalAABB()
            bodies.append((i, next((float(m) for prefix, m in pads.items() if short.startswith(prefix)), 0.0),
                           np.asarray(body.geometry.aabb_center, float), float(body.geometry.aabb_radius)))
        rows = np.asarray(rows, float)
        revolute = self._revolute[arm]
        worst: dict[str, Gap] = {}
        last = None
        for k, row in enumerate(rows):
            if last is not None and k < len(rows) - 1 and np.max(np.abs(row[revolute] - last[revolute])) < max_step_rad:
                continue
            last = row
            self._q[self._iq[arm]] = row[: len(self._iq[arm])]
            pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, self._q)
            for i, pad, local, radius in bodies:
                placed = self.gdata.oMg[i]
                geometry = self.geom.geometryObjects[i].geometry
                at = coal.Transform3s(placed.rotation, placed.translation)
                centre = np.asarray(placed.rotation) @ local + np.asarray(placed.translation)
                for name, shape, where, s_centre, s_radius in shapes:
                    best = worst.get(name)
                    if best is not None and (float(np.linalg.norm(centre - s_centre)) - radius - s_radius - pad
                                             >= best.distance_m):
                        continue
                    raw = float(coal.distance(geometry, at, shape, where, coal.DistanceRequest(), coal.DistanceResult()))
                    if best is None or raw - pad < best.distance_m:
                        worst[name] = Gap(raw - pad, self.geom.geometryObjects[i].name, name, k, raw)
        return worst

    def _add_tool(self, arm: str, profile) -> None:
        import coal

        pin = self._pin
        frame_name = f"{arm}/tattoo_pen"
        fid = self.model.getFrameId(frame_name)
        if fid >= self.model.nframes:
            raise ValueError(f"the model has no {frame_name} for the {arm} arm's tool")
        frame = self.model.frames[fid]
        for k, (centre, length, radius) in enumerate(_capsules(profile)):
            placement = frame.placement * pin.SE3(np.eye(3), np.array([0.0, 0.0, centre]))
            self.geom.addGeometryObject(pin.GeometryObject(f"{arm}/tool_{k}", frame.parentJoint, fid, placement,
                                                           coal.Capsule(radius, length)))

    @classmethod
    def from_repo(cls, repo=None, arms=("xarm",), registrations: dict | None = None) -> Scene:
        """The checkout's arm placed by `registrations` ({arm: registration path or world_from_arm_base}), with its
        fitted tool (config/workspace.yaml `tool_id`, its datasheet's profile)."""
        from tatbot_description import repo_root, robot_description

        root = repo_root(repo)
        lib = str(root / "scripts" / "lib")
        if lib not in sys.path:
            sys.path.insert(0, lib)
        import tool_spec

        tools = {}
        for arm in arms:
            tool_id = tool_spec.active_tool_id(root, arm)
            if tool_id:
                tools[arm] = tool_spec.load_tool(tool_id, root).profile
        return cls(robot_description(root, arms=tuple(arms), registrations=registrations), tools)

    def base_pose(self, arm):
        """Fixed arm registration in this loaded scene, independent of later file edits."""
        from tatbot_description.names import base_frame

        self._pin.framesForwardKinematics(self.model, self.data, self._q)
        return self.data.oMf[self.model.getFrameId(base_frame(arm))].homogeneous.copy()


SELF_SLACK_M = 0.001    # a way near itself may come this much nearer than it starts (the model's own jitter)
FIXED_BODIES = ("base_link",)   # bolted to the desk: it cannot move toward or away from a fixed part, so it is no
#                                 obstacle check's (and one it stands in must not set where any other check starts)


class Guard:
    """Whether a planned way keeps the arm off itself, off the workspace's fixed keep-outs, off the scene's
    obstacles and off the station's parts (set_station): every goal the stack sends passes it (tatbot_session ArmIO.execute). A way that never brings two of its
    bodies nearer than it starts is never refused, so an arm already folded can always unfold; so with each keep-out
    and obstacle on its own, so a way out of one is never refused, and starting near one never excuses another."""

    def __init__(self, scene: Scene, rest: dict, step_rad: float = 0.01, self_margin_m: float = 0.010,
                 obstacles: list | None = None, obstacle_margin_m: float = 0.010):
        self.scene, self.rest, self.step_rad = scene, rest, float(step_rad)
        self.self_margin_m = float(self_margin_m)
        self.obstacle_margin_m = float(obstacle_margin_m)
        self._lock = threading.Lock()   # one scene, asked from the executor's and the node's threads
        self._floors: dict[str, np.ndarray] = {}   # arm -> each self pair's floor (_self_floors)
        self._obstacles: list = list(obstacles or ())
        self._keepouts: list = []
        self._station: list = []

    def set_obstacles(self, obstacles: list) -> None:
        """Replace the scene obstacles checked on every goal (e.g. a live head dome or fixture), in the scene's
        world; the keep-outs stay."""
        with self._lock:
            self._obstacles = list(obstacles)

    def set_keepouts(self, keepouts: list, arm: str | None = None) -> None:
        """Replace the workspace's fixed keep-outs (load_keepouts: the table, the desk, the overhead camera's pole,
        ...) checked on every goal beside the obstacles. Given in `arm`'s base, they are placed by the registration
        the scene placed that arm with, so they stand where the arm does in any world; None: in the scene's world."""
        with self._lock:
            world_from_base = None if arm is None else self.scene.base_pose(arm)
            self._keepouts = [part if world_from_base is None else _placed(part, world_from_base) for part in keepouts]

    def set_station(self, parts: list) -> None:
        """Replace the station's parts (tatbot_motion.station.station_world_parts: the palette's e-stop, tag, camera
        and its mount, probe and caps, and the rinse holder's), in the scene's world as the newest station read placed
        them, checked on every goal beside the keep-outs and the obstacles; [] drops them. Their own slot: the head's
        obstacles (set_obstacles) and the workspace's keep-outs replace theirs without touching these."""
        with self._lock:
            self._station = list(parts)

    @classmethod
    def from_stack(cls, repo, stack: dict, motion: dict) -> tuple[Guard | None, str]:
        """(the guard, a line for the log), or (None, why not): the arms the stack drives (stack.yaml `arms`) that it
        registers (`registration`), placed by their registrations, each one's rest its landed pose (its model's
        `rest`), kept out of the workspace keep-outs keepouts_spec names. Unlisted registrations on the node are
        not this stack's."""
        from tatbot_description import arm_model, registrations

        spec = keepouts_spec(stack)   # first: a stack.yaml keepouts that names nothing usable stops it either way
        placed = registrations(stack)
        if not placed:
            return None, "arm clearance not checked: no arm registration"
        rest = {arm: np.asarray(arm_model.for_arm(arm, repo).rest, float) for arm in placed}
        guard = cls.from_registrations(repo, placed, motion, rest)
        text = f"arm clearance: the {', '.join(placed)} arm kept off itself"
        if spec is not None:
            text += guard.keep_out_of(repo, spec, placed)
        elif stack.get("hardware") == "real":
            text += " (no workspace keep-outs: stack.yaml keepouts says none)"
        return guard, text

    def keep_out_of(self, repo, spec, placed) -> str:
        """Set the keep-outs of the obstacle spec at `spec` (stack.yaml `keepouts`: a path, the checkout's when
        relative) in the arm base it names, which `placed` must hold; the log's words for them. A spec that is
        named but does not load raises: the stack runs with the keep-outs it was given or not at all."""
        from pathlib import Path

        from tatbot_description import repo_root

        path = Path(str(spec)).expanduser()
        path = path if path.is_absolute() else repo_root(repo) / path
        arm, parts = load_keepouts(path)
        if arm not in placed:
            raise ValueError(f"{path}: its keep-outs stand in the {arm} arm's base, which no registration places")
        self.set_keepouts(parts, arm)
        return f" and {len(parts)} workspace keep-outs ({path.name})"

    @classmethod
    def from_registrations(cls, repo, registrations: dict, motion: dict, rest: dict) -> Guard:
        """The arm placed by `registrations` ({arm: path or world_from_arm_base}), with motion.yaml `collision`'s
        step and self margin, and `rest` ({arm: joints}) its landed pose."""
        cfg = motion["collision"]
        return cls(Scene.from_repo(repo, tuple(registrations), registrations), rest, cfg["step_rad"],
                   cfg.get("self_m", 0.010))

    def refusal(self, arm: str, rows, *, check_tool: bool = False) -> str | None:
        """Why the way `rows` (joints, row by row) of `arm` must not be sent, or None: it brings the arm onto itself
        (the self pairs, the wrist cube among them) or too close to a keep-out, a scene obstacle or a station part."""
        rows = np.asarray(rows, float)
        if len(rows) == 0:
            return None
        with self._lock:
            reason = self._self_refusal(arm, rows)
            parts = self._keepouts + self._obstacles + self._station
            if reason is not None or not parts:
                return reason
            return self._obstacle_refusal(arm, rows, parts, check_tool=check_tool)

    def _obstacle_refusal(self, arm: str, rows, parts, *, check_tool: bool = False) -> str | None:
        """Each part on its own: the way is refused when it brings the moving bodies (all but the fixed base, and
        the tool unless `check_tool`) under the obstacle clearance of a part, and nearer to that part than they
        start (SELF_SLACK_M)."""
        skip = (*FIXED_BODIES, "tattoo_needle") if check_tool else (*FIXED_BODIES, "tool", "tattoo_needle")
        gaps = self.scene.parts_clearances(arm, rows, parts, skip=skip, max_step_rad=self.step_rad)
        near = {name: gap for name, gap in gaps.items() if gap.distance_m < self.obstacle_margin_m}
        if not near:
            return None
        start = self.scene.parts_clearances(arm, rows[:1], [part for part in parts if part[0] in near], skip=skip,
                                            max_step_rad=self.step_rad)
        for name, gap in sorted(near.items(), key=lambda item: item[1].distance_m):
            if gap.distance_m < start[name].distance_m - SELF_SLACK_M:
                return (f"the {arm} arm's way brings its {gap.body_a.split('/')[-1]} {gap.raw_m * 1000:.0f} mm from "
                        f"{name}, under the {self.obstacle_margin_m * 1000:.0f} mm obstacle clearance; not sent")
        return None

    def self_gap(self, arm: str, q) -> float:
        """How far the arm at joints q stands from coming onto itself: its tightest self pair's distance less that
        pair's floor (_self_floors), m; negative inside. For a single pose (a view to choose), no way needed."""
        with self._lock:
            return self.scene.self_clearance(arm, q, self._self_floors(arm)).distance_m

    def _self_refusal(self, arm: str, rows) -> str | None:
        """At each checked pose the guard takes the smallest gap minus floor across all pairs. It refuses the path
        if the worst sampled value is negative and more than 1 mm below the starting pose’s smallest value."""
        floors = self._self_floors(arm)
        gap = self.scene.path_self_clearance(arm, rows, self.step_rad, floors)
        if gap.distance_m >= 0.0:
            return None
        start = self.scene.self_clearance(arm, rows[0], floors)
        if gap.distance_m >= start.distance_m - SELF_SLACK_M:
            return None
        return (f"the {arm} arm's way brings its {gap.body_a.split('/')[-1]} {gap.raw_m * 1000:.0f} mm from its own "
                f"{gap.body_b.split('/')[-1]}, under the {(gap.raw_m - gap.distance_m) * 1000:.0f} mm those keep; "
                "not sent")

    def _self_floors(self, arm: str) -> np.ndarray:
        """Each pair’s floor is the smaller of self_margin_m and its rest gap minus 1 mm (SELF_SLACK_M).
        In the checkout xArm model every self pair stands over 100 mm apart at rest, so self_margin_m (10 mm)
        sets every floor."""
        if arm not in self._floors:
            at_rest = self.scene.self_gaps(arm, np.asarray(self.rest[arm], float))
            self._floors[arm] = np.minimum(self.self_margin_m, at_rest - SELF_SLACK_M)
        return self._floors[arm]
