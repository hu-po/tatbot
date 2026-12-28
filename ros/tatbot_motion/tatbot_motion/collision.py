"""How close the drawing arm comes to itself and to the station's parts: the arm and its tool as convex bodies in the
overhead camera's world, placed by its registration (tatbot_description robot_description). Each link is its URDF
collision: a mesh's convex hull or a primitive (on the xArm the hub's parts and the wrist D405s' cases among them,
and their cables as cylinders). The fitted tool is a chain of capsules along its datasheet profile
(config/tools). Distances come from pinocchio's geometry model on
coal, the library the stack's kinematics already load. A hull encloses its mesh and a capsule its profile, so a
clearance is never overstated. Pure numpy on pinocchio
and coal; no ROS import.
"""
from __future__ import annotations

import hashlib
import re
import sys
import threading
from dataclasses import dataclass

import numpy as np
from tatbot_contracts.overhead import SCENE as RIG_KEEPOUTS

try:
    from tatbot_motion import _native as _native_mod
except ImportError:
    _native_mod = None

_USE_NATIVE = True


def _q_fingerprint(rows: np.ndarray) -> bytes:
    """Fast SHA-1 fingerprint of a trajectory's joint array for clearance-token validation."""
    arr = np.ascontiguousarray(rows, dtype=np.float64)
    return hashlib.sha1(memoryview(arr)).digest()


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


def _hull_data(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convex hull (vertices (V, 3), triangles (T, 3)) over `points`, by scipy."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    index = {int(k): i for i, k in enumerate(hull.vertices)}
    verts = np.ascontiguousarray(points[hull.vertices], dtype=np.float64)
    tris = np.ascontiguousarray([[index[int(a)], index[int(b)], index[int(c)]] for a, b, c in hull.simplices],
                                dtype=np.int32)
    return verts, tris


def _hull(points: np.ndarray):
    """coal's convex polyhedron over `points`, by scipy (the ROS build of coal has no qhull to build it itself)."""
    import coal

    verts, tris = _hull_data(points)
    vertices, triangles = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
    for v in verts:
        vertices.append(v)
    for a, b, c in tris:
        triangles.append(coal.Triangle(int(a), int(b), int(c)))
    return coal.Convex(vertices, triangles)


def _native_part(part):
    """Build a `_NATIVE.ObstaclePart` from a scene part descriptor."""
    name, kind, centre, radius, *extra = part
    c = np.asarray(centre, float)
    if kind == "post":
        size = np.array([float(radius)], float)
        return _native_mod.NativeCollisionScene.make_part(
            name, kind, c, size, np.eye(3), float(extra[0]), np.asarray(extra[1], float),
        )
    if kind in ("ellipsoid", "box"):
        size = np.array([float(v) for v in radius], float)
        rot = np.asarray(extra[0], float) if extra else np.eye(3)
        return _native_mod.NativeCollisionScene.make_part(name, kind, c, size, rot, 0.0, np.array([0.0, 0.0, 1.0]))
    size = np.array([float(radius)], float)
    return _native_mod.NativeCollisionScene.make_part(name, "sphere", c, size, np.eye(3), 0.0, np.array([0.0, 0.0, 1.0]))


def _body_shape_spec(geom, hull_cache: tuple[np.ndarray, np.ndarray] | None = None):
    """Extract (kind, params, verts, tris) for mirroring a Pinocchio/coal GeometryObject into C++."""
    empty_v = np.zeros((0, 3), dtype=np.float64)
    empty_t = np.zeros((0, 3), dtype=np.int32)
    if hull_cache is not None:
        return "convex", np.zeros(0, dtype=np.float64), hull_cache[0], hull_cache[1]
    tname = type(geom).__name__
    if tname == "Box":
        hs = np.asarray(geom.halfSide, float) * 2.0
        return "box", hs, empty_v, empty_t
    if tname == "Capsule":
        return "capsule", np.array([float(geom.radius), float(geom.halfLength) * 2.0], float), empty_v, empty_t
    if tname == "Cylinder":
        return "cylinder", np.array([float(geom.radius), float(geom.halfLength) * 2.0], float), empty_v, empty_t
    if tname == "Sphere":
        return "sphere", np.array([float(geom.radius)], float), empty_v, empty_t
    if tname == "Ellipsoid":
        return "ellipsoid", np.asarray(geom.radii, float), empty_v, empty_t
    return None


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


def _compile_parts(parts) -> list:
    """Build `(name, coal.Shape, coal.Transform3s, sphere_c, sphere_r)` for every part descriptor."""
    out = []
    for part in parts:
        name, shape, where = _coal_shape(part)
        out.append((name, shape, where, *_bound(shape, where)))
    return out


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


def load_keepouts(path, *, inflate: bool = False, repo=None, base_from_optical=None) -> tuple[str, list]:
    """The workspace's fixed keep-outs from a calibrated obstacle spec (`KEEPOUTS_SCHEMA`, as
    config/sim2/rig-scene-obstacles.yaml): (the arm whose base they are given in, its `frame`; the parts in that
    base, a "box" or a "post" each as _coal_shape takes them). As measured: the guard keeps its own obstacle
    clearance off them. `inflate` grows each by its spec's `safety_margin_m` (12-40 mm), which on the rig refuses
    its own rinse at its touch heading. A size, radius or height not positive and finite, a margin negative or not
    finite, two ids alike or a kind not a box or a cylinder: ValueError."""
    from tatbot_contracts.overhead import read_scene
    from tatbot_description import repo_root

    root = repo_root(repo)
    return _scene_keepouts(root, path, read_scene(root, path), inflate, base_from_optical)


def _scene_arm(path, spec):
    frame = str(spec.get("frame", ""))
    if not frame.endswith("/base_link"):
        raise ValueError(f"{path}: its frame {frame!r} is not an arm's base_link")
    return frame.removesuffix("/base_link")


def _scene_keepouts(root, path, spec, inflate, base_from_optical):
    from tatbot_contracts.overhead import resolve_scene
    from tatbot_description.transforms import rpy_matrix

    arm = _scene_arm(path, spec)
    parts = []
    for row in resolve_scene(root, spec, base_from_optical):
        margin = _spec_number(path, row, "safety_margin_m", row.get("safety_margin_m", 0.0), positive=False)
        margin = margin if inflate else 0.0
        # The new photo-derived shapes carry their placement allowance even on ordinary transits.
        if row["id"].startswith("overhead/"):
            margin += max(row["uncertainty_m"])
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
    return arm, parts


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
        hull_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for idx, body in enumerate(self.geom.geometryObjects):   # a mesh's convex hull: 350x faster, and it encloses the mesh
            if hasattr(body.geometry, "vertices"):
                pts = np.array(body.geometry.vertices(), float)
                hull_map[idx] = _hull_data(pts)
                body.geometry = _hull(pts)
        self.arms = sorted({_arm(self.model.names[j]) for j in range(1, self.model.njoints)})
        for arm, profile in (tools or {}).items():
            self._add_tool(arm, profile)
        self.self_pairs = {arm: self._self_pairs(arm) for arm in self.arms}
        self.gdata = pin.GeometryData(self.geom)
        self._iq = {arm: np.array([self.model.idx_qs[self.model.getJointId(n)] for n in names.joint_names(arm)])
                    for arm in self.arms}
        self._revolute = {arm: arm_model.for_arm(arm).arm_index for arm in self.arms}
        self._q = pin.neutral(self.model)
        # Precompute local AABBs once for all arm bodies (reused on every clearance call).
        self._body_aabbs: list[tuple[np.ndarray, float]] = []
        for body in self.geom.geometryObjects:
            body.geometry.computeLocalAABB()
            self._body_aabbs.append((np.asarray(body.geometry.aabb_center, float), float(body.geometry.aabb_radius)))
        self._native = self._build_native(xml, hull_map) if _native_mod is not None else None

    def _build_native(self, xml: str, hull_map: dict[int, tuple[np.ndarray, np.ndarray]]):
        native = _native_mod.NativeCollisionScene(xml)
        for arm in self.arms:
            iq = [int(i) for i in self._iq[arm]]
            rev_slice = self._revolute[arm]
            rev = list(range(len(iq))[rev_slice]) if isinstance(rev_slice, slice) else [int(i) for i in rev_slice]
            native.add_arm(arm, iq, rev)
        for idx, body in enumerate(self.geom.geometryObjects):
            spec = _body_shape_spec(body.geometry, hull_map.get(idx))
            if spec is None:
                return None  # unknown shape type: fall back cleanly to Python
            kind, params, verts, tris = spec
            native.add_body(
                body.name, int(body.parentJoint), int(body.parentFrame),
                np.asarray(body.placement.homogeneous, float), kind, params, verts, tris,
            )
        for arm in self.arms:
            native.set_self_pairs(arm, [(int(i), int(j)) for i, j in self.self_pairs[arm]])
        return native

    def _self_pairs(self, arm: str) -> list[tuple[int, int]]:
        """The pairs of one arm's bodies checked against each other: every two whose joints stand more than two
        apart along the chain (links within two joints stay a few millimetres apart in every pose, their hulls
        overlapping about the compact wrist)."""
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
        return [(i, j) for k, i in enumerate(mine) for j in mine[k + 1:]
                if apart(bodies[i].parentJoint, bodies[j].parentJoint) > 2]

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
                         max_step_rad: float = 0.01, *, compiled_shapes=None) -> dict[str, Gap]:
        """parts_clearance for each part on its own: {part name: its closest approach} (parts of one name are one
        part). A body and a part whose bounding spheres stand farther apart than that part's nearest body so far
        are not measured: the answer is the same, and a scene of many parts stays cheap."""
        import coal

        pin = self._pin
        shapes = _compile_parts(parts) if compiled_shapes is None else compiled_shapes
        pads = pads or {}
        bodies = []
        for i, body in enumerate(self.geom.geometryObjects):
            short = body.name.split("/", 1)[-1]
            if _arm(body.name) != arm or short.startswith(tuple(skip)):
                continue
            local_c, local_r = self._body_aabbs[i]
            bodies.append((i, next((float(m) for prefix, m in pads.items() if short.startswith(prefix)), 0.0),
                           local_c, local_r))
        rows = np.asarray(rows, float)
        revolute = self._revolute[arm]
        worst: dict[str, Gap] = {}
        req, dres = coal.DistanceRequest(), coal.DistanceResult()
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
                    dres.clear()
                    raw = float(coal.distance(geometry, at, shape, where, req, dres))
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
        self._obstacles: list = []
        self._keepouts: list = []
        self._station: list = []
        self._person: list = []        # compiled, and in none of the slots a refusal reads (set_person)
        self._compiled: dict[str, list] = {"keepouts": [], "obstacles": [], "station": []}
        self._version: int = 0
        self._last_overhead_fix = None  # guard geometry only, also retained if the disk write fails
        self.station_stand_in = ""     # log line while the saved geometry occupies the station slot
        if obstacles:
            self.set_obstacles(list(obstacles))

    @property
    def version(self) -> int:
        """Monotonic counter incremented whenever keep-outs, obstacles, or station parts change."""
        return self._version

    def _compile_slot(self, slot: str, parts: list) -> None:
        """Compile coal shapes once per obstacle update (both Python fallback and native C++ scene)."""
        self._compiled[slot] = _compile_parts(parts)
        self._version += 1
        native = getattr(self.scene, "_native", None)
        if native is not None:
            native.set_slot_parts(slot, [_native_part(p) for p in parts])

    def set_obstacles(self, obstacles: list) -> None:
        """Replace the scene obstacles checked on every goal (e.g. a live head dome or fixture), in the scene's
        world; the keep-outs stay."""
        with self._lock:
            self._obstacles = list(obstacles)
            self._compile_slot("obstacles", self._obstacles)

    def set_keepouts(self, keepouts: list, arm: str | None = None) -> None:
        """Replace the workspace's fixed keep-outs (load_keepouts: the table, the desk, the overhead camera's pole,
        ...) checked on every goal beside the obstacles. Given in `arm`'s base, they are placed by the registration
        the scene placed that arm with, so they stand where the arm does in any world; None: in the scene's world."""
        with self._lock:
            world_from_base = None if arm is None else self.scene.base_pose(arm)
            self._keepouts = [part if world_from_base is None else _placed(part, world_from_base) for part in keepouts]
            self._compile_slot("keepouts", self._keepouts)

    def set_station(self, parts: list) -> None:
        """Replace the station's parts (tatbot_motion.station.station_world_parts: the palette's e-stop, tag, camera
        and its mount, probe and caps, and the rinse holder's), in the scene's world as the newest station read placed
        them, checked on every goal beside the keep-outs and the obstacles; [] drops them. Their own slot: the head's
        obstacles (set_obstacles) and the workspace's keep-outs replace theirs without touching these."""
        with self._lock:
            self._station = list(parts)
            self.station_stand_in = ""
            self._compile_slot("station", self._station)

    def set_person(self, parts: list, arm: str) -> None:
        """Where the person lies (tatbot_session.body.shapes, in `arm`'s base), for person_gap_m alone. No way is
        refused for them: they are who the arm works on, they move, and half of them is a model's guess. The executor
        takes the way and the heading that keep farther from them where it has more than one."""
        with self._lock:
            world_from_base = self.scene.base_pose(arm)
            self._person = _compile_parts([_placed(part, world_from_base) for part in parts])

    def person_gap_m(self, arm: str, rows) -> float:
        """How near `arm` comes to the person (set_person) along `rows` (joints, or one pose), m, its tool left out;
        inf with nobody there."""
        with self._lock:
            if not self._person:
                return float("inf")
            gaps = self.scene.parts_clearances(arm, np.atleast_2d(np.asarray(rows, float)), [],
                                               skip=(*FIXED_BODIES, "tool", "tattoo_needle"),
                                               max_step_rad=5 * self.step_rad, compiled_shapes=self._person)
        return min((float(gap.distance_m) for gap in gaps.values()), default=float("inf"))

    def remember_station(self, arm, fix) -> str:
        """Retain a real overhead observation for the guard across goals and process restarts."""
        from tatbot_motion import station

        note = ""
        try:
            station.save_guard_fix(arm, fix)
        except OSError as error:
            note = f" (retained in memory only: {error})"
        self._last_overhead_fix = fix
        return f"station guard: fresh overhead fix from {fix.measured_utc}{note}"

    def restore_station(self, repo, arm: str) -> str:
        """Install the last observation as guard-only geometry before a real goal can move."""
        from tatbot_description import repo_root

        from tatbot_motion import station

        try:
            fix = station.latest_guard_fix(arm, self._last_overhead_fix)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            parts, line = [], f"station guard stand-in unavailable ({error}); no station parts"
        else:
            root = repo_root(repo)
            with self._lock:
                base = self.scene.base_pose(arm)
            parts = station.fix_world_parts(root, fix, base, station.guard_loads(root))
            self._last_overhead_fix = fix
            line = f"station guard stand-in: {len(parts)} parts at the overhead fix from {fix.measured_utc}"
        with self._lock:
            self._station, self.station_stand_in = parts, line
            self._compile_slot("station", self._station)
        return line

    @classmethod
    def from_stack(cls, repo, stack: dict, motion: dict, *, inflate: bool = False) -> tuple[Guard | None, str]:
        """(the guard, a line for the log), or (None, why not): the arms the stack drives (stack.yaml `arms`) that it
        registers (`registration`), placed by their registrations, each one's rest its landed pose (its model's
        `rest`), kept out of the workspace keep-outs keepouts_spec names (`inflate`: each grown by its safety margin,
        load_keepouts). Unlisted registrations on the node are not this stack's."""
        from tatbot_description import arm_model, registrations

        spec = keepouts_spec(stack)   # first: a stack.yaml keepouts that names nothing usable stops it either way
        placed = registrations(stack)
        if not placed:
            return None, "arm clearance not checked: no arm registration"
        rest = {arm: np.asarray(arm_model.for_arm(arm, repo).rest, float) for arm in placed}
        guard = cls.from_registrations(repo, placed, motion, rest)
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
        from tatbot_description import repo_root

        root = repo_root(repo)
        path = root / Path(str(spec)).expanduser()
        scene_spec = read_scene(root, path)
        arm = _scene_arm(path, scene_spec)
        if arm not in placed:
            raise ValueError(f"{path}: its keep-outs stand in the {arm} arm's base, which no registration places")
        base = self.scene.base_pose(arm)
        optical = None if np.allclose(base, np.eye(4)) else np.linalg.inv(base)
        _, parts = _scene_keepouts(root, path, scene_spec, inflate, optical)
        self.set_keepouts(parts, arm)
        grown = ", each grown by its safety margin" if inflate else ""
        return f" and {len(parts)} workspace keep-outs ({path.name}{grown})"

    @classmethod
    def from_registrations(cls, repo, registrations: dict, motion: dict, rest: dict) -> Guard:
        """The arm placed by `registrations` ({arm: path or world_from_arm_base}), with motion.yaml `collision`'s
        step and self margin, and `rest` ({arm: joints}) its landed pose."""
        cfg = motion["collision"]
        return cls(Scene.from_repo(repo, tuple(registrations), registrations), rest, cfg["step_rad"],
                   cfg.get("self_m", 0.010))

    def refusal(self, arm: str, rows, *, check_tool: bool = False) -> str | None:
        """Why the way `rows` (joints, row by row) of `arm` must not be sent, or None: it brings the arm onto itself
        (the self pairs) or too close to a keep-out, a scene obstacle or a station part."""
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        if len(rows) == 0:
            return None
        native = getattr(self.scene, "_native", None)
        if _USE_NATIVE and native is not None:
            with self._lock:
                floors = self._self_floors(arm)
            res = native.check_path(arm, rows, self.step_rad, floors, SELF_SLACK_M, self.obstacle_margin_m, check_tool)
            if res.self_refused:
                return (f"the {arm} arm's way brings its {res.self_body_a.split('/')[-1]} {res.self_raw * 1000:.0f} mm "
                        f"from its own {res.self_body_b.split('/')[-1]}, under the "
                        f"{(res.self_raw - res.self_dist) * 1000:.0f} mm those keep; not sent")
            if res.obs_refused:
                return (f"the {arm} arm's way brings its {res.obs_body_a.split('/')[-1]} {res.obs_raw * 1000:.0f} mm "
                        f"from {res.obs_name}, under the {self.obstacle_margin_m * 1000:.0f} mm obstacle clearance; "
                        "not sent")
            return None
        with self._lock:
            reason = self._self_refusal(arm, rows)
            parts = self._keepouts + self._obstacles + self._station
            if reason is not None or not parts:
                return reason
            compiled = self._compiled["keepouts"] + self._compiled["obstacles"] + self._compiled["station"]
            return self._obstacle_refusal(arm, rows, parts, check_tool=check_tool, compiled_shapes=compiled)

    def refusal_for_trajectory(self, arm: str, traj, *, check_tool: bool = False) -> str | None:
        """Like refusal(), reusing a verified clearance token on `traj.info` when `traj.q` and the guard's scene
        version are unchanged (eliminates redundant checks across _flying, _rehead_to_clear, and ports.execute)."""
        rows = np.asarray(traj.q, float)
        token = (arm, self._version, bool(check_tool), _q_fingerprint(rows))
        info = getattr(traj, "info", None)
        if isinstance(info, dict) and info.get("_clearance_ok") == token:
            return None
        why = self.refusal(arm, rows, check_tool=check_tool)
        if why is None and isinstance(info, dict):
            info["_clearance_ok"] = token
        return why

    def _obstacle_refusal(self, arm: str, rows, parts, *, check_tool: bool = False,
                          compiled_shapes=None) -> str | None:
        """Each part on its own: the way is refused when it brings the moving bodies (all but the fixed base, and
        the tool unless `check_tool`) under the obstacle clearance of a part, and nearer to that part than they
        start (SELF_SLACK_M)."""
        skip = (*FIXED_BODIES, "tattoo_needle") if check_tool else (*FIXED_BODIES, "tool", "tattoo_needle")
        gaps = self.scene.parts_clearances(arm, rows, parts, skip=skip, max_step_rad=self.step_rad,
                                           compiled_shapes=compiled_shapes)
        near = {name: gap for name, gap in gaps.items() if gap.distance_m < self.obstacle_margin_m}
        if not near:
            return None
        near_shapes = [s for s in compiled_shapes if s[0] in near] if compiled_shapes is not None else None
        start = self.scene.parts_clearances(arm, rows[:1], [part for part in parts if part[0] in near], skip=skip,
                                            max_step_rad=self.step_rad, compiled_shapes=near_shapes)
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

    def pose_clearance_m(self, arm: str, q, *, check_tool: bool = False) -> float:
        """Signed clearance margin (m) of a single pose `q` against all self pairs and workspace keep-outs/obstacles/
        station parts (`>= 0.0` clears `obstacle_margin_m`; `< 0.0` violates a floor)."""
        row = np.ascontiguousarray(q, dtype=np.float64)
        native = getattr(self.scene, "_native", None)
        if _USE_NATIVE and native is not None:
            with self._lock:
                floors = self._self_floors(arm)
            return float(native.pose_clearance_m(arm, row, floors, self.obstacle_margin_m, check_tool))
        with self._lock:
            self_gap = float(self.scene.self_clearance(arm, row, self._self_floors(arm)).distance_m)
            if self_gap < 0.0:
                return self_gap
            parts = self._keepouts + self._obstacles + self._station
            if not parts:
                return self_gap
            skip = (*FIXED_BODIES, "tattoo_needle") if check_tool else (*FIXED_BODIES, "tool", "tattoo_needle")
            compiled = self._compiled["keepouts"] + self._compiled["obstacles"] + self._compiled["station"]
            gaps = self.scene.parts_clearances(arm, row[None, :], parts, skip=skip, max_step_rad=self.step_rad,
                                               compiled_shapes=compiled)
            obs_gap = min((float(gap.distance_m) - self.obstacle_margin_m for gap in gaps.values()), default=np.inf)
            return min(self_gap, obs_gap)

    def pose_clear(self, arm: str, q, *, check_tool: bool = False, extra_margin_m: float = 0.0) -> bool:
        """Whether a single pose `q` clears every self pair and every workspace keep-out, scene obstacle, and station
        part by at least `obstacle_margin_m + extra_margin_m`."""
        return self.pose_clearance_m(arm, q, check_tool=check_tool) >= float(extra_margin_m)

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
