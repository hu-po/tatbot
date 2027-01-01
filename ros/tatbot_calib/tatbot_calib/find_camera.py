"""A registration tour that finds the overhead camera before it plans around it (`register --find`).

A tour planned from the last fit aims at where the camera was. After the camera is moved most of its holds show it no
sticker, and some bring the wrist right up to it (2026-12-29: 10 of 47 holds seen, the wrist 19 mm from the housing).
So the first holds are chosen to be seen from wherever the camera may have gone. A few sightings place it, and the
rest of the tour is planned from there: in front of the lens, and a berth away from the housing."""
from __future__ import annotations

import itertools
import math

import numpy as np

from tatbot_calib import register

MAX_SCOUTS = 16                  # holds spent looking for the camera before the tour gives up
GUESSES = 48                     # places the camera may have been moved to, the last fit's own among them
MOVED_M = 0.15                   # one sigma of a guess's shift along each base axis
AIMED_M = 0.12                   # one sigma of where a guess looks, from the point the last fit looked at
ROLLED_DEG = 15.0                # one sigma of a guess's turn about its own view
LOOKS_AT_M = 0.55                # the lens to the space it is aimed at
SEED = 20261229                  # the same guesses, so the same holds, every time
MISSED = 0.3                     # a guess's weight after a hold it did not expect: a sticker is sometimes missed
SEEN_WORTH = 5.0                 # the weight of a place a sticker was seen from, against a guess's 1
VIEWS_WANTED = 2                 # distinct holds that must see a sticker before the camera counts as found
ROUGH, ROUGH_M, ROUGH_DEG = 6, 0.03, 4.0   # places tried about each camera one sticker fits, and their one sigma
STARTS = 3                       # the newest stickers a fit is started from
SURE, SAME_M = 2.0, 0.05         # a fit another place, this far off, does not match within this factor is the camera's
NEAR_M = 0.25                    # a sticker nearer the lens than this fills the picture, and the wrist is at the housing
CLOSE_M = 0.20                   # the arm's middle line this near a guess's lens: the housing and a link's own width, and a hand
CLOSE_COST = 3                   # one guess the arm would come that close to undoes this many that would see a sticker
SCOUT_XY = (np.linspace(0.24, 0.48, 4), np.linspace(-0.20, 0.20, 4))   # m, <arm>/base_link
OVER_TABLE_M = 0.16              # the tool stays this far over the table: what stands on it is not in the map
SCOUT_HEIGHTS_M = (0.18, 0.28, 0.38, 0.48, 0.58)   # over the table: a camera moved up or back sees only the high ones
BERTHS_M = (0.10, 0.06)          # the arm's distance from the camera's housing; the second when the first leaves too few holds
LENS_TO_HUB_M = (0.35, 0.42, 0.49, 0.56)   # where along the camera's view the wrist's stickers are tried
WAY_STEP_M = 0.02                # the way between two holds is checked this finely
LEAVING_M = 0.002                # what a way out may lose on its first steps
SPREAD_M = 0.12
STEPS_M = (-0.05, 0.0, 0.05)     # the tour's heights about its middle


def _turn(axis, angle: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()


def guesses(camera_from_base: np.ndarray, count: int = GUESSES) -> list[np.ndarray]:
    """Where the camera may be now (camera <- base): the last fit, then that camera moved, aimed again at about the same
    place and turned a little about its view, as a person moves one."""
    rng = np.random.default_rng(SEED)
    last = np.linalg.inv(camera_from_base)
    target = last[:3, 3] + LOOKS_AT_M * last[:3, 2]
    out = [np.asarray(camera_from_base, float)]
    while len(out) < count:
        moved = last.copy()
        moved[:3, 3] += rng.normal(0.0, MOVED_M, 3)
        aim = target + rng.normal(0.0, AIMED_M, 3) - moved[:3, 3]
        if np.linalg.norm(aim) < NEAR_M:
            continue
        aim /= np.linalg.norm(aim)
        axis = np.cross(last[:3, 2], aim)
        size = float(np.linalg.norm(axis))
        if size > 1e-9:
            moved[:3, :3] = _turn(axis / size, math.atan2(size, float(last[:3, 2] @ aim))) @ last[:3, :3]
        moved[:3, :3] = _turn(aim, math.radians(rng.normal(0.0, ROLLED_DEG))) @ moved[:3, :3]
        out.append(np.linalg.inv(moved))
    return out


def from_sticker(sighting: dict, optics: dict) -> list[np.ndarray]:
    """Where the camera may be, from one sticker it saw: a flat square seen once fits two cameras, each a few
    centimetres rough, so both, and places about them."""
    import cv2

    rng = np.random.default_rng(SEED)
    _, turns, shifts, _ = cv2.solvePnPGeneric(np.asarray(sighting["points"], float), np.asarray(sighting["pixels"], float),
                                              optics["k"], optics["dist"], flags=cv2.SOLVEPNP_IPPE)
    out = []
    for rvec, tvec in zip(turns, shifts, strict=True):
        at = np.eye(4)
        at[:3, :3], at[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        out.append(at)
        for _ in range(ROUGH):
            near = np.linalg.inv(at)
            near[:3, 3] += rng.normal(0.0, ROUGH_M, 3)
            axis = rng.normal(size=3)
            near[:3, :3] = _turn(axis / np.linalg.norm(axis), math.radians(rng.normal(0.0, ROUGH_DEG))) @ near[:3, :3]
            out.append(np.linalg.inv(near))
    return out


class Stickers:
    """The wrist's stickers at one hold's joints, in the arm's base, which of them a camera sees, and the arm's line."""

    def __init__(self, kin, arm: str, q, target):
        joints = np.array([*(kin.frame(np.asarray(q, float), f"{arm}/link{i}")[:3, 3] for i in range(2, 8)), kin.fk(q)[:3, 3]])
        self.line = np.concatenate([np.linspace(a, b, 5) for a, b in itertools.pairwise(joints)])
        frames = [kin.frame(np.asarray(q, float), f"{arm}/wrist_tag{tag}") for tag in target.ids]
        self.edges = np.array([target.edge_of(tag) for tag in target.ids])
        self.at = np.array([f[:3, 3] for f in frames])
        self.normals = np.array([f[:3, 2] for f in frames])
        self.corners = np.array([register.corner_points(kin, arm, q, tag, target.edge_of(tag)) for tag in target.ids])

    def worth(self, camera_from_base: np.ndarray, optics: dict) -> int:
        """The hold's worth to a camera there: the stickers it sees, two at most, or less than none with the arm at it."""
        lens = np.linalg.inv(camera_from_base)[:3, 3]
        if np.linalg.norm(self.line - lens, axis=1).min() < CLOSE_M:
            return -CLOSE_COST
        return min(2, self.seen(camera_from_base, optics))

    def seen(self, camera_from_base: np.ndarray, optics: dict) -> int:
        """How many it sees by register.predicted_views' rule, none of them nearer than NEAR_M."""
        size = np.array(optics["size"], float)
        scale = register.px_scale(size[0])
        way = np.linalg.inv(camera_from_base)[:3, 3] - self.at
        far = np.linalg.norm(way, axis=1)
        if far.min() < NEAR_M:
            return 0
        facing = np.einsum("ij,ij->i", self.normals, way) / far >= math.cos(math.radians(register.VIEW_MAX_ANGLE_DEG))
        px = register._project(camera_from_base, self.corners.reshape(-1, 3), optics["k"], optics["dist"]).reshape(-1, 4, 2)
        side = np.linalg.norm(px - np.roll(px, 1, axis=1), axis=2).mean(axis=1)
        margin = register.VIEW_MARGIN_PX * scale
        inside = np.all((px >= margin) & (px <= size - margin), axis=(1, 2))
        big = side >= np.array([register.view_min_side_px(edge) for edge in self.edges]) * scale
        return int(np.sum(facing & inside & big))


class Search:
    """The tour as it is driven: `holds` yields the next pose, given what every hold before it saw."""

    def __init__(self, kin, arm: str, prior: dict, target, table_z: float, *, ready, motion: dict, posture_for, count: int):
        """`posture_for(camera_from_base, berth_m)` is the arm's posture rule (register.Posture) with that berth from a
        camera there, `motion` motion.yaml. `count` is the holds in all, the scouts among them."""
        self.kin, self.arm, self.prior, self.target, self.table_z = kin, arm, prior, target, table_z
        self.ready, self.motion, self.posture_for, self.count = ready, motion, posture_for, count
        self.heading = register.rest_heading_deg(kin)
        self.found = None       # the prior with the camera where this tour saw it
        self.why = ""           # what stopped the tour, for whoever pressed the button
        self.scouts = self._scouts()

    def _posture(self, camera_from_base, berth_m: float):
        """The arm's posture rule about a camera there, the way to each hold as clear as the hold itself."""
        posture = self.posture_for(camera_from_base, berth_m)
        posture.route = lambda pose, seed: self._way(posture, pose, seed)
        return posture

    def _way(self, posture, pose, seed):
        """The joints at `pose` by the travel the executor plans there from `seed`, or None: it refuses that travel, or
        the arm comes too near something on it."""
        from tatbot_motion import plan_travel
        from tatbot_motion.clik import PlanError

        try:
            rows = np.asarray(plan_travel(q_seed=np.asarray(seed, float), base_from_tcp=pose, kin=self.kin, motion=self.motion).q)
        except PlanError:
            return None
        moved = float(np.linalg.norm(self.kin.fk(rows[-1])[:3, 3] - self.kin.fk(rows[0])[:3, 3]))
        checked = np.linspace(0, len(rows) - 1, max(3, math.ceil(moved / WAY_STEP_M))).astype(int)
        # A scout may have ended nearer the camera than its berth: the way out may start there, and only leave.
        floor = min(0.0, posture.keepout_gap(rows[0]).distance_m - LEAVING_M)
        return rows[-1] if all(posture.keepout_gap(rows[i]).distance_m >= floor for i in checked) else None

    def _scouts(self) -> tuple[list[np.ndarray], list[Stickers]]:
        """Holds spread over the space in front of the arm, and its stickers at each."""
        posture = self._posture(self.prior["camera_from_base"], BERTHS_M[0])
        poses, stickers = [], []
        for x, y, h, turn, (axis, tilt) in itertools.product(*SCOUT_XY, SCOUT_HEIGHTS_M, register.VIEW_TURNS[::2],
                                                             register.VIEW_TILTS):
            pose = register._hold_pose((x, y, self.table_z + h), self.heading + turn, axis, tilt)
            q = posture.solve(pose, posture.rest)
            if q is None:
                continue
            poses.append(pose)
            stickers.append(Stickers(self.kin, self.arm, q, self.target))
        return poses, stickers

    def _views(self, places) -> np.ndarray:
        """Each scout hold's worth (row) to a camera at each of `places` (column)."""
        views = [[stickers.worth(place, self.prior) for place in places] for stickers in self.scouts[1]]
        return np.array(views, int).reshape(len(views), len(places))

    def _scouting(self, sightings, rig):
        """Yield scout holds until the camera is found or they run out. Each is the one likeliest to be seen by the
        guesses still standing, two stickers better than one. What a hold saw weighs the guesses again, and a sticker
        adds the places it was seen from."""
        poses = self.scouts[0]
        posture = self._posture(self.prior["camera_from_base"], BERTHS_M[0])
        wide = views = self._views(guesses(self.prior["camera_from_base"]))
        weight, left, seen_by = np.ones(views.shape[1]), set(range(len(poses))), len(sightings)
        done: list[np.ndarray] = []
        q = posture.rest if rig is None else rig.joints()
        while left and len(done) < min(MAX_SCOUTS, self.count):
            ranked = sorted(left, key=lambda i: (-float(views[i] @ weight), i))
            pick = next((i for i in ranked if self._new_view(poses[i], done) and posture.travel(poses[i], q) is not None), None)
            if pick is None:
                return
            left.discard(pick)
            done.append(poses[pick])
            yield poses[pick]
            q = posture.rest if rig is None else rig.joints()
            if rig is not None and register.off_hold(self.kin, q, poses[pick]):
                continue                                  # the way there was refused: it says nothing of the camera
            saw = len(sightings) > seen_by
            weight = np.where((views[pick] > 0) == saw, weight, weight * MISSED)
            if not saw:
                continue
            seen_by = len(sightings)
            if self.locate(sightings):
                return
            near = self._views(from_sticker(sightings[-1], self.prior))
            views = np.hstack([wide, near])
            weight = np.concatenate([weight[:wide.shape[1]], np.full(near.shape[1], SEEN_WORTH)])

    @staticmethod
    def _new_view(pose, done) -> bool:
        return len(set(register.pose_views([*done, pose]))) == len(set(register.pose_views(done))) + 1 if done else True

    def locate(self, sightings) -> bool:
        """Place the camera from stickers seen at VIEWS_WANTED distinct holds or more, when their corners agree."""
        if len(sightings) < 3 or len(set(register.pose_views([s["tcp"] for s in sightings]))) < VIEWS_WANTED:
            return False
        fits = self._fits(sightings)
        if not fits or fits[0][0] > register.MAX_MEDIAN_PX * register.px_scale(self.prior["size"][0]):
            return False
        apart, camera_from_base = fits[0]
        here = np.linalg.inv(camera_from_base)[:3, 3]
        if any(px < SURE * apart and np.linalg.norm(np.linalg.inv(other)[:3, 3] - here) > SAME_M for px, other in fits[1:]):
            return False         # another place fits them about as well: a further hold tells the two apart
        at, was = (np.linalg.inv(c)[:3, 3] for c in (camera_from_base, self.prior["camera_from_base"]))
        self.found = {**self.prior, "camera_from_base": camera_from_base, "run": "this tour"}
        print(f"# found the camera at {np.round(at, 3).tolist()} m in {self.arm}/base_link, "
              f"{np.linalg.norm(at - was) * 1000:.0f} mm from the last registration's, from {len(sightings)} stickers "
              f"({apart:.1f} px)", flush=True)
        return True

    def _fits(self, sightings) -> list[tuple[float, np.ndarray]]:
        """(median corner error, camera <- base) of every camera the stickers together settle on, the best first. Flat
        squares seen from about one side fit two places, and one start finds one of them."""
        k, dist = self.prior["k"], self.prior["dist"]
        points = np.concatenate([s["points"] for s in sightings])
        pixels = np.concatenate([s["pixels"] for s in sightings])
        starts = [None, self.prior["camera_from_base"],
                  *(place for s in sightings[-STARTS:] for place in from_sticker(s, self.prior)[::ROUGH + 1])]
        fits = []
        for start in starts:
            try:
                fit = register._pnp(points, pixels, k, dist, start)
            except RuntimeError:
                continue
            fits.append((float(np.median(register.residuals(fit, sightings, k, dist))), fit))
        return sorted((f for f in fits if np.isfinite(f[0])), key=lambda f: f[0])

    def _middle(self, prior: dict, posture) -> tuple[np.ndarray, float] | None:
        """The tour's centre and height: the stickers on the camera's own view, where the weakest is best supported."""
        lens = np.linalg.inv(prior["camera_from_base"])
        rest = np.asarray(self.kin.arm_model.rest, float)
        hub = np.mean([self.kin.frame(rest, f"{self.arm}/wrist_tag{tag}")[:3, 3] for tag in self.target.ids], axis=0)
        up = float(hub[2] - self.kin.fk(rest)[2, 3])     # the stickers over the tool's tip, the tool upright
        best = None
        for along, dx, dy in itertools.product(LENS_TO_HUB_M, (-0.08, 0.0, 0.08), (-0.08, 0.0, 0.08)):
            at = lens[:3, 3] + along * lens[:3, 2] + [dx, dy, -up]
            z = max(float(at[2]), self.table_z + OVER_TABLE_M - STEPS_M[0])
            corners = [[at[0] + sx * SPREAD_M, at[1] + sy * SPREAD_M, z] for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1), (0, 0))]
            score = register._survey_score(self.kin, posture, self.target, prior, corners, self.heading)
            if best is None or score > best[0]:
                best = score, at[:2], z - self.table_z
        return None if best[0][3] == 0 else best[1:]

    def plan(self, prior: dict, count: int, start) -> tuple[object, list[np.ndarray]]:
        """(its posture rule, the tour) around a camera whose place is known, from joints `start`: `count` holds at most, none when too few
        show it a sticker for a registration to pass."""
        for berth in BERTHS_M:
            posture = self._posture(prior["camera_from_base"], berth)
            middle = self._middle(prior, posture)
            if middle is None:
                continue
            (x, y), height = middle
            tour, _ = register.planned_poses(
                self.kin, self.arm, prior, self.target, (x, y), self.table_z, heading_deg=self.heading, spread_m=SPREAD_M,
                heights_m=tuple(height + step for step in STEPS_M), count=count, ready=self.ready, posture=posture, start=start)
            print(f"# {len(tour.poses)} holds around ({x:.3f}, {y:.3f}), {height:.2f} m over the table, "
                  f"{berth * 1000:.0f} mm or more from the camera", flush=True)
            if len(set(register.pose_views(tour.poses))) >= register.MIN_HOLDS:
                return posture, tour.poses
        return None, []

    def holds(self, sightings, rig):
        """The whole tour: scouts until the camera is found, then the holds planned around it."""
        scouts = 0
        for pose in self._scouting(sightings, rig):
            scouts += 1
            yield pose
        if self.found is None:
            seen = len({s["hold"] for s in sightings})
            self.why = (f"the overhead camera saw a wrist sticker at {seen} of {scouts} arm positions, too few to tell where "
                        "it is: point it at the space in front of the arm, and calibrate again")
            print(f"# {self.why}", flush=True)
            return
        posture, poses = self.plan(self.found, self.count - scouts, rig.joints())
        if not poses:
            self.why = ("the arm cannot show its wrist stickers to the overhead camera where it stands now: move it so that it "
                        "looks at the space in front of the arm from about half a metre, and calibrate again")
            print(f"# {self.why}", flush=True)
        for pose in poses:       # a hold before it may have been refused, and the arm still stand at an earlier one
            if posture.travel(pose, rig.joints()) is not None:
                yield pose
