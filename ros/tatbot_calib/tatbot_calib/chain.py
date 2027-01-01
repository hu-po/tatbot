"""Registration residuals for the wrist tags' placement and the model's declared joint offsets.

The tags' placement is a seat (one pose shared by every tag, as on a printed cube) or, for stickers placed by hand,
one pose per tag. Model selection uses left-out runs, or left-out holds for one run. Layout output is an adoption
candidate. Adopting it requires new registrations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tatbot_calib import geometry

ROBUST_PX = 2.0              # soft-L1 scale: a corner this far off counts less than squared
STILL_RAD = 2e-3             # a hold whose joints moved more than this during its capture is not used (register's)
# The per-tag model's prior on each tag's pose against its layout frame, 1 sigma: a sticker pressed onto its face
# by hand. It holds a tag in place along what its sightings leave unmeasured, at a pixel's cost per sigma.
TAG_PRIOR_MM = 3.0
TAG_PRIOR_DEG = 5.0


def _mode(seat) -> str | None:
    """A placement model by name: None (the layout as it stands), "seat" (one pose for every tag) or "tags" (one
    each). True and False name the seat and no placement, as the callers before the per-tag model did."""
    return "seat" if seat is True else None if seat is False else seat


def _placement_size(mode, tags) -> int:
    return {None: 0, "seat": 6, "tags": 6 * len(tags)}[mode]


def _place(placement, tag) -> np.ndarray:
    """A tag's correction on the parent frame: the seat's, or its own."""
    return placement[tag] if isinstance(placement, dict) else placement


@dataclass
class Run:
    """One registration's sightings ({"hold", "q" (7), "tag", "pixels" (4x2)}), the camera's optics and the
    fitted camera <- base transform from its report (the initial camera pose)."""
    name: str
    k: np.ndarray
    dist: np.ndarray
    sightings: list
    camera_from_base: np.ndarray


def run_from_dir(path: Path) -> Run:
    """A registration's holds, fitted camera pose and bundle optics. Without a saved bundle, use the frame optics."""
    from tatbot_bridge import capture

    from tatbot_calib import register

    path = Path(path)
    rows = [json.loads(line) for line in (path / "holds.jsonl").read_text().splitlines() if line.strip()]
    bundle = path / "calibration.json"
    if bundle.is_file():
        k, dist, _ = register._bundle_optics(json.loads(bundle.read_text()))
    else:
        optics = next((row["intrinsics"] for row in rows if row.get("intrinsics")), None)
        if optics is None:
            raise ValueError(f"{path.name}: no hold carries the camera's optics")
        k, dist = capture.k_dist(optics)
    camera = np.asarray(json.loads((path / "report.json").read_text())["camera_from_base"], float)
    return Run(path.name, k, dist, sightings_of(rows), camera)


def sightings_of(rows) -> list:
    """A register run's hold rows (holds.jsonl) as sightings: every tag each reached, still hold saw."""
    return [{"hold": row["hold"], "q": np.asarray(row["q"], float), "tag": int(tag), "pixels": np.asarray(px, float)}
            for row in rows if row.get("reached", True) and row.get("q") is not None
            and float(row.get("still_rad", 0.0)) <= STILL_RAD
            for tag, px in (row.get("tags") or {}).items()]


@dataclass
class Chain:
    """The arm's kinematics, its wrist target (fiducials inventory) and the tags' layout on the parent frame."""
    kin: object
    arm: str
    target: object

    def __post_init__(self):
        from fiducials import tag_model_corners

        zero = np.zeros(self.kin.n)
        parent = np.linalg.inv(self.kin.frame(zero, self.target.parent_frame))
        self.parent_from_tag = {t: parent @ self.kin.frame(zero, f"{self.arm}/wrist_tag{t}") for t in self.target.ids}
        # Each tag's corners in its own frame (homogeneous), at its own black edge.
        self.tag_corners = {t: np.c_[tag_model_corners(self.target.edge_of(t)), np.ones(4)] for t in self.target.ids}

    @property
    def free(self) -> tuple[int, ...]:
        """The joints whose zero offsets the fit frees: the arm's model's calibrated_offsets."""
        return tuple(self.kin.arm_model.calibrated_offsets)

    def models(self) -> dict:
        """What compare weighs: the chain rigid, its tags' seat free, the seat and any calibrated joints free, and
        for a target of several tags each tag free on its own (stickers placed by hand)."""
        out = {"rigid": ((), None), "seat": ((), "seat")}
        if self.free:
            out["seat+joints"] = (self.free, "seat")
        if len(self.target.ids) > 1:
            out["tags"] = ((), "tags")
        return out

    def corners(self, s, dq, placement) -> np.ndarray:
        """A sighting's four corners in the base at its joints moved by dq, the tags placed by `placement`: one
        correction for every tag (the seat) or one each (a dict by tag)."""
        tag = (self.kin.frame(s["q"] + dq, self.target.parent_frame) @ _place(placement, s["tag"])
               @ self.parent_from_tag[s["tag"]])
        return (tag @ self.tag_corners[s["tag"]].T).T[:, :3]

    def _projector(self, run: Run, fixed_dq=None):
        """The run's corner residuals (px, 8 per sighting) at a camera and the shared terms, prepared once per fit.
        A fixed joint correction also fixes the parent poses."""
        if not run.sightings:
            return lambda camera6, dq, seat: np.empty(0)
        observed = np.array([s["pixels"] for s in run.sightings], float).reshape(-1, 2)
        tags, tag_of = np.unique([s["tag"] for s in run.sightings], return_inverse=True)
        on_parent = np.array([self.parent_from_tag[t] @ self.tag_corners[t].T for t in tags])
        joints, row = np.unique([s["q"] for s in run.sightings], axis=0, return_inverse=True)

        def parents(dq):
            return np.array([self.kin.frame(q + dq, self.target.parent_frame) for q in joints])[row.ravel()]

        fixed = parents(fixed_dq) if fixed_dq is not None else None

        def errors(camera6, dq, seat):
            placed = (np.array([_place(seat, t) for t in tags]) @ on_parent)[tag_of]
            points = geometry.pose(camera6) @ (parents(dq) if fixed is None else fixed) @ placed
            return (geometry.project(points[:, :3].transpose(0, 2, 1), run.k, run.dist) - observed).ravel()

        return errors

    def errors(self, run: Run, camera6, dq, seat) -> np.ndarray:
        """Each sighting's corners as projected less as detected (px, 8 per sighting)."""
        return self._projector(run)(camera6, dq, seat)


def _norms(errors) -> np.ndarray:
    return np.linalg.norm(errors.reshape(-1, 2), axis=1)


def _shared(x, n: int, free, seat, joints: int, tags=()) -> tuple[np.ndarray, np.ndarray | dict]:
    """The terms every run shares, from the solver's vector: the joint offsets and the tags' placement."""
    mode = _mode(seat)
    dq = np.zeros(joints)
    dq[list(free)] = x[6 * n:6 * n + len(free)]
    rest = x[6 * n + len(free):]
    if mode == "tags":
        return dq, dict(zip(tags, geometry.pose(rest.reshape(-1, 6)), strict=True))
    return dq, (geometry.pose(rest) if mode == "seat" else np.eye(4))


def _prior(x, n: int, free, seat, tags) -> np.ndarray:
    """The per-tag model's prior residuals (TAG_PRIOR_*), none for the others."""
    if _mode(seat) != "tags":
        return np.zeros(0)
    scale = np.tile(np.r_[[np.radians(TAG_PRIOR_DEG)] * 3, [TAG_PRIOR_MM / 1000.0] * 3], len(tags))
    return x[6 * n + len(free):] / scale


def _solve(chain: Chain, runs, free, seat, x0=None):
    """Each run's camera and the shared terms, soft-L1 on every corner (and on the per-tag model's prior)."""
    from scipy.optimize import least_squares

    n, tags = len(runs), chain.target.ids
    fixed = None if free else np.zeros(chain.kin.n)
    projectors = [chain._projector(r, fixed) for r in runs]

    def residuals(x):
        dq, placement = _shared(x, n, free, seat, chain.kin.n, tags)
        parts = [project(x[6 * i:6 * i + 6], dq, placement) for i, project in enumerate(projectors)]
        parts.append(_prior(x, n, free, seat, tags))
        return np.concatenate(parts)

    start = np.r_[np.concatenate([geometry.vector(r.camera_from_base) for r in runs]),
                  np.zeros(len(free) + _placement_size(_mode(seat), tags))]
    return least_squares(residuals, start if x0 is None else x0, loss="soft_l1", f_scale=ROBUST_PX)


def _corner_errors(result, runs) -> np.ndarray:
    """A solve's corner residuals alone, without a prior's."""
    return result.fun[:8 * sum(len(r.sightings) for r in runs)]


def _camera_alone(chain: Chain, run: Run, dq, seat):
    """A run's camera <- base alone, the shared terms held."""
    from scipy.optimize import least_squares

    project = chain._projector(run, dq)
    return least_squares(lambda x: project(x, dq, seat), geometry.vector(run.camera_from_base),
                         loss="soft_l1", f_scale=ROBUST_PX)


def fit(chain: Chain, runs: list[Run], free=None, seat=True) -> dict:
    """The shared terms over the runs, each run its camera <- base: dq (one per joint, rad), the seat (parent <- parent
    as measured: one pose, or with seat="tags" one per tag by id), their 1-sigma from the Jacobian scaled by the
    median corner error, the cameras and the corner error. `free` defaults to the chain's calibrated joints."""
    free = chain.free if free is None else free
    n, mode = len(runs), _mode(seat)
    result = _solve(chain, runs, free, seat)
    norms = _norms(_corner_errors(result, runs))
    cov = np.linalg.pinv(result.jac.T @ result.jac) * float(np.median(norms)) ** 2
    sd = np.sqrt(np.clip(np.diag(cov)[6 * n:], 0.0, None))
    dq, pose = _shared(result.x, n, free, seat, chain.kin.n, chain.target.ids)
    names = [chain.kin.joint_names[j].split("/")[-1] for j in free]
    placement_sd = sd[len(free):]
    if mode == "tags":
        placement_sd = {t: placement_sd[6 * i:6 * i + 6].tolist() for i, t in enumerate(chain.target.ids)}
    elif mode == "seat":
        placement_sd = placement_sd.tolist()
    return {"dq": dq, "seat": pose, "sigma": {**dict(zip(names, sd[:len(free)].tolist(), strict=True)),
                                              **({"seat": placement_sd} if mode else {})},
            "cameras": {r.name: geometry.pose(result.x[6 * i:6 * i + 6]) for i, r in enumerate(runs)},
            "median_px": float(np.median(norms)), "p95_px": float(np.percentile(norms, 95)),
            "corners": int(len(norms)), "x": result.x}


def hold_out(chain: Chain, runs: list[Run], free=None, seat: bool = True, full=None) -> dict:
    """Score each held-out run with shared terms fitted to the other runs and its camera fitted to its own corners.
    For a single run, predict each held-out hold with both camera and shared terms fitted to the remaining holds,
    starting from the full fit. Return the median of the per-run or per-hold median corner errors."""
    free = chain.free if free is None else free
    n = len(runs)
    if n > 1:
        each = {}
        for i, run in enumerate(runs):
            others = [r for j, r in enumerate(runs) if j != i]
            dq, pose = _shared(_solve(chain, others, free, seat).x, n - 1, free, seat, chain.kin.n,
                               chain.target.ids)
            each[run.name] = float(np.median(_norms(_camera_alone(chain, run, dq, pose).fun)))
        return {"by": "run", "median_px": float(np.median(list(each.values()))), "each": each}
    run, x0 = runs[0], (full or fit(chain, runs, free, seat))["x"]
    held = []
    for hold in sorted({s["hold"] for s in run.sightings}):
        rest = Run(run.name, run.k, run.dist, [s for s in run.sightings if s["hold"] != hold], run.camera_from_base)
        left = Run(run.name, run.k, run.dist, [s for s in run.sightings if s["hold"] == hold], run.camera_from_base)
        x = _solve(chain, [rest], free, seat, x0).x
        dq, pose = _shared(x, 1, free, seat, chain.kin.n, chain.target.ids)
        held.append(float(np.median(_norms(chain.errors(left, x[:6], dq, pose)))))   # arm-model: not joints, camera6
    return {"by": "hold", "median_px": float(np.median(held)), "p90_px": float(np.percentile(held, 90)),
            "holds": len(held)}


def compare(chain: Chain, runs: list[Run], models=None) -> tuple[dict, dict]:
    """Each model fitted and held out; the best is the least held-out median. Returns (the report, JSON-ready;
    each model's fit)."""
    report, fits = {}, {}
    for name, (free, seat) in (models or chain.models()).items():
        fits[name] = fit(chain, runs, free, seat)
        report[name] = {"fit": summary(chain, fits[name], free, seat),
                        "held_out": hold_out(chain, runs, free, seat, fits[name])}
    best = min(report, key=lambda name: report[name]["held_out"]["median_px"])
    return {"runs": [r.name for r in runs], "best": best, "models": report}, fits


def summary(chain: Chain, fitted: dict, free, seat) -> dict:
    """A fit for the report: corner error, dq (mrad) and the seat (mm, deg) with their sigma, or each tag's."""
    names = [chain.kin.joint_names[j].split("/")[-1] for j in free]
    out = {"median_px": fitted["median_px"], "p95_px": fitted["p95_px"], "corners": fitted["corners"],
           "camera_from_base": {name: pose.tolist() for name, pose in fitted["cameras"].items()}}
    if free:
        out["dq_mrad"] = {name: round(float(fitted["dq"][j]) * 1e3, 2) for name, j in zip(names, free, strict=True)}
        out["dq_sigma_mrad"] = {name: round(fitted["sigma"][name] * 1e3, 2) for name in names}
    if _mode(seat) == "seat":
        out["seat"] = _placement_row(chain, fitted["seat"], fitted["sigma"]["seat"])
    elif _mode(seat) == "tags":
        out["tags"] = {str(t): _placement_row(chain, fitted["seat"][t], fitted["sigma"]["seat"][t])
                       for t in chain.target.ids}
    return out


def _placement_row(chain: Chain, pose: np.ndarray, sd) -> dict:
    """A placement correction for the report: on the parent frame, in mm and deg, with its sigma."""
    x6 = geometry.vector(pose)
    return {"parent_frame": chain.target.parent_frame, "parent_from_measured": pose.tolist(),
            "mm": np.round(x6[3:] * 1e3, 2).tolist(), "deg": np.round(np.degrees(x6[:3]), 3).tolist(),
            "sigma_mm": np.round(np.asarray(sd[3:]) * 1e3, 2).tolist(),
            "sigma_deg": np.round(np.degrees(sd[:3]), 3).tolist()}


def layout_record(chain: Chain, runs: list[Run], fitted: dict) -> dict:
    """The placed layout (seat or per tag) as the wrist solve scripts/vision/export_wrist_tags.py adopts: each tag on
    the parent frame, the sightings behind it and their corner error, in px and as millimetres at the corner's
    depth."""
    px, mm, poses = [], [], {}
    for run in runs:
        camera6 = geometry.vector(fitted["cameras"][run.name])
        rotation = geometry.pose(camera6)[:3, :3]
        errors = _norms(chain.errors(run, camera6, fitted["dq"], fitted["seat"])).reshape(-1, 4)
        for s, err in zip(run.sightings, errors, strict=True):
            points = chain.corners(s, fitted["dq"], fitted["seat"])
            depth = (rotation @ points.T).T[:, 2] + camera6[5]
            px += err.tolist()
            mm += (err * depth / float(np.mean(np.diag(run.k)[:2])) * 1e3).tolist()
            poses.setdefault(s["tag"], set()).add((run.name, s["hold"]))
    return {"link": chain.target.parent_frame, "mode": "corner_reprojection",
            "link_from_tag": {str(t): (_place(fitted["seat"], t) @ m).tolist() for t, m in chain.parent_from_tag.items()},
            "observations": sum(len(r.sightings) for r in runs),
            "pose_observations_by_tag": {str(t): len(v) for t, v in sorted(poses.items())},
            "corner_px_median": float(np.median(px)), "residual_mm_median": float(np.median(mm)),
            "residual_mm_max": float(np.max(mm)), "runs": [r.name for r in runs]}


NOISE_PX = 0.8   # the corner error a plan is judged at: the rigid fits' median left about this


def information(c: Chain, k, dist, camera_from_base, q, tags, step: float = 1e-5, seat="seat") -> np.ndarray:
    """A hold's rows of the Jacobian at the measured chain: d(corner px)/d(camera 6, c.free, the placement: the seat's
    6 or each tag's 6) for the tags it would show from camera_from_base (forward differences)."""
    sightings = [{"q": np.asarray(q, float), "tag": t, "pixels": np.zeros((4, 2))} for t in tags]
    x0 = np.r_[geometry.vector(camera_from_base), np.zeros(len(c.free) + _placement_size(_mode(seat), c.target.ids))]

    run = Run("info", k, dist, sightings, camera_from_base)
    project = c._projector(run, None if c.free else np.zeros(c.kin.n))

    def pixels(x):
        dq, placement = _shared(x, 1, c.free, seat, c.kin.n, c.target.ids)
        return project(x[:6], dq, placement)  # arm-model: not joints, camera6

    base = pixels(x0)
    columns = []
    for i in range(len(x0)):
        x = x0.copy()
        x[i] += step
        columns.append((pixels(x) - base) / step)
    return np.array(columns).T


def predicted_sigma(jacobians, free: int = 0, noise_px: float = NOISE_PX) -> dict:
    """The 1-sigma the holds would give the placement (mm, deg: the seat's, or the worst tag's on each axis) and the
    model's declared joint offsets (the `free` columns after the camera's, mrad) at `noise_px` per corner."""
    info = sum(j.T @ j for j in jacobians)
    sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(info)), 0.0, None)) * noise_px
    sd[np.diag(info) <= 1e-12] = np.inf   # what no hold measures (a tag none shows), which pinv would call exact
    placement = sd[6 + free:].reshape(-1, 6).max(axis=0)
    return {"seat_mm": np.round(placement[3:] * 1e3, 2).tolist(),
            "seat_deg": np.round(np.degrees(placement[:3]), 3).tolist(),
            "dq_mrad": np.round(sd[6:6 + free] * 1e3, 2).tolist()}


def describe(report: dict) -> list[str]:
    """The comparison as summary lines: each model's held-out error, the seat and the joint offsets."""
    models = report["models"]
    by = next(iter(models.values()))["held_out"]["by"]
    lines = [f"# chain over {len(report['runs'])} run(s), held out by {by}: " + ", ".join(
        f"{name} {row['held_out']['median_px']:.2f} px" + (" (best)" if name == report["best"] else "")
        for name, row in models.items())]
    seat = models.get("seat", {}).get("fit", {}).get("seat")
    if seat:
        lines.append(f"# the tags' seat on {seat['parent_frame']} (seat alone): "
                     f"{', '.join(f'{v:+.1f}' for v in seat['mm'])} mm +- {', '.join(f'{v:.1f}' for v in seat['sigma_mm'])}"
                     f"; {', '.join(f'{v:+.2f}' for v in seat['deg'])} deg")
    for tag, row in (models.get("tags", {}).get("fit", {}).get("tags") or {}).items():
        lines.append(f"# tag {tag} on its own: {', '.join(f'{v:+.1f}' for v in row['mm'])} mm +- "
                     f"{', '.join(f'{v:.1f}' for v in row['sigma_mm'])}; {', '.join(f'{v:+.2f}' for v in row['deg'])} deg")
    joints = models.get("seat+joints", {}).get("fit", {})
    if joints.get("dq_mrad"):
        lines.append("# joint offsets (with the seat): " + ", ".join(
            f"{name} {value:+.1f} +- {joints['dq_sigma_mrad'][name]:.1f}" for name, value in joints["dq_mrad"].items())
                     + " mrad")
    return lines


LAYOUT_MODELS = ("seat", "tags")   # what a stack that carries no joint model can adopt


def report_for(c: Chain, runs: list[Run], out_dir: Path) -> dict:
    """compare, with the better held out of the seat's layout and the per-tag one written as
    out_dir/wrist-layout.json: the candidate for a stack that carries no joint model."""
    report, fits = compare(c, runs)
    placed = [name for name in LAYOUT_MODELS if name in fits]
    if placed:
        best = min(placed, key=lambda name: report["models"][name]["held_out"]["median_px"])
        record = {**layout_record(c, runs, fits[best]), "model": best}
        (Path(out_dir) / "wrist-layout.json").write_text(json.dumps(record, indent=2) + "\n")
        report["layout"] = "wrist-layout.json"
        report["layout_model"] = best
    return report


def main(argv=None) -> int:
    """`ros2 run tatbot_calib chain RUN...`: the chain over earlier registrations of one arm, pooled; moves nothing
    and adopts nothing. Writes chain.json and wrist-layout.json into ~/tatbot-logs/ros-chain/<run-id>/."""
    import argparse
    import sys

    from tatbot_calib import register

    parser = argparse.ArgumentParser(prog="chain", description=main.__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="ros-register run ids or directories, all of one arm")
    parser.set_defaults(arm="xarm")
    ns = parser.parse_args(argv)
    from tatbot_description import repo_root, robot_description
    repo = repo_root()
    register._lib(repo)
    import tatbot_runlog
    from fiducials import load_inventory
    from tatbot_motion import Kinematics

    paths = [register.run_path(value) for value in ns.runs]
    other = [p.name for p in paths if json.loads((p / "report.json").read_text()).get("arm") != ns.arm]
    if other:
        print(json.dumps({"ok": False, "message": f"runs {other} did not register the {ns.arm} arm"}))
        return 2
    kin = Kinematics(robot_description(None, arms=(ns.arm,)), ns.arm)
    c = Chain(kin, ns.arm, load_inventory(repo / "config" / "fiducials.json").target(register.wrist_target(repo, ns.arm)))
    runs = [run_from_dir(p) for p in paths]
    run = tatbot_runlog.init("ros-chain", meta={"arm": ns.arm, "runs": [r.name for r in runs]}, attach_logging=False,
                             argv=["tatbot_calib", "chain", *(argv or sys.argv[1:])])
    try:
        report = report_for(c, runs, Path(run.dir))
        (Path(run.dir) / "chain.json").write_text(json.dumps(report, indent=2) + "\n")
    except BaseException:
        run.finalize(1, status="fail")
        raise
    for line in describe(report):
        print(line, flush=True)
    run.finalize(0, status="ok")
    print(json.dumps({"ok": True, "run_dir": str(run.dir), "best": report["best"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
