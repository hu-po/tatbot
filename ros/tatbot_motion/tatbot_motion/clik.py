"""URDF kinematics and damped-least-squares CLIK for the ROS drawing stack."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

try:
    from tatbot_motion import _native as _native_mod
except ImportError:  # bare checkout / pure-Python environment
    _native_mod = None

_USE_NATIVE = True


class PlanError(RuntimeError):
    """The planner cannot produce the motion: a joint limit on the way, or a tip it cannot follow."""


class LastResortError(PlanError):
    """A motion that can be flown, by `trajectory`, and is only for a caller with no other way. `short_m`: how much
    room it leaves a person short of; `words`: what is said of it once it is flown."""

    words, short_m = "", 0.0

    def __init__(self, why: str, trajectory):
        super().__init__(why, trajectory)
        self.trajectory = trajectory

    def __str__(self) -> str:
        return str(self.args[0])


class SlowPlanError(LastResortError):
    """A motion the wrist follows only far slower than asked, near its singularity."""

    words = "slowly, there is no quicker way"


class ClosePlanError(LastResortError):
    """A motion that takes the arm closer to the person than it should."""

    words = "close to the person, there is no roomier way"

    def __init__(self, why: str, trajectory, short_m: float):
        super().__init__(why, trajectory)
        self.args, self.short_m = (why, trajectory, short_m), short_m


class JointLimitError(PlanError):
    """A joint step crosses its effective guarded range, at row `sample` of the path."""

    def __init__(self, why: str, sample: int | None = None):
        super().__init__(why)
        self.sample = sample


def orientation_error(r_cur: np.ndarray, r_tgt: np.ndarray) -> np.ndarray:
    """0.5 * sum_c cross(R_cur[:, c], R_tgt[:, c]), the C++ term. Written out, the same products and sums as
    np.cross over the columns to the last bit: three calls a tick, np.cross's axis handling was 40% of a plan."""
    (a00, a01, a02), (a10, a11, a12), (a20, a21, a22) = np.asarray(r_cur).tolist()
    (b00, b01, b02), (b10, b11, b12), (b20, b21, b22) = np.asarray(r_tgt).tolist()
    return np.array([0.5 * ((a10 * b20 - a20 * b10) + (a11 * b21 - a21 * b11) + (a12 * b22 - a22 * b12)),
                     0.5 * ((a20 * b00 - a00 * b20) + (a21 * b01 - a01 * b21) + (a22 * b02 - a02 * b22)),
                     0.5 * ((a00 * b10 - a10 * b00) + (a01 * b11 - a11 * b01) + (a02 * b12 - a12 * b02))])


def _omega_ff_all(rot: np.ndarray, period_s: float) -> np.ndarray:
    """Vectorized 6-DOF feedforward angular velocity: orientation_error(rot[k], rot[k + 1]) / period_s."""
    n = len(rot)
    out = np.zeros((n, 3))
    if n < 2:
        return out
    a, b = rot[:-1], rot[1:]
    scale = 0.5 / period_s
    out[:-1, 0] = scale * np.sum(a[:, 1, :] * b[:, 2, :] - a[:, 2, :] * b[:, 1, :], axis=1)
    out[:-1, 1] = scale * np.sum(a[:, 2, :] * b[:, 0, :] - a[:, 0, :] * b[:, 2, :], axis=1)
    out[:-1, 2] = scale * np.sum(a[:, 0, :] * b[:, 1, :] - a[:, 1, :] * b[:, 0, :], axis=1)
    return out


def _tilt_error_xy(r_cur: np.ndarray, z_tgt: np.ndarray) -> np.ndarray:
    """Tool-axis tilt error projected onto the current tool (x, y) plane: R_cur[:, :2]^T (z_cur x z_tgt)."""
    return np.array([-float(r_cur[:, 1] @ z_tgt), float(r_cur[:, 0] @ z_tgt)])


def _tilt_angle(r_cur: np.ndarray, z_tgt: np.ndarray) -> float:
    """Exact angle (rad) between current tool +z (r_cur[:, 2]) and z_tgt."""
    return math.atan2(math.hypot(float(r_cur[:, 1] @ z_tgt), float(r_cur[:, 0] @ z_tgt)),
                      float(r_cur[:, 2] @ z_tgt))


def _tilt_ff_xy(r_cur: np.ndarray, z_k: np.ndarray, z_next: np.ndarray, period_s: float) -> np.ndarray:
    """Minimal tilt angular velocity (z_k x z_next) / dt projected onto the current tool (x, y) plane."""
    ax, ay, az = float(z_k[0]), float(z_k[1]), float(z_k[2])
    bx, by, bz = float(z_next[0]), float(z_next[1]), float(z_next[2])
    omega = np.array([(ay * bz - az * by) / period_s, (az * bx - ax * bz) / period_s, (ax * by - ay * bx) / period_s])
    return r_cur[:, :2].T @ omega


class Kinematics:
    """pinocchio model of one arm from URDF text (tatbot_description.robot_description(), or the
    /robot_description topic). Frames: <arm>/base_link -> <arm>/tcp; joints: the arm's model's, in controller order
    (scripts/lib/arm_model.py, as tatbot_description.arm_model). Each thread has its own pinocchio data: sharing one with the stroke pre-planner, a lift read its
    placements (2026-10-21)."""

    def __init__(self, urdf_xml: str, arm: str = "xarm"):
        import pinocchio as pin
        from tatbot_description import arm_model, names

        self._pin = pin
        self.arm = arm
        self.urdf_xml = urdf_xml
        self.model = pin.buildModelFromXML(urdf_xml)
        self._local = threading.local()
        self.joint_names = names.joint_names(arm)
        self.arm_model = arm_model.for_arm(arm)
        self.n = self.arm_model.n
        self.revolute = self.arm_model.arm_index
        ids = [self.model.getJointId(name) for name in self.joint_names]
        if any(i >= self.model.njoints for i in ids):
            raise ValueError(f"URDF lacks a joint of {self.joint_names}")
        self._iq = np.array([self.model.idx_qs[i] for i in ids])
        self._iv = np.array([self.model.idx_vs[i] for i in ids])
        self._tcp = self.model.getFrameId(names.tcp_frame(arm))
        self._base = self.model.getFrameId(names.base_frame(arm))
        for frame, fid in ((names.tcp_frame(arm), self._tcp), (names.base_frame(arm), self._base)):
            if fid >= self.model.nframes:
                raise ValueError(f"URDF lacks frame {frame}")
        self.lower = np.array(self.model.lowerPositionLimit[self._iq], float)
        self.upper = np.array(self.model.upperPositionLimit[self._iq], float)
        pin.framesForwardKinematics(self.model, self.data, pin.neutral(self.model))
        world_from_base = self.data.oMf[self._base]
        self._r_bw = np.array(world_from_base.rotation).T
        self._p_bw = -self._r_bw @ np.array(world_from_base.translation)
        self._r_bw_eye = bool(np.array_equal(self._r_bw, np.eye(3)))
        self._native = None
        if _native_mod is not None:
            rev = list(range(self.n)[self.revolute]) if isinstance(self.revolute, slice) else [int(i) for i in self.revolute]
            posture = getattr(self.arm_model, "posture", None)
            has_posture = posture is not None
            p_target = np.asarray(posture.target, float) if has_posture else np.zeros(self.n)
            p_weights = np.asarray(posture.weights, float) if has_posture else np.zeros(self.n)
            p_gain = float(posture.gain_s) if has_posture else 0.0
            p_max = float(posture.max_rad_s) if has_posture else 0.0
            self._native = _native_mod.NativeKinematics(
                urdf_xml, list(self.joint_names), rev,
                names.tcp_frame(arm), names.base_frame(arm),
                has_posture, p_target, p_weights, p_gain, p_max,
            )

    @classmethod
    def from_repo(cls, repo=None, arm: str = "xarm") -> "Kinematics":
        from tatbot_description import robot_description

        return cls(robot_description(repo, arms=(arm,)), arm)

    @property
    def data(self):
        """This thread's pinocchio data (the model is shared and never written)."""
        local = self._local
        if not hasattr(local, "data"):
            local.data, local.q = self.model.createData(), self._pin.neutral(self.model)
        return local.data

    def _full(self, q) -> tuple:
        """(this thread's data, its full configuration set to q)."""
        data, full = self.data, self._local.q
        full[self._iq] = q
        return data, full

    def evaluate(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tcp position (3,), tcp rotation (3, 3), Jacobian (6, n) [linear; angular]), all in the base."""
        pin = self._pin
        data, full = self._full(q)
        jac = pin.computeFrameJacobian(self.model, data, full, self._tcp, pin.LOCAL_WORLD_ALIGNED)
        placement = data.oMf[self._tcp]
        j = jac[:, self._iv]
        if self._r_bw_eye:
            return placement.translation + self._p_bw, placement.rotation.copy(), j
        r = self._r_bw
        jac_b = np.empty_like(j)
        jac_b[:3] = r @ j[:3]
        jac_b[3:] = r @ j[3:]
        return r @ placement.translation + self._p_bw, r @ placement.rotation, jac_b

    def fk(self, q) -> np.ndarray:
        """base_from_tcp (4, 4) at joints q (n,)."""
        return self._frame(q, self._tcp)

    def frame(self, q, name: str) -> np.ndarray:
        """base_from_<name> (4, 4) at joints q (n,), for any URDF frame (e.g. the wrist camera's)."""
        fid = self.model.getFrameId(name)
        if fid >= self.model.nframes:
            raise ValueError(f"URDF lacks frame {name}")
        return self._frame(q, fid)

    def _frame(self, q, fid):
        pin = self._pin
        data, full = self._full(q)
        pin.forwardKinematics(self.model, data, full)
        placement = pin.updateFramePlacement(self.model, data, fid)
        out = np.eye(4)
        out[:3, :3] = self._r_bw @ placement.rotation
        out[:3, 3] = self._r_bw @ placement.translation + self._p_bw
        return out

    def jacobian(self, q) -> np.ndarray:
        """(6, n) [linear; angular] TCP Jacobian, base-aligned (pinocchio LOCAL_WORLD_ALIGNED in the base)."""
        return self.evaluate(q)[2]

    def solve(self, base_from_tcp: np.ndarray, q_seed, iterations: int = 200, tol: float = 1e-9) -> np.ndarray:
        """Joints reaching a TCP pose from q_seed (Newton steps of the revolute chain): a start
        pose for tests and reach checks, not a path."""
        q = np.array(q_seed, float)
        target = np.asarray(base_from_tcp, float)
        for _ in range(iterations):
            position, rotation, jac = self.evaluate(q)
            error = np.concatenate([target[:3, 3] - position, orientation_error(rotation, target[:3, :3])])
            if np.linalg.norm(error) < tol:
                return q
            chain = jac[:, self.revolute]
            q[self.revolute] += chain.T @ np.linalg.solve(chain @ chain.T + 1e-8 * np.eye(6), error)
        raise PlanError(f"no joints reach the pose from the seed (residual {np.linalg.norm(error):.2e})")


def depth_sensitivity(kin: Kinematics, q, axis, damping: float = 1e-4) -> np.ndarray:
    """(M, n) joints per metre of TCP travel along `axis` (M, 3, unit, base) at each row of q (M, n), the tool's
    rotation held. A pen-height change h composes as q + h * dq_dh."""
    q_arr = np.ascontiguousarray(q, dtype=float)
    axis_arr = np.ascontiguousarray(axis, dtype=float)
    if _USE_NATIVE and getattr(kin, "_native", None) is not None:
        return np.asarray(kin._native.depth_sensitivity(q_arr, axis_arr, float(damping)), float)
    out = np.zeros((len(q_arr), kin.n))
    twist, eye6 = np.zeros(6), np.eye(6)
    for k, (qk, ak) in enumerate(zip(q_arr, axis_arr, strict=True)):
        chain = kin.evaluate(qk)[2][:, kin.revolute]
        twist[:3] = ak
        out[k, kin.revolute] = chain.T @ np.linalg.solve(chain @ chain.T + damping * damping * eye6, twist)
    return out


@dataclass
class ClikResult:
    q: np.ndarray            # (N, n) joints after each sample's tick
    qd: np.ndarray           # (N, n) the velocity integrated over that tick
    tip: np.ndarray          # (N, 3) FK tip after the tick
    model_error_m: np.ndarray        # (N,) |reference - FK tip| after the tick
    orientation_error_rad: np.ndarray  # (N,)


class _PostureConflictError(Exception):
    """A nominal trajectory is approaching a joint guard."""

    def __init__(self, five_dof: bool = False):
        self.five_dof = five_dof


class _Solve:
    """CLIK's joint velocities each tick: damped least squares for the task twist, and that with a joint velocity sent
    through the task's null space, which the tip does not feel."""

    def __init__(self, kin: Kinematics, damping: float, lower, upper, margin, dt, *, task_dim: int = 6):
        self.task_dim = task_dim
        self.damping2 = damping ** 2
        self.eye = np.eye(task_dim)
        r = kin.revolute
        self.lower, self.upper = lower[r], upper[r]
        self.dt = dt
        posture = None if len(range(kin.n)[r]) <= task_dim else kin.arm_model.posture   # chain longer than task_dim
        self.target = None if posture is None else np.asarray(posture.target)[r]
        self.pull = None if posture is None else posture.gain_s * np.asarray(posture.weights)[r]
        if posture is not None:
            self.self_motion_max = posture.max_rad_s
            self.band = max(margin, dt * posture.max_rad_s)
            self.inner_lower, self.inner_upper = self.lower + self.band, self.upper - self.band
            max_step = dt * posture.max_rad_s
            self.free_lower, self.free_upper = self.inner_lower + max_step, self.inner_upper - max_step

    def dls(self, jac, twist, jjt=None):
        gram = jac @ jac.T if jjt is None else jjt
        return jac.T @ np.linalg.solve(gram + self.damping2 * self.eye, twist)

    def chain(self, jac, twist, q, guard_posture):
        """The revolute chain alone: the task, and a chain longer than six pulled toward its model's posture. The
        pull goes through the task's exact (undamped) null space: using a damped projection it leaked into the
        tip, which the position gain held 0.5 mm off its reference, and an xArm dip's dwell rose 0.54 mm in its hold
        and failed (2026-11-09). Its fastest joint moves at the posture's max_rad_s at most: the pull grows with the
        distance from the posture and no slower time law reaches it, so from a calibration hold a radian off the
        posture a plan's first tenth of a second ran a joint past its speed cap however slowly the tip was to move,
        and neither a lift nor a landing planned from there (2026-11-13)."""
        jjt = jac @ jac.T
        task = self.dls(jac, twist, jjt)
        if self.target is None:
            return task
        z = self.pull * (self.target - q)
        if guard_posture:
            return self.guarded_chain(jac, task, q, z, jjt)
        motion = self.project(jac, z, jjt)
        fastest = float(np.abs(motion).max())
        if fastest > self.self_motion_max:
            motion *= self.self_motion_max / fastest
        velocity = task + motion
        task_q = q + self.dt * task
        # Even the largest allowed posture step cannot reach the band from here.
        if ((self.free_lower < task_q) & (task_q < self.free_upper)).all():
            return velocity
        next_q = q + self.dt * velocity
        approaching = ((next_q < self.inner_lower) & (velocity < 0)) | ((next_q > self.inner_upper) & (velocity > 0))
        if approaching.any() and np.isfinite(next_q).all():
            raise _PostureConflictError(self.task_dim == 5)
        return velocity

    @staticmethod
    def project(jac, z, jjt=None):
        """Exact null-space projection (I - J^+ J) z. Uses a direct linear solve on J J^T when well-conditioned
        (falling back to SVD lstsq near rank deficiency) to avoid per-tick SVD overhead."""
        gram = jac @ jac.T if jjt is None else jjt
        rhs = jac @ z
        try:
            sol = np.linalg.solve(gram, rhs)
            res = gram @ sol - rhs
            if np.isfinite(sol).all() and float(res @ res) <= 1e-16 * (float(rhs @ rhs) + 1e-24):
                return z - jac.T @ sol
        except np.linalg.LinAlgError:
            pass
        return z - jac.T @ np.linalg.lstsq(gram, rhs, rcond=None)[0]

    def guarded_chain(self, jac, task, q, z, jjt=None):
        """Spend the redundant motion only on joints in the guard band, fading to zero at its inner edge."""
        room = np.minimum(q - self.lower, self.upper - q)
        weight = np.clip(1. - room / self.band, 0., 1.)
        peak = weight.max()
        next_task = q + self.dt * task
        push = (
            (np.maximum(0.0, self.inner_lower - next_task) - np.maximum(0.0, next_task - self.inner_upper)) / self.dt
            if self.task_dim == 5 else np.zeros_like(q)
        )
        if peak == 0 and not np.any(push):
            return task
        motion = self.project(jac, weight * z + push, jjt)
        speed = np.linalg.norm(motion)
        cap = max(peak * self.self_motion_max, float(np.linalg.norm(push)) * 1.5)
        if speed > cap:
            motion *= cap / speed
        velocity = task + motion
        next_q = q + self.dt * velocity
        if np.isfinite(next_q).all():
            task_over = float(np.maximum(0.0, self.lower - next_task).max() + np.maximum(0.0, next_task - self.upper).max())
            vel_over = float(np.maximum(0.0, self.lower - next_q).max() + np.maximum(0.0, next_q - self.upper).max())
            if vel_over > task_over:
                return task
        return velocity


def _task_system(jac_r, rotation, position, p_k, v_k, rot, k: int, n: int, period_s: float, kp: float, ko: float,
                 five_dof: bool, omega_ff_k=None):
    """Build (task Jacobian, task twist) for 6-DOF hard pose or 5-DOF free tool-axis yaw."""
    if not five_dof:
        twist = np.empty(6)
        twist[:3] = v_k + kp * (p_k - position)
        omega_ff = omega_ff_k if omega_ff_k is not None else (
            orientation_error(rot[k], rot[k + 1]) / period_s if k + 1 < n else 0.0
        )
        twist[3:] = omega_ff + ko * orientation_error(rotation, rot[k])
        return jac_r, twist
    jac5 = np.empty((5, jac_r.shape[1]))
    jac5[:3] = jac_r[:3]
    jac5[3:] = rotation[:, :2].T @ jac_r[3:]
    twist5 = np.empty(5)
    twist5[:3] = v_k + kp * (p_k - position)
    omega_ff = _tilt_ff_xy(rotation, rot[k, :, 2], rot[k + 1, :, 2], period_s) if k + 1 < n else 0.0
    twist5[3:] = omega_ff + ko * _tilt_error_xy(rotation, rot[k, :, 2])
    return jac5, twist5


# A 5-DOF solve that takes over mid-motion from 6-DOF ticks eases in over this long. Started at once, its freed-yaw
# posture pull stepped joint7 by up to 0.25 rad/s in one tick 3 mm over the skin (a review probe, 2026-12-07), and
# 2.4-4.4 rad/s^2 joint moves have rung the tip 0.6-0.7 mm (ready.JOINT_ACCEL_RAD_S2).
FREE_YAW_RAMP_S = 0.25


def clik(kin: Kinematics, q0, p, v, rot, period_s: float, clik_cfg: dict, *,
         free_yaw: bool = False, free_yaw_from: int = 0) -> ClikResult:
    """Track the TCP pose while using the xArm's null space to stay near its model's posture.

    With `free_yaw=True`, solves a 5-DOF task (TCP position + tool +z axis, 2-DOF null space on a 7-DOF arm)
    from sample `free_yaw_from` onward (keeping samples `< free_yaw_from` strictly 6-DOF) so non-reading
    transits can unwind tool-axis yaw and elbow swivel without dropping the elbow or hitting j7 limits. A handoff
    at `free_yaw_from > 0` eases from the 6-DOF solve's velocity to the 5-DOF one's over FREE_YAW_RAMP_S."""
    if free_yaw_from < 0:
        raise ValueError(f"free_yaw_from must be non-negative, got {free_yaw_from!r}")
    if _USE_NATIVE and getattr(kin, "_native", None) is not None:
        q0_arr = np.ascontiguousarray(q0, dtype=float)
        p_arr = np.ascontiguousarray(p, dtype=float)
        v_arr = np.ascontiguousarray(v, dtype=float)
        rot_arr = np.ascontiguousarray(rot, dtype=float)
        margin = float(clik_cfg.get("joint_limit_margin_rad", 0.0))
        out = kin._native.clik_track(
            q0_arr, p_arr, v_arr, rot_arr, float(period_s),
            float(clik_cfg["damping"]), float(clik_cfg["position_gain_s"]),
            float(clik_cfg["orientation_gain_s"]), margin,
            bool(free_yaw), int(free_yaw_from),
        )
        if out.status == 1:
            raise PlanError(f"joint {kin.joint_names[out.error_joint]} is non-finite at sample {out.error_sample}")
        if out.status == 2:
            j = out.error_joint
            lower = np.minimum(kin.lower + margin, q0_arr)
            upper = np.maximum(kin.upper - margin, q0_arr)
            raise JointLimitError(
                f"joint {kin.joint_names[j]} reaches its guarded limit at sample {out.error_sample}: "
                f"planned {out.error_val:.4f} rad from start {float(q0_arr[j]):.4f} rad "
                f"(guarded [{lower[j]:.4f}, {upper[j]:.4f}] rad, "
                f"URDF [{kin.lower[j]:.4f}, {kin.upper[j]:.4f}] rad)", int(out.error_sample)
            )
        return ClikResult(
            np.asarray(out.q, float), np.asarray(out.qd, float), np.asarray(out.tip, float),
            np.asarray(out.model_error_m, float), np.asarray(out.orientation_error_rad, float),
        )
    guard6 = guard5 = False
    while True:
        try:
            return _track(kin, q0, p, v, rot, period_s, clik_cfg, guard6=guard6, guard5=guard5,
                          free_yaw=free_yaw, free_yaw_from=int(free_yaw_from))
        except _PostureConflictError as err:
            # Earlier rest motion can use the room needed later on the same path. Reintegrate from the measured seed.
            if err.five_dof:
                guard5 = True
            else:
                guard6 = True


def _require_finite(q, kin, k):
    nonfinite = ~np.isfinite(q)
    if nonfinite.any():
        j = int(np.argmax(nonfinite))
        raise PlanError(f"joint {kin.joint_names[j]} is non-finite at sample {k}")


def _track(kin, q0, p, v, rot, period_s, clik_cfg, *, guard6: bool, guard5: bool,
           free_yaw: bool = False, free_yaw_from: int = 0):
    q0 = np.asarray(q0, float)
    _require_finite(q0, kin, 0)
    margin = float(clik_cfg.get("joint_limit_margin_rad", 0.0))
    # A start already inside the margin may back out, never farther toward the stop than it stands.
    lower, upper = np.minimum(kin.lower + margin, q0), np.maximum(kin.upper - margin, q0)
    damping = float(clik_cfg["damping"])
    solve6 = (None if (free_yaw and free_yaw_from <= 0)
              else _Solve(kin, damping, lower, upper, margin, period_s, task_dim=6))
    solve5 = _Solve(kin, damping, lower, upper, margin, period_s, task_dim=5) if free_yaw else None
    r, joints = kin.revolute, kin.n
    q, n = q0.copy(), len(p)
    kp, ko = float(clik_cfg["position_gain_s"]), float(clik_cfg["orientation_gain_s"])
    out_q, out_qd = np.empty((n, joints)), np.empty((n, joints))
    tip, orient_err = np.empty((n, 3)), np.empty(n)
    omega_ff_6 = _omega_ff_all(rot, period_s) if solve6 is not None else None
    position, rotation, jac = kin.evaluate(q)
    ramp_ticks = math.ceil(FREE_YAW_RAMP_S / period_s) if free_yaw_from > 0 else 0
    for k in range(n):
        use_5dof = free_yaw and k >= free_yaw_from
        jac_r = jac[:, r]
        ff_k = None if omega_ff_6 is None else omega_ff_6[k]
        task_jac, twist = _task_system(jac_r, rotation, position, p[k], v[k], rot, k, n, period_s, kp, ko,
                                       use_5dof, ff_k)
        velocity = (solve5 if use_5dof else solve6).chain(task_jac, twist, q[r], guard5 if use_5dof else guard6)
        eased = k - free_yaw_from + 1
        if use_5dof and eased < ramp_ticks:
            # Ease from the velocity the 6-DOF solve would command here, guarded as it is, to the 5-DOF one's.
            jac6, twist6 = _task_system(jac_r, rotation, position, p[k], v[k], rot, k, n, period_s, kp, ko, False, ff_k)
            held = solve6.chain(jac6, twist6, q[r], guard6)
            velocity = held + (eased / ramp_ticks) * (velocity - held)
        q += period_s * velocity
        bad = ~np.isfinite(q) | (q < lower) | (q > upper)
        if bad.any():
            _require_finite(q, kin, k)
            j = int(np.argmax(bad))
            raise JointLimitError(
                f"joint {kin.joint_names[j]} reaches its guarded limit at sample {k}: "
                f"planned {q[j]:.4f} rad from start {float(q0[j]):.4f} rad "
                f"(guarded [{lower[j]:.4f}, {upper[j]:.4f}] rad, "
                f"URDF [{kin.lower[j]:.4f}, {kin.upper[j]:.4f}] rad)", k
            )
        position, rotation, jac = kin.evaluate(q)
        out_q[k], out_qd[k], tip[k] = q, velocity, position
        if use_5dof:
            orient_err[k] = _tilt_angle(rotation, rot[k, :, 2])
        else:
            oe = orientation_error(rotation, rot[k])
            orient_err[k] = math.sqrt(float(oe[0] * oe[0] + oe[1] * oe[1] + oe[2] * oe[2]))
    model_err = np.linalg.norm(p - tip, axis=1)
    return ClikResult(out_q, out_qd, tip, model_err, orient_err)
