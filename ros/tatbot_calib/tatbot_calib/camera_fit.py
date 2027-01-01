"""One fit of the wrist cameras to one palette tag: each camera's place on the tool mount, and the tag's pose.

A camera fitted alone trades its own place on the mount for the tag's: on 2026-12-26 two cameras alone put the probe's
ball 4.4 mm apart sideways, and one camera's two runs 2.4 mm apart in height. Fitted together, on opposite sides of the
tool, they hold the tag between them (0.6 mm sideways and 1.3 mm in height over the same runs).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from tatbot_calib import geometry

MIN_HOLDS = 4                 # a camera keeps at least this many views, however badly they fit
OUTLIER_PX = 3.0              # a view the fit misses by no more than this (rms over its corners) always stays
OUTLIER_MEDIANS = 2.0         # past that, a view goes when it misses by more than this many times the median view


@dataclass(frozen=True)
class Views:
    """What one camera saw: base <- mount and the tag's four corners in the image, a row for each view."""
    mounts: np.ndarray
    pixels: np.ndarray
    k: np.ndarray
    dist: np.ndarray
    seed: np.ndarray          # mount <- camera, where a fit starts

    def take(self, rows) -> Views:
        return replace(self, mounts=self.mounts[rows], pixels=self.pixels[rows])


@dataclass(frozen=True)
class Fit:
    cameras: list[np.ndarray]   # mount <- camera, for each camera
    tag: np.ndarray             # base <- tag
    errors: list[np.ndarray]    # signed pixel errors, (views, 4, 2) for each camera

    @property
    def rms_px(self) -> float:
        return float(np.sqrt(np.mean(np.concatenate(self.errors) ** 2)))


def corner_errors(views: Views, camera: np.ndarray, tag: np.ndarray, model: np.ndarray) -> np.ndarray:
    """Signed pixel errors of the tag's corners at each view, with the supplied poses and no refitting."""
    camera_from_base = np.linalg.inv(views.mounts @ camera)
    points = np.einsum("nij,jk->nki", camera_from_base, tag @ np.c_[model, np.ones(len(model))].T)[:, :, :3]
    return geometry.project(points, views.k, views.dist).reshape(-1, len(model), 2) - views.pixels


def fit(cameras: list[Views], tag: np.ndarray, model: np.ndarray) -> Fit:
    """Least squares over every view's tag corners in the images (a view's PnP depth, ~1-2 mm at 20-25 cm, no longer
    averages in as a pose), from each camera's seed and `tag`."""
    def poses(x):
        *at, base_from_tag = geometry.pose(x.reshape(-1, 6))
        return at, base_from_tag

    def errors(x):
        at, base_from_tag = poses(x)
        return [corner_errors(views, camera, base_from_tag, model) for views, camera in zip(cameras, at, strict=True)]

    start = np.concatenate([geometry.vector(views.seed) for views in cameras] + [geometry.vector(tag)])
    x = least_squares(lambda x: np.concatenate(errors(x)).ravel(), start, x_scale="jac", loss="soft_l1").x
    return Fit(*poses(x), errors(x))


def view_px(errors: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(errors ** 2, axis=(1, 2)))


def cut_px(px: np.ndarray) -> float:
    """Past how many px a view is an outlier among these. The camera's bracket gives with the arm's turn, so a whole
    run can scatter past OUTLIER_PX. Cut there, a run of 20 views (2026-12-30) kept 4, any one of which moved the tip
    6 mm; all 20 together held it within 1.6 mm."""
    return max(OUTLIER_PX, OUTLIER_MEDIANS * float(np.nanmedian(np.asarray(px, float))))


def kept(px: np.ndarray) -> np.ndarray:
    """The views a fit keeps, by each one's rms px: those past cut_px go, the worst first, down to MIN_HOLDS."""
    px, cut = np.asarray(px, float), cut_px(px)
    worst = [row for row in np.argsort(-px) if px[row] > cut][:max(0, len(px) - MIN_HOLDS)]
    return np.setdiff1d(np.arange(len(px)), worst)


def fit_kept(cameras: list[Views], tag: np.ndarray, model: np.ndarray) -> tuple[Fit, list[Views]]:
    """The fit without the views it misses, and each camera's views it kept."""
    first = fit(cameras, tag, model)
    cameras = [replace(views.take(kept(view_px(errors))), seed=camera)
               for views, errors, camera in zip(cameras, first.errors, first.cameras, strict=True)]
    return fit(cameras, first.tag, model), cameras


def apart(together: Fit, cameras: list[Views], model: np.ndarray) -> float:
    """How much worse one tag fits both cameras than a tag of each camera's own: 1 when they agree."""
    alone = [fit([views], together.tag, model).errors[0] for views in cameras]
    return together.rms_px / max(float(np.sqrt(np.mean(np.concatenate(alone) ** 2))), 1e-3)


def standard_error(together: Fit, cameras: list[Views], model: np.ndarray, point: np.ndarray) -> np.ndarray:
    """A tag-frame point's standard error in the base, axis by axis: the jackknife over every view of every camera.
    The errors come from the arm's pose at each view, so the pixel fit's own covariance reads them two to four times
    too small (2026-12-21 to 26, against station touches)."""
    seeded = [replace(views, seed=camera) for views, camera in zip(cameras, together.cameras, strict=True)]
    moved = []
    for i, views in enumerate(seeded):
        for row in range(len(views.mounts)):
            rest = [*seeded[:i], views.take(np.arange(len(views.mounts)) != row), *seeded[i + 1:]]
            moved.append((fit(rest, together.tag, model).tag @ np.r_[point, 1.0])[:3])
    moved = np.asarray(moved)
    n = len(moved)
    return np.sqrt((n - 1) / n * np.sum((moved - moved.mean(axis=0)) ** 2, axis=0))
