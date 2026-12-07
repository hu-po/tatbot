"""The search (docs/lab.md "Searching"): where in mark space a study's read trials landed, a model of where untried
settings would land, and batches of trials aimed at what is not yet known.

- The archive (MAP-Elites): for one technique, cartridge and ink, two descriptor axes read from a trial's metrics,
  darkness and the technique's own (AXES), each cut into bins. A bin's elite is its cleanest trial, the least
  speckle about its strokes, and of two as clean the faster.
- The surrogate: per axis, a linear trend over the settings the study bounds, each scaled to [0, 1] by its bounds,
  and a Gaussian process over what the trend leaves, with the length scale and noise its read trials make likeliest.
  The trend carries a response past the trials (deeper is darker); the process alone falls back to the mean there.
  Under MIN_FIT read trials there is none.
- A batch mixes three kinds of trial. Novelty: settings the surrogate puts in a bin no trial holds, or, before
  there is a surrogate, settings far from every trial. Quality: a near neighbour of a weak elite. Surprise: an A/A
  repeat of a read trial (not already in a live A/A repeat) that the surrogate, fitted without it, predicted more
  than SURPRISE_Z sds off, once MIN_SURPRISE trials are read.

Each distinct depth trim and speed is a run of its own, one page set-up, so a batch holds at most `max_runs` of
them. Quality and novelty picks snap to TRIM_STEP_MM and SPEED_STEP_MM_S, and once `max_runs` runs are chosen they
take the nearest run already in the batch; surprises keep the repeated trial's exact trim and speed and wait when
they would need a new run past `max_runs`. Where the runs are all the study lets vary and every one is picked, the
rest of the batch repeats its own picks, for their noise floor.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil, floor

import numpy as np
from tatbot_contracts import lab

from tatbot_lab import space

MIN_FIT = 4                          # read trials a surrogate needs
MIN_SURPRISE = 8                     # read trials before a misprediction is taken for a bad read, not a sparse model
RIDGE = 0.1                          # the trend's slopes are shrunk by this, so a few trials cannot tilt it far
CANDIDATES = 2048                    # random settings a novelty pick is chosen from
LENGTH_SCALES = (0.15, 0.3, 0.5, 0.8, 1.2)   # in units of a setting's bounds
NOISES = (0.01, 0.05, 0.15, 0.4)     # of the axis's variance
SURPRISE_Z = 3.0                     # a trial is surprising past this many predicted sds
STEP = 0.08                          # a quality pick's step from its elite, in units of the bounds
TRIM_STEP_MM, SPEED_STEP_MM_S, VOLTS_STEP_V = 0.25, 0.5, 0.5
RUN_SETTINGS = {"trim_mm": TRIM_STEP_MM, "speed_mm_s": SPEED_STEP_MM_S, space.VOLTS: VOLTS_STEP_V}


@dataclass(frozen=True)
class Axis:
    """One descriptor: its name, its bin edges and how it is read from a trial's metrics."""
    name: str
    edges: tuple[float, ...]
    read: Callable[[dict], float | None]

    def value(self, metrics: dict) -> float | None:
        v = self.read(metrics or {})
        return None if v is None or not np.isfinite(v) else float(v)

    def bin(self, value: float | None) -> int | None:
        return None if value is None else int(np.searchsorted(self.edges, value, side="right"))

    def label(self, k: int) -> str:
        if k == 0:
            return f"<{self.edges[0]:g}"
        if k == len(self.edges):
            return f">{self.edges[-1]:g}"
        return f"{self.edges[k - 1]:g}-{self.edges[k]:g}"


def _width(m: dict) -> float | None:
    widths = [w for w in m.get("ink_width_mm") or [] if w is not None]
    return float(np.median(widths)) if widths else None


def _carry(m: dict) -> float | None:
    cycles = m.get("carry") or []
    return cycles[0].get("visible_mm") if cycles else None


def _speckle(m: dict) -> float | None:
    return (m.get("speckle") or {}).get("share")


DARKNESS = Axis("darkness", (3.0, 8.0, 15.0, 25.0, 40.0), lambda m: m.get("dL_mean"))   # under 3: no mark
AXES: dict[str, tuple[Axis, Axis]] = {
    "line": (DARKNESS, Axis("width_mm", (0.3, 0.45, 0.6, 0.8, 1.1), _width)),
    "carry": (DARKNESS, Axis("carry_mm", (40.0, 80.0, 160.0, 320.0), _carry)),
    "solid": (DARKNESS, Axis("speckle", (0.02, 0.05, 0.1, 0.2), _speckle)),
    "whip": (DARKNESS, Axis("fade", (1.5, 3.0, 6.0, 12.0), lambda m: (m.get("along") or {}).get("first_over_last"))),
    "corners": (DARKNESS, Axis("ends", (1.2, 1.6, 2.4), lambda m: m.get("ends_over_middles"))),
    "wave": (DARKNESS, Axis("gaps", (0.02, 0.05, 0.1, 0.25), lambda m: (m.get("gaps") or {}).get("share"))),
}


def members(trials: dict, technique: str, cartridge: str, ink: str) -> list[dict]:
    """The study's trials of one archive: this technique, cartridge and (first) ink, in the order written."""
    return [t for t in trials.values() if t["technique"] == technique and t["cartridge"]["type"] == cartridge
            and t["inks"][:1] == [ink]]


def descriptors(trial: dict) -> tuple[float | None, float | None]:
    return tuple(axis.value(trial.get("metrics")) for axis in AXES[trial["technique"]])


def quality(trial: dict) -> tuple[float, float]:
    """Higher is better: the least speckle about the strokes (no blowout, clean edges), then the fastest. A ring that
    read nothing (its share None) counts as all speckle: it shows no clean edge."""
    share = _speckle(trial.get("metrics") or {})
    return -(1.0 if share is None else share), float(trial["settings"]["speed_mm_s"])


def _is_live(trial: dict) -> bool:
    return trial.get("status") not in ("failed", "dropped")


def _is_read(trial: dict) -> bool:
    return bool(trial.get("metrics")) and trial.get("status", "read") == "read"


def archive(group: list[dict]) -> dict[tuple[int, int], dict]:
    """(darkness bin, second bin) -> the elite trial among the group's read trials."""
    out: dict[tuple[int, int], dict] = {}
    for trial in group:
        if not _is_read(trial):
            continue
        bins = tuple(axis.bin(v) for axis, v in zip(AXES[trial["technique"]], descriptors(trial), strict=True))
        if None in bins:
            continue
        if bins not in out or quality(trial) > quality(out[bins]):
            out[bins] = trial
    return out


class Surrogate:
    """A linear trend over unit settings and a Gaussian process (squared-exponential kernel) over its residuals: the
    trend a ridge fit, the process's length scale and noise the grid's likeliest for the residuals."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, float)
        self.mean, self.spread = float(np.mean(y)), float(np.std(y)) or 1.0
        z = (np.asarray(y, float) - self.mean) / self.spread
        design = np.column_stack([np.ones(len(self.x)), self.x])
        shrink = RIDGE * np.diag([0.0] + [1.0] * self.x.shape[1])
        self.trend = np.linalg.solve(design.T @ design + shrink, design.T @ z)
        self.z = z - design @ self.trend
        self.length, self.noise = max(((ls, nz) for ls in LENGTH_SCALES for nz in NOISES),
                                      key=lambda p: self._evidence(*p))
        self.inverse = np.linalg.inv(self._gram(self.length, self.noise))
        self.alpha = self.inverse @ self.z

    def _line(self, q: np.ndarray) -> np.ndarray:
        return self.trend[0] + np.atleast_2d(q) @ self.trend[1:]

    def _kernel(self, a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-0.5 * d2 / length ** 2)

    def _gram(self, length: float, noise: float) -> np.ndarray:
        return self._kernel(self.x, self.x, length) + (noise + 1e-9) * np.eye(len(self.x))

    def _evidence(self, length: float, noise: float) -> float:
        chol = np.linalg.cholesky(self._gram(length, noise))
        w = np.linalg.solve(chol, self.z)
        return float(-0.5 * w @ w - np.log(np.diag(chol)).sum())

    def predict(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and sd at unit settings `q` (rows), in the axis's own units."""
        k = self._kernel(np.atleast_2d(q), self.x, self.length)
        mean = self._line(q) + k @ self.alpha
        var = np.clip(1.0 + self.noise - np.einsum("ij,jk,ik->i", k, self.inverse, k), 1e-12, None)
        return self.mean + self.spread * mean, self.spread * np.sqrt(var)

    def observed(self) -> np.ndarray:
        return self.mean + self.spread * (self._line(self.x) + self.z)

    def held_out(self) -> tuple[np.ndarray, np.ndarray]:
        """Each data point's prediction (mean, sd, in the axis's units) from a surrogate fitted afresh to all the
        others, its trend, length scale and noise included: a bad read fitted with the rest inflates their spread
        and hides itself (a +40 dL* cell read 2.5 sds off that way, 2026-11-09's tests)."""
        y = self.observed()
        out = [Surrogate(np.delete(self.x, i, axis=0), np.delete(y, i)).predict(self.x[i:i + 1])
               for i in range(len(self.x))]
        return np.array([m[0] for m, _ in out]), np.array([sd[0] for _, sd in out])


def _search_bounds(name: str, lo: float, hi: float) -> tuple[float, float]:
    if lab.SETTINGS[name] is int:
        low, high = max(1, ceil(lo)), floor(hi)
        if low > high:
            raise ValueError(f"{name} bounds [{lo:g}, {hi:g}] contain no positive whole number")
        return low, high
    return float(lo), float(hi)


@dataclass
class Space:
    """The settings a study lets one technique's search move, each scaled to [0, 1] by its effective bounds (narrowed
    to positive integers for int settings), those it holds fixed (effective low equals high), and any cartridge
    datasheet dip defaults needed to resolve omitted dip settings."""
    names: list[str]
    low: np.ndarray
    high: np.ndarray
    held: dict[str, float]
    defaults: dict[str, float] = field(default_factory=dict)

    @classmethod
    def of(cls, study: dict, technique: str, *, cartridge: str | None = None, ink: str | None = None) -> Space:
        uses = {*space.TECHNIQUES[technique], *space.REQUIRED, space.VOLTS, *space.DIP}
        bounds = {n: _search_bounds(n, lo, hi) for n, (lo, hi) in study["bounds"].items() if n in uses}
        if missing := [n for n in space.REQUIRED if n not in bounds]:
            raise ValueError(f"the search moves within the study's bounds, and it bounds no {', '.join(missing)}")
        variable_dip = any(n in space.DIP and hi > lo for n, (lo, hi) in bounds.items())
        inherited_drain = "dip_drain_above_rim_mm" in bounds and "dip_drain_s" not in bounds
        defaults = space.dip_defaults(cartridge, ink) if cartridge and ink and (variable_dip or inherited_drain) else {}
        max_drain = bounds["dip_drain_s"][1] if "dip_drain_s" in bounds else defaults.get("dip_drain_s")
        if max_drain == 0:
            bounds.pop("dip_drain_above_rim_mm", None)
        names = sorted(n for n, (lo, hi) in bounds.items() if hi > lo)
        return cls(names, np.array([bounds[n][0] for n in names]), np.array([bounds[n][1] for n in names]),
                   {n: lo for n, (lo, hi) in bounds.items() if hi <= lo}, defaults)

    def unit(self, settings: dict, technique: str) -> np.ndarray:
        full = {**self.defaults, **space.resolve(technique, settings)}
        if missing := [n for n in self.names if n not in full]:
            raise ValueError(f"trial settings omit {', '.join(missing)} and no cartridge defaults were loaded")
        return np.clip((np.array([float(full[n]) for n in self.names]) - self.low) / (self.high - self.low), 0, 1)

    def settings(self, x: np.ndarray) -> dict:
        out = dict(self.held)
        for name, lo, hi, v in zip(self.names, self.low, self.high, x, strict=True):
            value = float(lo) + float(v) * float(hi - lo)
            out[name] = int(round(value)) if lab.SETTINGS[name] is int else min(float(hi), max(float(lo), round(value, 3)))
        if out.get("dip_drain_s") == 0:
            out.pop("dip_drain_above_rim_mm", None)
        return out

    def snap(self, x: np.ndarray) -> np.ndarray:
        """Place run settings on their steps and stroke counts on whole numbers before scoring the candidate."""
        x = np.array(x, float)
        for i, name in enumerate(self.names):
            step = 1 if lab.SETTINGS[name] is int else RUN_SETTINGS.get(name)
            if step is not None:
                value = np.clip(round((self.low[i] + x[i] * (self.high[i] - self.low[i])) / step) * step,
                                self.low[i], self.high[i])
                x[i] = (value - self.low[i]) / (self.high[i] - self.low[i])
        return x

    def run_names(self) -> list[str]:
        """The run settings this study's trials state: depth and speed, and the voltage where it bounds it."""
        return [n for n in RUN_SETTINGS if n in self.names or n in self.held]

    def run_indices(self) -> list[int]:
        return [self.names.index(n) for n in RUN_SETTINGS if n in self.names]

    def run_coords(self, x: np.ndarray) -> tuple[float, ...]:
        return tuple(float(x[i]) for i in self.run_indices())


@dataclass
class Batch:
    """A batch being chosen: its picks so far, the runs they need and the empty bins they aim at."""
    space: Space
    max_runs: int
    runs: dict[tuple[float, ...], tuple[float, ...]]  # exact trim and speed -> unit coordinates
    points: list[np.ndarray]
    proposals: list[dict]
    aimed: set[tuple[int, int]]

    def nearest_run(self, x: np.ndarray) -> tuple[float, ...]:
        point = self.space.run_coords(x)
        return min(self.runs, key=lambda run: sum((a - b) ** 2 for a, b in zip(self.runs[run], point, strict=True)))

    def place(self, x: np.ndarray) -> np.ndarray:
        x = self.space.snap(x)
        if len(self.runs) >= self.max_runs:
            x[self.space.run_indices()] = self.runs[self.nearest_run(x)]
        return x

    def settings(self, x: np.ndarray) -> dict:
        settings = self.space.settings(x)
        if len(self.runs) >= self.max_runs:
            # A surprise repeats the saved trial verbatim. Its run may have more precision than the search grid.
            settings.update(zip(self.space.run_names(), self.nearest_run(x), strict=True))
        return settings

    def add(self, x: np.ndarray, proposal: dict) -> None:
        run = tuple(proposal["settings"][name] for name in self.space.run_names())
        self.runs.setdefault(run, self.space.run_coords(x))
        self.points.append(np.asarray(x, float))
        self.proposals.append(proposal)


def _surrogates(sp: Space, group: list[dict], technique: str) -> list[tuple[Surrogate, list[dict]] | None]:
    out = []
    for axis in AXES[technique]:
        pairs = [(t, v) for t in group if (v := axis.value(t.get("metrics"))) is not None]
        if len(pairs) < MIN_FIT:
            out.append(None)
            continue
        read = [t for t, _ in pairs]
        x = np.stack([sp.unit(t["settings"], technique) for t in read])
        out.append((Surrogate(x, np.array([v for _, v in pairs])), read))
    return out


def _proposal(technique: str, cartridge: str, ink: str, settings: dict, why: str, repeat_of: str | None = None):
    return {"technique": technique, "cartridge": cartridge, "inks": [ink], "settings": settings, "hypothesis": why,
            **({"repeat_of": repeat_of} if repeat_of else {})}


def _surprises(models, technique: str, skip: set[str] | frozenset[str] = frozenset()) -> list[tuple[float, dict, str]]:
    """(|z|, trial, why) for each read trial its held-out prediction missed by more than SURPRISE_Z sds."""
    out: dict[str, tuple[float, dict, str]] = {}
    for axis, model in zip(AXES[technique], models, strict=True):
        if model is None or len(model[1]) < MIN_SURPRISE:
            continue
        surrogate, read = model
        mean, sd = surrogate.held_out()
        for trial, m, s, y in zip(read, mean, sd, surrogate.observed(), strict=True):
            if trial["id"] in skip:
                continue
            z = abs(y - m) / s
            if z > SURPRISE_Z and z > out.get(trial["id"], (0.0,))[0]:
                out[trial["id"]] = (z, trial, f"surprise: {axis.name} read {y:.3g}, the other trials predict "
                                              f"{m:.3g} +- {s:.2g}; an A/A repeat says which to trust")
    return sorted(out.values(), key=lambda item: -item[0])


def _weak_elites(elites: dict) -> list[tuple[tuple[int, int], dict]]:
    """Elites whose speckle is above the archive's median elite's, the worst first."""
    if len(elites) < 2:
        return []
    scores = {bins: quality(t)[0] for bins, t in elites.items()}
    median = float(np.median(list(scores.values())))
    return [(b, elites[b]) for b in sorted(scores, key=scores.get) if scores[b] < median]


def _quality_pick(batch: Batch, bins: tuple[int, int], elite: dict, technique: str,
                  rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """A near neighbour of a weak elite, placed on the batch's runs, and why it was chosen."""
    sp = batch.space
    step = rng.normal(0.0, STEP, len(sp.names))
    x = batch.place(np.clip(sp.unit(elite["settings"], technique) + step, 0, 1))
    cells = " x ".join(axis.label(b) for axis, b in zip(AXES[technique], bins, strict=True))
    share = _speckle(elite["metrics"])
    speckle = "unmeasured" if share is None else f"{share:.3g}"
    why = f"quality: {elite['id']} holds {cells} with speckle {speckle}; a neighbour may hold it cleaner"
    return x, why


def _novelty(batch: Batch, models, elites: dict, technique: str,
             rng: np.random.Generator) -> tuple[np.ndarray, str, tuple[int, int] | None]:
    """The candidate that most adds to what is known, why, and the bin it aims at: an empty bin the surrogate
    predicts, its uncertainty, and its distance from every trial and pick."""
    sp, axes = batch.space, AXES[technique]
    cands = np.stack([batch.place(x) for x in rng.random((CANDIDATES, len(sp.names)))])
    known = np.stack(batch.points) if batch.points else np.empty((0, len(sp.names)))
    spacing = (np.min(np.linalg.norm(cands[:, None, :] - known[None, :, :], axis=-1), axis=1) if len(known)
               else np.full(len(cands), np.sqrt(len(sp.names))))
    if all(m is not None for m in models):
        predicted = [m[0].predict(cands) for m in models]
        bins = [np.searchsorted(axis.edges, mean, side="right") for axis, (mean, _) in zip(axes, predicted, strict=True)]
        taken = set(elites) | batch.aimed
        empty = np.array([(int(a), int(b)) not in taken for a, b in zip(*bins, strict=True)])
        doubt = np.mean([sd / m[0].spread for (_, sd), m in zip(predicted, models, strict=True)], axis=0)
        k = int(np.argmax(2.0 * empty + doubt + spacing))
        where = ", ".join(f"{axis.name} ~{mean[k]:.3g} ({axis.label(int(b[k]))})"
                          for axis, (mean, _), b in zip(axes, predicted, bins, strict=True))
        why = f"novelty: the model puts it at {where}, " + ("a bin no trial holds" if empty[k] else "where it is least sure")
        return cands[k], why, (int(bins[0][k]), int(bins[1][k]))
    k = int(np.argmax(spacing))
    return cands[k], f"novelty: as far as it gets from every trial so far (too few read for a model, {MIN_FIT} needed)", None


def _add_surprises(out: Batch, models, technique: str, cartridge: str, ink: str, repeated: set[str],
                   quota: int, limit: int) -> None:
    added = 0
    for _, trial, why in _surprises(models, technique, repeated):
        if added >= quota or len(out.proposals) >= limit:
            break
        x = out.space.unit(trial["settings"], technique)
        run = tuple(trial["settings"][name] for name in out.space.run_names())
        if len(out.runs) >= out.max_runs and run not in out.runs:
            continue
        out.add(x, _proposal(technique, cartridge, ink, dict(trial["settings"]), why, repeat_of=trial["id"]))
        added += 1


def batch(study: dict, trials: dict, technique: str, cartridge: str, ink: str, n: int, *, seed: int = 0,
          max_runs: int = 3) -> list[dict]:
    """`n` proposals for one archive (propose.add writes them): surprises first, then weak elites' neighbours, the
    rest novelty, in at most `max_runs` runs of depth and speed."""
    if technique not in AXES:
        raise ValueError(f"technique {technique!r} has no descriptors; it is one of {', '.join(AXES)}")
    if n < 1:
        raise ValueError(f"batch size must be at least 1, got {n}")
    if max_runs < 1:
        raise ValueError(f"max_runs must be at least 1, got {max_runs}")
    sp, rng = Space.of(study, technique, cartridge=cartridge, ink=ink), np.random.default_rng(seed)
    live = [t for t in members(trials, technique, cartridge, ink) if _is_live(t)]
    read = [t for t in live if _is_read(t)]
    models = _surrogates(sp, read, technique)
    elites = archive(read)
    out = Batch(sp, max_runs, {}, [sp.unit(t["settings"], technique) for t in live], [], set())
    quota = max(1, n // 5) if n >= 3 else 0
    repeated = {tid for t in live if t.get("repeat_of") for tid in (t["id"], t["repeat_of"])}
    _add_surprises(out, models, technique, cartridge, ink, repeated, quota, n)
    for bins, elite in _weak_elites(elites)[:quota]:
        if len(out.proposals) >= n:
            break
        x, why = _quality_pick(out, bins, elite, technique, rng)
        out.add(x, _proposal(technique, cartridge, ink, out.settings(x), why))
    while len(out.proposals) < n:
        x, why, aim = _novelty(out, models, elites, technique, rng)
        if (k := _same_pick(out, x)) is not None:   # nothing new left inside the runs: repeat a pick instead
            why = f"repeat of this batch's pick {k + 1}: its runs hold nothing else new, so it measures the floor"
        out.add(x, _proposal(technique, cartridge, ink, out.settings(x), why))
        if aim is not None:
            out.aimed.add(aim)
    return out.proposals


def _same_pick(batch: Batch, x: np.ndarray) -> int | None:
    """The batch's earlier pick at these very settings, if any."""
    return next((k for k, p in enumerate(batch.proposals) if p["settings"] == batch.settings(x)), None)


def grid(group: list[dict]) -> dict:
    """The archive as a table: each bin's elite id and descriptors, for `tatbot lab map`."""
    technique = group[0]["technique"]
    read = [t for t in group if _is_read(t)]
    elites = archive(read)
    rows, cols = AXES[technique]
    return {"technique": technique, "cartridge": group[0]["cartridge"]["type"], "ink": group[0]["inks"][0],
            "axes": [rows.name, cols.name], "rows": [rows.label(k) for k in range(len(rows.edges) + 1)],
            "cols": [cols.label(k) for k in range(len(cols.edges) + 1)],
            "read": len(read), "trials": len(group),
            "elites": {f"{a},{b}": {"trial": t["id"], "descriptors": list(descriptors(t)), "quality": list(quality(t))}
                       for (a, b), t in sorted(elites.items())},
            "bins": (len(rows.edges) + 1) * (len(cols.edges) + 1)}


def groups(trials: dict) -> list[list[dict]]:
    """The study's trials by archive: technique, cartridge and first ink, in the order first written."""
    out: dict[tuple, list[dict]] = {}
    for t in trials.values():
        if t["technique"] in AXES:
            out.setdefault((t["technique"], t["cartridge"]["type"], t["inks"][0]), []).append(t)
    return list(out.values())
