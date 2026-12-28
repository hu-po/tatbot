"""The ramp pass that jumps cruise runs returns bit for bit what the plain per-knot loop returns."""
import math

import numpy as np
import pytest
from tatbot_motion import timelaw as tl


def _reference_pass(arc, caps, accel, jerk, v_start):
    """The per-knot loop the pass replaced, kept verbatim as the oracle."""
    v = np.asarray(caps, float).copy()
    if v_start is not None:
        v[0] = min(v[0], float(v_start))
    base = v[0]
    for i in range(len(arc) - 1):
        ds = arc[i + 1] - arc[i]
        a = float(accel[i])
        reach = math.sqrt(v[i] * v[i] + 2.0 * a * ds)
        if jerk is not None and ds > 0.0:
            j = float(jerk[i])
            room = v[i] - base
            if room <= 0.0:
                reach = min(reach, base + 0.5 * j * (6.0 * ds / j) ** (2.0 / 3.0))
            else:
                reach = min(reach, math.sqrt(v[i] * v[i] + 2.0 * min(a, math.sqrt(2.0 * j * room)) * ds))
            gap = caps[i + 1] - v[i]
            if gap > 0.0:
                reach = min(reach, math.sqrt(v[i] * v[i] + 2.0 * math.sqrt(2.0 * j * gap) * ds))
        v[i + 1] = min(v[i + 1], reach)
        if v[i + 1] >= caps[i + 1] - 1e-15:
            base = v[i + 1]
    return v


def _reference_speeds(arc, caps, accel, v_start=None, v_end=None, jerk=None):
    arc = np.asarray(arc, float)
    caps = np.asarray(caps, float)
    ds = np.diff(arc)
    a = np.broadcast_to(np.asarray(accel, float), ds.shape)
    j = None if jerk is None else np.broadcast_to(np.asarray(jerk, float), ds.shape)
    forward = _reference_pass(arc, caps, a, j, v_start)
    backward = _reference_pass(arc[-1] - arc[::-1], caps[::-1], a[::-1], None if j is None else j[::-1], v_end)[::-1]
    return np.minimum(forward, backward)


def _assert_bits(arc, caps, accel, v_start=None, v_end=None, jerk=None):
    with np.errstate(all="ignore"):
        try:
            expected = _reference_speeds(arc, caps, accel, v_start, v_end, jerk)
        except (ValueError, TypeError) as refused:
            with pytest.raises(type(refused)):
                tl.accel_limited_speeds(arc, caps, accel, v_start=v_start, v_end=v_end, jerk=jerk)
            return
        got = tl.accel_limited_speeds(arc, caps, accel, v_start=v_start, v_end=v_end, jerk=jerk)
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert got.tobytes() == expected.tobytes()


CRUISE = 0.01


def _knots(n, step=tl.KNOT_STEP_M):
    return np.arange(n) * step


@pytest.mark.parametrize("v_start, v_end", [(None, None), (0.0, 0.0), (0.004, None), (None, 0.02)])
@pytest.mark.parametrize("jerk", [None, 0.05, 1e-6])
def test_flat_caps_partial_plateaus_and_ramps_match_the_loop(v_start, v_end, jerk):
    n = 3000
    arc = _knots(n)
    flat = np.full(n, CRUISE)
    plateau = flat.copy()
    plateau[700:900] = 0.004
    plateau[1500] = 0.001                                   # an isolated corner
    plateau[2200:2210] = 0.0                                # a stop inside the stroke
    ramp = np.minimum(flat, np.linspace(0.0, 2 * CRUISE, n))
    falling = np.minimum(flat, np.linspace(2 * CRUISE, 0.0, n))
    for caps in (flat, plateau, ramp, falling):
        _assert_bits(arc, caps, 0.010, v_start, v_end, jerk)
        _assert_bits(arc, caps, np.linspace(0.001, 0.02, n - 1), v_start, v_end,
                     None if jerk is None else np.linspace(0.001, 0.02, n - 1) / 0.2)


def test_tight_jerk_non_uniform_arcs_repeated_knots_and_tiny_inputs_match_the_loop():
    rng = np.random.default_rng(7)
    gaps = rng.exponential(tl.KNOT_STEP_M, 999)
    gaps[rng.random(999) < 0.1] = 0.0                        # repeated knots
    arc = np.r_[0.0, np.cumsum(gaps)]
    caps = np.full(1000, CRUISE)
    caps[rng.integers(0, 1000, 40)] = CRUISE * rng.random(40)
    _assert_bits(arc, caps, 0.010, 0.0, 0.0, 1e-9)            # a jerk so tight the S-curve bounds every step
    _assert_bits(arc, caps, 0.010, 0.0, 0.0, 0.05)
    _assert_bits(np.zeros(50), np.full(50, CRUISE), 0.010, 0.0, 0.0, 0.05)    # zero length
    for n in (1, 2, 3):
        _assert_bits(_knots(n), np.full(n, CRUISE), 0.010, 0.0, None, 0.05)
        _assert_bits(_knots(n), np.full(n, CRUISE), 0.010, None, None, None)


def test_degenerate_budgets_keep_the_loops_values():
    n = 400
    arc = _knots(n)
    caps = np.full(n, CRUISE)
    caps[200:220] = 0.003
    jerk = np.full(n - 1, 0.05)
    jerk[[10, 100, 250]] = [0.0, np.inf, np.nan]             # NumPy's inf/nan arithmetic, not an exception
    _assert_bits(arc, caps, 0.010, 0.0, 0.0, jerk)
    _assert_bits(arc, caps, -0.010, None, None, None)        # a negative budget never reaches the next cap
    _assert_bits(arc, caps, -1.0, None, None, None)          # ... nor a root of a negative square: both refuse
    big = caps.copy()
    big[50:60] = np.inf
    _assert_bits(arc, big, 0.010, None, None, 0.05)


@pytest.mark.parametrize("seed", range(4))
def test_random_strokes_match_the_loop(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        n = int(rng.integers(2, 1500))
        arc = np.r_[0.0, np.cumsum(rng.exponential(tl.KNOT_STEP_M, n - 1))]
        cruise = float(rng.choice([0.004, CRUISE, 0.03]))
        caps = np.full(n, cruise)
        for _ in range(int(rng.integers(0, 6))):
            lo = int(rng.integers(0, n))
            caps[lo:lo + int(rng.integers(1, 200))] = cruise * rng.random()
        accel = rng.uniform(0.001, 0.02, n - 1) if rng.random() < 0.5 else float(rng.choice([0.003, 0.010]))
        jerk = None if rng.random() < 0.3 else np.broadcast_to(np.asarray(accel, float), (n - 1,)) / 0.2
        v_start = None if rng.random() < 0.3 else float(cruise * rng.random())
        v_end = None if rng.random() < 0.3 else 0.0
        _assert_bits(arc, caps, accel, v_start, v_end, jerk)


def test_falling_cap_runs_are_jumped_and_bit_identical():
    """Decreasing finite caps (e.g. rotary caps along a curved stroke) stay at their cap in the forward
    pass without scalar integration and match the reference loop bit for bit."""
    n = 2000
    arc = _knots(n)
    caps = np.linspace(0.02, 0.002, n)
    ds = np.diff(arc)
    accel = np.full(n - 1, 0.010)
    jerk = accel / 0.2
    assert tl._cruise_steps(ds, caps, accel, jerk).all()
    _assert_bits(arc, caps, accel, v_start=None, v_end=0.0, jerk=jerk)
    _assert_bits(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=jerk)
    _assert_bits(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=None)


def test_corner_time_law_on_a_dense_stroke_is_unchanged():
    """The stroke law end to end over the pass: a polyline of many corners at the real knot step."""
    rng = np.random.default_rng(3)
    poly = np.cumsum(rng.normal(0.0, 0.0008, (60, 2)), axis=0)
    original = tl._ramp_pass
    try:
        tl._ramp_pass = _reference_pass
        expected = tl.corner_time_law(poly, CRUISE, 0.05, 0.0025, tl.Retime())
    finally:
        tl._ramp_pass = original
    got = tl.corner_time_law(poly, CRUISE, 0.05, 0.0025, tl.Retime())
    for a, b in zip(expected[:3], got[:3], strict=True):
        assert a.tobytes() == b.tobytes()
    assert expected[3] == got[3]
