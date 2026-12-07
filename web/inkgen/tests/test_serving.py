"""Admission policy and inference gate, with an injected clock and no model."""
from __future__ import annotations

import threading
import time

import pytest
from contracts import GenerationSettings, normalize_request  # noqa: E402
from engine import check_request  # noqa: E402
from fake_engine import FakeEngine  # noqa: E402
from serving import AdmissionPolicy, InferenceGate, RefusalError, quota  # noqa: E402


class Clock:
    def __init__(self, t: float = 1_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_quota_defaults_are_public_only():
    assert quota("INKGEN_PER_IP_PER_MIN", 6, public=True, env={}) == 6
    assert quota("INKGEN_PER_IP_PER_MIN", 6, public=False, env={}) == 0
    assert quota("INKGEN_PER_IP_PER_MIN", 6, public=False, env={"INKGEN_PER_IP_PER_MIN": "2"}) == 2
    assert quota("INKGEN_PER_IP_PER_MIN", 6, public=True, env={"INKGEN_PER_IP_PER_MIN": "0"}) == 0
    with pytest.raises(ValueError):
        quota("INKGEN_PER_IP_PER_MIN", 6, public=True, env={"INKGEN_PER_IP_PER_MIN": "-1"})


def test_public_policy_from_env_and_private_off():
    public = AdmissionPolicy.from_env(public=True, env={})
    assert (public.per_ip_per_min, public.per_ip_per_day, public.daily_budget_s) == (6, 60, 1800)
    private = AdmissionPolicy.from_env(public=False, env={})
    assert (private.per_ip_per_min, private.per_ip_per_day, private.daily_budget_s) == (0, 0, 0)
    for _ in range(100):  # a batch worker's own process never inherits the public cap
        private.admit("198.51.100.1", 12)


def test_per_minute_cap_refuses_with_a_wait_and_recovers():
    clock = Clock()
    policy = AdmissionPolicy(per_ip_per_min=2, clock=clock)
    policy.admit("a", 12)
    clock.t += 10
    policy.admit("a", 12)
    with pytest.raises(RefusalError) as refused:
        policy.admit("a", 12)
    assert refused.value.status == 429
    assert refused.value.retry_after_s == 50
    policy.admit("b", 12)  # another address is not the same visitor
    clock.t += 51
    policy.admit("a", 12)


def test_daily_budget_is_shared_and_reports_spend():
    clock = Clock()
    policy = AdmissionPolicy(daily_budget_s=30, clock=clock)
    policy.admit("a", 12)
    policy.admit("b", 12)
    assert policy.describe()["budget_spent_s"] == 24
    with pytest.raises(RefusalError) as refused:
        policy.admit("c", 12)
    assert refused.value.status == 503
    assert refused.value.retry_after_s >= 60
    clock.t += 86_401
    policy.admit("c", 12)
    assert policy.spent_s() == 12


@pytest.mark.parametrize(("limits", "elapsed"), [
    pytest.param({"per_ip_per_min": 1}, 10.75, id="fractional-minute-wait"),
    pytest.param({"per_ip_per_day": 1}, 10, id="daily-address-expiry"),
    pytest.param({"daily_budget_s": 12}, 10, id="daily-budget-expiry"),
])
def test_retry_after_allows_the_next_request_when_the_quota_expires(limits, elapsed):
    clock = Clock()
    policy = AdmissionPolicy(clock=clock, **limits)
    policy.admit("a", 12)
    clock.t += elapsed
    with pytest.raises(RefusalError) as refused:
        policy.admit("a", 12)
    clock.t += refused.value.retry_after_s
    if "daily_budget_s" in limits:
        assert policy.spent_s() == 0
    policy.admit("a", 12)


def test_zero_cost_requests_do_not_skew_daily_budget_retry_after():
    clock = Clock(1_000.0)
    policy = AdmissionPolicy(daily_budget_s=24, clock=clock)
    policy.admit("cloud", 0)
    clock.t = 50_000.0
    policy.admit("a", 12)
    policy.admit("b", 12)
    clock.t = 50_010.0
    with pytest.raises(RefusalError) as refused:
        policy.admit("c", 12)
    assert refused.value.status == 503
    assert refused.value.retry_after_s == 86_390


def test_gate_runs_one_render_at_a_time_and_bounds_the_line():
    gate = InferenceGate(max_waiting=1, wait_s=5)
    engine = FakeEngine(GenerationSettings())
    release = threading.Event()
    inside = threading.Event()
    engine.render_hook = lambda _request: (inside.set(), release.wait(5))
    request = normalize_request({"subject": "a swallow", "seed": 1})
    outcomes: list[str] = []

    def worker(name: str) -> None:
        try:
            with gate.acquire():
                engine.render(request)
            outcomes.append(f"{name}:ok")
        except RefusalError as exc:
            outcomes.append(f"{name}:{exc.status}")

    first = threading.Thread(target=worker, args=("first",))
    first.start()
    assert inside.wait(5)
    assert gate.state()["inference_in_flight"] == 1
    second = threading.Thread(target=worker, args=("second",))
    second.start()
    for _ in range(100):
        if gate.state()["inference_waiting"] == 1:
            break
        time.sleep(0.01)
    assert gate.state()["inference_waiting"] == 1
    # The line is full: a third caller is refused at once, not parked.
    with pytest.raises(RefusalError) as refused, gate.acquire():
        pass
    assert refused.value.status == 503
    release.set()
    first.join(5)
    second.join(5)
    assert sorted(outcomes) == ["first:ok", "second:ok"]
    assert engine.max_concurrent == 1
    assert gate.state() == {"inference_in_flight": 0, "inference_running_s": None,
                            "inference_waiting": 0, "inference_max_waiting": 1}


def test_gate_wait_is_bounded():
    gate = InferenceGate(max_waiting=2, wait_s=0.05)
    held = threading.Event()
    go = threading.Event()

    def hold() -> None:
        with gate.acquire():
            held.set()
            go.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(5)
    with pytest.raises(RefusalError) as refused, gate.acquire():
        pass
    assert refused.value.status == 503 and refused.value.retry_after_s >= 1
    go.set()
    thread.join(5)


def test_model_and_revision_mismatch_are_refused_before_drawing():
    loaded = GenerationSettings(model="Tongyi-MAI/Z-Image-Turbo", model_revision="a" * 40)
    engine = FakeEngine(loaded)
    ok = normalize_request({"subject": "a swallow", "seed": 0}, defaults=loaded)
    engine.render(ok)
    assert engine.calls == [ok]
    other_model = normalize_request({"subject": "a swallow", "seed": 0, "model": "someone/else"}, defaults=loaded)
    with pytest.raises(ValueError, match="serves 'Tongyi-MAI/Z-Image-Turbo', not 'someone/else'"):
        engine.render(other_model)
    other_revision = normalize_request({"subject": "a swallow", "seed": 0, "model_revision": "b" * 40}, defaults=loaded)
    with pytest.raises(ValueError, match="at revision " + "a" * 40):
        check_request(loaded, other_revision)
    assert engine.calls == [ok], "a refused request must not reach the model"
    # An engine that could not resolve its own revision cannot confirm one either.
    unresolved = GenerationSettings(model="Tongyi-MAI/Z-Image-Turbo", model_revision=None)
    pinned = normalize_request({"subject": "a swallow", "seed": 0, "model_revision": "b" * 40}, defaults=unresolved)
    with pytest.raises(ValueError, match="cannot confirm"):
        check_request(unresolved, pinned)
    # An unpinned request against pinned weights is fine: it asked for nothing else.
    check_request(loaded, normalize_request({"subject": "a swallow", "seed": 0}))


def test_fake_engine_follows_the_seed():
    engine = FakeEngine(GenerationSettings())
    a = engine.render(normalize_request({"subject": "x", "seed": 1}))
    b = engine.render(normalize_request({"subject": "x", "seed": 2}))
    again = engine.render(normalize_request({"subject": "x", "seed": 1}))
    assert a.data.startswith(b"\x89PNG") and a.data != b.data and a.data == again.data


def test_gate_without_a_line_still_runs_on_an_idle_engine():
    # max_waiting=0 means no line behind the render, not no render: an idle
    # engine admits its caller, and only a caller who would have to wait is busy.
    gate = InferenceGate(max_waiting=0, wait_s=5)
    held = threading.Event()
    go = threading.Event()

    def hold() -> None:
        with gate.acquire():
            held.set()
            go.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(5)
    with pytest.raises(RefusalError) as refused, gate.acquire():
        pass
    assert refused.value.status == 503
    go.set()
    thread.join(5)
    with gate.acquire():
        pass


def test_concurrent_admissions_record_timestamps_in_order():
    """Reading the clock outside the lock let an older timestamp land behind a newer one."""
    first_read = threading.Event()
    second_done = threading.Event()
    reads = 0

    def clock() -> float:
        nonlocal reads
        reads += 1
        if reads == 1:
            first_read.set()
            second_done.wait(0.05)
            return 1_000.0
        if reads == 2:
            return 1_010.0
        return 1_000.0 + 86_400

    policy = AdmissionPolicy(per_ip_per_day=2, clock=clock)
    errors: list[BaseException] = []

    def first() -> None:
        try:
            policy.admit("a", 0)
        except BaseException as exc:
            errors.append(exc)

    def second() -> None:
        try:
            policy.admit("a", 0)
        except BaseException as exc:
            errors.append(exc)
        finally:
            second_done.set()

    t1 = threading.Thread(target=first)
    t1.start()
    assert first_read.wait(5)
    t2 = threading.Thread(target=second)
    t2.start()
    t1.join(5)
    t2.join(5)
    assert errors == []
    # 24 hours after t=1000, that admission has expired; only the t=1010 one remains.
    policy.admit("a", 0)


def test_expired_and_unbounded_addresses_do_not_accumulate():
    clock = Clock(1_000.0)
    policy = AdmissionPolicy(per_ip_per_min=5, per_ip_per_day=50, clock=clock)
    for i in range(20):
        policy.admit(f"198.51.100.{i}", 0)
    assert len(policy._per_ip) == 20
    clock.t += 86_401
    policy.admit("203.0.113.1", 0)
    assert list(policy._per_ip) == ["203.0.113.1"]

    unlimited = AdmissionPolicy(clock=clock)
    for i in range(10):
        unlimited.admit(f"198.51.100.{i}", 0)
    assert unlimited._per_ip == {}


def test_expiry_keeps_a_returning_address_and_removes_its_older_neighbor():
    clock = Clock()
    policy = AdmissionPolicy(per_ip_per_day=2, clock=clock)
    policy.admit("returning", 0)
    policy.admit("once", 0)
    clock.t += 1
    policy.admit("returning", 0)
    clock.t += 86_399
    policy.admit("new", 0)
    assert set(policy._per_ip) == {"returning", "new"}


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_gate_refuses_non_finite_wait_s(raw):
    with pytest.raises(ValueError, match="wait_s"):
        InferenceGate(wait_s=float(raw))
    with pytest.raises(ValueError, match="wait_s"):
        InferenceGate.from_env({"INKGEN_QUEUE_WAIT_S": raw})


def test_combined_address_limits_report_the_binding_retry_after():
    """When both per-minute and daily limits are exceeded, retry_after_s must clear both."""
    clock = Clock(1_000.0)
    policy = AdmissionPolicy(per_ip_per_min=2, per_ip_per_day=2, clock=clock)
    policy.admit("a", 0)
    policy.admit("a", 0)
    clock.t += 10
    with pytest.raises(RefusalError) as refused:
        policy.admit("a", 0)
    assert refused.value.status == 429
    assert "daily limit" in refused.value.detail
    assert refused.value.retry_after_s == 86_390
    clock.t += refused.value.retry_after_s
    policy.admit("a", 0)

    clock = Clock(1_000.0)
    policy = AdmissionPolicy(per_ip_per_min=2, per_ip_per_day=3, clock=clock)
    policy.admit("b", 0)
    clock.t += 86_380
    policy.admit("b", 0)
    policy.admit("b", 0)
    clock.t += 10  # 10 s until the daily slot frees, 50 s until the minute burst clears
    with pytest.raises(RefusalError) as refused:
        policy.admit("b", 0)
    assert refused.value.status == 429
    assert "slow down" in refused.value.detail
    assert refused.value.retry_after_s == 50
    clock.t += refused.value.retry_after_s
    policy.admit("b", 0)
