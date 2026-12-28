"""ArmIO goals whose acceptance comes late or never, with deferred ROS transport replies."""
from concurrent.futures import Future
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session.arm import ArmIO
from tatbot_session.ports import Phase


class Handle:
    accepted = True

    def __init__(self):
        self.result = Future()
        self.cancels = 0

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancels += 1
        return SimpleNamespace(goals_canceling=[object()])


@pytest.fixture
def controller():
    io = ArmIO.__new__(ArmIO)
    sent, asked = [], []
    io.arm, io.safety, io.goals, io._handoff = 'xarm', {}, None, None
    io.joint_names, io.measured = [f"xarm/joint{i}" for i in range(1, 8)], lambda: np.zeros(7)
    io.goal = lambda traj, first=0: traj
    io.clearance = lambda arm, q: asked.append(q) or None
    io.jtc = SimpleNamespace(wait_for_server=lambda **kwargs: True,
                             send_goal_async=lambda goal: sent.append(Future()) or sent[-1])
    io.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(warning=lambda text: None))
    traj = SimpleNamespace(t=np.array([.0, .001]), q=np.zeros((2, 7)), phase=np.full(2, Phase.PHASE_DRAW))
    return SimpleNamespace(io=io, sent=sent, asked=asked, traj=traj)


def run(r, **kwargs):
    result = []
    thread = Thread(target=lambda: result.append(r.io.execute(r.traj, **kwargs)))
    thread.start()
    return thread, result


def pending(r):
    import time

    deadline = time.monotonic() + 1.
    while (not r.sent or r.sent[-1].done()) and time.monotonic() < deadline:
        time.sleep(.001)
    assert r.sent and not r.sent[-1].done()
    return r.sent[-1]


def accepted(r):
    future = pending(r)
    handle = Handle()
    future.set_result(handle)
    return handle


def test_stop_before_acceptance_cancels_the_late_accepted_goal(controller):
    r = controller
    thread, result = run(r, should_stop=lambda: bool(r.sent))
    thread.join(3.)
    assert not thread.is_alive() and result[0][0] == 'cancelled'
    assert accepted(r).cancels == 1


@pytest.mark.parametrize("off, sent", [(0.015, True), (0.05, False)])
def test_a_goal_that_starts_away_from_where_the_arm_stands_is_not_sent(controller, off, sent):
    """JTC splines from the measured state to a goal's first knot 50 ms in: a view's goal planned before another
    client sent the arm to rest swung two joints 0.5-0.6 rad in ~60 ms (2026-11-19). A goal whose start stands past
    START_OFF_RAD from the measured arm joints is not sent; within it, it is."""
    r = controller
    r.traj.q[:, 1] += off
    thread, result = run(r, should_stop=lambda: bool(r.sent))
    thread.join(3.)
    assert not thread.is_alive() and bool(r.sent) == sent
    if sent:
        assert result[0][0] == "cancelled" and accepted(r).cancels == 1
    else:
        assert result[0][0] == "failed" and "starts 0.050 rad from where xarm/joint2 stands" in result[0][2]


@pytest.mark.parametrize("callback", ["on_tick", "should_stop"])
def test_a_callback_that_raises_cancels_its_goal_before_the_error_leaves(controller, callback):
    """A stroke's tick reads the tracker and its stop asks the charge: one that raised left the goal drawing the rest
    of the stroke while the draw's finally switched the machine off."""
    r, errors = controller, []

    def died(*args):
        if r.sent and r.sent[-1].done():   # once the goal runs
            raise RuntimeError("the reader died")

    def draw():
        try:
            r.io.execute(r.traj, **{callback: died})
        except RuntimeError as error:
            errors.append(str(error))

    thread = Thread(target=draw)
    thread.start()
    handle = accepted(r)
    thread.join(5.)
    assert not thread.is_alive() and errors == ["the reader died"]
    assert handle.cancels == 1


def test_no_acceptance_fails_after_five_seconds_and_cancels_a_later_one(controller, monkeypatch):
    from test_ports import StepClock

    r = controller
    r.io.clock = StepClock()
    send = r.io._send

    def clocked_send(*args, **kwargs):
        done, box = send(*args, **kwargs)

        def wait(seconds):
            if not done.is_set():
                r.io.clock.sleep(seconds)
            return done.is_set()

        return SimpleNamespace(wait=wait, is_set=done.is_set), box

    monkeypatch.setattr(r.io, "_send", clocked_send)
    thread, result = run(r)
    thread.join(8.)
    assert not thread.is_alive() and result[0] == ('failed', 0, 'no goal acceptance within 5 s')
    assert 7.0 <= r.io.clock.now() <= 7.1   # the acceptance deadline and two-second cancellation grace both ran
    assert accepted(r).cancels == 1


def test_a_clearance_refusal_uses_the_real_arm_entry_point(controller, monkeypatch):
    r = controller
    warned, servers = [], []
    r.io.jtc.wait_for_server = lambda **kw: servers.append(kw) or True
    r.io.node.get_logger = lambda: SimpleNamespace(warning=warned.append)
    monkeypatch.setattr(r.io, "_run", lambda *a: ("ok", 1, "done"))
    r.io.clearance = lambda arm, q: f"{arm} {len(q)} rows too near"
    assert r.io.execute(r.traj) == ("failed", 0, "xarm 2 rows too near")
    assert warned == ["xarm 2 rows too near"] and servers == r.sent == []
    r.io.clearance = lambda arm, q: None
    assert r.io.execute(r.traj) == ("ok", 1, "done")


@pytest.mark.parametrize("seconds, sec, nanosec", [(14.9999999998, 15, 0), (15.0, 15, 0), (0.01, 0, 10_000_000),
                                                     (2.5, 2, 500_000_000)])
def test_a_knot_a_hair_under_a_second_does_not_wrap_back(seconds, sec, nanosec):
    """A 15 s jog's last knot, 14.9999999998 s, went out as 14.0 s, behind the knot before it (2026-10-12)."""
    from tatbot_session.arm import _duration

    d = _duration(seconds)
    assert (d.sec, d.nanosec) == (sec, nanosec)


def test_every_safety_command_carries_the_guard_level_asked_last():
    """GpioCommandController applies only the newest message at each 10 ms update: the snag guard's disarm followed
    at once by a land request was overwritten and the guard stayed armed into the next wake (2026-10-23)."""
    io = ArmIO.__new__(ArmIO)
    published = []
    io.arm = 'xarm'
    io.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None)))
    io.gpio = SimpleNamespace(publish=published.append)

    def newest():   # what the controller applies from the one message it holds
        values = published[-1].interface_values[0]
        return dict(zip(values.interface_names, values.values, strict=True))

    io.write(land=4.0)
    assert newest() == {'guard_mode': 0.0, 'land': 4.0}
    io.write(guard_mode=3)
    io.write(guard_mode=0)
    io.write(land=5.0)        # on the disarm's heels, as _land_now sends it
    assert newest() == {'guard_mode': 0.0, 'land': 5.0}
    io.write(guard_mode=3)
    io.write(unlatch=6.0)
    assert newest() == {'guard_mode': 3.0, 'unlatch': 6.0}


def test_joint_state_and_gpio_callbacks_cache_indices_and_skip_idle_wakeups():
    import threading

    io = ArmIO.__new__(ArmIO)
    io.arm = 'xarm'
    io.joint_names = [f'xarm/joint{i}' for i in range(1, 8)]
    io._cv = threading.Condition()
    io.q, io.q_time, io._recording, io.safety, io._on_change = None, 0.0, None, {}, None

    notifies = 0
    real_notify_all = io._cv.notify_all

    def counting_notify():
        nonlocal notifies
        notifies += 1
        real_notify_all()

    io._cv.notify_all = counting_notify
    msg = SimpleNamespace(
        name=['extra', *reversed(io.joint_names)],
        position=[99.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        effort=[],
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
    )
    io.on_joint_state(msg)
    assert np.allclose(io.q, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert io._joint_indices == (7, 6, 5, 4, 3, 2, 1)
    assert notifies == 0  # no waiter: idle 400 Hz callback does not broadcast

    # Reordered joint names invalidate and refresh the cached mapping.
    msg2 = SimpleNamespace(
        name=list(io.joint_names),
        position=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        effort=[],
        header=SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=0)),
    )
    io.on_joint_state(msg2)
    assert np.allclose(io.q, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    assert io._joint_indices == (0, 1, 2, 3, 4, 5, 6)
    assert notifies == 0

    # Active waiter gets woken by _on_gpio and on_joint_state.
    from tatbot_description import names

    changes = []
    io._on_change = lambda arm, before, state: changes.append((arm, state.get('latched')))
    group = names.safety_gpio('xarm')
    gpio_msg = SimpleNamespace(
        interface_groups=['other', group],
        interface_values=[
            SimpleNamespace(interface_names=['x'], values=[0.0]),
            SimpleNamespace(interface_names=['latched'], values=[1.0]),
        ],
    )
    io._on_gpio(gpio_msg)
    assert io._gpio_idx == 1 and io.safety == {'latched': 1.0}
    assert changes == [('xarm', 1.0)] and notifies == 0

    # With a real waiter, notify_all fires and wakes it cleanly.
    woken = []
    t = Thread(target=lambda: woken.append(io.wait(lambda: io.safety.get('latched') == 0.0, timeout=2.0)))
    t.start()
    while io._waiters == 0:
        pass
    gpio_msg2 = SimpleNamespace(
        interface_groups=[group],
        interface_values=[SimpleNamespace(interface_names=['latched'], values=[0.0])],
    )
    io._on_gpio(gpio_msg2)
    t.join(2.0)
    assert woken == [True] and notifies >= 1 and io._gpio_idx == 0 and io._waiters == 0


def test_track_jsonl_writes_offload_to_executor_pool_and_flush(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor

    from tatbot_session.track import Tracker

    tracker = Tracker.__new__(Tracker)
    with ThreadPoolExecutor(max_workers=1) as pool:
        tracker.ex = SimpleNamespace(run_dir=tmp_path, _writes=pool)
        tracker._write_track_row({"op": "s1", "rms_m": 0.00012})
        tracker._write_track_row({"op": "s2", "rms_m": 0.00015})
        tracker.flush_track_log()
    rows = [json.loads(line) for line in (tmp_path / "track.jsonl").read_text().splitlines()]
    assert rows == [{"op": "s1", "rms_m": 0.00012}, {"op": "s2", "rms_m": 0.00015}]


def test_arm_io_q_at_interpolates_joint_history_and_bounds_ring():
    import collections
    import threading

    io = ArmIO.__new__(ArmIO)
    io.arm = 'xarm'
    io.joint_names = [f'xarm/joint{i}' for i in range(1, 8)]
    io._cv = threading.Condition()
    io._q_history = collections.deque(maxlen=400)
    io.q, io.q_time, io._recording, io.safety, io._on_change = None, 0.0, None, {}, None

    now = [10.0]
    io.clock = SimpleNamespace(now=lambda: now[0])
    assert io.q_at(10.0) is None

    for k in range(5):
        now[0] = 10.0 + 0.01 * k
        msg = SimpleNamespace(
            name=list(io.joint_names),
            position=[float(k) * (j + 1) for j in range(7)],
            effort=[],
            header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=k * 10_000_000)),
        )
        io.on_joint_state(msg)

    # Exact midpoint interpolation between k=1 (t=10.01) and k=2 (t=10.02)
    q_mid = io.q_at(10.015)
    assert np.allclose(q_mid, [1.5 * (j + 1) for j in range(7)])
    # Clamps to newest when t >= latest
    assert np.allclose(io.q_at(10.50), [4.0 * (j + 1) for j in range(7)])
    # Returns None when t predates oldest sample
    assert io.q_at(9.99) is None
