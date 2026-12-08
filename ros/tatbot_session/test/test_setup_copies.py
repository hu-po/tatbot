"""Each page set-up keeps its own surface.npz and session-camera touches/<name>.npz beside the latest: two set-ups
leave two readable sets, and the run's own paths and their readers' globs see the latest set-up alone. No camera or
motion."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tatbot_session import executor_common, gauge
from tatbot_session.executor import ArmExecutor

HOLDS = 3


class _Now:
    """A frame writer that writes at once (the executor's is a one-thread pool)."""

    def submit(self, fn, *args):
        fn(*args)
        return SimpleNamespace(result=lambda: None)


def _executor(run_dir: Path) -> SimpleNamespace:
    ex = SimpleNamespace(run_dir=run_dir, page_record={}, _later=[], _writes=_Now(),
                         _write_frames=ArmExecutor._write_frames, clock=SimpleNamespace(utc=lambda: ex.utc),
                         wrist_on=lambda: True, setup_camera=lambda: ex.cam, utc=1_800_000_000.0)
    ex.cam = SimpleNamespace(raw_depth=[], depth_metadata={"serial": "test"})

    def grab_both(count, fresh):
        ex.cam.raw_depth = [np.full((6, 8), ex.level, np.uint16) for _ in range(count)]
        return [np.full((6, 8, 3), ex.level % 256, np.uint8) for _ in range(count)], None
    ex.cam.grab_both = grab_both
    return ex


def _set_up(ex: SimpleNamespace, index: int) -> None:
    """One set-up: its gauge holds' frames written as the executor writes them, then its fit's surface.npz."""
    ex.page_record = {"setup_index": index}
    for hold in range(HOLDS):
        ex.level, ex.utc = 100 * index + hold, ex.utc + 1.0
        ArmExecutor._wrist_frames(ex, f"gauge-{hold}", np.full(7, float(index)), 2, every=True)
    fit = SimpleNamespace(holds=[{"patch": np.full((4, 3), float(index))} for _ in range(HOLDS)])
    executor_common._SurfaceFit.save_patches(fit, ex.run_dir, executor_common.setup_dir(ex.run_dir, ex.page_record))


def _depth(path: Path) -> int:
    with np.load(path, allow_pickle=False) as data:
        return int(data["depth_raw"][0, 0])


def test_two_setups_leave_two_readable_sets_and_the_run_paths_name_the_latest(tmp_path):
    ex = _executor(tmp_path)
    _set_up(ex, 0)
    first_utc = (tmp_path / "touches" / "gauge-0.npz").stat().st_mtime
    _set_up(ex, 1)
    for index in (0, 1):
        kept = tmp_path / "touches" / "setups" / f"{index:03d}"
        assert sorted(p.name for p in kept.glob("gauge-*.npz")) == [f"gauge-{h}.npz" for h in range(HOLDS)]
        assert [_depth(kept / f"gauge-{h}.npz") for h in range(HOLDS)] == [100 * index + h for h in range(HOLDS)]
        with np.load(kept / "surface.npz", allow_pickle=False) as saved:
            assert sorted(saved.files) == [f"hold{h}" for h in range(HOLDS)] and saved["hold0"][0, 0] == index
    latest = tmp_path / "touches" / "setups" / "001"
    for hold in range(HOLDS):   # the run's path is the latest set-up's file, its mtime the capture's
        assert os.path.samefile(tmp_path / "touches" / f"gauge-{hold}.npz", latest / f"gauge-{hold}.npz")
        assert _depth(tmp_path / "touches" / f"gauge-{hold}.npz") == 100 + hold
    assert os.path.samefile(tmp_path / "surface.npz", latest / "surface.npz")
    assert (tmp_path / "touches" / "gauge-0.npz").stat().st_mtime > first_utc
    assert not os.path.samefile(tmp_path / "touches" / "setups" / "000" / "surface.npz", tmp_path / "surface.npz")
    assert not list(tmp_path.rglob("*.tmp"))   # nothing staged is left behind
    # the colour and the series stay the run's own, as before (the set-up keeps the raw depth alone)
    assert (tmp_path / "touches" / "gauge-0.png").is_file() and (tmp_path / "touches" / "gauge-0" / "1.npz").is_file()
    assert not list((tmp_path / "touches" / "setups").rglob("*.png"))


def test_the_readers_globs_never_reach_a_kept_setup(tmp_path):
    ex = _executor(tmp_path)
    for index in range(3):
        _set_up(ex, index)
    touches = tmp_path / "touches"
    # Tracker._seed, the simulator's tracker report and gauge's curved replay: the session camera's latest holds
    seeds = sorted(touches.glob("gauge-*.npz"))
    assert seeds == [touches / f"gauge-{h}.npz" for h in range(HOLDS)]
    assert [_depth(p) for p in seeds] == [200 + h for h in range(HOLDS)]
    assert {p.parent for p in tmp_path.glob("touches/*.npz")} == {touches}
    assert gauge._trip_snapshots(tmp_path) == []
    # internal/evidence/hold_overlap.py: the run's surface.npz, else its immediate children's
    assert list(tmp_path.glob("*/surface.npz")) == [] and (tmp_path / "surface.npz").is_file()


def test_without_a_setup_frames_are_written_as_before(tmp_path):
    ex = _executor(tmp_path)
    ex.level = 7
    ArmExecutor._wrist_frames(ex, "0-1", np.zeros(7), 1)   # a touch's trip snapshot before any set-up
    assert _depth(tmp_path / "touches" / "0-1.npz") == 7
    assert not (tmp_path / "touches" / "setups").exists()
    assert executor_common.setup_dir(tmp_path, {}) is None and executor_common.setup_dir(None, {"setup_index": 2}) is None
