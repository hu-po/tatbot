"""Offline acquisition, grading, transport and replay regression tests."""

import base64
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

_ULTRASOUND_SRC = Path(__file__).resolve().parents[2] / "tatbot_ultrasound" / "src"
if _ULTRASOUND_SRC.is_dir() and str(_ULTRASOUND_SRC) not in sys.path:
    sys.path.insert(0, str(_ULTRASOUND_SRC))

pytest.importorskip("PIL")
pytest.importorskip("tatbot_ultrasound")
from tatbot_mcp.eval import phantom_eval as bench  # noqa: E402
from tatbot_mcp.eval.guidance import guidance_cases  # noqa: E402
from tatbot_mcp.eval.phantom_report import _categories, build_report  # noqa: E402
from tatbot_mcp.eval.phantom_views import PASS, acquire, display, initial_views, quality  # noqa: E402


@pytest.mark.parametrize("seed", [7, 42])
def test_all_twenty_start_inadequate_but_are_reachable(seed, tmp_path):
    cases = initial_views(seed)
    assert [c.case_id for c in cases] == [c.id for c in guidance_cases(seed)]
    assert len(cases) == 20
    for case in cases:
        result = bench.episode(case, "oracle", tmp_path)
        steps = result["steps"]
        assert steps[0]["quality"] < PASS <= steps[-1]["quality"]
        assert result["passed"] and result["gain"] > 0
        assert len(steps) == (3 if case.case_id.endswith("planes-b") else 2)
        assert all(s["settings"]["case_id"] not in s["prompt"] for s in steps)


def test_image_and_control_change_the_actual_output():
    cases = {c.case_id: c for c in initial_views(7)}
    for key, right, wrong in [("brightness-b", "far_up", "gain_up"), ("flow-a", "steer_oblique", "centre_box"),
                              ("bands-b", "restore_contact", "tilt"), ("planes-a", "quarter_turn", "half_turn")]:
        case = cases["guidance-" + key]
        good, bad = case.adjust(right), case.adjust(wrong)
        assert quality(good, acquire(good)) >= PASS > quality(bad, acquire(bad))
        assert (acquire(good) != acquire(bad)).any()
    assert (acquire(cases["guidance-flow-a"]) == acquire(cases["guidance-flow-a"])).all()


def test_stop_on_a_bad_frame_and_stale_id(monkeypatch, tmp_path):
    case = initial_views(7)[0]
    monkeypatch.setattr(bench, "_respond", lambda *args: '{"frame":0,"action":"accept"}')
    result = bench.episode(case, "fake", tmp_path)
    assert not result["passed"] and result["false_accept"] and not result["all_tags_read"]
    answers = iter(['{"frame":0,"action":"deeper"}', '{"frame":0,"action":"accept"}'])
    monkeypatch.setattr(bench, "_respond", lambda *args: next(answers))
    result = bench.episode(case, "fake", tmp_path)
    assert result["adequate"] and not result["passed"] and not result["false_accept"]


def test_reject_unknown_actions_and_bound_retries(monkeypatch, tmp_path):
    case = initial_views(7)[0]
    for command, calls in [("draw", 1), ("gain_down", 3)]:
        monkeypatch.setattr(bench, "_respond", lambda *args, command=command: json.dumps({"frame": 0, "action": command}))
        result = bench.episode(case, "fake", tmp_path)
        assert len(result["steps"]) == calls
        assert result["error"] == "invalid decision" and not result["passed"]


def test_local_sends_current_png_and_no_answer_key(monkeypatch):
    case = initial_views(7)[0]
    image = display(case, acquire(case), 123)
    seen = []

    def post(url, **kwargs):
        parts = kwargs["json"]["messages"][0]["content"]
        assert "123" not in parts[0]["text"]
        seen.append(base64.b64decode(parts[1]["image_url"]["url"].split(",")[1]))
        return bench.httpx.Response(200, request=bench.httpx.Request("POST", url),
                                    json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(bench.httpx, "post", post)
    assert bench._local("http://localhost:8000/v1::vl", bench.prompt(case, []), image, 10) == "ok"
    assert seen == [image]


def test_report_categories():
    cases = [case.id for case in guidance_cases(7)]
    groups = _categories(cases)
    assert sorted(len(indices) for indices in groups.values()) == [2, 2, 4, 4, 4, 4]
    assert sorted(i for indices in groups.values() for i in indices) == list(range(20))
    assert _categories(["guidance-flow-b", "guidance-range-a", "guidance-focus-b"]) == {
        "Depth & focus": [1, 2],
        "Colour flow": [0],
    }


def test_resume_and_matched_report(tmp_path):
    path = tmp_path / "result.json"
    options = Namespace(out=str(path), adapter=["oracle"], seed=7, reps=1, case=["guidance-range-a"], json=False)
    assert bench.run_phantom(options) == 0
    first = path.read_bytes()
    assert bench.run_phantom(options) == 0 and first == path.read_bytes()
    options.seed = 9
    with pytest.raises(ValueError, match="another run"):
        bench.run_phantom(options)
    out = tmp_path / "report.html"
    build_report([path], out)
    assert "/*RESULTS*/" not in out.read_text()
    assert '"categories":{"Depth & focus":[0]}' in out.read_text()
    other = tmp_path / "other.json"
    options.out = str(other)
    bench.run_phantom(options)
    with pytest.raises(ValueError, match="same cases"):
        build_report([path, other], out)
    next(Path(str(path) + ".frames").glob("*.png")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="frame mismatch"):
        build_report([path], out)
