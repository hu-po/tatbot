"""The kiosk's history: the arm's runs and the scans kept here, prepared once, shown without internet."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from pathlib import Path

from starlette.testclient import TestClient
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.history import RECOLOURED, THREE_CDN, HistoryShelf
from tatbot_mcp.ui.session import KioskSession

REPO = Path(__file__).resolve().parents[3]
OLD, NEW = "20270101T000000Z-node-0001", "20270102T000000Z-node-0002"


def _save(root: Path, run_id: str) -> None:
    (root / run_id).mkdir(parents=True, exist_ok=True)
    (root / run_id / "report.html").write_text(f'<script>import "{THREE_CDN}build/three.module.min.js"</script>')
    (root / run_id / "summary.json").write_text(json.dumps({"frames": 5, "verdict": {"grade": "good", "text": "Good"}}))


def _answer(*rows: dict) -> str:
    return "[node] ssh ...\n" + json.dumps({"history": list(rows)})


class Rig:
    """The CLI, as the shelf calls it."""

    def __init__(self, root: Path, code: int = 0, said: str = ""):
        self.root, self.code, self.said, self.calls = root, code, said, []

    def __call__(self, argv, timeout_s):
        self.calls.append(argv[3])
        if argv[2] == "history":
            row = {"run_id": NEW, "type": "ultrasound", "title": "Far wall", "site": "neck:right", "scan": "recorded"}
            return subprocess.CompletedProcess(argv, 0, _answer(row), "")
        if self.code == 0:
            _save(self.root, argv[3])
        return subprocess.CompletedProcess(argv, self.code, self.said, "")


def _client(shelf: HistoryShelf) -> TestClient:
    session = KioskSession(mcp_url="http://127.0.0.1:1/mcp", model="mock")
    return TestClient(create_ui_app(session, repo_root=REPO, backend_kind="mock", history=shelf))


def test_a_scan_is_prepared_on_its_first_opening_and_shown_with_the_kiosks_own_3d_library(tmp_path):
    _save(tmp_path, OLD)
    rig = Rig(tmp_path)
    with _client(HistoryShelf(Path("tatbot"), tmp_path, rig)) as client:
        listed = client.get("/api/runs").json()
        assert [(r["run_id"], r["here"]) for r in listed["runs"]] == [(NEW, False), (OLD, True)] and not listed["note"]
        assert listed["runs"][0]["site"] == "Right side of the neck"
        assert client.get(f"/api/scans/{NEW}").status_code == 404
        assert client.post(f"/api/scans/{NEW}").json() == {"ok": True}
        assert client.post(f"/api/scans/{NEW}").json() == {"ok": True}
        page = client.get(f"/api/scans/{NEW}").text
        assert "/assets/three/build/three.module.min.js" in page and "jsdelivr" not in page
        opened = client.get("/api/runs").json()["runs"][0]
        assert (opened["here"], opened["title"], opened["verdict"]["grade"]) == (True, "Far wall", "good")
    assert rig.calls.count(NEW) == 1


def test_listing_copies_the_newest_prepared_scan_ahead_of_its_opening(tmp_path):
    copied = threading.Event()

    def rig(argv, timeout_s):
        if argv[2] == "history":
            rows = [{"run_id": NEW, "scan": "recorded"}, {"run_id": OLD, "scan": "made"}]
            return subprocess.CompletedProcess(argv, 0, _answer(*rows), "")
        _save(tmp_path, argv[3])
        copied.set()
        return subprocess.CompletedProcess(argv, 0, "", "")

    HistoryShelf(Path("tatbot"), tmp_path, rig).runs()
    assert copied.wait(5)
    assert (tmp_path / OLD / "report.html").is_file() and not (tmp_path / NEW).exists()


def test_a_scan_the_rig_cannot_prepare_says_why(tmp_path):
    for code, said, words in ((6, "", "working"), (1, "scan-report: tf places none of the probe's frames", "tf places none")):
        with _client(HistoryShelf(Path("tatbot"), tmp_path, Rig(tmp_path, code, said))) as client:
            answer = client.post(f"/api/scans/{NEW}")
            assert answer.status_code == 409 and words in answer.json()["error"]
            assert client.post("/api/scans/..%2Fsecret").status_code in (404, 409)


def _asleep(argv, timeout_s):
    raise subprocess.TimeoutExpired(argv, timeout_s)


def test_the_last_answer_and_the_scans_here_still_list_when_the_arm_computer_is_asleep(tmp_path):
    _save(tmp_path, OLD)
    HistoryShelf(Path("tatbot"), tmp_path, Rig(tmp_path)).runs()
    listed = HistoryShelf(Path("tatbot"), tmp_path, _asleep).runs()          # the kiosk, started again
    assert [r["run_id"] for r in listed["runs"]] == [NEW, OLD] and "did not answer" in listed["note"]


def test_the_saved_list_is_given_without_asking_the_arm_computer(tmp_path):
    HistoryShelf(Path("tatbot"), tmp_path, Rig(tmp_path)).runs()
    rig = Rig(tmp_path)
    with _client(HistoryShelf(Path("tatbot"), tmp_path, rig)) as client:
        assert [r["run_id"] for r in client.get("/api/runs?saved=1").json()["runs"]] == [NEW]
    assert rig.calls == []


def test_the_scan_page_the_server_and_the_build_name_the_same_3d_library():
    page = (REPO / "ros/tatbot_bringup/scripts/scan_report.html").read_text()
    build = (REPO / "web/kiosk/vite.config.ts").read_text()
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page)[1])["imports"]
    assert all(address.startswith(THREE_CDN) for address in imports.values())
    assert f'"{imports["three"].removeprefix(THREE_CDN)}"' in build
    assert not any(old in page for old in RECOLOURED) and all(new in page for new in RECOLOURED.values())
    lock = json.loads((REPO / "web/kiosk/package-lock.json").read_text())
    assert f'three@{lock["packages"]["node_modules/three"]["version"]}/' in THREE_CDN
