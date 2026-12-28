"""Offline regression tests for the repository's audit scripts."""
import contextlib
import datetime
import os
import shutil
import signal
import subprocess
from pathlib import Path

import complexity_budget
import deps_audit
import pytest

REPO = Path(__file__).resolve().parents[2]


def test_complexity_budget_normalizes_scoped_paths_and_excludes_internal(tmp_path, monkeypatch):
    ruff = complexity_budget._ruff_cmd()
    monkeypatch.setattr(complexity_budget, "_ruff_cmd", lambda: ruff)
    monkeypatch.setattr(complexity_budget, "REPO", tmp_path)
    baseline = tmp_path / "complexity-debt.tsv"
    monkeypatch.setattr(complexity_budget, "BASELINE", baseline)
    baseline.write_text("src/module.py\tchoose\t11\n")
    # Both functions score 11. Only the public one belongs in the baseline.
    source = "def choose(x):\n" + "".join(f"    if x == {i}: return {i}\n" for i in range(10))
    for folder in ("src", "internal"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "module.py").write_text(source)
    for scope in ("./src/module.py", str(tmp_path / "src/module.py"), "src", ".", "./internal/module.py"):
        assert complexity_budget.main([scope]) == 0, scope


def test_deps_audit_handles_empty_summary_null_fields_and_pypi_case():
    """Advisories with empty summary/details or null lists must not crash, and PyPI allowances must normalize names."""
    key = ("PyPI", "typing-extensions", "4.0.0")
    found = {key: {"docs/requirements.txt"}}
    records = {
        key: [{
            "id": "GHSA-0000-0000-0001",
            "aliases": None,
            "affected": None,
            "summary": "",
            "details": None,
        }],
    }
    allowed = [{
        "id": "GHSA-0000-0000-0001",
        "package": "Typing_Extensions",
        "review_by": datetime.date(2099, 1, 1),
        "reason": "test",
    }]
    rows = deps_audit.judge(found, records, allowed, datetime.date(2026, 11, 23))
    assert len(rows) == 1
    assert rows[0]["summary"] == ""
    assert rows[0]["verdict"] == "accepted"


def test_deps_audit_reports_stale_allowances():
    """Allowances that match no current advisory are flagged; alias and PyPI-normalized matches are kept."""
    records = {
        ("PyPI", "typing-extensions", "4.0.0"): [{
            "id": "GHSA-0000-0000-0001",
            "aliases": ["PYSEC-2026-0001"],
            "affected": None,
            "summary": "active",
        }],
    }
    allowed = [
        {"id": "PYSEC-2026-0001", "package": "Typing_Extensions", "review_by": datetime.date(2099, 1, 1), "reason": "a"},
        {"id": "GHSA-9999-9999-9999", "package": "pillow", "review_by": datetime.date(2099, 1, 1), "reason": "old"},
    ]
    stale = deps_audit.stale_allowances(records, allowed)
    assert [entry["id"] for entry in stale] == ["GHSA-9999-9999-9999"]


@pytest.mark.parametrize(("idle_minutes", "expected_s"), [("08", "480"), ("09", "540"), ("010", "600")])
def test_inkgen_ctl_parses_leading_zero_idle_minutes_as_decimal(tmp_path, idle_minutes, expected_s):
    """Leading zeros in --idle-minutes must not fail or convert as octal."""
    for rel in ("scripts/inkgen_ctl.sh", "scripts/lib/cli_hint.sh"):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)
    captured = tmp_path / "idle_stop_s.txt"
    serve = tmp_path / "scripts/inkgen_serve.sh"
    serve.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"${INKGEN_IDLE_STOP_S:-}\" > \"$TEST_IDLE_OUT\"\nsleep 30\n")
    serve.chmod(0o755)
    bins = tmp_path / "bin"
    bins.mkdir()
    curl = bins / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "for _ in $(seq 1 50); do [ -s \"$TEST_IDLE_OUT\" ] && break; sleep 0.05; done\n"
        "[ -s \"$TEST_IDLE_OUT\" ] || exit 7\n"
        "printf '{\"ok\":true}'\n"
    )
    curl.chmod(0o755)
    home = tmp_path / "inkgen-home"
    env = dict(os.environ, PATH=f"{bins}:{os.environ['PATH']}", INKGEN_HOME=str(home),
               TATBOT_NO_HINT="1", TEST_IDLE_OUT=str(captured))
    try:
        proc = subprocess.run(
            ["bash", str(tmp_path / "scripts/inkgen_ctl.sh"), "start", "--idle-minutes", idle_minutes],
            capture_output=True, text=True, timeout=15, env=env,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert captured.read_text().strip() == expected_s
    finally:
        pidfile = home / "inkgen.pid"
        if pidfile.is_file():
            with contextlib.suppress(OSError, ValueError):
                os.kill(int(pidfile.read_text().strip()), signal.SIGTERM)
