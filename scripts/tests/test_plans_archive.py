"""Regression tests for scripts/plans_archive.py."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("plans_archive", REPO / "scripts/plans_archive.py")
pa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pa)
SOURCE_REPO = "/".join(pa.BLOB.split("/")[3:5])


def _plans_dir(root: Path) -> Path:
    return root / "internal" / "plans"


def test_envelope_preserves_subdirectory_source_path(tmp_path, monkeypatch):
    """A plan in a subdirectory must record its full repo-relative source path, not drop its parent."""
    plans = _plans_dir(tmp_path)
    sub = plans / "sim2" / "lead-current.md"
    sub.parent.mkdir(parents=True)
    sub.write_text("# Sim lead\n\nvalid_as_of: abc1234\n")
    monkeypatch.setattr(pa, "REPO", tmp_path)
    monkeypatch.setattr(pa, "PLANS", plans)

    out = pa.envelope(sub, "abc1234", "2026-11-23")
    front = yaml.safe_load(out.split("---\n")[1])
    assert front["sources"] == [f"{SOURCE_REPO}@abc1234 {sub.relative_to(tmp_path).as_posix()}"]


def test_absolutize_rewrites_cross_subdir_co_moving_link_to_flat_wiki_name(tmp_path, monkeypatch):
    """When plans from different subdirectories move into the flat wiki collection together,
    links between them must stay relative to the wiki collection rather than point at a deleted blob."""
    plans = _plans_dir(tmp_path)
    root_plan = plans / "sim2-current.md"
    sub_plan = plans / "sim2" / "lead-current.md"
    sub_plan.parent.mkdir(parents=True)
    root_plan.write_text("# Sim 2\n")
    sub_plan.write_text("See [sim2](../sim2-current.md#state) and [doc](../../../docs/sim2.md).\n")
    monkeypatch.setattr(pa, "REPO", tmp_path)
    monkeypatch.setattr(pa, "PLANS", plans)

    moving = frozenset(p.relative_to(tmp_path).as_posix() for p in (root_plan, sub_plan))
    rewritten = pa.absolutize(sub_plan.read_text(), sub_plan, moving)
    assert "[sim2](sim2-current.md#state)" in rewritten
    assert f"[doc]({pa.BLOB}/docs/sim2.md)" in rewritten

    sibling_link = "[lead](./other-current.md#work)"
    other = sub_plan.with_name("other-current.md").relative_to(tmp_path).as_posix()
    assert pa.absolutize(sibling_link, sub_plan, moving | {other}) == sibling_link


def test_envelope_strips_multiline_frontmatter_blocks_and_unquotes_summary(tmp_path, monkeypatch):
    """Stripping replaced frontmatter keys must also drop their indented continuation lines
    so the emitted YAML stays valid, and must not double-quote an already-quoted summary."""
    plans = _plans_dir(tmp_path)
    plan = plans / "sample-current.md"
    plans.mkdir(parents=True)
    plan.write_text(
        "---\n"
        "valid_as_of: 1234567\n"
        'summary: "A: quoted title"\n'
        "sources:\n"
        f"  - {SOURCE_REPO}@0000000 old.md\n"
        "owner: rig\n"
        "---\n"
        "# Ignored heading\n"
    )
    monkeypatch.setattr(pa, "REPO", tmp_path)
    monkeypatch.setattr(pa, "PLANS", plans)

    out = pa.envelope(plan, "1234567", "2026-11-23")
    front = yaml.safe_load(out.split("---\n")[1])
    assert front["summary"] == "A: quoted title"
    assert front["valid_as_of"] == 1234567
    assert front["owner"] == "rig"
    assert front["sources"] == [f"{SOURCE_REPO}@1234567 {plan.relative_to(tmp_path).as_posix()}"]


@pytest.mark.parametrize("summary", [
    ">-\n  The first line\n  and the second.",
    '"A: title" # editor comment',
    r'"Use\_a nonbreaking space"',
])
def test_envelope_preserves_a_yaml_summary_value(tmp_path, monkeypatch, summary):
    plan = tmp_path / "plan.md"
    header = f"summary: {summary}\n"
    plan.write_text(f"---\n{header}---\n# Heading\n")
    monkeypatch.setattr(pa, "REPO", tmp_path)

    archived = yaml.safe_load(pa.envelope(plan, "abc1234", "2026-11-23").split("---\n")[1])
    assert archived["summary"] == yaml.safe_load(header)["summary"]


def test_envelope_replaces_an_unindented_source_list_with_comments(tmp_path, monkeypatch):
    plan = tmp_path / "plan.md"
    plan.write_text("---\nsources:\n- old.md\n# Second source\n- other.md\nowner: rig\n---\n# Heading\n")
    monkeypatch.setattr(pa, "REPO", tmp_path)

    archived = yaml.safe_load(pa.envelope(plan, "abc1234", "2026-11-23").split("---\n")[1])
    assert archived["sources"] == [f"{SOURCE_REPO}@abc1234 plan.md"]
    assert archived["owner"] == "rig"


def _prepare_batch(tmp_path, monkeypatch, rels):
    monkeypatch.setattr(pa, "REPO", tmp_path)
    monkeypatch.setattr(pa, "PLANS", _plans_dir(tmp_path))
    wiki = tmp_path / "wiki"
    (wiki / pa.COLLECTION).mkdir(parents=True)
    (wiki / "operations/migrations").mkdir(parents=True)
    monkeypatch.setattr(pa, "WIKI", wiki)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", *rels], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                    "commit", "-qm", "plans"], cwd=tmp_path, check=True)
    return wiki


@pytest.mark.parametrize("command", ["archive", "retire"])
def test_batch_keeps_links_between_plans_from_different_directories(tmp_path, monkeypatch, command):
    plans = _plans_dir(tmp_path)
    suffix = "current" if command == "retire" else "2026-01-01"
    src = plans / "sub" / f"lead-{suffix}.md"
    dst = plans / f"design-{suffix}.md"
    src.parent.mkdir(parents=True)
    dst.write_text("# Design\n")
    src.write_text(f"See [design](../{dst.name}#state).\n")
    rels = [p.relative_to(tmp_path).as_posix() for p in (src, dst)]
    wiki = _prepare_batch(tmp_path, monkeypatch, rels)
    if command == "retire":
        assert pa.retire(rels) == 0
    else:
        assert pa.archive([{"path": r, "archive": True, "lines": 1, "quiet_days": 8} for r in rels]) == 0
    assert f"[design]({dst.name}#state)" in (wiki / pa.COLLECTION / src.name).read_text()


@pytest.mark.parametrize("command", ["archive", "retire"])
@pytest.mark.parametrize("collision", ["existing", "same_batch"])
def test_colliding_wiki_filenames_leave_entire_batch_in_place(tmp_path, monkeypatch, command, collision, capsys):
    plans = _plans_dir(tmp_path)
    suffix = "current" if command == "retire" else "2026-01-01"
    first = plans / (f"lead-{suffix}.md" if collision == "same_batch" else f"other-{suffix}.md")
    second = plans / "sub" / f"lead-{suffix}.md"
    second.parent.mkdir(parents=True)
    first.write_text("# First plan\n")
    second.write_text("# Second plan\n")
    rels = [p.relative_to(tmp_path).as_posix() for p in (first, second)]
    wiki = _prepare_batch(tmp_path, monkeypatch, rels)
    destination = wiki / pa.COLLECTION / second.name
    if collision == "existing":
        destination.write_text("# Previously archived plan\n")

    if command == "retire":
        rc = pa.retire(rels)
    else:
        rc = pa.archive([{"path": r, "archive": True, "lines": 1, "quiet_days": 8} for r in rels])

    assert rc != 0
    assert second.name in capsys.readouterr().err
    assert first.is_file() and second.is_file()
    if collision == "existing":
        assert destination.read_text() == "# Previously archived plan\n"
        assert not (destination.parent / first.name).exists()
    else:
        assert not destination.exists()
    assert not list((wiki / "operations/migrations").iterdir())


def test_referrers_matches_plan_stem_literally(tmp_path, monkeypatch):
    """Plan stems containing regex metacharacters must match literally, not as git grep regexes."""
    plans = _plans_dir(tmp_path)
    docs = tmp_path / "docs"
    plans.mkdir(parents=True)
    docs.mkdir(parents=True)
    dotted = plans / "2026-11-01-v2.0-plan.md"
    bracketed = plans / "2026-11-01-[wip-plan.md"
    dotted.write_text("# Dotted\n")
    bracketed.write_text("# Bracketed\n")
    (plans / "sibling.md").write_text("2026-11-01-v2.0-plan 2026-11-01-[wip-plan\n")
    (docs / "similar.md").write_text("See 2026-11-01-v2X0-plan.\n")
    (docs / "exact.md").write_text("See 2026-11-01-v2.0-plan.\n")
    (docs / "bracketed.md").write_text("See 2026-11-01-[wip-plan.\n")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                    "commit", "-qm", "plans"], cwd=tmp_path, check=True)
    monkeypatch.setattr(pa, "REPO", tmp_path)
    monkeypatch.setattr(pa, "PLANS", plans)

    assert pa.referrers(dotted) == ["docs/exact.md"]
    assert pa.referrers(bracketed) == ["docs/bracketed.md"]
