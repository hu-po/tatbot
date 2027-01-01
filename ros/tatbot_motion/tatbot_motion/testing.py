"""What the stack's tests share."""
from __future__ import annotations

from pathlib import Path

from tatbot_description import repo_root


def palette_checkout(directory: Path, revision: str) -> Path:
    """`directory`/repo: this checkout's files linked in, an empty cap load of its own, and the palette `revision`
    fitted the ROS owner's way (palette_fit's record, in `directory`/calib), whatever tool git's seed names."""
    import palette_fit

    source, repo = repo_root(None), Path(directory) / "repo"
    for parent, skip in ((source, {"config"}), (source / "config", {"palette_load.yaml"})):
        into = repo / parent.relative_to(source)
        into.mkdir(parents=True, exist_ok=True)
        for child in parent.iterdir():
            if child.name not in skip and not (into / child.name).exists():
                (into / child.name).symlink_to(child)
    (repo / "config/palette_load.yaml").write_text("schema_version: 1\nutc: null\nslots: {}\n")
    palette_fit.fit(repo, revision, note="test checkout")
    return repo
