"""What the script tests share: import paths, a clean environment, a scratch log root and one palette fixture.

    uvx --python 3.12 --with-requirements scripts/tests/requirements.txt pytest -q scripts/tests/

or just `scripts/check tests`, which does that for you.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Git exports its repository variables to hooks and `git bisect run` steps.
# With them set, a test that builds a scratch repository (`git init`, `git
# add`, `git update-ref`) acts on the repository they name instead, and can
# rewrite its config. No test here needs them: drop them before any runs.
GIT_LOCATION = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_PREFIX", "GIT_NAMESPACE")
for _name in GIT_LOCATION:
    os.environ.pop(_name, None)

# The rig's power marker (~/tatbot-logs/rig/state.json) is live fleet state on
# the node running the suite, and every CLI test spawns `tatbot` with a copy of
# this environment: with the rig asleep, its gate would answer before the one
# under test. No test here may see the real one; the tests of the marker set their own.
os.environ["TATBOT_RIG_STATE"] = "/nonexistent/tatbot-rig-state.json"

# The suite's one path setup: test modules import repo modules by bare name.
# The ROS build roots are here for their pure modules, which need no ROS install.
_repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_repo_root / "scripts" / "lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()
for _root in ("python/tatbot_contracts/src", "python/tatbot_art/src", "ros/tatbot_bridge", "ros/tatbot_ink",
              "ros/tatbot_motion", "ros/tatbot_description", "ros/tatbot_session", "ros/tatbot_calib"):
    sys.path.insert(0, str(_repo_root / _root))

# A public checkout has no fiducial inventory of its own, so the tests read the
# synthetic example. Runtime never substitutes an example for measured data.
if not (_repo_root / "config/fiducials.json").is_file():
    os.environ.setdefault("TATBOT_FIDUCIAL_CONFIG", str(_repo_root / "config/examples/fiducials.json"))

# Tests of public code that read a file only the deployment has. Release validation accepts these two skip
# reasons by their text: keep the wording.
NEEDS_PRIVATE_FILE = {
    "test_a_shade_artwork_compiles_to_strokes_that_fade": "config/sim2/tools/lutin-3rl-bugpin.yaml",
    "test_the_offset_fill_separates_without_dbv3_and_draws_each_ink_with_its_cartridge":
        "config/sim2/tools/lutin-11rl-wormhole.yaml",
    "test_separate_plans_the_brief_at_its_width": "config/workspace.yaml",
    "test_bundled_native_acquisition_keeps_source_recipe_pen_and_traversal": "config/workspace.yaml",
}


def pytest_collection_modifyitems(items):
    for item in items:
        path = NEEDS_PRIVATE_FILE.get(item.name.split("[")[0])
        if path and not (_repo_root / path).is_file():
            item.add_marker(pytest.mark.skip(reason=f"needs a measured touch-off ({path})" if path == "config/workspace.yaml"
                                             else f"needs files a public checkout omits ({path})"))


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """The light profile installs no OpenCV: a module that needs it is a named skip there and an error elsewhere."""
    report = yield
    light = os.environ.get("TATBOT_TEST_PROFILE") == "light"
    if light and report.failed and "No module named 'cv2'" in report.longreprtext:
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, "Skipped: cv2 is not in the light profile")
    return report


_OWNED_LOG_ROOT = "_TATBOT_TEST_LOG_ROOT"


def pytest_configure(config) -> None:
    # A test that drives a real script would write its run log to ~/tatbot-logs.
    # Every pytest process gets its own root; a worker inherits the controller's
    # environment, so it makes another.
    if not os.environ.get("TATBOT_LOG_ROOT") or os.environ.get(_OWNED_LOG_ROOT):
        worker = getattr(config, "workerinput", {}).get("workerid", "main")
        root = tempfile.mkdtemp(prefix=f"tatbot-test-logs-{worker}-")
        os.environ["TATBOT_LOG_ROOT"] = root
        os.environ[_OWNED_LOG_ROOT] = "1"
        config.add_cleanup(lambda: shutil.rmtree(root, ignore_errors=True))


@pytest.fixture
def ink_compile_repo(tmp_path):
    """A compiler checkout with the public ink profiles and a two-cap test palette."""
    root = tmp_path / "compiler"
    config = root / "config"
    config.mkdir(parents=True)
    for name in ("inks.yaml", "substrates.yaml", "tools"):
        (config / name).symlink_to(_repo_root / "config" / name)
    (root / "ros").symlink_to(_repo_root / "ros")
    (config / "palette.yaml").write_text(   # block style: ink_spec's reader takes no flow maps
        "slots:\n  inkcap_large_2: {}\n  inkcap_medium_1: {}\n  rinse_cup:\n    station: rinse\n"
    )
    return root
