"""Collection guard: the suite must run from a bare clone on any node.

Collection reports modules missing import dependencies and skips modules or
individual tests that require absent deployment files.

Install the full set to run everything (see `scripts/tests/requirements.txt`):

    uvx --python 3.12 --with-requirements scripts/tests/requirements.txt pytest -q scripts/tests/

or just `scripts/check tests`, which does that for you.
"""

from __future__ import annotations

import json
import os
import sys
from functools import cache
from importlib.util import find_spec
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

# The suite's one path setup. Test modules import repo modules by bare name
# (`import pen_path`), which needs every script root on sys.path; pytest
# loads this conftest before any of them, so no test file carries its own
# sys.path arithmetic. scripts/lib itself has to be found by hand, once.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()
_repo_root = Path(__file__).resolve().parents[2]
# These ROS build roots provide pure compiler/geometry libraries to root tests;
# loading their submitted source needs neither a ROS install nor an executor
# (tatbot_session for its pure modules only: inspect's wrist camera, not its nodes).
_SOURCE_ROOTS = [
    _repo_root / "python/tatbot_contracts/src",
    _repo_root / "python/tatbot_art/src",
    *(_repo_root / "ros" / name for name in ("tatbot_ink", "tatbot_motion", "tatbot_description", "tatbot_session")),
]
for root in _SOURCE_ROOTS:
    sys.path.insert(0, str(root))

# Every import a test module needs at collection time is read from its source,
# transitively through the repo's own modules (scripts/lib, scripts/vision, the
# python/ roots ...), and checked with find_spec. A hand-kept table lived here
# before: it had to be edited for every new test module, and three modules added
# in one afternoon were not, so the light profile failed collection on `yaml`
# and `cv2` for tests that had nothing to do with either. Derived, it cannot go
# stale. Imports inside `try:` and `if TYPE_CHECKING:` are not collection
# requirements and are not counted.
_SEARCH_ROOTS = [
    _repo_root / "scripts" / "tests",
    _repo_root / "scripts" / "lib",
    _repo_root / "scripts" / "vision",
    _repo_root / "scripts",
    *sorted((_repo_root / "python").glob("*/src")),
    *_SOURCE_ROOTS,
]


@cache
def _resolve_repo_module(name: str, here: Path | None = None) -> Path | None:
    """The repo file `import name` would load, searching the roots tests add to sys.path.

    A directory without `__init__.py` (scripts/lib is one) is a namespace
    package and resolves to itself; only files are read for further imports.
    """
    parts = name.split(".")
    roots = ([here] if here else []) + _SEARCH_ROOTS
    for root in roots:
        # Walk the dotted path as far as it names modules; a trailing segment
        # that is a symbol rather than a module resolves to its package.
        found = None
        base = root
        for part in parts:
            if (base / f"{part}.py").is_file():
                found = base / f"{part}.py"
            elif (base / part / "__init__.py").is_file():
                found = base / part / "__init__.py"
            elif (base / part).is_dir() and any((base / part).glob("*.py")):
                found = base / part
            else:
                break
            base = base / part
        if found is not None:
            return found
    return None


@cache
def _top_level_imports(path: Path) -> list[tuple[str, int]]:
    """(name, level) for each import that runs when the module is loaded."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[str, int]] = []

    def walk(stmts):
        for node in stmts:
            if isinstance(node, ast.Import):
                out.extend((alias.name, 0) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    for alias in node.names:
                        out.append(((node.module + "." if node.module else "") + alias.name, node.level))
                else:
                    out.extend((f"{node.module}.{alias.name}", 0) for alias in node.names)
            elif isinstance(node, ast.If):
                if "TYPE_CHECKING" not in ast.dump(node.test):
                    walk(node.body)
                walk(node.orelse)
            elif isinstance(node, (ast.With, ast.For, ast.While)):
                walk(node.body)
            # ast.Try: a guarded import is optional by construction.
            # Function and class bodies run later than collection.

    walk(tree.body)
    return out


def _collection_imports(path: Path, seen: set[Path]) -> set[str]:
    """Third-party top-level modules `path` imports when loaded, through repo modules."""
    if path in seen:
        return set()
    seen.add(path)
    needed: set[str] = set()
    for name, level in _top_level_imports(path):
        if level:
            pkg = path.parent
            for _ in range(level - 1):
                pkg = pkg.parent
            target = _resolve_repo_module(name, pkg)
            if target is not None and target.is_file():
                needed |= _collection_imports(target, seen)
            continue
        top = name.split(".")[0]
        if top in sys.stdlib_module_names or top == "pytest":
            continue
        target = _resolve_repo_module(name)
        if target is None:
            needed.add(top)
        elif target.is_file():
            needed |= _collection_imports(target, seen)
    return needed


def _runtime_imports(path: Path) -> set[str]:
    """Modules a test declares with `pytest.importorskip(...)` anywhere in its body.

    Those are run-time needs -- the test skips itself, one at a time, with a
    reason -- but a profile that promises full coverage must still install them.
    """
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "importorskip"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    # A repo module skipped this way is private tooling absent from the public
    # export, not a dependency any profile installs.
    return {name.split(".")[0] for name in names if _resolve_repo_module(name) is None}


def _absent(mods) -> list[str]:
    return [m for m in mods if find_spec(m) is None]


_TEST_MODULES = sorted(Path(__file__).resolve().parent.glob("test_*.py"))
_COLLECTION_IMPORTS = {path.stem: _collection_imports(path, set()) for path in _TEST_MODULES}
_RUNTIME_IMPORTS = {path.stem: _runtime_imports(path) for path in _TEST_MODULES}
# Shared imports recur across test modules. Cache only this discovery pass:
# tests can create files or change search roots after collection.
_top_level_imports.cache_clear()
_resolve_repo_module.cache_clear()

_missing = {stem: absent for stem, mods in _COLLECTION_IMPORTS.items() if (absent := _absent(sorted(mods)))}

collect_ignore = [f"{stem}.py" for stem in _missing]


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


@pytest.fixture
def capped_palette_repo(tmp_path):
    """A synthetic ink palette with matching pocket floors and a separate rinse cup."""
    import xml.etree.ElementTree as ET

    import yaml

    root = tmp_path / "capped-palette"
    config, urdf = root / "config", root / "urdf"
    config.mkdir(parents=True)
    urdf.mkdir()
    palette = yaml.safe_load((_repo_root / "config/examples/palette.yaml").read_text())
    palette["sizes"]["large"]["seat_m"] = 0.002
    palette["sizes"]["medium"] = {**palette["sizes"]["small"], "product": "example 11 mm ink cap",
                                  "diameter_m": 0.011, "capacity_ul": 746.13}
    pockets = [
        ("large", 1, "-0.01 -0.13 -0.007"),
        ("large", 2, "-0.01 -0.10 -0.007"),
        ("large", 3, "-0.01 -0.07 -0.007"),
        ("medium", 1, "0.02 -0.13 -0.004"),
        ("medium", 4, "0.02 -0.07 -0.004"),
        ("small", 1, "0.04 -0.13 -0.004"),
    ]
    slots = {}
    robot = ET.Element("robot", name="test_palette")
    ET.SubElement(robot, "link", name="palette_root")
    for size, number, xyz in pockets:
        name = f"inkcap_{size}_{number}"
        slots[name] = {"size": size}
        ET.SubElement(robot, "link", name=name)
        joint = ET.SubElement(robot, "joint", name=f"{name}_joint", type="fixed")
        ET.SubElement(joint, "parent", link="palette_root")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "origin", xyz=xyz)
    slots["rinse_cup"] = {"size": "small", "station": "rinse"}
    palette["slots"] = slots
    ET.ElementTree(robot).write(urdf / "palette.urdf")
    (urdf / "rinse.urdf").symlink_to(_repo_root / "urdf/rinse.urdf")
    (config / "palette.yaml").write_text(yaml.safe_dump(palette, sort_keys=False))
    (config / "palette_load.yaml").write_text("# palette_load.yaml — test contents\nschema_version: 1\nslots: {}\n")
    (config / "inks.yaml").symlink_to(_repo_root / "config/inks.yaml")
    import palette_fit

    (config / "palette_geometry.json").write_text(json.dumps({"schema_version": 3, "palettes": {"test_palette": {
        "urdf": "urdf/palette.urdf", "frame": "palette_root", "cad_design": "", "serves": [],
        "relay": {"role": "station", "estop": "usb", "probe": "usb", "probe_touched": "low", "machine": None,
                  "camera": False}}}}))
    palette_fit.fit(root, "test_palette")   # in tmp_path/calib, as the ROS owner's beside its repo
    return root


# --- deployment-configured tests --------------------------------------------
# Some modules exercise behaviour that only exists once a deployment has been
# described: its fleet (config/nodes.json), its hardware profile, its measured
# arm goldens, its ink/palette inventory. A public checkout has none of those,
# and a test that cannot run is a SKIP, not a failure — the same contract
# scripts/check keeps for a node that lacks a toolchain.
DEPLOYMENT_FILES: dict[str, tuple[str, ...]] = {}   # none now: such modules stay out of the export

_unconfigured = {
    stem: absent
    for stem, files in DEPLOYMENT_FILES.items()
    if (absent := [f for f in files if not (_repo_root / f).is_file()])
}
collect_ignore += [f"{stem}.py" for stem in _unconfigured]

# --- fleet-dependent tests --------------------------------------------------
# Most of the CLI suite is about grammar, gates, tiers and refusals, and runs
# anywhere. These exercise node routing, ssh targets or profile addresses, so
# they need config/nodes.json. Named explicitly: a new fleet test that forgets
# to list itself fails loudly in a public checkout rather than skipping
# silently, which is the right direction for that mistake.
NEEDS_FLEET = {
    "test_dashdash_passthrough_reaches_the_launcher_untouched",
    "test_hop_carries_autonomous_motion_over_a_tty",
    "test_hop_refuses_a_node_without_a_checkout",
    "test_hop_uses_the_canonical_ssh_target_and_no_hop",
    "test_hostname_alias_resolves_to_the_node_name",
    "test_inkgen_role_auto_hop_and_sync",
    "test_live_cockpit_requires_viewer_role_and_passes_flags",
    "test_viewer_view_streams_locally",
    "test_offline_verbs_run_anywhere",
    "test_remote_motion_json_refusal_is_one_object_before_any_exec",
    "test_tool_from_environment_is_accepted",
    "test_unknown_on_node_is_exit_2",
    "test_uv_setup_and_remote_native_effects_are_visible_in_plans",
    "test_wrong_node_is_exit_4_with_the_on_form",
}


# Verbs whose backing scripts are private (such as fleet deploy) do not
# exist in a public checkout, and the CLI hides them there on purpose. Tests
# that assert those verbs, read private CLI bookkeeping, or read one measured
# file the rest of their module does not need, only make sense where it exists.
NEEDS_PRIVATE_TOOLING: dict[str, tuple[str, ...]] = {
    "test_service_passes_an_exact_sensor_selection_before_running_capture": ("scripts/fleet_service.sh",),
    "test_live_manifest_puts_both_wrist_cameras_on_the_xarm_under_one_owner": ("rust/visiond/config/vision.toml",),
    # These shade or fill with a cartridge's needle layout: round liner or magnum is in the simulator's private tool
    # file (named here), and the layout's geometry in its private package (python/tatbot_site, needle/groups.py).
    "test_cli_shade_writes_a_render_a_preview_program_and_a_report": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_a_shade_artwork_compiles_to_strokes_that_rise_as_they_fade": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_the_offset_fill_separates_without_dbv3_and_draws_each_ink_with_its_cartridge": ("config/sim2/tools/lutin-11rl-wormhole.yaml",),
    "test_offset_solid_fill_cli_and_pipeline_wire_through_without_dbv3": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_a_negative_overlap_separates_for_the_dark_ink_first_with_a_gap_and_compiles_in_that_order": ("config/sim2/tools/lutin-11rl-wormhole.yaml",),
    "test_each_cartridge_lays_its_own_mark": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_whips_begin_dark_fade_out_and_follow_the_tone": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_a_pendulum_is_one_zigzag_lifted_at_its_light_turns_and_faster_than_whips": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_a_magnum_shades_across_its_row_in_square_swaths": ("config/sim2/tools/lutin-9m-ex.yaml",),
    "test_a_magnum_lays_no_offset_fill": ("config/sim2/tools/lutin-11rl-wormhole.yaml",),
    "test_offset_plan_refuses_unknown_or_non_positive_pitch": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_pendulum_joins_within_shaded_patches_up_to_the_join_distance": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_shade_freezes_a_heading_that_rounds_to_zero": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_shade_refuses_non_positive_pitch_or_rise": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_simplify_with_zero_tolerance_keeps_interior_deposition_changes": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_zero_tolerance_ramps_freeze_as_acquired_artwork": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_descent_angle_and_generate_handle_one_pixel_strip_tone_arrays": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_full_strength_magnum_whips_compile_with_the_acquired_pen_binding": ("config/sim2/tools/lutin-9m-ex.yaml",),
    "test_shade_artwork_records_the_catalogue_ink_colour": ("config/sim2/tools/lutin-3rl-bugpin.yaml",),
    "test_the_probe_modules_tags_are_its_inventory_targets_and_turn_with_it": ("config/fiducials.json",),
}

# These compare generated paths or compiled constants with the deployment's
# measured touch-off. The example workspace is intentionally not substituted:
# doing that would turn placeholder geometry into apparent qualification.
NEEDS_WORKSPACE = {
    "test_bundled_native_acquisition_keeps_source_recipe_pen_and_traversal",
    # The art and lab tests below place, fit or compile a design on the deployment's measured page.
    "test_separate_plans_the_brief_at_its_width",
    "test_separating_stock_art_after_generated_art_drops_the_previous_prompt",
    "test_plan_without_dbv3_writes_target_jobs_and_report",
    "test_a_brief_with_several_placements_separates_each_in_drawing_order",
    "test_one_failing_placement_does_not_stop_the_rest",
    "test_a_design_past_the_page_is_refused_before_dbv3_and_leaves_its_report",
    "test_the_entry_point_reaches_the_page_check",
    "test_planning_past_the_page_only_says_so",
    "test_separate_fits_a_design_to_the_frame",
    "test_separate_with_no_drawable_layers_plans_only_without_app_and_refuses_build",
    "test_tiles_separates_a_tile_round_into_the_corpus_at_the_tile",
    "test_tiles_takes_named_designs_and_lists_one_that_fails",
    "test_offset_settings_are_refused_without_the_offset_fill",
    # These resolve the stack's checkout, which is found by its measured page.
    "test_tip_follows_the_pen_axis_and_a_run_gives_back_its_own_gauge_tip",
}

_no_fleet = not (_repo_root / "config" / "nodes.json").is_file()
_no_workspace = not (_repo_root / "config" / "workspace.yaml").is_file()
_missing_tooling = {
    name: [path for path in paths if not (_repo_root / path).is_file()]
    for name, paths in NEEDS_PRIVATE_TOOLING.items()
}
_missing_tooling = {name: paths for name, paths in _missing_tooling.items() if paths}


def pytest_collection_modifyitems(config, items):
    fleet_skip = pytest.mark.skip(reason="needs a described fleet (config/nodes.json)")
    workspace_skip = pytest.mark.skip(reason="needs a measured touch-off (config/workspace.yaml)")
    for item in items:
        name = item.name.split("[")[0]
        if _no_fleet and name in NEEDS_FLEET:
            item.add_marker(fleet_skip)
        elif name in _missing_tooling:
            missing = ", ".join(_missing_tooling[name])
            item.add_marker(pytest.mark.skip(reason=f"needs files a public checkout omits ({missing})"))
        elif _no_workspace and name in NEEDS_WORKSPACE:
            item.add_marker(workspace_skip)



# Fiducial tests parse an inventory; the deployment's own (config/fiducials.json)
# is not in a public checkout, so fall back to the synthetic example. This is a
# TEST-ONLY fallback: runtime never substitutes an example for measured data.
_repo = Path(__file__).resolve().parents[2]
if not (_repo / "config" / "fiducials.json").is_file():
    os.environ.setdefault(
        "TATBOT_FIDUCIAL_CONFIG", str(_repo / "config" / "examples" / "fiducials.json"))

# The rig's power marker (~/tatbot-logs/rig/state.json) is live fleet state on
# the node running the suite, and every CLI test spawns `tatbot` with a copy of
# this environment. With the rig asleep, the rig gate answered first — exit 5,
# "tatbot rig wake" — where 16 tests expected the estop, profile or tool gate
# they were exercising, and the suite went red overnight and green at breakfast.
# Point the marker at a path that does not exist: no test here may see the
# real one, and the tests OF the marker (test_cli_rig) set their own.
os.environ["TATBOT_RIG_STATE"] = "/nonexistent/tatbot-rig-state.json"



def pytest_report_header(config) -> str | None:
    """Name what was not checked, so a green run is never mistaken for a full one."""
    def selected(stem):
        target = _repo_root / "scripts" / "tests" / f"{stem}.py"
        return any(
            (path := Path(arg.split("::", 1)[0]).resolve()) == target or path in target.parents
            for arg in config.args
        )

    missing = {stem: deps for stem, deps in _missing.items() if selected(stem)}
    unconfigured = {stem: files for stem, files in _unconfigured.items() if selected(stem)}
    lines = []
    if unconfigured:
        files = sorted({f for absent in unconfigured.values() for f in absent})
        lines.append(
            f"tatbot: skipping {len(unconfigured)} module(s) that need a configured "
            f"deployment ({', '.join(files)}) -- see config/examples/")
    if _no_fleet:
        lines.append(f"tatbot: skipping {len(NEEDS_FLEET)} item(s) that need config/nodes.json")
    if _missing_tooling:
        files = sorted({f for absent in _missing_tooling.values() for f in absent})
        lines.append(
            f"tatbot: skipping {len(_missing_tooling)} item(s) for omitted deployment tooling "
            f"({', '.join(files)})")
    if _no_workspace:
        lines.append(
            f"tatbot: skipping {len(NEEDS_WORKSPACE)} item(s) that compare measured touch-off geometry")
    if not missing:
        return "\n".join(lines) or None
    by_dep: dict[str, list[str]] = {}
    for stem, mods in sorted(missing.items()):
        for mod in mods:
            by_dep.setdefault(mod, []).append(stem)
    parts = [f"{mod} ({len(stems)})" for mod, stems in sorted(by_dep.items())]
    lines.append(f"tatbot: skipping {len(missing)} module(s), missing {', '.join(parts)}"
                 " -- see scripts/tests/requirements.txt")
    return "\n".join(lines)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Quiet pytest runs still disclose modules omitted during collection."""
    report = pytest_report_header(config)
    if report:
        for line in report.splitlines():
            terminalreporter.write_line(line)
    for line in _budget_lines():
        terminalreporter.write_line(line)


_OWNED_LOG_ROOT = "_TATBOT_TEST_LOG_ROOT"


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", "slow: over the per-test budget; the fast tier (bare scripts/check) skips it")
    # Tests that drive real scripts (the calibration driver, the run-log
    # writers) land in log_root() unless they set TATBOT_LOG_ROOT themselves.
    # On a rig that is ~/tatbot-logs: shared by every worker of a parallel run
    # and by concurrent runs, and the calibration solve lock there made two
    # runs fail each other (2026-09-16). Every pytest process gets its own
    # root; a worker re-derives one because it inherits the controller's.
    if not os.environ.get("TATBOT_LOG_ROOT") or os.environ.get(_OWNED_LOG_ROOT):
        import shutil
        import tempfile

        worker = getattr(config, "workerinput", {}).get("workerid", "main")
        root = tempfile.mkdtemp(prefix=f"tatbot-test-logs-{worker}-")
        os.environ["TATBOT_LOG_ROOT"] = root
        os.environ[_OWNED_LOG_ROOT] = "1"
        config.add_cleanup(lambda: shutil.rmtree(root, ignore_errors=True))


def pytest_sessionstart(session) -> None:
    """A named profile must install its required dependencies, or fail."""
    profile = os.environ.get("TATBOT_TEST_PROFILE")
    if profile == "offline":
        required = set().union(*_COLLECTION_IMPORTS.values(), *_RUNTIME_IMPORTS.values())
    elif profile == "light":
        required = {"numpy", "scipy"}
    elif profile is None:
        return
    else:
        raise pytest.UsageError(f"Unknown TATBOT_TEST_PROFILE: {profile}")
    missing = _absent(sorted(required))
    if missing:
        raise pytest.UsageError(f"{profile} profile missing required dependencies: {', '.join(missing)}")


# --- per-test time budget ---------------------------------------------------
# Nothing governed what one test may cost while the suite grew 3.5x in the
# first half of September 2026 (786 -> 2,750 functions), and the default check
# drifted from 7 to 14 minutes without anyone deciding that. Like the
# complexity ratchet, a passing test whose call phase exceeds the budget fails
# the job: mark it `slow` (the fast tier then skips it; --full and CI still
# run it) or make it cheaper. Wall time, measured on the controller only, so
# a parallel run counts each test once -- and inflates it: a 30 s test reads
# ~55 s beside seven busy workers, which is why the budget is 60. TATBOT_TEST_BUDGET_S=0 disables it; scripts/check
# does that on hosted runners, whose shared vCPUs are not this budget's clock.
TEST_BUDGET_S = float(os.environ.get("TATBOT_TEST_BUDGET_S", "60"))
_over_budget: list[tuple[float, str]] = []


def _is_worker(config) -> bool:
    return hasattr(config, "workerinput")


def pytest_runtest_logreport(report) -> None:
    if (TEST_BUDGET_S > 0 and report.when == "call" and report.passed
            and report.duration > TEST_BUDGET_S and "slow" not in report.keywords):
        _over_budget.append((report.duration, report.nodeid))


def _budget_lines() -> list[str]:
    if not _over_budget:
        return []
    lines = [f"tatbot: {len(_over_budget)} passing test(s) over the {TEST_BUDGET_S:.0f} s budget -- "
             "mark @pytest.mark.slow or make cheaper (TATBOT_TEST_BUDGET_S=0 disables):"]
    lines += [f"  {duration:6.1f}s {nodeid}" for duration, nodeid in sorted(_over_budget, reverse=True)]
    return lines


def pytest_sessionfinish(session, exitstatus) -> None:
    if _over_budget and not _is_worker(session.config):
        session.exitstatus = max(int(exitstatus), 1)
