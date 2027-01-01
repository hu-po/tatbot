"""python/tatbot_art bundle: a drawn separation as its acquired layers, inks, program and render."""
import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import tatbot_ink
from tatbot_art import acquire, bundle
from tatbot_art.inks import load_catalog
from tatbot_contracts.artwork import freeze_artwork
from tatbot_contracts.paths import freeze_program

ADAPTER = "dbv3-batik-paths/1"
CANVAS = (0.02, 0.024)


def _artwork(ink: str, rgb, paths, k: int) -> dict:
    elements = [{"id": f"p{j}", "kind": "path", "closed": False, "fill": False, "width_m": 0.0006, "deposition": 1,
                 "points_m": [list(map(float, p)) for p in pts]} for j, pts in enumerate(paths)]
    geometry = {"canvas_m": {"width": CANVAS[0], "height": CANVAS[1]}, "inks": [{"id": ink, "color_srgb": rgb}],
                "layers": [{"id": "layer-1", "ink_id": ink, "elements": elements}], "negative_space_masks": []}
    program = freeze_program(geometry, source_sha256=f"{k}" * 64, name=f"layer-{k}", adapter=ADAPTER)[0]
    return freeze_artwork(program, name=f"layer-{k}", source={
        "kind": "generated", "identifier": f"layer-{k}", "license": None, "attribution": "test",
        "generation": {"prompt": "a test", "model": None, "model_revision": None, "seed": None, "tracing": "test"}},
        conversion={"adapter": ADAPTER, "recipe_sha256": f"{k + 4}" * 64, "chord_error_m": 0.000005})


def _separation(root: Path, did="gx-1", *, drawn=True, line=None) -> Path:
    """A drawn separation as `tatbot art separate` leaves it: jobs, their acquisitions, inks.yaml, report."""
    sep = root / "separations" / did
    layers = [("bright_red", "solid", [[(0.004, 0.004), (0.016, 0.004), (0.016, 0.02)]], [0.98, 0.31, 0.2]),
              ("true_black", "solid", [[(0.002, 0.002), (0.018, 0.022)], [(0.018, 0.002), (0.002, 0.022)]],
               [0.24, 0.24, 0.25])]
    report_layers, pairs = [], []
    for k, (ink, fill, paths, rgb) in enumerate(layers):
        job = sep / "jobs" / f"gx-1-{k:02d}-{ink.replace('_', '-')}-{fill}"
        job.mkdir(parents=True)
        (job / "job.json").write_text(json.dumps({"job": k}) + "\n")
        acq = sep / "acq" / f"{job.name}-{hashlib.sha256((job / 'job.json').read_bytes()).hexdigest()[:8]}"
        acq.mkdir(parents=True)
        (acq / "artwork.json").write_text(json.dumps(_artwork(ink.replace("_", "-"), rgb, paths, k + 1)) + "\n")
        report_layers.append({"job": job.name, "ink": ink, "fill": fill, "angle_deg": 45.0, "area_mm2": 1.0})
        pairs.append((SimpleNamespace(ink_id=ink), acq / "artwork.json"))
    stale = sep / "acq" / "gx-1-00-bright-red-solid-00000000"   # a source's copy a fill study keeps beside its own
    stale.mkdir()
    (stale / "artwork.json").write_text("{}\n")
    line = line or {"true_black": 30, "bright_red": 10}
    acquire.inks_file(sep / "inks.yaml", pairs, line, "lutin-3rl-bugpin")
    report = {"schema": "tatbot.art-separation/1", "image": f"/corpus/flow/gx/{did.split('~')[0]}.jpg",
              "image_sha256": "c" * 64, "generation": {"prompt": "a test", "model": "test"}, "style": "geometric",
              "solid_fill": None, "canvas_mm": [CANVAS[0] * 1000, CANVAS[1] * 1000], "px_per_mm": 10.0,
              "inks": {"bright_red": {"source": "vendor-photo"}, "true_black": {"source": "vendor-photo"}},
              "weakest_source": "vendor-photo", "layers": report_layers, "refused": [],
              "line_mm": line}
    if drawn:
        report.update({"time": {"minutes": 1.0}, "fidelity": {"vs_target": {"mean": 5.0}}})
    (sep / "separation.json").write_text(json.dumps(report) + "\n")
    return sep


def _compile(artworks, inks, out, extra, *, repo):
    """`tatbot ros compile` in process, with the arguments the bundle passes it."""
    out.mkdir(parents=True, exist_ok=True)
    at_m = [float(v) / 1000 for a in extra if a.startswith("--at=") for v in a[5:].split(",")]
    program = tatbot_ink.compile(list(artworks), repo=repo, inks_path=inks, at_m=at_m)
    tatbot_ink.write_program(program, out / "program.json")
    return program["stats"]


@pytest.fixture
def compile_bundle(ink_compile_repo):
    return partial(_compile, repo=ink_compile_repo)


def _strokes(program):
    return [(op["resource_id"], op["points_m"]) for op in program["ops"] if op["op"] == "stroke"]


def test_bundle_carries_each_layer_and_draws_what_the_separation_drew(tmp_path, compile_bundle, ink_compile_repo):
    pytest.importorskip("PIL")
    sep = _separation(tmp_path)
    out = tmp_path / "out" / "gx-1"
    result = bundle.build(sep, out, load_catalog(), compile_bundle)
    assert not (out / "design.json").exists()
    for lay, row in zip(bundle.layers(sep), result["layers"], strict=True):
        # the frozen records travel byte for byte, so inks.yaml still binds them
        assert (out / row["file"]).read_bytes() == lay["path"].read_bytes()
        assert row["artwork_sha256"] == json.loads(lay["path"].read_text())["content_sha256"]
    layered = tatbot_ink.compile([lay["path"] for lay in bundle.layers(sep)], repo=ink_compile_repo, inks_path=sep / "inks.yaml")
    program = json.loads((out / "program" / "program.json").read_text())
    assert _strokes(program) == _strokes(layered)
    assert "set" not in result and [i["cap"] for i in result["inks"]] == ["inkcap_large_2", "inkcap_medium_1"]
    assert result["time"]["minutes"] > 0 and result["compile"]["strokes"] == len(_strokes(program))
    assert (out / "render.png").exists() and result["substrate"] == {"inks": "silicon_skin", "render": "silicone",
                                                                     "spread_mm": 0.0}
    for name, digest in result["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
