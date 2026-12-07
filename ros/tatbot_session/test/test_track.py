"""track.Tracker: the pen tip on the print, read in the wrist's frames and logged into the filter (ros/README.md 4.4,
stencil tracking)."""
import json

import numpy as np
import pytest
from tatbot_session.page_filter import PageFilter
from tatbot_session.track import Tracker, consistently_off

GAUGE = [[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02], [0.0, 0.0]]


def test_a_fit_the_runs_page_cannot_find_is_tried_from_the_overheads(monkeypatch):
    """A sheet slid 50 mm is past the wrist fit's reach from the run's page; the overhead saw where it went."""
    from tatbot_session import track

    def hold_tip(colors, frames, meta, tip_cam, cam_from_page, page, tile, markers=None, axis_cam=None, surface=None,
                 curved=False, near_m=0.0):
        found = cam_from_page[1, 3] > 0.01
        return {"tip_m": [0.0, 0.0, 0.011], "cam_from_print": np.eye(4).tolist(), "markers": 9 if found else 1,
                "ids": list(range(9 if found else 1)), "score": 1.0, "margin": 1.0 if found else 0.1,
                "rms_m": 0.0008, "accepted": found}
    monkeypatch.setattr(track, "_TILE", object())
    monkeypatch.setattr(track.gauge, "measure", lambda *a, **k: object())
    monkeypatch.setattr(track.ins, "hold_tip", hold_tip)
    moved = np.eye(4)
    moved[1, 3] = 0.05
    job = {"bgr": None, "depth": None, "meta": {}, "q": None, "used": np.eye(4), "tip_cam": None, "cal": {},
           "page": {}, "base_from_camera": np.eye(4)}
    assert not track._measure({**job, "overhead": None})["accepted"]
    out = track._measure({**job, "overhead": moved})
    assert out["accepted"] and out["prior"] == "overhead" and out["inliers"] == 9


def test_a_frame_whose_map_keeps_one_marker_is_read_by_its_markers_own_depth(monkeypatch):
    """Run c265 (2026-11-19): a sheet slid 41 mm, and every hover's map, rectified over the page believed, kept 1 marker
    (not accepted) where the frames held 3-6 the holds' own-depth read placed: in-stroke tracking took 0 of 24 and 0
    of 39 readings, and both strokes drew 40 mm off. The tracker reads such a frame as the holds do (lifted_hold)."""
    from tatbot_session import track

    pose = np.eye(4)
    pose[:3, 3] = [0.040, 0.010, 0.15]
    monkeypatch.setattr(track, "_TILE", object())
    monkeypatch.setattr(track.gauge, "measure", lambda *a, **k: object())
    monkeypatch.setattr(track.ins, "hold_tip", lambda *a, **k: {
        "tip_m": [0.0, 0.0, 0.011], "cam_from_print": np.eye(4).tolist(), "markers": 1, "ids": [400], "score": 0.2,
        "margin": 0.0, "rms_m": 0.0008, "accepted": False})
    monkeypatch.setattr(track, "print_read", lambda job, tile=None, markers=None: {"print_fit": [0.0, 0.0, 0.0],
        "print_sol": {"cam_from_print": pose.tolist(), "markers": 5, "ids": [400, 401, 402, 403, 404], "rms_m": 0.0007,
                      "accepted": True, "score": 1.0, "margin": 1.0, "theta_rad": 0.0}})
    job = {"bgr": np.zeros((4, 4, 3)), "depth": np.ones((4, 4)), "meta": {}, "q": None, "used": np.eye(4),
           "tip_cam": np.array([0.0, 0.0, 0.15]), "cal": {}, "page": {}, "base_from_camera": np.eye(4)}
    out = track._measure({**job, "overhead": None})
    assert out["accepted"] and out["lifted"] and out["inliers"] == 5
    assert np.allclose(out["tip_m"][:2], [-0.040, -0.010])
    assert not track._measure({**job, "depth": None, "overhead": None})["accepted"]   # no depth: the map's alone


def test_the_overheads_prior_is_the_runs_page_moved_in_its_own_plane_as_the_sheet_moved():
    """The wrist fit's retry prior: the run's page moved by the sheet's slide since setup that it has not followed
    (ArmExecutor.sheet_slide, in-plane: by the print's markers when kept), never the overhead pose's tilt or height."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    used, slide = np.eye(4), np.eye(4)
    used[:3, 3] = [0.3, 0.0, 0.002]
    slide[:3, 3] = [0.0, 0.047, 0.0]
    tracker.ex = SimpleNamespace(sheet_slide=lambda: slide, slid=np.eye(4))
    np.testing.assert_allclose(tracker._overhead(used)[:3, 3], [0.3, 0.047, 0.002])
    tracker.ex.slid = slide                                              # the page followed it already
    assert tracker._overhead(used) is None
    tracker.ex.slid, slide[:3, 3] = np.eye(4), [0.0, 0.001, 0.0]         # under 2 mm: the same prior
    assert tracker._overhead(used) is None
    tracker.ex.sheet_slide = lambda: None                                # no reading since setup
    assert tracker._overhead(used) is None


def test_a_reading_is_the_print_markers_on_the_gauges_surface(monkeypatch, tmp_path):
    """The tip on the print as the gauge holds read it (inspect.hold_tip), accepted as hold_tip accepts it; no tile,
    no gauge surface or no marker seen is not found, with the reason in the log."""
    from types import SimpleNamespace

    from tatbot_session import track

    surface, seen = object(), {}

    def hold_tip(colors, frames, meta, tip_cam, cam_from_page, page, tile, markers=None, axis_cam=None, surface=None,
                 curved=False, near_m=0.0):
        seen.update(frames=frames, cam_from_page=cam_from_page)
        return None if meta.get("blank") else {"tip_m": [0.001, 0.002, 0.012], "cam_from_print": np.eye(4).tolist(),
                                                "markers": meta["markers"], "ids": list(range(meta["markers"])),
                                                "score": 1.0, "margin": 1.0, "rms_m": 0.0009,
                                                "accepted": meta["markers"] >= 2}
    monkeypatch.setattr(track.gauge, "measure", lambda depth, bgr, meta, cal: surface if depth else None)
    monkeypatch.setattr(track.ins, "hold_tip", hold_tip)
    used = np.eye(4)
    used[0, 3] = 0.3
    job = {"bgr": None, "depth": 1, "meta": {"markers": 7}, "q": None, "used": used, "tip_cam": None, "cal": {},
           "page": {"size_m": [0.111, 0.1575], "clear_m": [0.111, 0.1575]}, "base_from_camera": np.eye(4),
           "overhead": None}
    monkeypatch.setattr(track, "_TILE", None)
    assert track._measure(job)["error"] == "no fiducial-tile print installed for the page"
    monkeypatch.setattr(track, "_TILE", object())
    out = track._measure(job)
    assert out["fit"] == "markers" and out["accepted"] and out["inliers"] == 7 and out["tip_m"][1] == 0.002
    assert seen["frames"] == [surface] and np.allclose(seen["cam_from_page"], used)   # the camera is base here
    assert not track._measure({**job, "meta": {"markers": 1}})["accepted"]
    out = track._measure({**job, "meta": {"blank": True}})
    assert not out.get("fit") and out["error"] == "no marker of the print seen"
    monkeypatch.setattr(track, "print_read", lambda job, markers=None: {"print_none": "no marker of the print read"})
    out = track._measure({**job, "depth": 0})                            # no surface by the tip: not a missing print
    assert not out.get("fit") and out["surface"] is False
    assert out["error"] == "gauge read no surface; no marker of the print read"

    events = []
    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.rigid = PageFilter(), 0.0, [], None
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": events.append(text),
                                 _timed_moves=lambda since: [])
    row = {**track._measure(job), "tip_m": [0.002, 0.001, 0.011]}
    assert tracker._log("s0001", "s0001", np.array([0.002, 0.0]), np.zeros(2), 1.0, row) == "added"
    assert "7 markers, rms 0.90 mm" in events[0] and "+0.00 +1.00 mm from the plan" in events[0]
    assert np.allclose(tracker.field.samples[0][2], [0.002, 0.001])


def _wrist_frame(base_from_print):
    """A wrist frame of the forearm fiducial-tile print (scripts/lib/stencil_tile.py, seed 0) with no pen in view:
    its colour, raw depth and their metadata (the D405's colour and depth one view), the camera's pose; the Tile."""
    import cv2

    pytest.importorskip("PIL")
    import stencil_tile
    from fiducials import stencil
    from tatbot_session import inspect as ins

    ink, record = stencil_tile.build("forearm", 0)
    (ox, oy), (tw, th) = record["tile_origin_in_stencil_mm"], record["tile_mm"]
    print_from_cam = ins.look_at(np.eye(4), (0.005, 0.0), tilt_rad=np.radians(20), azimuth_rad=np.radians(200),
                                 distance_m=0.13)
    v, u = np.mgrid[0:720, 0:1280].astype(float)
    rays = np.stack([(u - 640.0) / 640.0, (v - 360.0) / 640.0, np.ones_like(u)], axis=-1)
    o, d = print_from_cam[:3, 3], rays @ print_from_cam[:3, :3].T
    z = -o[2] / d[..., 2]                                                 # each pixel's depth to the print
    hit = (o[:2] + z[..., None] * d[..., :2]) * 1000
    sx = ((hit[..., 0] + tw / 2 + ox) * stencil_tile.PPM - 0.5).astype(np.float32)
    sy = ((th / 2 - hit[..., 1] + oy) * stencil_tile.PPM - 0.5).astype(np.float32)
    grey = (90 + cv2.remap(ink, sx, sy, cv2.INTER_AREA, borderValue=255).astype(np.float32) * 110 / 255).astype(np.uint8)
    meta = {"depth_units_m": 1e-4, "intrinsics": {"fx": 640.0, "fy": 640.0, "ppx": 640.0, "ppy": 360.0},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0] * 3},
            "color_intrinsics": {"k": [[640.0, 0, 640.0], [0, 640.0, 360.0], [0, 0, 1]], "coeffs": [0.0] * 5}}
    return {"bgr": np.dstack([grey] * 3), "depth": np.round(z / 1e-4).astype(np.uint16), "meta": meta,
            "base_from_camera": base_from_print @ print_from_cam}, stencil.tile(record)


def test_a_frame_whose_gauge_read_no_surface_still_reads_the_print_on_its_own_depth(monkeypatch):
    """Hovering 6 mm over a forearm print (2026-10-19) the gauge read no pen or no surface by the tip in 43 of 61
    unread readings, each logged as no marker of the print seen. The print's markers lifted by the frame's own depth
    (print_read) still place it on the page in use, here 3 mm, -2 mm and 2 deg from it, and the camera's FK pose 1 cm
    off along the page's normal (the hovers' read) moves nothing."""
    from tatbot_session import gauge, track
    from tatbot_session import inspect as ins

    used = ins.rpy_matrix([0.32, 0.05, 0.03], [0.02, -0.01, -1.5])
    moved = ins.correction_matrix(0.003, -0.002, np.radians(2.0))
    frame, tile = _wrist_frame(used @ moved)
    monkeypatch.setattr(track, "_TILE", tile)
    job = {**frame, "used": used, "q": None, "tip_cam": np.zeros(3), "cal": {}, "overhead": np.eye(4)}
    assert gauge.measure(job["depth"], job["bgr"], job["meta"], {}) is None
    out = track._measure(job)
    assert out["surface"] is False and not out.get("fit") and out["print_markers"] >= 8
    err = ins.correction_matrix(*out["print_fit"]) @ moved                # the reading undoes the move
    assert np.linalg.norm(err[:2, 3]) < 3e-4 and abs(np.degrees(np.arctan2(err[1, 0], err[0, 0]))) < 0.3
    at = np.asarray(out["print_at"])
    assert np.allclose(out["print_off_m"], (moved @ [*at, 0.0, 1.0])[:2] - at, atol=3e-4)
    assert out["error"].startswith("gauge read no surface; print ") and out["error"].endswith(
        f"mm off the page by {out['print_markers']} markers")
    lifted = used @ ins.rpy_matrix([0.0, 0.0, 0.01], [0.0, 0.0, 0.0]) @ np.linalg.inv(used) @ job["base_from_camera"]
    assert np.allclose(track.print_read({**job, "base_from_camera": lifted})["print_fit"], out["print_fit"], atol=1e-9)


def _lifted(tile, base_from_print, ids, radius_m=None, noise_m=0.0002, seed=0):
    """Markers `ids` of `tile` laid on its print (round a cylinder about print v of radius_m, unstretched) as a view
    looking down on them lifts their corners by depth: id -> (4, 3) camera metres, and base_from_camera."""
    rng = np.random.default_rng(seed)
    base_from_camera = base_from_print @ np.array([[1.0, 0, 0, 0.004], [0, -1.0, 0, 0.002], [0, 0, -1.0, 0.16],
                                                   [0, 0, 0, 1.0]])
    out = {}
    for i in ids:
        u, v = tile.corners[i].T
        x, z = (u, 0 * u) if radius_m is None else (radius_m * np.sin(u / radius_m), radius_m * (np.cos(u / radius_m) - 1))
        base = (base_from_print @ np.c_[x, v, z, np.ones(4)].T).T
        cam = (np.linalg.inv(base_from_camera) @ base.T).T[:, :3]
        out[i] = cam + rng.normal(0.0, noise_m, cam.shape)
    return out, base_from_camera


def test_a_print_round_a_forearm_is_judged_about_the_skins_curve_not_a_plane():
    """About the flat layout, in its plane, a forearm's own curve reads as error: over 57 locate views of forearm prints
    (2026-10-20/21) 1.08 mm median where the layout laid round the skin read 0.88 across the corners' rays, and two
    views at the 1.6 mm cap read 1.13 and 1.53. The whole forearm print round a slim 26 mm wrist (as tight as its layout
    bends), its corners 0.3 mm out: about a plane 1.6 mm, over three times what it reads about the skin's curve, which is
    accepted."""
    pytest.importorskip("PIL")
    import stencil_tile
    from fiducials import stencil
    from tatbot_session import track

    tile = stencil.tile(stencil_tile.build("forearm", 0)[1])
    ids = sorted(tile.corners)
    seen, base_from_camera = _lifted(tile, np.eye(4), ids, radius_m=0.026, noise_m=0.0003)
    points = np.concatenate([seen[i] for i in ids])
    target = np.concatenate([stencil.target_corners(tile, i) for i in ids])
    flat = stencil.kabsch(target, points)
    off = (np.c_[target, np.ones(len(target))] @ flat.T)[:, :3] - points
    off -= np.outer(off @ flat[:3, 2], flat[:3, 2])
    flat_rms = float(np.sqrt(np.mean(np.sum(off ** 2, axis=1))))
    fit = track.lifted_fit(seen, tile, base_from_camera, np.eye(4))
    assert fit["accepted"] and fit["markers"] == len(ids) and fit["rms_m"] < 0.0006
    assert fit["fit_radius_m"] == pytest.approx(.026, abs=.002)
    assert flat_rms > 0.0015 and flat_rms > 3 * fit["rms_m"]


def _placement_error(fit, moved):
    from tatbot_session import inspect as ins

    err = ins.correction_matrix(fit["tx_m"], fit["ty_m"], fit["theta_rad"]) @ moved
    return float(np.linalg.norm(err[:2, 3])), abs(float(np.degrees(np.arctan2(err[1, 0], err[0, 0]))))


def test_the_print_is_placed_by_its_markers_lifted_corners_whatever_the_tilt_of_the_page_it_is_put_on():
    """2026-10-21: a fresh run's blind search stood on the last run's page, the forearm since at another place and
    angle. Carried onto that page's plane, a print tilted 25 deg off it reads its markers shrunk and their spacing
    short by the tilt's cosine; the corners' 3-D fit (track.lifted_fit) places it at its slide and turn in that plane
    within 0.3 mm and 0.3 deg whatever the tilt, on a 40 mm forearm's curve too. A misread code (a marker read as
    another id) keeps no printed distance to the rest and is left out; a lone marker a pitch from where the page puts
    it is no placement (lone_ok)."""
    pytest.importorskip("PIL")
    import stencil_tile
    from fiducials import stencil
    from tatbot_session import inspect as ins
    from tatbot_session import track

    tile = stencil.tile(stencil_tile.build("forearm", 0)[1])
    used = ins.rpy_matrix([0.32, 0.05, 0.03], [0.02, -0.01, -1.5])
    moved = ins.correction_matrix(0.003, -0.002, np.radians(2.0))
    ids = sorted(tile.corners, key=lambda i: np.linalg.norm(tile.corners[i].mean(axis=0) - [0.008, 0.016]))[:4]
    #  ^ a 2 x 2 piece off the print's centre, as a view sees part of it
    tilted = ins.rpy_matrix([0.008, 0.004, 0.0], [np.radians(25.0), np.radians(8.0), 0.0])     # the skin, not the page
    for radius in (None, 0.040):
        seen, base_from_camera = _lifted(tile, used @ np.linalg.inv(moved) @ tilted, ids, radius)
        fit = track.lifted_fit(seen, tile, base_from_camera, used)
        assert fit["accepted"] and fit["ids"] == sorted(ids) and fit["rms_m"] <= track.LIFTED_RMS_M
        slide, turn = _placement_error(fit, np.linalg.inv(moved) @ ins.rpy_matrix(
            [*(tilted[:2, 3]), 0.0], [0.0, 0.0, float(np.arctan2(tilted[1, 0], tilted[0, 0]))]))
        assert slide < 3e-4 and turn < 0.3 and fit["tilt_deg"] > 20.0
        if radius is None:   # the print in the camera, FK aside (a gauge hold's tip through it, track.lifted_hold)
            truth = np.linalg.inv(base_from_camera) @ used @ np.linalg.inv(moved) @ tilted
            at = np.c_[np.concatenate([tile.corners[i] for i in ids]), np.zeros((4 * len(ids), 1)),
                       np.ones((4 * len(ids), 1))]
            assert np.allclose((np.asarray(fit["cam_from_print"]) @ at.T)[:3], (truth @ at.T)[:3], atol=5e-4)
    # as carried onto the page's plane before (each corner's x, y there): the markers shrink, the print is misplaced
    planar = {i: (np.linalg.inv(used) @ base_from_camera @ np.c_[c, np.ones(4)].T)[:2].T for i, c in seen.items()}
    old = stencil.fit_points(planar, tile)
    assert old is None or not old["accepted"] or _placement_error(old, np.linalg.inv(moved) @ ins.rpy_matrix(
        [*(tilted[:2, 3]), 0.0], [0.0, 0.0, float(np.arctan2(tilted[1, 0], tilted[0, 0]))]))[0] > 0.001
    wrong = next(i for i in tile.corners if i not in ids)   # a marker read as another code
    misread = {**{i: c for i, c in seen.items() if i != ids[0]}, wrong: seen[ids[0]]}
    fit = track.lifted_fit(misread, tile, base_from_camera, used)
    assert fit["accepted"] and wrong not in fit["ids"] and fit["markers"] == 3
    far = ins.correction_matrix(0.02, 0.0, 0.0)               # one marker, 20 mm (over a pitch) from the page's
    lone, cam = _lifted(tile, used @ np.linalg.inv(far), ids[:1])
    assert not track.lifted_fit(lone, tile, cam, used)["accepted"]


def test_a_transfer_stretched_with_the_skin_is_placed_and_a_misread_or_a_false_code_still_is_not():
    """2026-10-21, a faded transfer on a forearm turned since it was laid: its true 15 and 23 lifted 10.4-13.9 mm a
    side (printed 12) and their corners -2.6..+1.8 mm off their printed distances, past the 15% size and 2.5 mm
    checks, and no view placed the print. A print stretched 12% along u and pressed 8% across it, a 2 x 2 piece, is
    placed within 0.5 mm and 1 deg of where it lies. A code read a pitch from where it is printed (a misread) and one
    read off the print (a false code at its printed size) are each left out, and alone place nothing; the reads of a
    code at two places are kept apart (track._read_places), the median of each."""
    import dataclasses

    pytest.importorskip("PIL")
    import stencil_tile
    from fiducials import stencil
    from tatbot_session import inspect as ins
    from tatbot_session import track

    tile = stencil.tile(stencil_tile.build("forearm", 0)[1])
    used = ins.rpy_matrix([0.32, 0.05, 0.03], [0.02, -0.01, -1.5])
    moved = ins.correction_matrix(0.002, 0.010, np.radians(2.0))
    ids = sorted(tile.corners, key=lambda i: np.linalg.norm(tile.corners[i].mean(axis=0) - [0.008, 0.016]))[:4]
    centre = np.mean([tile.corners[i].mean(axis=0) for i in ids], axis=0)
    skin = dataclasses.replace(tile, corners={i: (c - centre) * [1.12, 0.92] + centre for i, c in tile.corners.items()})
    seen, cam = _lifted(skin, used @ np.linalg.inv(moved), ids, 0.040)
    fit = track.lifted_fit(seen, tile, cam, used)
    assert fit["accepted"] and fit["ids"] == sorted(ids)
    slide, turn = _placement_error(fit, np.linalg.inv(moved))
    assert slide < 5e-4 and turn < 1.0
    near = sorted(tile.corners, key=lambda i: np.linalg.norm(tile.corners[i].mean(axis=0) - tile.corners[ids[0]].mean(axis=0)))
    other = next(i for i in near if i not in ids)   # the code of the nearest marker not in view, read at ids[0]'s place
    misread = {(other, 0): seen[ids[0]], **{(i, 0): seen[i] for i in ids[1:]}}
    fit = track.lifted_fit(misread, tile, cam, used)
    assert fit["accepted"] and other not in fit["ids"] and "off the others' printed distances" in fit["why"]
    false = seen[ids[1]] + [0.09, 0.05, 0.02]        # a code at its printed size 100 mm off, on the mat
    fit = track.lifted_fit({**{(i, 0): seen[i] for i in ids[:2]}, (ids[2], 1): false}, tile, cam, used)
    assert fit["accepted"] and fit["ids"] == sorted(ids[:2])
    assert not track.lifted_fit({(ids[2], 1): false}, tile, cam, used)["accepted"]
    square = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]])
    places = track._read_places([(23, square + 640), (23, square + 641), (23, square + [1074, 584]), (12, square)])
    assert sorted(places) == [(12, 0), (23, 0), (23, 1)] and np.allclose(places[(23, 0)], square + 640.5)


def test_a_curved_pages_locate_view_reads_the_print_by_each_corners_depth_not_the_overheads_plane():
    """A curved page's locate view (ArmExecutor._view_read) lifts each marker corner by its own depth: a prior 9 mm
    over the print, as the overhead's plane stood over a forearm's skin (2026-10-19), still reads the print's 3 mm,
    -2 mm and 2 deg; rectified onto that prior's plane, as a flat page's view is, the same view reads it mm off."""
    from types import SimpleNamespace

    from tatbot_session import inspect as ins
    from tatbot_session.executor import ArmExecutor

    used = ins.rpy_matrix([0.32, 0.05, 0.03], [0.02, -0.01, -1.5])
    moved = ins.correction_matrix(0.003, -0.002, np.radians(2.0))
    frame, tile = _wrist_frame(used @ moved)
    prior = used @ ins.rpy_matrix([0.0, 0.0, 0.009], [0.0, 0.0, 0.0])
    shown = []   # the viewer's wrist pane: the view's markers at the frame the tap published (wrist_tap)
    cam = SimpleNamespace(raw_depth=[frame["depth"]] * 3, depth_metadata=frame["meta"], stamp_ns=1_800_000_000,
                          k=np.asarray(frame["meta"]["color_intrinsics"]["k"]), dist=np.zeros(5),
                          tap=SimpleNamespace(markers=shown.append, log=pytest.fail))
    args = (cam, [frame["bgr"]] * 3, frame["base_from_camera"], prior, tile, (ins.page_extent(tile.size_m), 5.0))
    _, sol, _ = ArmExecutor._view_read(*args, True)
    err = ins.correction_matrix(sol["tx_m"], sol["ty_m"], sol["theta_rad"]) @ moved
    assert np.linalg.norm(err[:2, 3]) < 3e-4 and abs(np.degrees(np.arctan2(err[1, 0], err[0, 0]))) < 0.3
    assert sol["markers"] >= 8 and sol["sides"] == ["markers"] and len(sol["sigma"]) == 3   # as combine_views takes
    (view,) = shown
    assert (view["frame_ns"], view["size"], view["reading"], view["accepted"]) == (1_800_000_000, [1280, 720], "locate",
                                                                                   True)
    assert sorted(m["id"] for m in view["markers"] if m["fit"]) == sol["ids"] and len(view["markers"]) >= sol["markers"]
    assert all(0 <= u < 1280 and 0 <= v < 720 for m in view["markers"] for u, v in m["corners_px"])
    _, flat, _ = ArmExecutor._view_read(*args, False)
    assert flat is None or np.linalg.norm([flat["tx_m"] - sol["tx_m"], flat["ty_m"] - sol["ty_m"]]) > 0.002


def test_a_gauge_miss_is_held_to_where_the_holds_read_the_print(tmp_path):
    """The camera's FK pose puts the print ~5 mm off the page at the holds and the hovers alike, so a hover's gauge
    miss is judged by where the holds read it there (their median), with its own op's readings only: a sheet slid
    15 mm reads 15 mm."""
    from types import SimpleNamespace

    from tatbot_session import track

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.rigid = PageFilter(), 0.0, [], None
    tracker.print_held, tracker.printed, events = [], [], []
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": events.append(text),
                                 _timed_moves=lambda since: [])

    def hold(fit):
        return {"fit": "markers", "tip_m": [0.0, 0.0, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 6,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True, "print_fit": fit, "print_at": [0, 0]}

    def miss(fit, at=(0.004, -0.004)):
        return {"fit": None, "surface": False, "error": "gauge read no surface; print ...", "print_fit": fit,
                "print_at": list(at)}
    for k, fit in enumerate(([-0.0055, -0.0045, 0.002], [-0.0056, -0.0042, 0.0], [-0.0054, -0.0054, 0.001])):
        tracker._log(f"gauge-{k}", "", None, np.zeros(2), 0.0, hold(fit))     # the setup's holds (end None)
    assert tracker.print_moved("s0001") == []
    still = [-0.0060, -0.0040, 0.01]
    slid = [still[0] - np.cos(still[2]) * 0.015, still[1] - np.sin(still[2]) * 0.015, still[2]]   # 15 mm along x
    tracker._viewing = True   # the hovers' own views, as at_hover logs them
    tracker._log("s0001-hover", "s0001", np.zeros(2), np.zeros(2), 1.0, miss(still))
    tracker._log("s0001-hover2", "s0001", np.zeros(2), np.zeros(2), 2.0, miss(slid))
    near, far = tracker.print_moved("s0001")
    assert near < 0.001 and abs(far - 0.015) < 0.001
    assert np.isclose(far, track.print_offset(tracker.print_held, slid, [0.004, -0.004]))
    tracker._log("s0002-hover", "s0002", np.zeros(2), np.zeros(2), 3.0, miss([-0.0055, -0.0045, 0.001]))
    assert tracker.print_moved("s0001") == [] and len(tracker.print_moved("s0002")) == 1
    # When print_held is empty (e.g. cleared after followed()), print_moved falls back to print_off_m so _print_stays
    # avoids pointless retract-and-rehover loops when markers still confirm the print is in place.
    tracker.print_held, tracker.printed = [], []
    tracker._log("s0003-hover", "s0003", np.zeros(2), np.zeros(2), 4.0,
                 {**miss([-0.0055, -0.0045, 0.001]), "print_off_m": [-0.0002, 0.0038]})
    assert tracker.print_moved("s0003") == pytest.approx([np.hypot(-0.0002, 0.0038)])
    assert events[3] == "track s0001-hover: gauge read no surface; print ..."
    assert len(tracker.field.samples) == 3                               # a miss adds nothing to the field


def test_two_strokes_ending_off_the_plan_one_way_are_consistently_off():
    """The incident's s0157 and s0158 ended 2.3 and 2.0 mm from the plan, one way; scattered or small ends are not."""
    s0157, s0158 = np.array([-0.00100, -0.00209]), np.array([-0.00093, -0.00172])
    assert consistently_off([s0157], 0.0015, 2) is None                      # one stroke is not a pattern
    assert np.allclose(consistently_off([np.zeros(2), s0157, s0158], 0.0015, 2), (s0157 + s0158) / 2)
    assert consistently_off([s0157, [0.0004, -0.0011]], 0.0015, 2) is None   # one under the limit
    assert consistently_off([[0.0018, 0.0], [-0.0018, 0.0]], 0.0015, 2) is None   # each past it, opposite ways
    assert consistently_off([s0157, s0158], 0.0015, 0) is None


def test_only_stroke_ends_count_toward_the_off_plan_pause(tmp_path):
    """A hover's reading carries its travel's older correction and a held one may be a misread: neither counts."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.off_m, tracker.off_count = 0.0015, 2
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": None, _timed_moves=lambda since: [])

    def read(tip):
        return {"fit": "markers", "tip_m": [*tip, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 9,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True}
    plan, tcp = np.zeros(2), np.zeros(2)
    assert tracker._log("s0001-hover", "s0001", plan, tcp, 1.0, read([0.0, 0.0020])) == "added"
    assert tracker._log("s0001", "s0001", plan, tcp, 2.0, read([0.0, 0.0021])) == "added"
    assert tracker.off_plan() is None                                         # the hover did not count
    assert tracker._log("s0002", "s0002", plan, tcp, 3.0, read([0.0, -0.0025])) == "held"
    assert tracker.off_plan() is None                                         # nor did a held reading
    assert tracker._log("s0003", "s0003", plan, tcp, 4.0, read([0.0002, 0.0019])) == "added"
    mean, ends = tracker.off_plan()
    assert [op for op, _ in ends] == ["s0001", "s0003"] and np.allclose(mean, [0.0001, 0.002])


def test_tracker_corrects_in_correct_mode_and_logs_only_in_log_mode(tmp_path):
    from types import SimpleNamespace

    def tracker(mode, curved, **surface):
        stack = {"page": {"surface": surface}}
        ex = SimpleNamespace(run_dir=tmp_path, stack=stack, _curved=lambda: curved, overhead_at=0.0)
        return Tracker(ex, None, None, {"tip_cam_m": [0.0, 0.0, 0.15]}, {"mode": mode})

    assert tracker("correct", False).correcting
    assert tracker("correct", True).correcting and tracker("correct", True).hover_frames == 5
    assert not tracker("log", False).correcting and not tracker("log", True).correcting


def test_moving_and_lift_frames_are_not_hovers_print(tmp_path):
    """A frame taken while a stroke drew or at its lift is never a hover's print (print_moved); a hover's first view
    starts its prints again (hover_begins)."""
    from types import SimpleNamespace

    from tatbot_motion.surface import PageSurface

    stack = {"page": {"surface": {}, "track": {"stop_m": 0.005}}}
    cal, cfg, tcp = {"tip_cam_m": [0.0, 0.0, 0.15]}, {"mode": "correct", "stroke_s": 0.5, "lift_reading": False}, np.array([0.005, 0.0])
    ex = SimpleNamespace(run_dir=tmp_path, stack=stack, _curved=lambda: True, overhead_at=0.0,
                         surface=lambda: PageSurface(np.eye(4)), event=lambda kind, text, op_id="": None,
                         _timed_moves=lambda since: [], _followed=lambda: np.eye(3))
    made = Tracker(ex, None, None, cal, cfg)
    try:
        for k, u in enumerate(GAUGE):
            made._log(f"gauge-{k}", "", None, np.asarray(u), 0.0, {
                "fit": "markers", "tip_m": [*u, 0.011], "inliers": 9, "rms_m": 0.0008, "accepted": True,
                "print_fit": [0.0, 0.0, 0.0]})
        drawn = {"fit": "markers", "tip_m": [*(tcp + [0.003, 0.0]), 0.011], "inliers": 9, "rms_m": 0.0008,
                 "accepted": True, "moving": True, "utc": 1e9}
        for k, op_id in enumerate(("s0001", "s0002")):
            assert made._log(f"{op_id}-draw-1", op_id, tcp, tcp, 1.0 + k, dict(drawn), follow=np.eye(3)) == "added"
        assert sorted(made._drawn_end) == ["s0001", "s0002"]
        miss = {"fit": None, "surface": False, "error": "gauge read no surface", "print_fit": [0.0, 0.0, 0.0],
                "print_at": [0.0, 0.0]}
        made._log("s0003-draw-1", "s0003", tcp, tcp, 3.0, {**miss, "moving": True, "utc": 1e9})
        assert made.print_moved("s0003") == []
        made._log("s0003", "s0003", tcp, tcp, 3.5, dict(miss))
        assert made.print_moved("s0003") == []
        made._viewing = True
        made._log("s0003-hover", "s0003", tcp, tcp, 4.0, dict(miss))
        made._viewing = False
        assert made.print_moved("s0003") == [0.0]
        made.hover_begins()
        assert made.print_moved("s0003") == []
    finally:
        if made._grabber is not None:
            made._grabber.shutdown(wait=True)


def test_a_frame_taken_while_a_stroke_drew_at_utc_zero_is_still_one(monkeypatch):
    """A frame's utc said whether it was taken while its stroke drew, by its truth: at a clock reading 0.0 (a
    simulator's, or a port's own epoch) the frame's skin was not read and its row was a reading at rest, which the
    stencil watch took as its own held reading. Whether a utc is there says it, whatever it reads."""
    from tatbot_session import track

    monkeypatch.setattr(track, "_fit", lambda job, *a: {"fit": "markers", "tip_m": [0.003, 0.0, 0.011], "inliers": 9,
                                                        "rms_m": 0.0005, "accepted": True})
    monkeypatch.setattr(track, "_moving_skin", lambda job, gauged: (0.1, 0.002))
    job = {"used": np.eye(4), "curved": True, "tcp": None, "surface": np.eye(4), "move_tcp": np.eye(4)}
    drawn = track._read({**job, "utc": 0.0})
    assert drawn["moving"] is True and drawn["utc"] == 0.0
    assert drawn["skin_tilt_rad"] == 0.1 and drawn["skin_gap_m"] == 0.002   # its skin read as a moving frame's
    rest = track._read({**job, "utc": None, "surface": None})
    assert "moving" not in rest and "skin_tilt_rad" not in rest


def test_the_tracker_takes_the_setups_camera_and_logs_its_readings_in_the_order_taken(tmp_path, monkeypatch):
    """The tracker opened its own wrist D405 (~2 s) after the setup's had closed, and read the holds' 9-11 frames one at
    a time in one worker (6 s, 2026-10-20). It takes the setup's camera, open already, once the holds' frames are
    written, and reads in three workers; whichever finishes first, the readings are logged in the order taken."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    pools, done, cam = [], [], SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: pools.append(n) or SimpleNamespace())

    def opened(serial):
        raise AssertionError("a second camera opened")
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: done.append("settled"), take_camera=lambda: cam, wrist_camera=opened,
                         event=lambda kind, text, op_id="": None, overhead_at=0.0)
    tracker = Tracker.start(ex)
    assert tracker.cam is cam and done == ["settled"] and pools == [3]
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or name)

    def future(ready):
        return SimpleNamespace(done=lambda: ready[0], result=lambda: {})
    first, second = [False], [True]
    tracker.pending = [("a", "", None, None, 0.0, None, 0, future(first)),   # (..., follow, camera, future)
                      ("b", "", None, None, 0.0, None, 0, future(second))]
    assert tracker.drain() is None and logged == []                         # b is done, a is not: neither yet
    first[0] = True
    assert tracker.drain() == "b" and logged == ["a", "b"] and tracker.pending == []


def test_a_set_ups_hold_read_apart_from_its_others_is_left_out_of_the_filter():
    """2026-11-14: a skin pushed before a set-up's last check hold. That hold read the print 34 mm from where the
    others did and went into the filter unchecked, as a hold does; the next hover's reading of the same push was
    judged against what the filter then predicted, and the page followed 64.6 mm for a 35 mm move. A hold past
    page.track.stop_m from the median of the set-up's holds is not the filter's; under three holds none is judged."""
    import concurrent.futures
    from types import SimpleNamespace

    def waiting(name, tcp, tip, accepted=True):
        future = concurrent.futures.Future()
        future.set_result({"fit": {"markers": 4}, "accepted": accepted, "tip_m": [*tip, 0.01]} if tip is not None
                          else {"fit": None})
        return (name, "", None, np.asarray(tcp, float), 0.0, np.eye(3), 0, future)
    tracker = Tracker.__new__(Tracker)
    tracker.ex = SimpleNamespace(stack={"page": {"track": {"stop_m": 0.005}}})
    still = [waiting(f"gauge-{k}", (0.01 * k, 0.0), (0.01 * k - 0.0005, 0.0003)) for k in range(4)]
    tracker.pending = [*still, waiting("gauge-111", (0.0, -0.011), (0.0344, -0.0096)), waiting("gauge-110", (0, 0), None),
                       waiting("gauge-105", (0.0, 0.0), (0.03, 0.0), accepted=False)]
    assert tracker._seeds_apart() == {"gauge-111"}
    tracker.pending = still[:1] + tracker.pending[4:5]
    assert tracker._seeds_apart() == set()
    tracker.ex.stack["page"]["track"]["stop_m"] = 0.0
    tracker.pending = [*still, waiting("gauge-111", (0.0, -0.011), (0.0344, -0.0096))]
    assert tracker._seeds_apart() == set()


def test_without_a_lift_reading_a_strokes_last_reading_while_it_drew_stands_for_its_end(tmp_path):
    """page.track.lift_reading false: after_lift grabs no frame; the stroke's newest reading while it drew (not a held
    one, nor a hover's) is its end's offset for off_plan, so the page still follows strokes that land off it."""
    from types import SimpleNamespace

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.off_m, tracker.off_count, tracker.lift_reading, tracker._drawn_end = 0.0015, 2, False, {}
    tracker.drawing, tracker._grabs, tracker._grabber = {}, [], None
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda kind, text, op_id="": None, _timed_moves=lambda since: [])
    tracker._grab = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a frame grabbed at the lift"))

    def read(tip):
        return {"fit": "markers", "tip_m": [*tip, 0.011], "cam_from_print": np.eye(4).tolist(), "inliers": 9,
                "score": 1.0, "margin": 1.0, "rms_m": 0.0008, "accepted": True}
    plan, tcp = np.zeros(2), np.zeros(2)
    op = {"id": "s0001", "points_m": [[0.0, 0.0], [0.001, 0.0]]}
    assert tracker._log("s0001-hover", "s0001", plan, tcp, 1.0, read([0.0, 0.0020])) == "added"
    assert tracker._log("s0001-draw-1", "s0001", plan, tcp, 1.5, read([0.0, 0.0019])) == "added"
    assert tracker._log("s0001-draw-2", "s0001", plan, tcp, 2.0, read([0.0, 0.0021])) == "added"
    tracker.after_lift(op)
    assert [o for o, _ in tracker.ends] == ["s0001"] and np.allclose(tracker.ends[0][1], [0.0, 0.0021])
    assert tracker._log("s0002-draw-1", "s0002", plan, tcp, 3.0, read([0.0002, 0.0019])) == "added"
    tracker.after_lift({**op, "id": "s0002"})
    mean, ends = tracker.off_plan()
    assert [o for o, _ in ends] == ["s0001", "s0002"] and np.allclose(mean, [0.0001, 0.002])
    tracker.after_lift({**op, "id": "s0003"})   # a stroke that read nothing while it drew adds no end
    assert len(tracker.ends) == 2


def test_the_arms_tip_is_taken_down_its_own_axis_as_the_reading_takes_the_cameras():
    """Tracker.tcp_on_print, the arm's side of a reading: where the TCP's z meets the page, on a curved one its skin
    (PageSurface.along), not the normal's foot under it. Over 25 survey holds on the curved mount the two normals'
    feet of one 10 mm hover stood 2.2 mm rms apart, the axis's 0.9 mm (2026-11-19)."""
    from tatbot_description.transforms import rpy_matrix
    from tatbot_motion.surface import PageSurface, fit_height

    tilt = 0.35   # 20 deg about the page's y
    tcp = rpy_matrix([0.005, -0.002, 0.010], [np.pi, tilt, 0.0])   # +z into the page, leaning
    d = tcp[:3, 2]
    assert np.allclose(Tracker.tcp_on_print(np.eye(4), tcp), (tcp[:3, 3] - d * tcp[2, 3] / d[2])[:2])
    xy = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 31), np.linspace(-0.03, 0.03, 31)), -1).reshape(-1, 2)
    skin = PageSurface(np.eye(4), fit_height(np.c_[xy, -xy[:, 0] ** 2 / (2 * 0.06)]))
    got = Tracker.tcp_on_print(np.eye(4), tcp, skin)
    assert np.allclose(got, skin.along(tcp[:3, 3], d)[0])
    assert np.linalg.norm(got - skin.foot(tcp[:3, 3])[0]) > 0.002   # the normal's foot stands aside


@pytest.mark.parametrize("markers, lifted, accepted, used", [
    (9, None, True, "map"), (3, "lifted", True, "lifted"), (3, None, False, "map"), (1, None, False, "map")])
def test_a_thin_map_read_is_read_by_its_markers_own_depth_or_left_out(markers, lifted, accepted, used):
    """A map rectified on a wrong field decoded 2-5 markers and its readings spread 3 mm (run 1451, 2026-11-19): a map
    read is trusted on MAP_MIN_MARKERS markers or more; on fewer the markers' own depth reads the frame (lifted_hold,
    no field), and a thin read neither takes is left out of the filter (not accepted)."""
    from tatbot_session import track

    mapped = {"markers": markers, "accepted": markers >= 2, "tip_m": [0.0, 0.0, 0.01]}
    other = {"markers": 4, "accepted": True, "lifted": True, "tip_m": [0.001, 0.0, 0.01]}
    calls = []
    read = track.trusted_read(mapped, lambda: calls.append(1) or (other if lifted else None))
    assert read["accepted"] is accepted and (read.get("lifted") is True) is (used == "lifted")
    assert bool(calls) is (markers < track.MAP_MIN_MARKERS)


def test_trusted_read_keeps_accepted_map_when_lifted_is_collinear_or_no_richer():
    """On a curved forearm after the outline inks over the middle columns, only one column remains: a collinear 3-D
    lifted fit rolls around that column axis and shifts the fill ~1.35 mm off the outline. Keep an accepted
    PageSurface map read when lifted is collinear or decodes no more markers."""
    from types import SimpleNamespace

    from tatbot_session import track

    mapped = {"markers": 3, "accepted": True, "tip_m": [0.0, 0.0, 0.003]}
    collinear_lifted = {"markers": 4, "accepted": True, "lifted": True, "collinear": True, "tip_m": [0.001, -0.001, 0.0]}
    same_count_lifted = {"markers": 3, "accepted": True, "lifted": True, "collinear": False, "tip_m": [0.001, 0.0, 0.0]}
    assert track.trusted_read(mapped, lambda: collinear_lifted) is mapped
    assert track.trusted_read(mapped, lambda: same_count_lifted) is mapped
    # Without an accepted map read, lifted still runs as the fallback.
    assert track.trusted_read(None, lambda: collinear_lifted) is collinear_lifted
    # Verify _collinear_markers geometry on a 1-column vs 2-column marker set.
    def sq(cx, cy):
        return np.array([[cx - 0.006, cy - 0.006], [cx + 0.006, cy - 0.006],
                         [cx + 0.006, cy + 0.006], [cx - 0.006, cy + 0.006]])
    tile = SimpleNamespace(corners={302: sq(-0.022, 0.0), 306: sq(-0.022, 0.015), 310: sq(-0.022, 0.030),
                                    303: sq(-0.007, 0.0)})
    assert track._collinear_markers([302, 306, 310], tile) is True
    assert track._collinear_markers([302, 306, 303], tile) is False


def test_closed_stroke_point_at_and_after_lift_include_closing_segment(tmp_path):
    """A closed stroke returns from its last vertex to its first: point_at and after_lift off-line must include that edge."""
    from types import SimpleNamespace

    from tatbot_session import track

    square = {"id": "sq", "op": "stroke", "closed": True,
              "points_m": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.02], [0.0, 0.02]]}
    assert np.allclose(track.point_at(square, 0.07), [0.0, 0.01])
    assert np.allclose(track.point_at(square, 0.08), [0.0, 0.0])

    events = []
    tracker = Tracker.__new__(Tracker)
    tracker.drawing, tracker.drawing_tilt, tracker._grabs, tracker._grabber = (
        {"sq": [track.StrokeReading(0., True, np.array([0.0, 0.01]))]}, {}, [], None)
    tracker.pending, tracker.lift_reading, tracker._drawn_end = [], False, {}
    tracker.ex = SimpleNamespace(event=lambda kind, text, op_id="": events.append(text))
    tracker.after_lift(square)
    assert events == ["track sq: 1 readings while it drew, 1 taken, the tip 0.00 mm off the plan's line (median)"]


@pytest.mark.parametrize("gap", [0.0, 0.5e-9, 1e-9, 2e-9, 0.01])
def test_closed_stroke_vertices_and_length_match_the_unblended_plan(gap):
    from tatbot_motion import timelaw
    from tatbot_motion.plan import page_points
    from tatbot_session import geometry

    op = {"points_m": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.01], [0.0, gap]], "closed": True}
    planned = page_points(op, np.eye(4), height_m=0.0)
    np.testing.assert_array_equal(geometry.stroke_points(op), planned[:, :2])
    assert geometry.stroke_length(op["points_m"], closed=True) == timelaw.polyline_length(planned)


def test_moving_curved_frame_preserves_its_skin_gap_for_the_executor(tmp_path, monkeypatch):
    """A moving curved frame records both skin_tilt_rad and skin_gap_m from its gauge ring, stores drawing_gap on
    the tracker, and leaves it for the executor when after_lift drains the last frames."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.executor import ArmExecutor

    monkeypatch.setattr(track, "_fit", lambda *a, **k: {"fit": None, "error": "no marker of the print seen"})
    monkeypatch.setattr(track, "_gauged", lambda job: (lambda: object()))
    monkeypatch.setattr(track.gauge, "ring", lambda frame: np.zeros((60, 3)))
    monkeypatch.setattr(track, "_carry_skin", lambda job, ring, tcp, most: np.zeros((60, 3)))
    monkeypatch.setattr(track.curved, "skin_tilt", lambda surface, pts: 0.03)
    monkeypatch.setattr(track.curved, "skin_gap", lambda surface, pts: -0.028)
    job = {"curved": True, "utc": 10.5, "surface": object(), "move_tcp": np.eye(4), "used": np.eye(4)}
    row = track._read({**job, "depth": None, "bgr": None, "meta": {}, "cal": {}})
    assert row["skin_tilt_rad"] == pytest.approx(0.03)
    assert row["skin_gap_m"] == pytest.approx(-0.028)

    tracker = Tracker.__new__(Tracker)
    tracker.field, tracker._fed, tracker.ends, tracker.pending = PageFilter(), 0.0, [], []
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, {}, {}
    tracker._grabs, tracker._grabber, tracker.lift_reading, tracker._drawn_end = [], None, False, {}
    tracker.ex = SimpleNamespace(run_dir=tmp_path, event=lambda *a, **k: None, _timed_moves=lambda since: [],
                                 SKIN_TILT_RAD=ArmExecutor.SKIN_TILT_RAD)
    tracker._log("s0002-draw-1", "s0002", np.zeros(2), np.zeros(2), 10.5, row)
    assert tracker.drawing_gap == {"s0002": [-0.028]}
    assert tracker.drawing_tilt == {"s0002": (10.5, 0.03)}
    tracker.after_lift({"id": "s0002", "points_m": [[0.0, 0.0], [0.001, 0.0]]})
    assert tracker.drawing_gap == {"s0002": [-0.028]} and tracker.drawing_tilt == {}


def test_resolve_modes_reads_page_context_without_fallback(tmp_path):
    """Tracker._resolve_modes calls reading_log._page_context without raising AttributeError."""
    from pathlib import Path
    from types import SimpleNamespace

    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin"}))
    events = []

    class FakeEx:
        repo = Path(__file__).resolve().parents[3]
        run_dir = tmp_path
        pen = SimpleNamespace(mode="hover")
        sensing = SimpleNamespace(wrist="sim")
        tool_id = None

        def event(self, kind, message):
            events.append((kind, message))

        def _print_tile(self):
            return SimpleNamespace(record={"layout": "silicone-ring"})

    context, rule_name, resolved = Tracker._resolve_modes(FakeEx(), {})
    assert not any("fallback" in msg for _, msg in events), f"unexpected fallback: {events}"
    assert context is not None and context["surface"] == "silicon_skin" and context["site"] == "mount"
    assert "wrist_tags" in resolved and "overhead_tags" in resolved and rule_name


def test_moving_gaugeless_frame_falls_back_to_print_off_m_when_print_held_is_empty():
    """After followed()/retracked() clears print_held, a gauge-less moving frame with print_off_m still records
    print_moved_m so _print_under does not falsely abort the stroke."""
    tr = Tracker.__new__(Tracker)
    tr.drawing, tr.drawing_tilt, tr.drawing_gap, tr.print_held = {}, None, None, []
    tr._say({"moving": True, "surface": False, "fit": None, "print_off_m": [0.0003, 0.0031]}, "err", "s0062", 10.0)
    assert tr.drawing["s0062"][-1].print_moved_m == pytest.approx(np.hypot(0.0003, 0.0031))
    # When print_held is populated, print_offset relative to the holds takes precedence (cancelling FK offset).
    tr.print_held = [[0.0, -0.003, 0.0]]
    tr._say({"moving": True, "surface": False, "fit": None,
             "print_fit": [0.0, -0.0032, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0032]},
            "err", "s0062", 10.5)
    assert tr.drawing["s0062"][-1].print_moved_m == pytest.approx(0.0002, abs=1e-6)


def test_print_here_confirms_look_height_and_offset_from_last_look_job(monkeypatch):
    """Tracker.print_here lifts agreeing markers from skin_here's frame into the surface's base frame and reports
    their median height gap over the surface and lateral offset (cancelling FK offset when print_held is populated)."""
    from types import SimpleNamespace

    from tatbot_session import track

    tr = Tracker.__new__(Tracker)
    tr.print_held = [[0.0, -0.002, 0.0]]
    tr.ex = SimpleNamespace(_print_tile=lambda: object())
    tr._look_job = {"used": np.eye(4), "tcp": np.eye(4), "base_from_camera": np.eye(4),
                    "cal": {"tip_cam_m": [0.0, 0.0, 0.0]}, "tilt": None}
    corners = np.array([[0.0, 0.0, 0.0004], [0.01, 0.0, 0.0006], [0.01, 0.01, 0.0004], [0.0, 0.01, 0.0006]])
    monkeypatch.setattr(track, "print_read", lambda job, tile: {
        "print_fit": [0.0, -0.0023, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0023],
        "print_markers": 4, "print_sol": {"corners_cam": corners.tolist()},
    })
    surface = SimpleNamespace(heights_over=lambda pts: np.asarray(pts)[:, 2])
    seen = tr.print_here(surface)
    assert seen is not None
    assert seen["markers"] == 4
    assert seen["gap_m"] == pytest.approx(0.0005, abs=1e-6)
    assert seen["off_m"] == pytest.approx(0.0003, abs=1e-6)
    # Without agreeing markers, print_here returns None.
    monkeypatch.setattr(track, "print_read", lambda job, tile: {"print_none": "no marker of the print read"})
    assert tr.print_here(surface) is None


def test_moving_gaugeless_frames_seed_per_stroke_print_baseline_after_follow():
    """After followed() clears print_held on a live limb, gauge-less moving frames seeing >= 3 agreeing markers within
    15 mm seed a per-stroke print_fit baseline so constant FK offset does not abort the stroke, while a real mid-stroke
    shift or a >15 mm jump still trips stop_m."""
    tr = Tracker.__new__(Tracker)
    tr.drawing, tr.drawing_tilt, tr.drawing_gap, tr.print_held, tr._stroke_print = {}, None, None, [], {}
    # Frame 1: 7 markers at 9.2 mm raw FK offset -> seeds baseline for s0008.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 7,
             "print_fit": [0.0, -0.0092, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0092]},
            "err", "s0008", 10.0)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.0, abs=1e-6)
    # Frame 2: steady print (0.14 mm from Frame 1) -> stays well under stop_m.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 5,
             "print_fit": [0.0, -0.00934, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.00934]},
            "err", "s0008", 10.5)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.00014, abs=1e-6)
    # Frame 3: real 8 mm mid-stroke limb move -> reports 8 mm so _print_under aborts.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 6,
             "print_fit": [0.0, -0.0172, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.0172]},
            "err", "s0008", 11.0)
    assert tr.drawing["s0008"][-1].print_moved_m == pytest.approx(0.008, abs=1e-6)
    # A stroke whose first frame is already >15 mm off does not seed a baseline and reports the raw offset.
    tr._say({"moving": True, "surface": False, "fit": None, "print_markers": 6,
             "print_fit": [0.0, -0.025, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.025]},
            "err", "s0009", 12.0)
    assert tr.drawing["s0009"][-1].print_moved_m == pytest.approx(0.025, abs=1e-6)


def test_skin_falls_back_to_wide_ring_when_tight_ring_drops_out(monkeypatch):
    """When glossy ink drops depth inside the 8-20 mm ring (<50 pts) while the 8-40 mm support ring still has >=50 pts,
    _skin falls back to the wide ring instead of returning (None, None)."""
    from tatbot_session import track

    wide_pts = np.ones((80, 3))
    monkeypatch.setattr(track.gauge, "ring",
                        lambda frame, outer_m=None: wide_pts if outer_m is not None else np.zeros((10, 3)))
    monkeypatch.setattr(track, "_carry_skin", lambda job, pts, tcp, most: pts[:most])
    skin, wide = track._skin({"tcp": np.eye(4)}, lambda: object())
    assert skin is not None and len(skin) == 80 and wide is not None and len(wide) == 80


def test_unbound_tracker_say_works_on_duck_typed_stub():
    """Unbound Tracker._say(stub, ...) works on duck-typed test stubs without inheriting Tracker methods/constants."""
    from types import SimpleNamespace

    stub = SimpleNamespace(ex=SimpleNamespace(SKIN_TILT_RAD=np.radians(15.0)), drawing={}, drawing_tilt={})
    Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25.0)}, "", "s1", 1.0)
    assert stub.drawing["s1"][-1].print_moved_m is None
    assert stub.drawing_tilt["s1"] == (1.0, pytest.approx(np.radians(25.0)))

    stub_print = SimpleNamespace(drawing={}, drawing_tilt=None, drawing_gap=None, print_held=[], _stroke_print={})
    Tracker._say(stub_print, {"moving": True, "print_markers": 4,
                              "print_fit": [0.0, -0.005, 0.0], "print_at": [0.0, 0.0], "print_off_m": [0.0, 0.005]},
                 "", "s2", 2.0)
    assert stub_print.drawing["s2"][-1].print_moved_m == pytest.approx(0.0, abs=1e-6)


def test_lifted_hold_reuses_prefound_markers_and_moving_skin_matches_two_pass(monkeypatch):
    """`lifted_hold(..., prefound=...)` avoids a second `stencil.find` call, and single-pass `_moving_skin`
    matches `(curved.skin_tilt, curved.skin_gap)` with one `heights_over` evaluation."""
    from types import SimpleNamespace

    from fiducials import stencil
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, track

    frame, tile = _wrist_frame(np.eye(4))
    prefound = stencil.find(frame["bgr"], tile, track._wrist_detector(tile))
    assert len(prefound) >= 8
    calls = []
    monkeypatch.setattr(stencil, "find", lambda *a, **k: calls.append(1) or {})
    lifted = track.lifted_hold(frame["bgr"], frame["depth"], frame["meta"], np.array([0.0, 0.0, 0.13]),
                               frame["base_from_camera"], np.eye(4), tile, prefound=prefound)
    assert lifted is not None and lifted["accepted"] and lifted["markers"] >= 8
    assert calls == []

    rng = np.random.default_rng(42)
    xy = rng.uniform(-0.025, 0.025, size=(120, 2))
    zz = 0.002 + 0.04 * xy[:, 0] - 0.02 * xy[:, 1]
    pts = np.column_stack((xy, zz))
    field = HeightField(extent=(-0.05, -0.05, 0.05, 0.05), coeffs=np.zeros((4, 4)))
    surface = PageSurface(np.eye(4), field)
    eval_count = [0]
    orig_heights = surface.heights_over

    def counted_heights(p):
        eval_count[0] += 1
        return orig_heights(p)

    monkeypatch.setattr(surface, "heights_over", counted_heights)
    job = {"surface": surface, "used": np.eye(4), "move_tcp": np.eye(4), "base_from_camera": np.eye(4),
           "cal": {"tip_cam_m": [0.0, 0.0, 0.0]}, "tilt": None}
    monkeypatch.setattr(track.gauge, "ring", lambda f: pts)
    monkeypatch.setattr(track, "_carry_skin", lambda j, ring, tcp, most: pts)
    tilt_fast, gap_fast = track._moving_skin(job, lambda: SimpleNamespace())
    assert eval_count[0] == 1
    tilt_ref = curved.skin_tilt(surface, pts)
    gap_ref = curved.skin_gap(surface, pts)
    assert tilt_fast == pytest.approx(tilt_ref, abs=1e-12)
    assert gap_fast == pytest.approx(gap_ref, abs=1e-12)


def _mini_surface_frame(mount):
    """A known mini print on a bent field, including a black anchor missed by the violet channel."""
    import cv2
    import stencil_tile
    from fiducials import stencil
    from fiducials.detector import tag_dictionary
    from tatbot_description import repo_root
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge
    from tatbot_session import inspect as ins

    _, record = stencil_tile.build("mini-36h11", 0)
    tile = stencil.tile(record)
    knots = np.arange(-0.06, 0.061, 0.01)
    if mount == "half-v4":
        design = json.loads((repo_root() / "cad/half-skin-mount-v4/design.json").read_text())
        x, z = np.array(design["left_profile_mm"] + design["right_profile_mm"][1:]).T * 1e-3
        profile = np.interp(knots, x, z)
    else:
        profile = np.sqrt(0.1607692**2 - knots**2) - 0.1607692
    field = HeightField(extent=(-0.05, -0.05, 0.05, 0.05), coeffs=np.tile(profile, (4, 1)))
    surface = PageSurface(np.eye(4), field)
    pose = np.linalg.inv(ins.look_at(np.eye(4), (0.004, -0.002), tilt_rad=0.47, azimuth_rad=0.3, distance_m=0.14))
    k = np.array([[700, 0, 480], [0, 700, 340], [0, 0, 1]], float)
    dist = np.zeros(5)
    image = np.full((680, 960, 3), 230, np.uint8)
    dictionary = tag_dictionary(tile.family)
    square = np.float32([[0, 0], [79, 0], [79, 79], [0, 79]])
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for marker, quad in tile.corners.items():
        uv = ins.page_to_pixel(quad, pose, np.eye(4), k, dist, surface)
        glyph = draw_marker(dictionary, marker, 80)
        ink = cv2.warpPerspective(glyph, cv2.getPerspectiveTransform(square, uv.astype(np.float32)),
                                  (image.shape[1], image.shape[0]), borderValue=255) < 128
        image[ink] = (55, 55, 55) if marker == max(tile.ids) else (120, 37, 116)
    skin = surface.moved(pose)
    xy = np.array([[0.009, -0.006]])
    c, n = (a[0] for a in skin.lift(xy))
    x, y = np.meshgrid(np.linspace(-0.021, 0.021, 44), np.linspace(-0.021, 0.021, 44))
    ring, _ = skin.lift(xy + np.c_[x.ravel(), y.ravel()])
    ring += n * 0.00045 * np.sin(1200 * x.ravel())[:, None]
    frame = gauge.Frame(np.empty((0, 3)), c, n, 0.0, ring)
    job = {"bgr": image, "surface": surface, "curved": True, "tip_cam": c + 0.009 * n,
           "page": {"size_m": tile.size_m}, "meta": {"color_intrinsics": {"k": k, "coeffs": dist}},
           "cal": {"axis_cam": pose[:3, 2]}, "near_m": 0.015}
    return job, frame, pose, tile


@pytest.mark.parametrize("mount", ["r5", "half-v4"])
def test_mapped_wrist_matches_hold_on_curved_mini_print(mount):
    from tatbot_session import inspect as ins
    from tatbot_session import track

    job, frame, pose, tile = _mini_surface_frame(mount)
    markers = {}
    ref = ins.hold_tip([job["bgr"]], [frame], job["meta"], job["tip_cam"], pose, job["page"], tile,
                       markers=markers, surface=job["surface"], curved=True, axis_cam=job["cal"]["axis_cam"],
                       near_m=job["near_m"])
    fast, found = track._fit_mapped_fast(job, frame, pose, tile)
    assert ref["accepted"] and fast["accepted"] and fast["ids"] == ref["ids"]
    assert found.keys() == markers.keys() == tile.ids
    for marker in markers:
        np.testing.assert_allclose(found[marker], markers[marker], atol=1e-6, rtol=0)
    assert np.linalg.norm(np.subtract(fast["tip_m"], ref["tip_m"])) < 5e-6
    missing, raw = track._fit_mapped_fast({**job, "surface": None}, frame, pose, tile)
    assert missing is None and raw.keys() == tile.ids


def _paired_holds(xy_offsets, turn_deltas=None, *, primary_accepted=True, role="wrist_2", unused=False):
    """Build synthetic page_record['gauge'] entries with paired session + fallback print_cameras."""
    holds = []
    for k, xy in enumerate(xy_offsets):
        t0 = [0.010 * k, -0.020, 0.011]
        t1 = [t0[0] + float(xy[0]), t0[1] + float(xy[1]), 0.011]
        c0 = {"accepted": primary_accepted, "tip_m": t0, "turn_rad": 0.01}
        c1 = {"accepted": True, "tip_m": t1}
        if turn_deltas is not None:
            # turn_rad = -yaw_rad, so yaw_role - yaw_primary = turn_primary - turn_role = delta_yaw
            c1["turn_rad"] = 0.01 - float(turn_deltas[k])
        holds.append({
            "unused": unused,
            "print_support": [{"role": "wrist_1"}, {"role": role}],
            "print_cameras": [c0, c1],
        })
    return holds


def test_while_drawing_falls_back_to_wrist_2_only_on_unaccepted_primary_and_aligns_offset(tmp_path, monkeypatch):
    """Observable-only opt-in wrist_2 fallback in Tracker.while_drawing: never polled when wrist_1 succeeds, polled
    when wrist_1 yields no accepted pose and >= 2 paired holds agree within 1.0 mm, uses wrist_2's own calibration and
    frame without moving skin untilt, aligns XY+yaw without PageFilter.add, logs activation once, and prevents
    UNREAD_STOP with zero false moves."""
    import concurrent.futures
    from types import SimpleNamespace

    from tatbot_session import track

    now = [10.0]
    clock = SimpleNamespace(now=lambda: now[0], utc=lambda: 1e9 + now[0])

    class FakeCam:
        def __init__(self, serial, preview=None):
            self.serial, self.preview = serial, preview
            self.raw_depth = [np.zeros((4, 4), np.uint16)]
            self.depth_metadata = {"serial": serial}
            self.stamp_ns, self.capture_timestamps, self.calls = None, [], 0

        def grab_both(self, n, observe=None, fresh=False):
            self.calls += 1
            self.capture_timestamps = [{"joints": observe()}]
            return [np.zeros((4, 4, 3), np.uint8)], []

    class ImmediatePool:
        def __init__(self, handler):
            self.handler, self.jobs = handler, []

        def submit(self, fn, *args, **kwargs):
            fut = concurrent.futures.Future()
            if fn is track._measure:
                self.jobs.append(args[0])
                fut.set_result(self.handler(args[0]))
            else:
                fut.set_result(fn(*args, **kwargs))
            return fut

        def shutdown(self, wait=True, cancel_futures=False):
            return None

    w2_cam = FakeCam("s-w2")
    w1_cam = FakeCam("s-w1", preview=SimpleNamespace(cameras=[w2_cam]))
    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.01, -0.02, 0.14], "axis_cam": [0.0, 0.0, 1.0]},
               "tip_cam": np.array([0.01, -0.02, 0.14])}
    w2_offset = np.array([0.0020, -0.0035])   # synthetic 4.0 mm inter-camera offset on paired holds
    w2_yaw_bias = np.radians(2.0)
    page_record = {"setup_index": 0, "gauge": _paired_holds(
        [w2_offset + np.array([-0.0002, 0.0001]), w2_offset + np.array([0.0002, -0.0001]), w2_offset],
        [w2_yaw_bias, w2_yaw_bias + 0.002, w2_yaw_bias - 0.002],
    )}
    frames_seen = []
    kin = SimpleNamespace(
        fk=lambda q: np.eye(4),
        frame=lambda q, name: frames_seen.append(name) or np.eye(4),
    )
    events = []
    ex = SimpleNamespace(
        stack={"page": {"size_m": [0.1, 0.1], "clear_m": [0.08, 0.08],
                        "locate": {"cameras": ["wrist_2"]},
                        "track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        arm="xarm", repo=tmp_path, run_dir=tmp_path, overhead_at=0.0, clock=clock,
        io=SimpleNamespace(q=np.zeros(7)), kin=kin, page_record=page_record,
        used=lambda: np.eye(4), _curved=lambda: True, surface=lambda: None,
        skin_tilt=lambda: [0.015, -0.010], sheet_slide=lambda: None, slid=np.eye(4),
        _followed=lambda: np.eye(3), _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append(text),
    )

    primary_ok = [True]

    def fake_measure(job):
        if job.get("camera_role") == "wrist_2":
            return {"fit": "markers", "tip_m": [w2_offset[0] + 0.0002, w2_offset[1] - 0.0001, 0.011],
                    "inliers": 6, "rms_m": 0.001, "accepted": True, "yaw_rad": float(w2_yaw_bias),
                    "moving": True, "utc": job["utc"]}
        if primary_ok[0]:
            return {"fit": "markers", "tip_m": [0.0001, 0.0, 0.011], "inliers": 9, "rms_m": 0.0007,
                    "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": job["utc"]}
        return {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": job["utc"]}

    pool = ImmediatePool(fake_measure)
    ex.wrist_port = SimpleNamespace(grabber=lambda: ImmediatePool(fake_measure), turn=None)
    monkeypatch.setattr(Tracker, "_views", lambda self, roles: [w2_view] if roles == ["wrist_2"] else [])
    tracker = Tracker(ex, w1_cam, pool, {"tip_cam_m": [0.0, 0.0, 0.15]},
                      {"mode": "correct", "stroke_s": 0.5, "fallback_cameras": ["wrist_2"]})
    assert tracker.views == [] and len(tracker._draw_views) == 1 and tracker._draw_views[0][2] is True
    # Seed one hold so field.samples is non-empty and record baseline filter state.
    tracker._log("gauge-0", "", None, np.zeros(2), 0.0,
                 {"fit": "markers", "tip_m": [0.0, 0.0, 0.011], "inliers": 9, "rms_m": 0.0007, "accepted": True})
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}

    # Tick 1 & 2: primary wrist_1 succeeds -> wrist_2 is never polled.
    assert tracker.while_drawing(op, 0.002) is False
    now[0] = 10.1
    assert tracker.while_drawing(op, 0.003) is False
    assert w1_cam.calls == 1 and w2_cam.calls == 0

    # Tick 3..5: primary wrist_1 returns 0 markers -> triggers wrist_2 fallback on next tick.
    x_before, p_before = tracker.field.x.copy(), tracker.field.P.copy()
    primary_ok[0] = False
    now[0] = 10.6
    assert tracker.while_drawing(op, 0.008) is False   # grabs wrist_1
    now[0] = 10.7
    assert tracker.while_drawing(op, 0.009) is False   # submits & drains wrist_1 (fails) -> grabs wrist_2
    assert w1_cam.calls == 2 and w2_cam.calls == 1
    now[0] = 10.8
    assert tracker.while_drawing(op, 0.010) is False   # submits & drains wrist_2 (succeeds)
    w2_job = pool.jobs[-1]
    assert w2_job["camera_role"] == "wrist_2" and w2_job["move_tcp"] is None
    assert np.allclose(w2_job["tip_cam"], w2_view["tip_cam"])
    assert frames_seen[-1] == "xarm/wrist_2_color_optical_frame"
    # No PageFilter.add, zero false move, accepted aligned StrokeReading appended to prevent UNREAD_STOP.
    np.testing.assert_array_equal(tracker.field.x, x_before)
    np.testing.assert_array_equal(tracker.field.P, p_before)
    assert tracker.field.loose is None
    assert [r.accepted for r in tracker.drawing["s0005"]] == [True, False, True]
    assert np.linalg.norm(tracker.drawing["s0005"][-1].tip_xy - np.array([0.0002, -0.0001])) < 1e-6
    assert sum("wrist_2 draw-time fallback active" in e for e in events) == 1
    rows = [json.loads(line) for line in (tmp_path / "track.jsonl").read_text().splitlines()]
    assert rows[-1]["camera"] == "wrist_2" and rows[-1]["fallback"] is True and rows[-1]["field"] == "added"
    assert np.linalg.norm(rows[-1]["moved_m"]) < 0.0005


def test_while_drawing_fallback_stops_on_real_move_yaw_alignment_and_far_behind(tmp_path):
    """With a real paired-hold XY and yaw offset in page_record: a still biased fallback frame is added, a real slide
    (> stop_m) or turn (> turn_gate after yaw alignment) trips field.loose (or drawn_far under RigidWatch), unread
    fallback frames do not double-count UNREAD_STOP, and _far_behind applies the paired-hold offset."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    w2_off = np.array([0.0060, -0.0035])   # 6.9 mm inter-camera offset (> stop_m 5 mm) to exercise alignment
    w2_yaw = np.radians(3.5)               # 3.5 deg mount yaw bias (eats most of 4.6 deg turn_gate if unaligned)
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005}}}, run_dir=tmp_path,
        page_record={"setup_index": 0, "gauge": _paired_holds(
            [w2_off, w2_off + np.array([0.0003, -0.0002])], [w2_yaw, w2_yaw],
        )},
        event=lambda *a, **k: None, _timed_moves=lambda since: [],
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [[0.0, 0.0, 0.0]], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._fallback_announced, tracker._pending_meta = {}, {}
    x0 = tracker.field.x.copy()

    # Unread primary + unread fallback -> only 1 unread StrokeReading recorded (no double count).
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 1.0}
    tracker._log("s0005-draw-1", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(miss), follow=np.eye(3))
    tracker._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.1, dict(miss), follow=np.eye(3),
                 fallback=(w2_view, True, 0))
    assert len(tracker.drawing["s0005"]) == 1 and tracker.drawing["s0005"][0].accepted is False

    # Still reading carrying the 6.9 mm XY offset and 3.5 deg + 2.0 deg (< 4.6 deg) yaw -> aligned and added (no false stop).
    still = {"fit": "markers", "tip_m": [float(w2_off[0] + 0.0004), float(w2_off[1] - 0.0002), 0.011],
             "inliers": 6, "rms_m": 0.0009, "accepted": True, "yaw_rad": float(w2_yaw + np.radians(2.0)),
             "moving": True, "utc": 1.5}
    assert tracker._log("s0005-draw-2b-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.5, dict(still),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) == "added"
    assert tracker.field.loose is None

    # Real 25 mm slide over the offset -> trips field.loose without mutating field.x.
    slid = {**still, "tip_m": [float(w2_off[0] + 0.025), float(w2_off[1]), 0.011], "yaw_rad": float(w2_yaw), "utc": 2.0}
    verdict = tracker._log("s0005-draw-3-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(slid),
                           follow=np.eye(3), fallback=(w2_view, True, 0))
    assert verdict == "held" and tracker.field.jump() == pytest.approx(0.025, abs=5e-4)
    np.testing.assert_array_equal(tracker.field.x, x0)

    # Real 12 deg rotation (> turn_gate 0.08 rad beyond yaw bias) with small aligned translation -> trips field.loose.
    tracker.field.loose = None
    turned = {**still, "tip_m": [float(w2_off[0] + 0.001), float(w2_off[1]), 0.011],
              "yaw_rad": float(w2_yaw + np.radians(12.0)), "utc": 3.0}
    assert tracker._log("s0005-draw-4-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.0, dict(turned),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) == "held"
    assert tracker.field.jump() > 0.005

    # Without paired holds, _log ignores accepted watch-only row.
    ex.page_record = {"setup_index": 1, "gauge": []}
    assert tracker._log("s0005-draw-8-wrist_2", "s0005", np.zeros(2), np.zeros(2), 6.0, dict(slid),
                        follow=np.eye(3), fallback=(w2_view, True, 0)) is None
    assert all(r.captured_at != 6.0 for r in tracker.drawing["s0005"])


def test_b1_unaccepted_watch_only_fallback_does_not_count_as_print_present(tmp_path):
    """B1: a 10 mm-off gauge-less watch-only fallback frame must not self-seed _stroke_print or count as print
    present, and a found-but-unaccepted (1-marker / unaligned) fallback frame must not be appended to drawing."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005}}}, run_dir=tmp_path,
        page_record={"setup_index": 0, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]])},
        event=lambda *a, **k: None, _timed_moves=lambda since: [],
        _stop_m=lambda: 0.005,
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [[0.0, 0.0, 0.0]], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._fallback_announced = {}
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}

    # (a) 10 mm-off gauge-less watch-only fallback frame must neither self-seed _stroke_print nor append.
    gl_10mm = {"moving": True, "surface": False, "fit": None, "error": "gauge read no surface",
               "print_markers": 5, "print_fit": [0.0, -0.010, 0.0], "print_at": [0.0, 0.0],
               "print_off_m": [0.0, 0.010]}
    tracker._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(gl_10mm),
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker.drawing.get("s0005", []) == []
    assert tracker._stroke_print == {}

    # (b) Found-but-unaccepted (1-marker, raw unaligned tip_xy near stroke) must not be appended or count as present.
    one_marker = {"moving": True, "fit": "markers", "tip_m": [0.001, 0.001, 0.011], "inliers": 1,
                  "rms_m": 0.001, "accepted": False, "utc": 2.0}
    tracker._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(one_marker),
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker.drawing.get("s0005", []) == []
    # 3 consecutive unread session-camera frames remain unread for UNREAD_STOP despite interleaved fallback rows.
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 3.0}
    for k in range(3):
        tracker._log(f"s0005-draw-p{k}", "s0005", np.zeros(2), np.zeros(2), 3.0 + k, dict(miss), follow=np.eye(3))
        tracker._log(f"s0005-draw-f{k}-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.1 + k, dict(gl_10mm),
                     follow=np.eye(3), fallback=(w2_view, True, 0))
        tracker._log(f"s0005-draw-u{k}-wrist_2", "s0005", np.zeros(2), np.zeros(2), 3.2 + k, dict(one_marker),
                     follow=np.eye(3), fallback=(w2_view, True, 0))
    assert len(tracker.drawing["s0005"]) == 3
    assert not any(ArmExecutor._print_under(ex, op, r) for r in tracker.drawing["s0005"])


def test_b2_fallback_offset_requires_two_paired_holds_within_spread_and_logs_once(tmp_path):
    """B2 + N8: watch-only fallback requires >= 2 used paired accepted holds with pairwise XY spread <= 1.0 mm;
    0 pairs, 1 pair, unaccepted primary, unused holds, and > 1.0 mm spread disable polling and emit one log event."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    events = []
    ex = SimpleNamespace(
        stack={"page": {"track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        run_dir=tmp_path, page_record={"setup_index": 0, "gauge": []},
        event=lambda kind, text, op_id="": events.append(text), _timed_moves=lambda since: [],
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [], [], {}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._grabs, tracker._grabber, tracker._fallback_req = [], None, None
    tracker._fallback_announced = {}
    miss = {"fit": None, "error": "no marker of the print seen", "moving": True, "utc": 1.0}

    # 1) 0 paired holds -> disabled, never queued, logged once.
    assert tracker._fallback_offset("wrist_2") is None
    tracker._queue_fallback(miss, "s0005", 0, None)
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req is None
    assert sum("wrist_2 draw-time fallback inactive (0 paired holds" in e for e in events) == 1

    # 2) 1 paired hold -> disabled, not polled.
    ex.page_record = {"setup_index": 1, "gauge": _paired_holds([[0.002, -0.004]])}
    assert tracker._fallback_offset("wrist_2") is None
    assert tracker._fallback_ready("wrist_2") is False
    assert any("1 paired hold" in e for e in events)

    # 3) Primary unaccepted at holds (even with 2 holds) -> disabled.
    ex.page_record = {"setup_index": 2, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]], primary_accepted=False)}
    assert tracker._fallback_offset("wrist_2") is None

    # 4) Unused holds ignored; stepped-down retries sharing one touch index count as only 1 hold.
    ex.page_record = {"setup_index": 3, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]], unused=True)}
    assert tracker._fallback_offset("wrist_2") is None
    stepped = [{**h, "touch": 0} for h in _paired_holds([[0.002, -0.004], [0.002, -0.004], [0.002, -0.004]])]
    ex.page_record = {"setup_index": 30, "gauge": stepped}
    assert tracker._fallback_offset("wrist_2") is None

    # 5) >= 2 paired holds with max_dist_to_median > 1.0 mm (2.4 mm apart -> 1.20 mm from median) -> disabled.
    ex.page_record = {"setup_index": 4, "gauge": _paired_holds([[0.0020, -0.0040], [0.0044, -0.0040]])}
    assert tracker._fallback_offset("wrist_2") is None
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req is None
    assert any("max_dist_to_median 1.20 mm > 1.00 mm" in e for e in events)

    # 6) >= 2 paired holds (3 holds) within 1.0 mm pairwise spread -> active, median XY and median yaw applied.
    ex.page_record = {"setup_index": 5, "gauge": _paired_holds(
        [[0.0020, -0.0040], [0.0026, -0.0040], [0.0022, -0.0036]],
        [np.radians(1.0), np.radians(2.0), np.radians(1.5)],
    )}
    align = tracker._fallback_offset("wrist_2")
    assert align is not None
    np.testing.assert_allclose(align[0], [0.0022, -0.0040], atol=1e-9)
    assert align[1] == pytest.approx(np.radians(1.5), abs=1e-9)
    tracker._queue_fallback(miss, "s0005", 0, None)
    assert tracker._fallback_req == ("s0005", 0)
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 1
    # Re-calling on same setup_index does not duplicate the active event; drop_skin resets for next page.
    tracker._announce_fallbacks()
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 1
    tracker.drop_skin()
    tracker._announce_fallbacks()
    assert sum("wrist_2 draw-time fallback active (3 paired holds" in e for e in events) == 2


def test_b3_explicit_opt_in_fallback_cameras_and_filter_camera_path(tmp_path, monkeypatch):
    """B3: page.locate.cameras alone never enables draw-time fallback; page.track.fallback_cameras enables watch-only
    fallback, while page.track.cameras enables filter-backed (watch_only=False) fallback without duplication."""
    from types import SimpleNamespace

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    monkeypatch.setattr(Tracker, "_views", lambda self, roles: [w2_view] if "wrist_2" in roles else [])
    def base_ex(track_cfg):
        return SimpleNamespace(
            stack={"page": {"size_m": [0.1, 0.1], "clear_m": [0.08, 0.08],
                            "locate": {"cameras": ["wrist_2"]}, "track": track_cfg}},
            arm="xarm", repo=tmp_path, run_dir=tmp_path, overhead_at=0.0,
            io=SimpleNamespace(q=np.zeros(7)), kin=SimpleNamespace(), page_record={},
            _curved=lambda: False, _timed_moves=lambda since: [], event=lambda *a, **k: None,
        )
    # Default rig config: locate.cameras=[wrist_2], track.cameras=[], track.fallback_cameras=[] -> no fallback views.
    t_default = Tracker(base_ex({"mode": "correct", "cameras": [], "fallback_cameras": []}),
                        None, None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                        {"mode": "correct", "cameras": [], "fallback_cameras": []})
    assert t_default.views == [] and t_default._draw_views == []

    # Opt-in filter camera (page.track.cameras) deduplicated against fallback_cameras -> watch_only=False, feeds filter.
    t_filter = Tracker(base_ex({"mode": "correct", "cameras": ["wrist_2"], "fallback_cameras": ["wrist_2"]}),
                       None, None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                       {"mode": "correct", "cameras": ["wrist_2"], "fallback_cameras": ["wrist_2"]})
    assert len(t_filter.views) == 1 and t_filter._draw_views == [(1, w2_view, False)]
    # Accepted watch_only=False fallback feeds PageFilter.add(camera=1, moving=True) and appends StrokeReading.
    accepted = {"fit": "markers", "tip_m": [0.001, -0.001, 0.011], "inliers": 6, "rms_m": 0.0008,
                "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": 1.0}
    verdict = t_filter._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, dict(accepted),
                            follow=np.eye(3), camera=1, fallback=(w2_view, False, 0))
    assert verdict == "added" and len(t_filter.field.samples) == 1
    assert len(t_filter.drawing["s0005"]) == 1 and t_filter.drawing["s0005"][0].accepted is True
    # Unaccepted watch_only=False fallback does NOT append to drawing.
    unacc = {**accepted, "inliers": 1, "accepted": False, "utc": 2.0}
    t_filter._log("s0005-draw-2-wrist_2", "s0005", np.zeros(2), np.zeros(2), 2.0, dict(unacc),
                  follow=np.eye(3), camera=1, fallback=(w2_view, False, 0))
    assert len(t_filter.drawing["s0005"]) == 1


def test_fallback_timing_provenance_exception_isolation_and_lifecycle_resets(tmp_path):
    """N1 (timing applied=False for watch-only), N6 (fallback grab exception does not kill session grabber),
    N7 + N9 (_fallback_req cleared on lifecycle transitions and ignored on op-id mismatch)."""
    import concurrent.futures
    import itertools
    from types import SimpleNamespace

    from tatbot_session.timing import pipeline

    w2_view = {"role": "wrist_2", "serial": "s-w2", "frame": "xarm/wrist_2_color_optical_frame",
               "cal": {"tip_cam_m": [0.0, 0.0, 0.15]}, "tip_cam": np.array([0.0, 0.0, 0.15])}
    emitted, events = [], []
    trace = SimpleNamespace(
        domain="host_monotonic",
        emit=lambda kind, **kw: emitted.append((kind, kw)) or f"m-{len(emitted)}",
    )
    now = [10.0]
    ex = SimpleNamespace(
        arm="xarm", pipeline_trace=trace, run_dir=tmp_path,
        clock=SimpleNamespace(now=lambda: now[0], utc=lambda: 1e9 + now[0]),
        stack={"page": {"track": {"stop_m": 0.005, "fallback_cameras": ["wrist_2"]}}},
        page_record={"setup_index": 0, "gauge": _paired_holds([[0.002, -0.004], [0.002, -0.004]])},
        _followed=lambda: np.eye(3), _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append((kind, text)),
    )
    tracker = Tracker.__new__(Tracker)
    tracker.ex, tracker.field, tracker._fed = ex, PageFilter(), 0.0
    tracker.ends, tracker.pending, tracker.rigid = [], [], None
    tracker.drawing, tracker.drawing_tilt, tracker.drawing_gap = {}, None, None
    tracker.print_held, tracker.printed, tracker._stroke_print = [], [], {}
    tracker._timing_applied = {0: "m-session-1"}
    tracker._draw_views = [(0, w2_view, True)]
    tracker._grabs, tracker._grab_meta, tracker._pending_meta = [], {}, {}
    tracker._fallback_announced, tracker._fallback_req = {}, None
    tracker.stroke_s, tracker._grabbed, tracker._count = 0.5, -np.inf, itertools.count(1)
    tracker.lift_reading, tracker._drawn_end = False, {}

    # N1: watch-only accepted fallback must emit applied=False and NOT overwrite _timing_applied[0].
    fb_row = {"fit": "markers", "tip_m": [0.002, -0.004, 0.011], "inliers": 6, "rms_m": 0.0008,
              "accepted": True, "yaw_rad": 0.0, "moving": True, "utc": 1.0,
              pipeline.INFO: {"measurement": "m-w2-1", "submitted_host_mono_s": 1.0}}
    tracker._log("s0005-draw-1-wrist_2", "s0005", np.zeros(2), np.zeros(2), 1.0, fb_row,
                 follow=np.eye(3), fallback=(w2_view, True, 0))
    assert tracker._timing_applied[0] == "m-session-1"
    assert emitted[-1][0] == "measurement_applied" and emitted[-1][1]["applied"] is False

    # N6: synchronous exception in _view_camera inside _submit_fallback_grab must NOT kill _grabber.
    session_submits = []

    class DummyGrabber:
        def submit(self, fn, *args, **kwargs):
            session_submits.append((fn, args))
            fut = concurrent.futures.Future()
            fut.set_result(None)
            return fut

    tracker._grabber = DummyGrabber()
    tracker._view_camera = lambda view: (_ for _ in ()).throw(RuntimeError("preview closed"))
    tracker._fallback_req = ("s0005", 0)
    op = {"id": "s0005", "points_m": [[0.0, 0.0], [0.02, 0.0]]}
    assert tracker.while_drawing(op, 0.005) is False
    assert tracker._grabber is not None   # session camera grabber stays alive
    assert len(session_submits) == 1      # fell through cleanly to normal session grab
    assert any("fallback grab failed: preview closed" in text for _, text in events)

    # N7 + N9: op-id mismatch skips fallback without polling; lifecycle methods clear _fallback_req.
    tracker._grabs.clear()
    view_calls = []
    tracker._view_camera = lambda view: view_calls.append(view["role"]) or None
    tracker._grabbed = now[0]   # suppress normal timed grab
    tracker._fallback_req = ("s0004", 0)
    assert tracker.while_drawing(op, 0.005) is False
    assert tracker._fallback_req is None and view_calls == []

    for method, args in (
        (tracker.drop_skin, ()),
        (tracker.after_lift, (op,)),
        (tracker.log_ready, ()),
        (tracker.followed, ()),
        (tracker.rebased, ()),
        (tracker.retracked, (0.01, 0.05)),
    ):
        tracker._fallback_req = ("s0005", 0)
        method(*args)
        assert tracker._fallback_req is None, method.__name__

    # at_hover also clears _fallback_req before and after drain.
    tracker._grab = lambda *a, **k: None
    tracker._fallback_req = ("s0005", 0)
    tracker.at_hover("s0005-hover", "s0005", [0.0, 0.0])
    assert tracker._fallback_req is None


def test_a_constellation_job_is_read_by_its_own_sticker_layout(monkeypatch):
    """A constellation page's frame is read by its stickers' layout (the job's `tile`), as an installed print's is:
    the fit gets that layout, never 'constellation mode' and no fit; without one it is no fit, as before."""
    from tatbot_session import track

    layout = object()
    seen = []

    def fit(job, base_from_page, gauged, markers=None):
        seen.append(track._tile(job))
        return {"fit": "markers", "accepted": True, "surface": True, "tip_m": [0.0, 0.0, 0.0], "margin": 1.0}

    monkeypatch.setattr(track, "_TILE", None)
    monkeypatch.setattr(track, "_fit", fit)
    monkeypatch.setattr(track, "_vision_path", lambda: None)
    job = {"constellation_ids": {101, 102}, "used": np.eye(4), "overhead": None, "bgr": None}
    out = track._read({**job, "tile": layout})
    assert out["accepted"] and out["fit"] == "markers" and seen == [layout]
    out = track._read(job)
    assert out["fit"] is False and out["error"] == "constellation mode" and seen == [layout]


def test_a_frame_in_flight_as_a_move_stops_the_stroke_is_dropped_before_the_wait_not_logged_after_it(tmp_path, monkeypatch):
    """A stroke's frame (0.2 s apart) still with the workers when the overhead read the print 28.9 mm off was left for
    Tracker.close, which ran after the arm's retract and the ~9.5 s wait for the sheet to be still: its tip on the
    print was logged then, on a page the arm had left (sim2, 2026-12-05). The retract drops what was not yet logged."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track
    from tatbot_session.executor_track import _TrackMixin

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: SimpleNamespace())
    events = []
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: None, take_camera=lambda: SimpleNamespace(close=lambda: None),
                         event=lambda kind, text, op_id="": events.append((kind, text)), overhead_at=0.0)
    tracker = Tracker.start(ex)
    events.clear()   # the start's own lines
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or "held")
    cancelled = []

    class _Future:
        def __init__(self, name):
            self.name = name

        def done(self):
            return False

        def result(self):
            return {}

        def cancel(self):
            cancelled.append(self.name)
            return False

    fit_fut, grab_fut = _Future("fit"), _Future("grab")
    tracker.pending = [("s0002-draw-7", "s0002", None, None, 36.0, None, 0, fit_fut)]
    tracker._grabs = [("s0002-draw-8", "s0002", None, grab_fut)]
    tracker._pending_meta = {fit_fut: ({"role": "wrist_2"}, True)}
    tracker._grab_meta = {grab_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 0)

    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))   # as the arm retracts
    tracker._take(wait=True)   # what close then reads, after the wait
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._grabs == []
    assert tracker._pending_meta == {} and tracker._grab_meta == {} and tracker._fallback_req is None
    assert sorted(cancelled) == ["fit", "grab"]
    assert events == [(track.Event.KIND_PAGE, "track: 2 frame(s) taken before the stop dropped unread")]
    assert tracker.drop_unread() == 0 and len(events) == 1   # nothing left: nothing said


def test_drop_unread_handles_futures_without_cancel_and_clears_state_before_cancelling(tmp_path, monkeypatch):
    """Sim futures (e.g. WristPort readers/grabber without .cancel()) drop unread cleanly with zero error events,
    and queues/fallback metadata are cleared before cancelling so a failing cancel never leaves frames for close."""
    from types import SimpleNamespace

    from tatbot_session import gauge, track
    from tatbot_session.executor_track import _TrackMixin

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(track, "ProcessPoolExecutor", lambda n, **kw: SimpleNamespace())
    events = []
    ex = SimpleNamespace(stack={"page": {"track": {"mode": "log"}, "pattern_id": "p", "locate": {}}}, arm="xarm",
                         sensing=SimpleNamespace(wrist="real"), run_dir=tmp_path, repo=tmp_path, _curved=lambda: False,
                         _settle=lambda: None, take_camera=lambda: SimpleNamespace(close=lambda: None),
                         event=lambda kind, text, op_id="": events.append((kind, text)), overhead_at=0.0)
    tracker = Tracker.start(ex)
    events.clear()
    logged = []
    monkeypatch.setattr(tracker, "_log", lambda name, *a, **k: logged.append(name) or "held")

    class _NoCancelFuture:
        def __init__(self, value):
            self._value = value

        def done(self):
            return False

        def result(self):
            return self._value

    fit_fut, grab_fut = _NoCancelFuture({}), _NoCancelFuture(())
    assert not hasattr(fit_fut, "cancel") and not hasattr(grab_fut, "cancel")
    tracker.pending = [("s0002-draw-7", "s0002", None, None, 36.0, None, 0, fit_fut)]
    tracker._grabs = [("s0002-draw-8", "s0002", None, grab_fut)]
    tracker._pending_meta = {fit_fut: ({"role": "wrist_2"}, True)}
    tracker._grab_meta = {grab_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 0)

    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))
    tracker._take(wait=True)
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._grabs == []
    assert tracker._pending_meta == {} and tracker._grab_meta == {} and tracker._fallback_req is None
    assert events == [(track.Event.KIND_PAGE, "track: 2 frame(s) taken before the stop dropped unread")]
    assert not any(kind == track.Event.KIND_ERROR for kind, _ in events)

    # Even if a future's cancel() raises, queues and fallback metadata are already cleared before cancel runs.
    class _BrokenCancelFuture(_NoCancelFuture):
        def cancel(self):
            raise RuntimeError("cancel boom")

    bad_fut = _BrokenCancelFuture({})
    tracker.pending = [("s0002-draw-9", "s0002", None, None, 37.0, None, 0, bad_fut)]
    tracker._pending_meta = {bad_fut: ({"role": "wrist_2"}, True)}
    tracker._fallback_req = ("s0002", 1)
    events.clear()
    _TrackMixin._drop_reads(SimpleNamespace(_later=[], tracker=tracker, event=ex.event))
    tracker._take(wait=True)
    tracker.drain(wait=True)
    assert logged == [] and tracker.pending == [] and tracker._pending_meta == {} and tracker._fallback_req is None
    assert events == [(track.Event.KIND_ERROR, "track: unread frames not dropped: cancel boom")]


def test_detect_constellation_markers_suppresses_cross_pass_duplicates():
    """Cross-pass duplicate detections separated by > 12 px are dropped, while close detections merge cleanly."""
    import cv2
    from tatbot_session.track import _detect_constellation_markers, _merge_constellation_pass

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    marker = draw_marker(dictionary, 101, 40)
    img = np.full((200, 300, 3), 240, np.uint8)
    for x0 in (40, 200):
        img[60:100, x0:x0 + 40] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    assert 101 not in _detect_constellation_markers(img, {101})

    c0 = np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]])
    c_near = c0 + [3.0, 0.0]
    c_far = c0 + [25.0, 0.0]
    out, dups = {}, set()
    _merge_constellation_pass([c0[None, ...]], np.array([102]), {102, 103}, out, dups)
    _merge_constellation_pass([c_near[None, ...]], np.array([102]), {102, 103}, out, dups)
    assert 102 in out and 102 not in dups

    _merge_constellation_pass([c0[None, ...]], np.array([103]), {102, 103}, out, dups)
    _merge_constellation_pass([c_far[None, ...]], np.array([103]), {102, 103}, out, dups)
    assert 103 in dups


def test_corner_depths_and_lift_constellation_corners_handle_depth_none():
    """Missing depth returns NaNs in _corner_depths and {} in lift_constellation_corners without raising."""
    from tatbot_session.track import _corner_depths, lift_constellation_corners

    bgr = np.zeros((100, 100, 3), np.uint8)
    k = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]])
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}, "depth_units_m": 1e-4}
    rays = np.zeros((4, 2))
    depths = _corner_depths({"bgr": bgr, "depth": None, "meta": meta}, rays, k)
    assert len(depths) == 4 and all(np.isnan(d) for d in depths)
    assert lift_constellation_corners(bgr, None, meta, {100: np.zeros((4, 2))}, np.eye(4)) == {}


def test_views_warns_and_falls_back_on_mismatched_or_missing_gauge(tmp_path, monkeypatch):
    """track.views checks measured_with == fitted_tool and falls back cleanly instead of failing setup."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    (tmp_path / "wrist-gauge-xarm-wrist_2.json").write_text(json.dumps({
        "measured_with": "old-tool", "tip_cam_m": [0.0, 0.0, 0.15],
    }))
    events = []
    ex = SimpleNamespace(
        repo=Path(__file__).resolve().parents[3],
        arm="xarm",
        tool_id="lutin-3rl-bugpin",
        io=SimpleNamespace(q=np.zeros(7)),
        kin=SimpleNamespace(frame=lambda q, f: np.eye(4)),
        event=lambda kind, text: events.append((kind, text)),
    )
    res = track.views(ex, ["wrist_2"], {})
    assert len(res) == 1 and res[0]["role"] == "wrist_2"
    assert "no wrist gauge calibration" in res[0]["cal"]["source"]
    assert res[0]["tip_cam"] is None
    assert any("measured with old-tool" in text for _, text in events)


def test_views_carries_mount_from_camera_without_180_flip_and_blocks_stale_primary_cal(tmp_path, monkeypatch):
    """Calibrated wrist_1 + uncalibrated/mismatched wrist_2 must transform mount_from_camera through inv(view_from_cam)
    and fall back cleanly when ex.io.q is None or primary cal measured_with mismatches."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session import gauge, track

    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    t_tcp = np.eye(4, dtype=float)
    t_tcp[:3, 3] = [0.35, 0.0, 0.10]
    t_mount = np.eye(4, dtype=float)
    t_mount[:3, 3] = [0.35, 0.0, 0.17]

    # wrist_1 faces +Z in mount; wrist_2 is rotated 180 deg around Z relative to wrist_1
    t_w1 = np.eye(4, dtype=float)
    t_w1[:3, 3] = [0.40, 0.02, 0.15]
    t_w2 = np.eye(4, dtype=float)
    t_w2[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    t_w2[:3, 3] = [0.30, -0.02, 0.15]

    mount_from_w1 = np.linalg.inv(t_mount) @ t_w1
    tip_mount = (t_tcp[:3, 3] - t_mount[:3, 3]).tolist()
    tip_w1 = (np.linalg.inv(t_w1)[:3, :3] @ (t_tcp[:3, 3] - t_w1[:3, 3])).tolist()
    cal_w1 = {
        "measured_with": "lutin-3rl-bugpin",
        "mount_from_camera": mount_from_w1.tolist(),
        "tip_mount_m": tip_mount,
        "tip_cam_m": tip_w1,
        "cone_end_cam_m": [0.0, 0.0, 0.02],
    }

    # io has no .q attribute (falls back to .measured())
    ex = SimpleNamespace(
        repo=Path(__file__).resolve().parents[3],
        arm="xarm",
        tool_id="lutin-3rl-bugpin",
        io=SimpleNamespace(measured=lambda: np.zeros(7)),
        kin=SimpleNamespace(frame=lambda q, f: t_w2 if "realsense2" in f else t_w1),
        event=lambda kind, text: None,
    )
    res = track.views(ex, ["wrist_2"], cal_w1)
    assert len(res) == 1
    pose = track._constellation_camera_pose({"tcp": t_tcp, "cal": res[0]["cal"], "base_from_camera": t_w2})
    assert pose is not None
    np.testing.assert_allclose(pose[:3, :3], t_w2[:3, :3], atol=1e-9)
    np.testing.assert_allclose(pose[:3, 3], t_w2[:3, 3], atol=1e-9)

    # Stale primary cal measured_with != fitted_tool must NOT be carried onto wrist_2
    stale_w1 = {**cal_w1, "measured_with": "stale-tool"}
    res_stale = track.views(ex, ["wrist_2"], stale_w1)
    assert "no wrist gauge calibration" in res_stale[0]["cal"]["source"]
    assert res_stale[0]["tip_cam"] is None


def test_resolve_modes_promotes_constellation_fused_without_breaking_stencil(tmp_path):
    """_resolve_modes resolves constellation_scalp, promotes constellation=='fused' when page.source=='constellation',
    and keeps legacy stencil mode as 'shadow'."""
    from pathlib import Path
    from types import SimpleNamespace

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "forearm"}}))
    ex_const = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="ink"),
        tool_id="lutin-3rl-bugpin", sensing=SimpleNamespace(wrist="real"),
        stack={"page": {"source": "constellation"}}, page_record={}, event=lambda *a, **k: None,
    )
    _, _, modes_const = Tracker._resolve_modes(ex_const, {})
    assert modes_const["constellation"] == "fused"

    _, _, modes_forced_off = Tracker._resolve_modes(ex_const, {"trackers": {"constellation": "off"}})
    assert modes_forced_off["constellation"] == "off"

    ex_stencil = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="ink"),
        tool_id="lutin-3rl-bugpin", sensing=SimpleNamespace(wrist="real"),
        stack={"page": {"source": "stencil"}}, page_record={}, event=lambda *a, **k: None,
    )
    _, _, modes_stencil = Tracker._resolve_modes(ex_stencil, {})
    assert modes_stencil["constellation"] == "shadow"


def _make_constellation_tracker_fixture(tmp_path, profile: str = "rigid"):
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import (
        CameraIntrinsics,
        ConstellationReference,
        fit_constellation_frame,
        project_points,
    )
    from tatbot_session.reading_log import ReadingLog

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "scalp"}}))
    (tmp_path / "track").mkdir(exist_ok=True)
    corners = {
        414: np.array([[0.34, 0.06, 0.05], [0.352, 0.06, 0.05], [0.352, 0.072, 0.05], [0.34, 0.072, 0.05]]),
        415: np.array([[0.30, 0.13, 0.05], [0.312, 0.13, 0.05], [0.312, 0.142, 0.05], [0.30, 0.142, 0.05]]),
        444: np.array([[0.34, 0.10, 0.05], [0.352, 0.10, 0.05], [0.352, 0.112, 0.05], [0.34, 0.112, 0.05]]),
        445: np.array([[0.27, 0.08, 0.05], [0.282, 0.08, 0.05], [0.282, 0.092, 0.05], [0.27, 0.092, 0.05]]),
    }
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    base_frame = fit_constellation_frame(corners)
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(k)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]

    events = []
    ex = SimpleNamespace(
        repo=repo, run_dir=tmp_path, arm="xarm", tool_id=None, pen=SimpleNamespace(mode="hover"),
        stack={"page": {"source": "constellation", "trim": {"xarm": [0.0, 0.0]},
                        "track": {"mode": "correct", "stop_m": 0.008}}},
        camera=base_frame.copy(), overhead=base_frame.copy(), overhead_at=0.0,
        slid=np.eye(4), correction=np.eye(4), _constellation_warp=None,
        used=lambda: ex.camera @ ex.correction,
        _followed=lambda: (np.linalg.inv(ex.used()) @ ex.slid @ ex.used())[np.ix_([0, 1, 3], [0, 1, 3])],
        _timed_moves=lambda since: [],
        event=lambda kind, text, op_id="": events.append((kind, op_id, text)),
    )
    trk = Tracker.__new__(Tracker)
    trk.ex = ex
    trk.field = PageFilter()
    trk._fed = 0.0
    trk.pending = []
    trk.ends, trk.print_held, trk.printed, trk._stroke_print = [], [], [], {}
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk.views, trk._draw_views = (), ()
    trk._pending_meta, trk._fallback_req, trk._fallback_announced = {}, None, {}
    trk._drawn_end, trk._viewing, trk.lift_reading, trk.hover_print_gap = {}, False, True, None
    trk.skin, trk.wide, trk.drawn_far = None, [], None
    trk.seed_apart = frozenset()
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.constellation = None
    trk._constellation_t0 = 0.0
    trk.set_constellation(ref, profile=profile, t0=0.0)
    trk.readings = ReadingLog(ex, "wrist-gauge-xarm-wrist_1.json", [])

    def obs_row(live_corners: dict[int, np.ndarray], tcp_xy_page=(0.0, 0.0)):
        tcp_3d = ex.used().copy()
        tcp_3d[:3, 3] = tcp_3d[:3, :3] @ np.array([tcp_xy_page[0], tcp_xy_page[1], 0.01]) + tcp_3d[:3, 3]
        tcp_3d[:3, 2] = -ex.used()[:3, 2]
        shown = {m: project_points(c4, t_bc, intr) for m, c4 in live_corners.items()}
        meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}
        return {
            "fit": None, "error": "no fiducial-tile print installed for the page",
            "_constellation_obs": (t_bc, meta, shown), "_constellation_tcp": tcp_3d,
        }

    return ex, trk, corners, obs_row


def test_active_constellation_tracker_drives_page_filter_with_tile_none(tmp_path, monkeypatch):
    """With _TILE=None, fused ConstellationTracker drives PageFilter without double-shifting after follow."""
    from scipy.spatial.transform import Rotation
    from tatbot_session import track

    monkeypatch.setattr(track, "_TILE", None)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="rigid")
    try:
        # 1) Setup pose -> added
        v0 = trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(corners))
        assert v0 == "added" and len(trk.field.samples) == 1

        # 2) Shifted (+5 mm X, +3 deg Z) -> two agreeing readings shift PageFilter cleanly
        r_s = Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
        ctr = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
        t_s = np.array([0.005, 0.0, 0.0]) - (r_s - np.eye(3)) @ ctr
        shifted = {m: c @ r_s.T + t_s for m, c in corners.items()}
        v1 = trk._log("s0002-hover", "s0002", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 2.0, obs_row(shifted))
        v2 = trk._log("s0002-hover2", "s0002", np.array([0.005, 0.0]), np.array([0.005, 0.0]), 2.5,
                      obs_row(shifted, tcp_xy_page=(0.005, 0.0)))
        assert v1 in ("added", "held", "moved") and v2 in ("added", "moved")
        op = {"id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
        corr_op, corr = trk.field.snapshot(ex._followed()).corrected(op)
        np.testing.assert_allclose(corr_op["points_m"][0], [0.005, 0.0], atol=8e-4)
        np.testing.assert_allclose(corr[0], [-0.005, 0.0], atol=8e-4)

        # 3) Simulate _follow_sheet updating correction & slid (camera invariant): next read has ~0 residual
        step = np.eye(4, dtype=float)
        step[:3, :3], step[:3, 3] = r_s, t_s
        ex.correction = np.linalg.inv(ex.camera) @ step @ ex.camera @ ex.correction
        ex.slid = step
        trk.followed()
        v3 = trk._log("s0003-hover", "s0003", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 3.0,
                      obs_row(shifted), follow=ex._followed())
        assert v3 in ("added", "moved")
        corr_after = trk.field.snapshot(ex._followed()).corrected(op)[1]
        np.testing.assert_allclose(corr_after[0], [0.0, 0.0], atol=8e-4)
    finally:
        trk.readings.close()

    rows = [json.loads(line) for line in (tmp_path / "track-readings.jsonl").read_text().splitlines()]
    assert rows and all(r["tracker"] == "constellation" and r["mode"] == "fused" for r in rows)


def test_active_constellation_compliant_surface_plans_warped_strokes(tmp_path, monkeypatch):
    """Non-rigid constellation warp updates ex.surface() -> WarpedSurface and ex.plan lifts/tilts strokes."""
    from pathlib import Path

    from tatbot_motion import Kinematics, PenDown, load_motion, plan_op
    from tatbot_session import track
    from tatbot_session.curved import WarpedSurface

    monkeypatch.setattr(track, "_TILE", None)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="forearm_medium")
    try:
        warped_corners = {m: c + (np.array([0.0, 0.0, 0.0025]) if m == 414 else np.zeros(3))
                          for m, c in corners.items()}
        trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(warped_corners))
        assert ex._constellation_warp is not None and ex._constellation_warp.locked
        from tatbot_motion.surface import PageSurface

        surf = WarpedSurface(PageSurface(ex.used()), ex._constellation_warp)
        assert not surf.flat
        kin = Kinematics.from_repo(Path(__file__).resolve().parents[3], "xarm")
        motion = load_motion()
        op = {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[-0.01, 0.0], [0.01, 0.0]]}
        traj = plan_op(op, base_from_page=ex.used(), q_seed=np.asarray(kin.arm_model.rest, float),
                       kin=kin, motion=motion, speed_m_s=0.005, surface=surf, pen=PenDown("hover", 0.005, 0.0))
        assert len(traj.t) > 2
    finally:
        trk.readings.close()


def test_legacy_stencil_mode_regression_with_shadow_constellation(tmp_path):
    """Legacy stencil mode keeps _fit + shadow_constellation working identically without altering PageFilter."""
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    trk.tracker_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "shadow"}
    try:
        row = {
            **obs_row(corners),
            "fit": "markers", "tip_m": [0.001, 0.002, 0.0], "cam_from_print": np.eye(4).tolist(),
            "yaw_rad": 0.0, "inliers": 4, "ids": [1, 2, 3, 4], "rms_m": 0.0007, "accepted": True,
        }
        verdict = trk._log("s0001", "s0001", np.array([0.0, 0.0]), np.zeros(2), 1.0, row)
        assert verdict == "added"
        assert ex._constellation_warp is None
        np.testing.assert_allclose(trk.field.samples[0][2], [0.001, 0.002])
    finally:
        trk.readings.close()
    rows = [json.loads(line) for line in (tmp_path / "track-readings.jsonl").read_text().splitlines()]
    assert any(r["tracker"] == "wrist_tags" and r["mode"] == "fused" for r in rows)
    assert any(r["tracker"] == "constellation" and r["mode"] == "shadow" for r in rows)


def test_submit_includes_fk_tcp_for_moving_fallback_constellation_camera_pose():
    """_constellation_camera_pose uses fk_tcp when tcp and move_tcp are absent on moving fallback jobs."""
    from tatbot_session import track

    t_tcp = np.eye(4, dtype=float)
    t_tcp[:3, 3] = [0.35, 0.05, 0.02]
    cal = {
        "mount_from_camera": np.array([[1, 0, 0, 0.04], [0, 1, 0, -0.01], [0, 0, 1, 0.02], [0, 0, 0, 1]], float),
        "tip_mount_m": [0.0, 0.0, 0.08],
        "tip_cam_m": [-0.04, 0.01, 0.06],
    }
    pose = track._constellation_camera_pose({
        "tcp": None, "move_tcp": None, "fk_tcp": t_tcp, "cal": cal, "base_from_camera": np.eye(4),
    })
    np.testing.assert_allclose(pose[:3, :3] @ np.array(cal["tip_cam_m"]) + pose[:3, 3], t_tcp[:3, 3], atol=1e-9)


def test_executor_surface_propagates_oop_se3_and_correction_and_warp_changed(tmp_path, monkeypatch):
    """End-to-end ex.surface() propagates rigid Z/pitch/roll (rigid & compliant), reconciles ex.correction,
    and _warp_changed_m catches uniform normal swell without false-firing on None -> rigid WarpField."""
    from pathlib import Path
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation
    from tatbot_session import track
    from tatbot_session.constellation import (
        ConstellationReference,
        OverheadObservation,
        fit_constellation_frame,
        project_points,
    )
    from tatbot_session.curved import WarpedSurface
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.page_filter import PageFilter
    from tatbot_session.reading_log import ReadingLog

    monkeypatch.setattr(track, "_TILE", None)
    _, _, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="forearm_medium")
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    base_frame = fit_constellation_frame(corners)
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    intr = track.CameraIntrinsics(k)
    t_bc = np.eye(4)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]

    ex = ArmExecutor.__new__(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.run_dir = tmp_path
    ex.arm = "xarm"
    ex.tool_id = None
    ex.pen = SimpleNamespace(mode="hover")
    ex.stack = {"page": {"source": "constellation", "trim": {"xarm": [0.0, 0.0]},
                         "surface": {"mode": "fitted", "source_replan_m": 0.0005},
                         "track": {"mode": "correct", "stop_m": 0.008}}}
    ex.camera = base_frame.copy()
    ex.overhead = base_frame.copy()
    ex.overhead_at = 0.0
    ex.slid = np.eye(4)
    # Non-identity gauge hold correction (+2.5 mm Z, +2 mm X)
    ex.correction = np.eye(4)
    ex.correction[:3, 3] = [0.002, -0.001, 0.0025]
    ex.surface_field = None
    ex._surface_chart = None
    ex.surface_source = None
    ex.marks = None
    ex._constellation_warp = None
    ex._constellation_ref = ref
    ex._constellation_profile = "rigid"
    ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: None, event=lambda *a, **k: None)
    ex.event = lambda *a, **k: None

    trk = track.Tracker.__new__(track.Tracker)
    trk.ex = ex
    trk.field = PageFilter()
    trk._fed = 0.0
    trk.pending = []
    trk.ends, trk.print_held, trk.printed, trk._stroke_print = [], [], [], {}
    trk.drawing, trk.drawing_tilt, trk.drawing_gap = {}, {}, {}
    trk.drawing_tilt_step, trk._tilt_prev = {}, {}
    trk.views, trk._draw_views = (), ()
    trk._pending_meta, trk._fallback_req, trk._fallback_announced = {}, None, {}
    trk._drawn_end, trk._viewing, trk.lift_reading, trk.hover_print_gap = {}, False, True, None
    trk.skin, trk.wide, trk.drawn_far = None, [], None
    trk.seed_apart = frozenset()
    trk.tracker_modes = {"wrist_tags": "off", "overhead_tags": "off", "constellation": "fused"}
    trk.constellation = None
    trk._constellation_t0 = 0.0
    trk.set_constellation(ref, profile="rigid", t0=0.0)
    trk.readings = ReadingLog(ex, "wrist-gauge-xarm-wrist_1.json", [])
    try:
        # 1) Identity constellation + non-identity ex.correction: _constellation_ref_frame reconciles with used()
        np.testing.assert_allclose(trk._constellation_ref_frame(), ex.used(), atol=1e-12)
        row0 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in corners.items()})}
        assert trk._log("h0", "s0", None, np.zeros(2), 1.0, row0) == "added"
        np.testing.assert_allclose(trk.field.samples[-1][2], [0.0, 0.0], atol=2e-4)
        assert ex.surface() is None  # rigid identity: no out-of-plane delta -> flat None
        op = {"id": "s0", "points_m": [[-0.01, 0.0], [0.01, 0.0]]}
        assert ex._warp_changed_m(None, ex._constellation_warp, op) == pytest.approx(0.0, abs=1e-9)

        # 2) Combined rigid +3 mm Z, +2.5 deg pitch, -2 deg roll + in-plane +5 mm X on "rigid" profile
        w_id = ex._constellation_warp
        ctr = base_frame[:3, 3]
        r_oop = Rotation.from_euler("xyz", [-2.0, 2.5, 0.0], degrees=True).as_matrix()
        t_oop = np.array([0.005, 0.0, 0.003]) - (r_oop - np.eye(3)) @ ctr
        moved = {m: c @ r_oop.T + t_oop for m, c in corners.items()}
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, **k: OverheadObservation(moved, captured_at=2.0),
            event=lambda *a, **k: None,
        )
        row1 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in moved.items()})}
        trk._log("h1", "s1", None, np.zeros(2), 2.0, row1)
        surf_rigid_oop = ex.surface()
        assert isinstance(surf_rigid_oop, WarpedSurface) and not surf_rigid_oop.flat
        pts_lifted, nrm_lifted = surf_rigid_oop.lift(np.array([[0.005, 0.0]]))
        # Out-of-plane Z = +3 mm and tilted normal preserved; in-plane XY shift (+5 mm) NOT double-applied at uv=[0.005, 0]
        assert pts_lifted[0, 2] - ex.used()[2, 3] == pytest.approx(0.003, abs=4e-4)
        np.testing.assert_allclose(nrm_lifted[0], r_oop @ ex.used()[:3, 2], atol=0.01)
        assert ex._warp_changed_m(w_id, ex._constellation_warp, op) >= 0.0025

        # 3) Compliant forearm_medium with +2 mm uniform normal swell + local GP warp through ex.surface()
        trk.set_constellation(ref, profile="forearm_medium", t0=0.0)
        swelled = {m: c + np.array([0.0, 0.0, 0.002 + (0.0015 if m == 414 else 0.0)]) for m, c in corners.items()}
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, **k: OverheadObservation(swelled, captured_at=3.0),
            event=lambda *a, **k: None,
        )
        row2 = {"fit": None, "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}},
                                                  {m: project_points(c4, t_bc, intr) for m, c4 in swelled.items()})}
        trk._log("h2", "s2", None, np.zeros(2), 3.0, row2)
        surf_comp = ex.surface()
        assert isinstance(surf_comp, WarpedSurface) and not surf_comp.flat
        pts_c, _ = surf_comp.lift(np.array([[0.0, 0.0]]))
        assert pts_c[0, 2] - ex.used()[2, 3] > 0.0018
        assert ex._warp_changed_m(w_id, ex._constellation_warp, op) > 0.0015
    finally:
        trk.readings.close()


def test_cold_start_constellation_tracker_without_touches_routes_initial_move_to_sheet(tmp_path, monkeypatch):
    """Cold-start _seed without touches/gauge-*.npz seeds PageFilter ARM covariance so a 14.4 mm initial rigid move
    resolves into x[SHEET] (held -> moved) instead of being absorbed into x[ARM]."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.constellation import OverheadObservation

    monkeypatch.setattr(track, "_TILE", None)
    ex, trk, corners, obs_row = _make_constellation_tracker_fixture(tmp_path, profile="rigid")
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex._followed = lambda: np.eye(3)
    trk.correcting = True
    try:
        (tmp_path / "touches").mkdir(exist_ok=True)
        trk._seed(0.0)  # no gauge-*.npz files on disk -> constellation anchor seeding
        assert len(trk.field.samples) >= 4

        shifted = {m: c + np.array([0.0144, 0.0, 0.0]) for m, c in corners.items()}
        ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: OverheadObservation(shifted, captured_at=1.0))
        v1 = trk._log("s0001-hover", "s0001", np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0, obs_row(shifted))
        assert v1 == "held"
        assert np.linalg.norm(trk.field.x[3:5]) < 1e-4

        v2 = trk._log("s0001-hover2", "s0001", np.array([0.0144, 0.0]), np.array([0.0144, 0.0]), 1.5,
                      obs_row(shifted, tcp_xy_page=(0.0144, 0.0)))
        assert v2 == "moved"
        np.testing.assert_allclose(trk.field.x[:2], [0.0144, 0.0], atol=1e-3)
        assert np.linalg.norm(trk.field.x[3:5]) < 1e-3
    finally:
        trk.readings.close()


def test_empty_wrist_with_stale_or_unstamped_overhead_is_not_accepted_for_unread_stop(tmp_path, monkeypatch):
    """Empty wrist frame (0 markers) with stale (>1.5s) or unstamped overhead must yield accepted=False so UNREAD_STOP fires."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.constellation import OverheadObservation

    monkeypatch.setattr(track, "_TILE", None)
    ex, trk, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    t_bc = np.eye(4)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.315, 0.095, 0.22]
    empty_row = {
        "fit": None, "moving": True,
        "_constellation_obs": (t_bc, {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}}, {}),
    }
    try:
        # 1) Unstamped cached overhead_obs -> accepted=False -> UNREAD_STOP sees accepted=False
        ex.node = SimpleNamespace(constellation_overhead=lambda *a, **k: OverheadObservation(corners))
        trk._log("s0001-draw-1", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is False

        # 2) Stale overhead_obs (4.0 s old) -> accepted=False
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, max_age_s=5.0: (
                None if max_age_s < 4.0 else OverheadObservation(corners, captured_at=6.0)
            )
        )
        trk._log("s0001-draw-2", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is False

        # 3) Strictly fresh overhead_obs (0.4 s old) -> accepted=True
        ex.node = SimpleNamespace(
            constellation_overhead=lambda *a, max_age_s=5.0: OverheadObservation(corners, captured_at=9.6)
        )
        trk._log("s0001-draw-3", "s0001", np.zeros(2), np.zeros(2), 10.0, dict(empty_row))
        assert trk.drawing["s0001"][-1].accepted is True
    finally:
        trk.readings.close()


def test_tracker_set_constellation_propagates_existing_exclusions(tmp_path):
    """Tracker.set_constellation inherits excluded markers from ex._constellation_tracker and page_record."""
    from tatbot_session.constellation import ConstellationTracker

    ex, trk, corners, _ = _make_constellation_tracker_fixture(tmp_path, profile="scalp_rigid")
    ref = trk.constellation.reference
    try:
        ex._constellation_tracker = ConstellationTracker(ref, profile="scalp_rigid")
        ex._constellation_tracker.exclude_markers([414])
        ex.page_record = {"excluded_markers": [445]}
        trk.set_constellation(ref, profile="scalp_rigid", t0=1.0)
        assert trk.constellation._excluded == {414, 445}
        assert trk.constellation.active_marker_ids() == [415, 444]
    finally:
        trk.readings.close()


def test_moving_skin_fit_returns_finite_tilt_gap_slope_on_warped_surface_and_sim_node_signature(tmp_path, monkeypatch):
    """_moving_skin_fit returns finite (tilt, gap, slope) on WarpedSurface, and SimNode accepts active_ids/min_markers."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, gauge, track
    from tatbot_session.constellation import WarpField
    from tatbot_session.sim import SimNode

    page = np.eye(4)
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.03, 0.03, 0.0], [-0.03, 0.03, 0.0], [0.03, -0.03, 0.0], [-0.03, -0.03, 0.0]])
    k_gp = (0.008 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.06 ** 2))
    alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.zeros((4, 3)))
    warp = WarpField(
        rot=np.eye(3), trans=np.zeros(3), warps_m={}, peel_flags={}, modalities_used=("wrist_1",),
        locked=True, reproj_rms_px=0.2, _centers_ref=centers, _alpha=alpha,
        _sigma_warp_m=0.008, _ell_warp_m=0.06,
    )
    warped = curved.WarpedSurface(base_surf, warp)
    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    tilted_ring = np.column_stack([xs.ravel(), ys.ravel(), np.tan(np.radians(25.0)) * ys.ravel() + 0.001])

    monkeypatch.setattr(gauge, "ring", lambda frame: tilted_ring)
    job = {
        "surface": warped,
        "used": np.eye(4),
        "cal": {"tip_cam_m": np.zeros(3)},
        "base_from_camera": np.eye(4),
        "move_tcp": np.eye(4),
        "tilt": None,
    }
    tilt, gap, slope = track._moving_skin_fit(job, lambda: object())
    assert tilt is not None and np.degrees(tilt) == pytest.approx(25.0, abs=0.5)
    assert gap is not None and gap == pytest.approx(0.001, abs=1e-4)
    assert slope is not None and slope[1] == pytest.approx(np.tan(np.radians(25.0)), abs=0.02)

    sim_node = SimNode({}, tmp_path, SimpleNamespace(now=lambda: 0.0, utc=lambda: 0.0))
    assert sim_node.constellation_last_seen_at(0.0, active_ids={414, 415}, min_markers=2) is None


def test_watch_skin_job_survives_spawn_process_pool_with_warped_surface():
    """Tracker._watch_skin_job runs cleanly across multiprocessing spawn with rigid and non-rigid WarpedSurface."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, track
    from tatbot_session.constellation import WarpField

    page = np.eye(4, dtype=float)
    page[:3, 3] = [0.35, 0.02, 0.05]
    base_surf = PageSurface(page, HeightField((-0.05, -0.05, 0.05, 0.05)))
    centers = np.array([[0.38, 0.05, 0.05], [0.32, 0.05, 0.05], [0.38, -0.01, 0.05], [0.32, -0.01, 0.05]])
    k_gp = (0.002 ** 2) * np.exp(-0.5 * np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (0.05 ** 2))
    alpha = np.linalg.solve(k_gp + 1e-16 * np.eye(4), np.array([[0.0, 0.0, 0.0015]] * 4))

    rigid = curved.WarpedSurface(
        base_surf,
        WarpField(np.eye(3), np.zeros(3), {}, {}, ("wrist_1",), True, 0.3, centers, None, 0.0, 0.05),
        page_base=page,
    )
    forearm = curved.WarpedSurface(
        base_surf,
        WarpField(np.eye(3), np.zeros(3), {}, {}, ("wrist_1",), True, 0.3, centers, alpha, 0.002, 0.05),
        page_base=page,
    )

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for surf in (rigid, forearm):
            job = {
                "depth": None,
                "bgr": None,
                "meta": {},
                "cal": {},
                "curved": True,
                "surface": surf,
                "used": page,
                "base_from_camera": np.eye(4),
                "move_tcp": np.eye(4),
                "tilt": None,
            }
            assert pool.submit(track._watch_skin_job, job).result(timeout=30) == (None, None)
