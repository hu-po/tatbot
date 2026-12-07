"""stencild samples (tatbot.target-pose/1) as the bridge reads them, and the pose helpers."""
import json
import math
import os

import numpy as np
import pytest
from tatbot_bridge import page, stack, watch

PATTERN = "stencil-" + "a" * 64


def envelope(source="measured", pose=None, pattern=PATTERN, **extra):
    payload = {"target_id": pattern, "target_frame": "world", "source": source,
               "world_from_target": (np.eye(4).tolist() if pose is None else pose) if source == "measured" else None,
               "calibration_id": "bundle", "translation_sigma_m": 0.001 if source == "measured" else None,
               "rotation_sigma_rad": 0.01 if source == "measured" else None, "tag_ids": [],
               "support": {"physical_instance_id": "print-7", "physical_instance_identity_verified": True,
                           "motion_authority": False}}
    payload.update(extra)
    return json.dumps({"schema": page.SCHEMA, "producer": {"role": "track"}, "seq": 5,
                       "stamp": {"mono_ns": 0, "wall_ns": 1_790_000_000_123_456_789, "basis": "x"},
                       "payload": payload}).encode()


def test_measured_sample():
    s = page.parse(envelope(), PATTERN)
    # Guaranteed non-None because envelope() constructs a valid tatbot.target-pose/1 payload for PATTERN
    assert s is not None
    assert s["source"] == "measured" and np.allclose(s["world_from_target"], np.eye(4))
    assert s["stamp_ns"] == 1_790_000_000_123_456_789 and s["seq"] == 5
    assert (s["print_id"], s["identity_verified"], s["calibration_id"]) == ("print-7", True, "bundle")
    assert s["translation_sigma_m"] == 0.001


def test_lost_sample_has_no_pose():
    s = page.parse(envelope("lost"), PATTERN)
    # Guaranteed non-None because envelope("lost") produces a valid lost sample for PATTERN
    assert s is not None
    assert s["source"] == "lost" and s["world_from_target"] is None and math.isnan(s["translation_sigma_m"])


def test_other_prints_and_malformed_samples_are_ignored():
    assert page.parse(envelope(pattern="stencil-" + "b" * 64), PATTERN) is None
    assert page.parse(b"not json", PATTERN) is None
    assert page.parse(json.dumps({"schema": "tatbot.other/1"}), PATTERN) is None
    assert page.parse(envelope(pose=(2 * np.eye(4)).tolist()), PATTERN) is None   # not rigid
    assert page.parse(envelope(source="guessed"), PATTERN) is None
    s = page.parse(envelope(), None)
    # Guaranteed non-None because passing pattern_id=None matches any target_id in a valid envelope
    assert s is not None
    assert s["pattern_id"] == PATTERN


def pose_at(x, y=0.0):
    pose = np.eye(4)
    pose[:2, 3] = [x, y]
    return pose


def test_a_samples_copies_are_samples_of_their_own():
    other = {"world_from_target": pose_at(0.3).tolist(), "translation_sigma_m": 0.003, "rotation_sigma_rad": 0.02,
             "support": {"markers": {"read": 7}, "anchor_points_m": [[1, 2, 3]]}}
    bad = {**other, "world_from_target": (2 * np.eye(4)).tolist()}
    s = page.parse(envelope(support={"markers": {"read": 9}, "motion_authority": False, "bundle_id": "b",
                                     "copies": [other, bad]}), PATTERN)
    first, second = page.copies(s)
    assert np.allclose(first["world_from_target"], np.eye(4)) and "copies" not in first["support"]
    assert np.allclose(second["world_from_target"], pose_at(0.3)) and second["translation_sigma_m"] == 0.003
    assert second["support"]["markers"] == {"read": 7} and second["support"]["anchor_points_m"] == [[1, 2, 3]]
    assert second["support"]["bundle_id"] == "b" and "copies" not in second["support"]   # stencild's own, on each
    assert second["stamp_ns"] == first["stamp_ns"] and page.others_m(first, [first, second]) == [0.3]


def test_a_sample_without_copies_is_one_sheet():
    s = page.parse(envelope(), PATTERN)
    assert [sheet["support"] for sheet in page.copies(s)] == [s["support"]]


COPIES = {"same_m": 0.05}
PAGE, SPARE, FAR = 0.3, 0.5, 0.95     # three places along x, the arm's base at the origin


def sheet(x, read=20, t=0.0):
    return {"world_from_target": pose_at(x), "support": {"markers": {"read": read}}, "stamp_ns": int(t * 1e9)}


def chooser(place=None, chosen=False):
    return page.PageChooser(COPIES, place=None if place is None else [place, 0.0, 0.0], chosen=chosen)


def x_of(chosen):
    return None if chosen is None else round(float(chosen["world_from_target"][0, 3]), 3)


def test_the_page_stays_the_page_whichever_sheet_reads_more():
    c = chooser(PAGE)
    for t, (page_read, spare_read) in enumerate([(20, 21), (21, 20), (3, 22), (2, 22)]):
        turn = sorted([sheet(PAGE, page_read, t), sheet(SPARE, spare_read, t)], key=lambda s: -s["support"]["markers"]["read"])
        assert x_of(c.choose(turn)) == PAGE


def test_with_no_page_yet_one_sheet_in_view_is_it_and_of_several_none_until_one_is_chosen():
    assert x_of(chooser().choose([sheet(FAR)])) == FAR
    c = chooser()
    assert c.choose([sheet(FAR, 22), sheet(SPARE, 21), sheet(PAGE, 20)]) is None and c.place is None
    assert c.why_none() == "none chosen"
    assert c.choose([sheet(SPARE)]) is None   # the others hidden a moment: still none chosen


def test_a_slow_slide_carries_the_page_any_distance():
    c = chooser(PAGE)
    for t, x in enumerate(np.arange(PAGE, 0.6, 0.04)):
        assert x_of(c.choose([sheet(float(x), t=t)])) == round(float(x), 3)


def test_on_a_rig_with_one_sheet_the_moved_page_is_followed_at_once():
    c = chooser(PAGE)
    assert x_of(c.choose([sheet(0.1, t=1)])) == 0.1
    assert x_of(c.choose([sheet(0.1, t=2)])) == 0.1


def test_a_lone_sheet_far_from_the_page_needs_enough_markers_to_be_the_page():
    """While the arm hid the bottle, two codes of the flat print on the table decoded as the page's (2026-11-24): on a
    rig with one sheet the page jumped 360 mm onto it. The real print read 3 markers and more."""
    c = chooser(PAGE)
    assert c.choose([sheet(FAR, read=2)]) is None and c.place[0] == PAGE
    assert "a far sheet's 2 markers are under the 3 a jump needs" in c.why_none()
    assert x_of(c.choose([sheet(PAGE, read=2)])) == PAGE          # the page itself reads two under the arm
    assert x_of(c.choose([sheet(FAR, read=3)])) == FAR            # a sheet that did move there
    assert c.thin is None and x_of(chooser().choose([sheet(FAR, read=2)])) == FAR   # no page yet: the first sheet read
    assert "a far sheet" not in c.why_none()


def test_a_table_that_needed_a_choice_has_other_mounts_so_the_page_never_jumps():
    """Restarted from a chosen sheet with the arm over it: the one sheet in view is another mount's."""
    c = chooser(PAGE, chosen=True)
    assert c.choose([sheet(SPARE)]) is None
    c = chooser(PAGE)
    c.choose_at([PAGE, 0.0], np.eye(4))
    assert x_of(c.choose([sheet(PAGE)])) == PAGE and c.choose([sheet(SPARE)]) is None


def test_once_two_sheets_were_in_view_the_page_never_jumps_to_another():
    """The arm rests over the page and hides it, for as long as it likes: the other mount's sheet never stands in for
    it, and the page is the page again when it comes back."""
    c = chooser(PAGE)
    assert x_of(c.choose([sheet(PAGE, t=0), sheet(SPARE, t=0)])) == PAGE
    for t in range(1, 2000, 100):
        assert c.choose([sheet(SPARE, t=t)]) is None
    assert "where the page stood" in c.why_none()
    assert x_of(c.choose([sheet(SPARE, t=2000), sheet(PAGE, t=2000)])) == PAGE


def test_a_page_moved_too_far_at_once_is_lost_until_chosen_again():
    c = chooser(PAGE)
    c.choose([sheet(PAGE), sheet(FAR)])
    assert c.choose([sheet(0.1), sheet(FAR)]) is None   # moved 200 mm while hidden
    c.choose_at([0.11, 0.0], np.eye(4))
    assert x_of(c.choose([sheet(0.1), sheet(FAR)])) == 0.1
    assert c.wanted is None and x_of(c.choose([sheet(0.12), sheet(FAR)])) == 0.12   # followed from there


def test_a_chosen_sheet_is_found_in_the_arms_base_and_until_then_there_is_no_page():
    c = chooser(PAGE)
    c.choose([sheet(PAGE), sheet(SPARE)])
    base_from_world = np.linalg.inv(pose_at(0.2, 0.1))   # the arm's base stands at (0.2, 0.1) in the world
    c.choose_at([0.3, -0.1], base_from_world)            # the spare, in the base
    assert c.choose([sheet(PAGE)]) is None and "the chosen (+300, -100) mm" in c.why_none()
    assert x_of(c.choose([sheet(PAGE), sheet(SPARE)])) == SPARE
    assert x_of(c.choose([sheet(PAGE), sheet(SPARE)])) == SPARE   # and it stays the page


def test_page_at_names_an_arm_and_a_point_in_mm():
    arm, xy = page.parse_at(" xarm, 400, -100 ")
    assert arm == "xarm" and np.allclose(xy, [0.4, -0.1])
    for bad in ("xarm,400", ",1,2", "xarm,nan,0", "xarm,a,b"):
        with pytest.raises(ValueError):
            page.parse_at(bad)


def test_the_last_touched_or_chosen_page_is_where_to_look_first(tmp_path):
    touched = tmp_path / "page-touched-xarm.json"
    touched.write_text(json.dumps({"camera": pose_at(0.3).tolist()}))
    place = page.page_place(touched, pose_at(0.0, 0.2))
    assert np.allclose(place, [0.3, 0.2, 0.0])
    assert page.page_place(touched, None) is None
    assert page.page_place(tmp_path / "none.json", np.eye(4)) is None
    touched.write_text("{}")
    assert page.page_place(touched, np.eye(4)) is None


def test_a_stacks_chooser_starts_where_the_newer_of_the_touches_and_the_choice_put_the_page(tmp_path, monkeypatch):
    import os

    touched, chosen = tmp_path / "page-touched-xarm.json", tmp_path / "page-chosen-xarm.json"
    touched.write_text(json.dumps({"camera": pose_at(0.3).tolist()}))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    c = stack.page_chooser({"page": {"copies": COPIES}}, {"left": None, "xarm": pose_at(0.0, 0.2)})
    assert np.allclose(c.place, [0.3, 0.2, 0.0])
    assert c.alone   # touches alone say nothing of other mounts
    chosen.write_text(json.dumps({"camera": pose_at(0.5).tolist()}))
    os.utime(touched, (1, 1))
    c = stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": pose_at(0.0, 0.2)})
    assert np.allclose(c.place, [0.5, 0.2, 0.0]) and stack.chosen_path("xarm") == chosen and not c.alone
    assert stack.page_chooser({"page": {"copies": COPIES}}, {"left": pose_at(0.0)}).place is None


def test_an_old_unscoped_choice_does_not_pin_a_later_single_sheet_setup(tmp_path, monkeypatch):
    """The bridge leaves its choice on disk when another print is fitted and touched."""
    import os

    touched, chosen = tmp_path / "page-touched-xarm.json", tmp_path / "page-chosen-xarm.json"
    chosen.write_text(json.dumps({"arm": "xarm", "camera": pose_at(0.3).tolist(), "stamp_ns": 1}))
    touched.write_text(json.dumps({"arm": "xarm", "pattern_id": PATTERN, "camera": pose_at(0.31).tolist()}))
    os.utime(chosen, (10, 10))
    os.utime(touched, (20, 20))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    c = stack.page_chooser({"page": {"copies": COPIES, "pattern_id": PATTERN}}, {"xarm": pose_at(0.0, 0.2)})
    assert np.allclose(c.place, [0.31, 0.2, 0.0])
    assert x_of(c.choose([sheet(FAR)])) == FAR


def test_a_print_starts_where_it_stood_and_not_where_another_print_was_touched(tmp_path, monkeypatch):
    """Touched on one print, the rig was switched to a second 140 mm off, read by two markers: the second was looked
    for where the first stood and refused as a far sheet's, though it had not moved (2026-11-24)."""
    other, touched = "stencil-" + "9" * 64, tmp_path / "page-touched-xarm.json"
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)

    def started(pattern):
        stack.keep_places(["xarm"])
        return stack.page_chooser({"page": {"copies": COPIES, "pattern_id": PATTERN}}, {"xarm": np.eye(4)}, pattern)

    def touch(pattern, x):
        touched.write_text(json.dumps({"arm": "xarm", "pattern_id": pattern, "camera": pose_at(x).tolist()}))

    stack.chosen_path("xarm").write_text(json.dumps({"camera": pose_at(0.9).tolist()}))   # of no known print
    touch(other, FAR)
    c = started(PATTERN)
    assert c.place is None and c.alone   # never placed: the other print's touches and the old choice say nothing
    assert c.choose([sheet(PAGE, 2)]) is None
    touch(PATTERN, PAGE)
    assert np.allclose(started(other).place, [FAR, 0.0, 0.0])   # each print keeps its own across the other's touches
    touch(other, FAR)
    c = started(PATTERN)
    assert np.allclose(c.place, [PAGE, 0.0, 0.0])
    assert c.choose([sheet(FAR, 2)]) is None   # and with it the guard against a chance match far off
    touched.write_text("[]")
    assert np.allclose(started(PATTERN).place, [PAGE, 0.0, 0.0])   # a record that is no record places nothing


def test_a_prints_kept_place_is_its_newest_whole_record(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    touched, chosen = stack.touched_path("xarm"), stack.chosen_path("xarm")
    other = "stencil-" + "9" * 64

    def write(path, pattern, camera, when):
        path.write_text(json.dumps({"pattern_id": pattern, "camera": camera}))
        os.utime(path, (when, when))

    def started(pattern):
        assert stack.keep_places(["xarm"]) == []
        return stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, pattern)

    write(stack.print_path(chosen, PATTERN), PATTERN, "bad", 400)   # a newer partial record has no place
    # Chosen after its touch; the bridge starts (keeping both) only later: the copies carry the records' own times.
    write(chosen, PATTERN, pose_at(FAR).tolist(), 200)
    stack.keep_places(["xarm"])
    write(touched, PATTERN, pose_at(PAGE).tolist(), 100)
    started(other)
    write(touched, other, pose_at(0.9).tolist(), 300)
    write(chosen, other, pose_at(0.9).tolist(), 310)
    c = started(PATTERN)
    assert np.allclose(c.place, [FAR, 0.0, 0.0]) and not c.alone   # the choice still counts over the older touch
    kept = stack.print_path(chosen, PATTERN)
    write(chosen, PATTERN, pose_at(PAGE).tolist(), 150)   # an older record, then one that places nothing
    write(touched, PATTERN, pose_at(SPARE).tolist(), 175)
    assert np.allclose(started(PATTERN).place, [FAR, 0, 0])
    assert kept.stat().st_mtime == 200
    write(chosen, PATTERN, "bad", 400)
    assert np.allclose(started(PATTERN).place, [FAR, 0.0, 0.0])
    write(touched, "../x/y", pose_at(0.9).tolist(), 500)   # no file can be named by it: it is left alone
    assert np.allclose(started(PATTERN).place, [FAR, 0.0, 0.0])
    assert stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, "a/b").place is None
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize(("live_choice_ns", "kept_choice_ns", "touch_ns", "expected"), [
    (1, 3, 2, FAR),       # the kept choice is newer than both live records
    (2, 1, 1, SPARE),     # the live choice is newer by one nanosecond
    (1, 1, 2, PAGE),      # a newer touch supersedes the choice
    (2, 1, 2, SPARE),     # a live choice beats even a kept touch on a tie
    (2, 2, 2, FAR),       # on a tie: explicit choice, then kept copy
])
def test_restart_orders_all_matching_records(tmp_path, monkeypatch, live_choice_ns, kept_choice_ns, touch_ns, expected):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    chosen = stack.chosen_path("xarm")
    kept_touch = stack.print_path(stack.touched_path("xarm"), PATTERN)
    for path, x, offset in [(chosen, SPARE, live_choice_ns), (stack.print_path(chosen, PATTERN), FAR, kept_choice_ns),
                            (kept_touch, PAGE, touch_ns)]:
        path.write_text(json.dumps({"pattern_id": PATTERN, "camera": pose_at(x).tolist()}))
        ns = 1_700_000_000_000_000_000 + offset
        os.utime(path, ns=(ns, ns))
    c = stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, PATTERN)
    assert np.allclose(c.place, [expected, 0, 0])
    assert c.alone == (expected == PAGE)


@pytest.mark.parametrize("keep", [False, True], ids=["choose", "keep"])
def test_replacing_live_record_after_read_keeps_its_print_and_pose_together(tmp_path, monkeypatch, keep):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    live, replacement = stack.touched_path("xarm"), tmp_path / "replacement"
    data = json.dumps({"pattern_id": PATTERN, "camera": pose_at(PAGE).tolist(), "stamp_ns": 123}, indent=2).encode()
    live.write_bytes(data)
    ns = live.stat().st_mtime_ns
    replacement.write_text(json.dumps({"pattern_id": "other", "camera": pose_at(FAR).tolist()}))
    os.utime(replacement, ns=(ns + 1000, ns + 1000))
    loads = json.loads

    def replace_after_read(raw):
        if replacement.exists():
            replacement.replace(live)
        return loads(raw)

    monkeypatch.setattr(json, "loads", replace_after_read)
    if keep:
        assert stack.keep_places(["xarm"]) == []
        kept = stack.print_path(live, PATTERN)
        assert kept.read_bytes() == data and kept.stat().st_mtime_ns == ns
    else:
        c = stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, PATTERN)
        assert np.allclose(c.place, [PAGE, 0, 0])
    assert not replacement.exists()


@pytest.mark.parametrize("kept", [False, True], ids=["live", "kept"])
def test_only_a_valid_other_print_requires_markers_for_the_first_lone_sheet(tmp_path, monkeypatch, kept):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    live = stack.chosen_path("xarm")
    path = stack.print_path(live, "other") if kept else live

    def started():
        return stack.page_chooser({"page": {"copies": {**COPIES, "jump_markers": 4}}}, {"xarm": np.eye(4)}, PATTERN)

    assert x_of(started().choose([sheet(PAGE, 2)])) == PAGE
    path.write_text(json.dumps({"pattern_id": "other", "camera": "bad"}))
    assert x_of(started().choose([sheet(PAGE, 2)])) == PAGE
    path.write_text(json.dumps({"pattern_id": "other", "camera": pose_at(FAR).tolist()}))
    c = started()
    assert c.place is None and c.choose([sheet(FAR, 3)]) is None
    assert "another print" in c.why_none() and "4" in c.why_none()
    assert x_of(c.choose([sheet(PAGE, 4)])) == PAGE
    assert x_of(c.choose([sheet(PAGE, 2)])) == PAGE
    c = started()
    c.choose_at([PAGE, 0], np.eye(4))
    assert x_of(c.choose([sheet(PAGE, 2)])) == PAGE


def test_a_record_of_no_known_print_also_requires_markers_for_the_first_lone_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    stack.chosen_path("xarm").write_text(json.dumps({"arm": "xarm", "camera": pose_at(FAR).tolist()}))
    c = stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, PATTERN)
    assert c.place is None and c.choose([sheet(PAGE, 2)]) is None


def test_only_registered_arms_and_their_own_records_say_where_prints_stand(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)

    def accepts(**registrations):
        return stack.page_chooser({"page": {"copies": COPIES}}, registrations, PATTERN).choose([sheet(PAGE, 2)]) is not None

    stack.touched_path("left").write_text(json.dumps({"pattern_id": "other", "camera": pose_at(FAR).tolist()}))
    assert accepts(left=None, xarm=np.eye(4)) and not accepts(left=np.eye(4))
    # The glob for xarm's kept copies also meets xarm-2's.
    path = stack.touched_path("xarm-2")
    path.write_text(json.dumps({"arm": "xarm-2", "pattern_id": "2", "camera": pose_at(FAR).tolist()}))
    assert accepts(xarm=np.eye(4))
    path.write_text(json.dumps({"arm": "xarm", "pattern_id": "2", "camera": pose_at(FAR).tolist()}))
    assert not accepts(xarm=np.eye(4))


def test_kept_copies_of_other_prints_are_not_read_when_this_print_has_a_place(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    live = stack.touched_path("xarm")
    for pattern in [PATTERN, *(f"other-{i}" for i in range(20))]:
        stack.print_path(live, pattern).write_text(json.dumps({"pattern_id": pattern, "camera": pose_at(PAGE).tolist()}))
    from tatbot_bridge import page

    read, read_place = [], page.read_place
    monkeypatch.setattr(page, "read_place", lambda path: read.append(path) or read_place(path))
    c = stack.page_chooser({"page": {"copies": COPIES}}, {"xarm": np.eye(4)}, PATTERN)
    assert np.allclose(c.place, [PAGE, 0, 0]) and len(read) == 4


def test_the_watch_says_where_each_sheet_stands_and_which_is_the_page():
    page_sheet, spare = sheet(PAGE, 19), sheet(FAR, 20)
    assert watch.sheet_rows([spare, page_sheet], page_sheet, np.eye(4)) == [
        {"markers": 20, "page": False, "arm_mm": 950, "base_xy_mm": [950.0, 0.0]},
        {"markers": 19, "page": True, "arm_mm": 300, "base_xy_mm": [300.0, 0.0]}]
    assert watch.sheet_rows([spare], None, None) == [{"markers": 20, "page": False}]


def test_covariance_and_rpy_deg():
    from tatbot_description.transforms import rpy_matrix

    cov = page.covariance(0.002, 0.01)
    assert np.allclose(np.diag(np.reshape(cov, (6, 6))), [4e-6] * 3 + [1e-4] * 3)
    assert page.covariance(math.nan, 0.0)[0] == -1.0
    assert np.allclose(page.rpy_deg(rpy_matrix([0, 0, 0], np.radians([10, -20, 30]))[:3, :3]), [10, -20, 30])
    for angles in ([35, 90, 0], [-40, -90, 0], [15, 90, 45], [25, -90, -60]):
        rot = rpy_matrix([0, 0, 0], np.radians(angles))[:3, :3]
        assert np.allclose(rpy_matrix([0, 0, 0], np.radians(page.rpy_deg(rot)))[:3, :3], rot, atol=1e-9)
    for pitch in (89.99999998, -89.99999998):
        rot = rpy_matrix([0, 0, 0], np.radians([35, pitch, 45]))[:3, :3]
        assert np.round(page.rpy_deg(rot), 2).tolist() == [35, round(pitch, 2), 45]


def test_a_lost_turn_carries_the_last_pose_and_where_each_sheet_it_read_stands():
    """The chooser follows none of them; the session, its arm clear of the view, may choose one (page_at)."""
    last = page.parse(envelope(), PATTERN)
    moved = np.eye(4)
    moved[:3, 3] = [0.06, 0.0, 0.0]
    turn = {**last, "world_from_target": moved}
    held = page.held(last, turn)
    assert np.allclose(held["world_from_target"], np.eye(4)) and held["support"]["in_view_m"] == [[0.06, 0.0, 0.0]]
    assert page.held(last, page.parse(envelope("lost"), PATTERN))["support"]["in_view_m"] == []
    assert "in_view_m" not in last["support"]


def test_page_watch_until_measured_prints_sample_before_summary(tmp_path, monkeypatch, capsys):
    """--until-measured must not let the main thread print the summary before the callback prints the sample."""
    import builtins
    import threading
    import time
    from types import SimpleNamespace

    cfg = tmp_path / "stack.yaml"
    cfg.write_text(json.dumps({"page": {"pattern_id": PATTERN, "copies": COPIES}, "registration": {}}))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)

    class FakeBus:
        def declare_subscriber(self, topic, callback):
            sample = SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: envelope()))
            self._thread = threading.Thread(target=callback, args=(sample,), daemon=True)
            self._thread.start()
            return SimpleNamespace(undeclare=lambda: None)

        def close(self):
            pass

    bus = FakeBus()
    monkeypatch.setattr(stack, "open_bus", lambda endpoint: bus)
    real_print = builtins.print

    def delayed_sample_print(*args, **kwargs):
        if args and isinstance(args[0], str) and '"summary"' not in args[0]:
            time.sleep(0.05)
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", delayed_sample_print)
    code = watch.main(["--config", str(cfg), "--endpoint", "tcp/127.0.0.1:1", "--seconds", "2",
                       "--until-measured", "--json"])
    bus._thread.join(timeout=1.0)
    assert code == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 2 and lines[0]["source"] == "measured" and "summary" in lines[1]


def test_page_watch_clears_unchosen_sheet_fields_when_measured_sample_is_refused(tmp_path, monkeypatch, capsys):
    """When PageChooser refuses a measured sample (e.g. two sheets, none chosen), the lost row must not carry the
    unchosen sheet's sigma or identity."""
    from types import SimpleNamespace

    cfg = tmp_path / "stack.yaml"
    cfg.write_text(json.dumps({"page": {"pattern_id": PATTERN, "copies": COPIES}, "registration": {}}))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    other = {"world_from_target": pose_at(0.5).tolist(), "translation_sigma_m": 0.002, "rotation_sigma_rad": 0.02,
             "support": {"markers": {"read": 8}}}
    raw = envelope(support={"physical_instance_id": "print-7", "physical_instance_identity_verified": True,
                            "markers": {"read": 10}, "copies": [other]})

    class FakeBus:
        def declare_subscriber(self, topic, callback):
            callback(SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: raw)))
            callback(SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: envelope("lost"))))
            return SimpleNamespace(undeclare=lambda: None)

        def close(self):
            pass

    monkeypatch.setattr(stack, "open_bus", lambda endpoint: FakeBus())
    code = watch.main(["--config", str(cfg), "--endpoint", "tcp/127.0.0.1:1", "--seconds", "0.01", "--json"])
    assert code == 1
    row, lost, end = map(json.loads, capsys.readouterr().out.splitlines())
    assert row["source"] == "lost" and len(row["sheets"]) == 2
    assert row["sigma_mm"] is None and row["sigma_deg"] is None
    assert row["print_id"] == "" and row["identity_verified"] is False
    assert row["seq"] == 5 and row["calibration_id"] == "bundle" and row["age_ms"] is not None
    assert "base_xyz_mm" not in row and "world_xyz_mm" not in row
    assert [s["markers"] for s in row["sheets"] if not s["page"]] == [10, 8]
    assert lost["sheets"] == [] and lost["print_id"] == "print-7" and lost["identity_verified"]
    assert end["summary"]["last"] == lost and end["summary"]["lost"] == 2


def test_page_watch_registration_override_handles_null_section(tmp_path, monkeypatch):
    """--registration must work when stack.yaml has `registration: null`."""
    from types import SimpleNamespace

    cfg = tmp_path / "stack.yaml"
    cfg.write_text("page:\n  pattern_id: " + PATTERN + "\n  copies:\n    same_m: 0.05\nregistration:\n")
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist(), "calibration_id": "bundle"}))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)

    class EmptyBus:
        def declare_subscriber(self, topic, callback):
            return SimpleNamespace(undeclare=lambda: None)

        def close(self):
            pass

    monkeypatch.setattr(stack, "open_bus", lambda endpoint: EmptyBus())
    code = watch.main(["--config", str(cfg), "--registration", str(reg), "--endpoint", "tcp/127.0.0.1:1",
                       "--seconds", "0.01", "--json"])
    assert code == 1


@pytest.mark.parametrize("failure", ["declare", "undeclare"])
def test_page_watch_closes_bus_when_subscription_fails(tmp_path, monkeypatch, failure):
    cfg = tmp_path / "stack.yaml"
    cfg.write_text(json.dumps({"page": {"pattern_id": PATTERN, "copies": COPIES}, "registration": {}}))
    monkeypatch.setattr(stack, "log_root", lambda: tmp_path)
    closed = []

    class FailingBus:
        def declare_subscriber(self, topic, callback):
            if failure == "declare":
                raise RuntimeError("declare failed")
            return self

        def undeclare(self):
            raise RuntimeError("undeclare failed")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(stack, "open_bus", lambda endpoint: FailingBus())
    with pytest.raises(RuntimeError, match=f"^{failure} failed$"):
        watch.main(["--config", str(cfg), "--endpoint", "tcp/127.0.0.1:1", "--seconds", "0"])
    assert closed == [True]
