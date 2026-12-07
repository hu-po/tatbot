"""Pin the tool registry: the datasheet is the tool's one description.

    uvx --with pytest --with numpy pytest -q scripts/tests/test_tool_spec.py

The registry replaced constants the sim and the scripts each carried, so the
first tests here pin the fitted 3RL's datasheet numbers and the visuals they
build. If a datasheet edit is meant to change the sim, that expectation
changes with it — deliberately, in the same commit.

The rest guards the properties the design depends on: a dataset's tool stamp
is self-contained, a calibration cannot be filed under the wrong tool, and a
safety floor is never derived from a surface nobody touched.
"""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

import tool_spec  # noqa: E402

# The 3RL datasheet, whose numbers the first tests pin.
FITTED = "lutin-3rl-bugpin"


def test_datasheet_snapshot_is_parsed_without_a_second_file_read(tmp_path):
    raw = (REPO/'config/tools'/f'{FITTED}.yaml').read_bytes()
    frozen = tool_spec.load_tool(FITTED, tmp_path, snapshot=raw)
    assert frozen.tool_id == FITTED and frozen.touchoff_nominal_m == tool_spec.load_tool(FITTED, REPO).touchoff_nominal_m


def test_workspace_yaml_duplicate_key_is_refused():
    with pytest.raises(ValueError, match='duplicate key'):
        tool_spec.parse_simple_yaml('xarm:\n  tool_id: first\n  tool_id: second\n')

@pytest.mark.parametrize("line", [
    "tcp_z_m: nan",
    "tcp_z_m: inf",
    "tcp_z_m: 1e999",
    "profile: [[0.0, 0.005], [NaN, 0.001]]",
    "profile: [\n  [0.0, 0.005],\n  [Infinity, 0.001]\n]",
    "nested:\n  limit: -inf",
])
def test_a_non_finite_number_is_refused_not_read_as_geometry(line):
    """NaN compares false, so it passed every range check in _validate."""
    with pytest.raises(ValueError, match="not a finite number"):
        tool_spec.parse_simple_yaml(line)


def calibrated_workspace(spec):
    """Synthetic good pivot fixture independent of the installed calibration."""
    return {"xarm": {
        "tool_id": spec.tool_id, "tip_frame": "xarm/tool_mount",
        "pen_tip_offset_x": 0.001, "pen_tip_offset_y": 0.002,
        "pen_tip_offset_z": spec.protrusion_m,
        "touchoff": {"n_pad": 9, "cond": 6.2, "spread_deg": 141.1,
                     "residual_mm": 1.197, "holdout_mm": 1.170,
                     "tip_loo_max_mm": 1.020},
    }}


@pytest.fixture(scope="module")
def spec():
    return tool_spec.load_tool(FITTED, REPO)


def test_a_tool_fades_by_its_measured_lift_or_draws_no_deposition(tmp_path):
    """The 3RL's measured fade (a ladder on silicone, 2026-11-03) is carried in metres, a cartridge that has measured
    none draws no fading stroke, and a lift past the trim's reach is refused."""
    assert tool_spec.load_tool(FITTED, REPO).fade_lift_m == pytest.approx(0.0007)
    assert tool_spec.load_tool("lutin-9m-ex", REPO).fade_lift_m is None
    raw = (REPO / "config/tools" / f"{FITTED}.yaml").read_text()
    over = raw.replace("fade_lift_mm: 0.7", "fade_lift_mm: 5.0", 1)
    assert over != raw
    with pytest.raises(ValueError, match="fade_lift_mm must be in"):
        tool_spec.load_tool(FITTED, tmp_path, snapshot=over.encode())


def test_a_tool_without_a_mesh_renders_its_taper_as_a_stack(tmp_path):
    """A new pen is describable with calipers alone — no scan, no mesh."""
    (tmp_path / "config" / "tools").mkdir(parents=True)
    (tmp_path / "config" / "tools" / "bare.yaml").write_text(
        "schema_version: 2\ntool_id: bare\nkind: rotary_pen\n"
        'display_name: "Bare"\nprompt_phrase: "using a needle"\n'
        "profile: [[-0.04, 0.010], [0.01, 0.010], [0.05, 0.001]]\n")
    bare = tool_spec.load_tool("bare", tmp_path)
    kinds = [p["kind"] for p in bare.geometry_parts()]
    assert kinds == ["cylinder"] * (1 + tool_spec.TAPER_STEPS)
    radii = [p["radius"] for p in bare.geometry_parts()[1:]]
    assert radii == sorted(radii, reverse=True)  # it tapers toward the tip


@pytest.mark.parametrize("profile,message", [
    ("[[-0.05, 0.01], [-0.02, 0.001]]", "must protrude"),
    ("[[-0.05, 0.01], [-0.06, 0.01], [0.06, 0.001]]", "strictly increase"),
    ("[[-0.05, 0.0]]", "at least two"),
])
def test_a_nonsense_profile_is_refused_at_load(tmp_path, profile, message):
    (tmp_path / "config" / "tools").mkdir(parents=True)
    (tmp_path / "config" / "tools" / "bad.yaml").write_text(
        "schema_version: 2\ntool_id: bad\nkind: rotary_pen\n"
        f'display_name: "Bad"\nprompt_phrase: "x"\nprofile: {profile}\n')
    with pytest.raises(ValueError, match=message):
        tool_spec.load_tool("bad", tmp_path)


def test_the_yaml_subset_reads_nesting_arrays_and_quoted_hashes():
    parsed = tool_spec.parse_simple_yaml(
        'name: "a # not a comment"   # this one is\n'
        "profile: [\n  [-0.05, 0.0145],  # back\n  [0.06, 0.001]\n]\n"
        "measured:\n  utc: 2026-08-22T20:04:37Z\n  n: 3\n  missing: null\n")
    assert parsed["name"] == "a # not a comment"
    assert parsed["profile"] == [[-0.05, 0.0145], [0.06, 0.001]]
    assert parsed["measured"] == {"utc": "2026-08-22T20:04:37Z", "n": 3, "missing": None}


def _write_tool(tmp_path, name, extra=""):
    (tmp_path / "config" / "tools").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config" / "tools" / f"{name}.yaml").write_text(
        f"schema_version: 2\ntool_id: {name}\nkind: rotary_pen\n"
        f'display_name: "T"\nprompt_phrase: "x"\n'
        "profile: [[-0.04, 0.010], [0.01, 0.010], [0.05, 0.001]]\n" + extra)
    return tool_spec.load_tool(name, tmp_path)


def test_a_non_contact_tool_works_at_a_distance_from_its_own_body(tmp_path):
    """A laser's focus is in free space: past the body, with nothing at it."""
    laser = _write_tool(tmp_path, "beam", "contact: false\ntcp_z_m: 0.090\n")
    assert laser.body_tip_z_m == pytest.approx(0.05)   # the aperture
    assert laser.protrusion_m == pytest.approx(0.090)  # the working point
    assert laser.standoff_m == pytest.approx(0.040)
    # a touch-off plants the aperture, not the focus — so it is checked
    # against the aperture nominal rather than protrusion_m
    assert laser.touchoff_nominal_m[2] == pytest.approx(0.05)


def test_the_working_point_extends_along_the_measured_direction(tmp_path):
    laser = _write_tool(tmp_path, "beam", "contact: false\ntcp_z_m: 0.090\n")
    measured = (0.05, 0.0, 0.0)
    tcp = tool_spec.tcp_from_touchoff_m(laser, measured)
    assert tcp[0] == pytest.approx(0.090)
    # off-axis: the standoff follows where the tool actually points
    tilted = (0.03, 0.04, 0.0)  # 50 mm long
    tcp = tool_spec.tcp_from_touchoff_m(laser, tilted)
    assert sum(v * v for v in tcp) ** 0.5 == pytest.approx(0.090)
    assert tcp[1] / tcp[0] == pytest.approx(tilted[1] / tilted[0])


def test_a_contact_tool_working_point_is_its_own_tip(tmp_path, spec):
    plain = _write_tool(tmp_path, "plain")
    assert plain.standoff_m == 0
    assert plain.touchoff_nominal_m == (0.0, 0.0, plain.protrusion_m)
    measured = (0.063, -0.007, -0.002)
    assert tool_spec.tcp_from_touchoff_m(spec, measured) == measured


def test_resolved_contact_geometry_puts_the_visible_body_at_the_tcp(spec):
    """A touch-off moves the physical body endpoint, not an invisible child."""
    workspace = calibrated_workspace(spec)
    geometry = tool_spec.resolved_tool_geometry(spec, workspace)
    measured = tool_spec.tip_offset_m(workspace)
    assert measured is not None
    assert geometry.source == "touch-axis-inferred"
    assert geometry.status == "contact-qualified"
    assert geometry.contact_status == "pivot-calibrated"
    assert geometry.body_pose_status == "axis-inferred"
    assert geometry.contact_qualification_error is None
    assert geometry.contact_uncertainty_m == pytest.approx(0.001197)
    assert geometry.touch_offset_m == pytest.approx(measured)
    assert geometry.body_tip_offset_m == pytest.approx(measured)
    assert geometry.tcp_offset_m == pytest.approx(measured)
    assert geometry.alignment_error_m <= 0.0005
    assert spec.contact_radius_m == pytest.approx(0.0005)


def test_pivot_contact_qualification_is_separate_from_body_pose(spec):
    workspace = {"xarm": {
        "tool_id": spec.tool_id,
        "tip_frame": "xarm/tool_mount",
        "pen_tip_offset_x": 0.0,
        "pen_tip_offset_y": 0.0,
        "pen_tip_offset_z": 0.060,
        "touchoff": {
            "n_plate": 0, "n_pad": 9, "cond": 7.0,
            "residual_mm": 1.0, "holdout_mm": 4.0,
            "tip_loo_max_mm": 1.5, "spread_deg": 60.0,
        },
    }}
    geometry = tool_spec.resolved_tool_geometry(spec, workspace)
    assert geometry.status == "contact-qualified"
    assert geometry.contact_status == "pivot-calibrated"
    assert geometry.body_pose_status == "axis-inferred"
    assert geometry.contact_uncertainty_m == pytest.approx(0.004)


@pytest.mark.parametrize("field,value,message", [
    ("cond", 51.0, "condition number"),
    ("spread_deg", 29.0, "rotation spread"),
    ("residual_mm", 3.6, "residual"),
])
def test_bad_pivot_observability_remains_provisional(spec, field, value, message):
    receipt = {"n_plate": 0, "n_pad": 9, "cond": 7.0,
               "residual_mm": 1.0, "holdout_mm": 0.5,
               "spread_deg": 60.0}
    receipt[field] = value
    workspace = {"xarm": {
        "tool_id": spec.tool_id,
        "tip_frame": "xarm/tool_mount",
        "pen_tip_offset_x": 0.0,
        "pen_tip_offset_y": 0.0,
        "pen_tip_offset_z": 0.060,
        "touchoff": receipt,
    }}
    geometry = tool_spec.resolved_tool_geometry(spec, workspace)
    assert geometry.status == "provisional"
    assert geometry.contact_status == "unqualified"
    assert message in geometry.contact_qualification_error


@pytest.mark.parametrize("extra,message", [
    ("contact: true\ntcp_z_m: 0.090\n", "cannot float"),
    ("contact: false\ntcp_z_m: 0.030\n", "buried in the tool"),
    ("grip_force_n: 33.0\n", "schema-1 field"),
])
def test_an_impossible_tool_is_refused_at_load(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        _write_tool(tmp_path, "bad", extra)


def test_the_drawn_line_is_a_complete_measurement_record_or_absent(tmp_path, spec):
    """`line:` is what the tool lays on its substrate, recorded like `measured:`.
    The planning width and the schedule's dedup footprint read it; nothing
    about motion does. A partial or out-of-range block is refused at load."""
    bare = _write_tool(tmp_path, "bare")
    assert bare.line == {} and bare.line_width_m is None
    block = ('line:\n  width_mm: 0.5\n  status: assumed\n  utc: 2026-09-15\n'
             '  method: "datasheet needle grouping"\n  substrate: silicon_skin\n')
    recorded = _write_tool(tmp_path, "recorded", block)
    assert recorded.line_width_m == pytest.approx(0.0005)
    assert recorded.line["status"] == "assumed"
    for extra, message in [
        (block.replace("  utc: 2026-09-15\n", ""), "missing utc"),
        (block.replace("0.5", "0.02"), "width_mm must be in"),
        (block.replace("0.5", "2.5"), "width_mm must be in"),
        (block.replace("assumed", "guessed"), "measured or assumed"),
    ]:
        with pytest.raises(ValueError, match=message):
            _write_tool(tmp_path, "bad", extra)
    # Nobody has measured a swatch of the fitted 3RL's line yet, so it records none.
    assert spec.line == {} and spec.line_width_m is None


def test_the_stroke_is_where_the_running_tip_travels_or_absent(tmp_path, spec):
    """stroke_mm and tip_out_at_top_mm place a rotary machine's working tip: a touch jams it at the top of its
    stroke, tip_out_at_top_mm out of the tube. They are optional, and a nonsense value is refused at load."""
    assert (spec.stroke_m, spec.tip_out_at_top_m) == (pytest.approx(0.004), None)  # its needles top out inside
    bare = _write_tool(tmp_path, "bare")
    assert bare.stroke_m is None and bare.tip_out_at_top_m is None
    assert _write_tool(tmp_path, "recessed", "stroke_mm: 4.0\ntip_out_at_top_mm: -1.5\n").tip_out_at_top_m == -0.0015
    for extra, message in [("stroke_mm: 0\n", "stroke_mm must be in"), ("stroke_mm: 12\n", "stroke_mm must be in"),
                           ("tip_out_at_top_mm: 9\n", "tip_out_at_top_mm must be within"),
                           ("stroke_mm: long\n", "number of millimetres")]:
        with pytest.raises(ValueError, match=message):
            _write_tool(tmp_path, "bad", extra)


def test_an_unmeasured_datasheet_says_so(tmp_path, spec):
    # The fitted tool went measured with the 2026-08-31 touch-off
    # (fixed EE mount) and must no longer
    # flag itself; a datasheet that is still a guess has to say so, and does.
    assert ("UNVERIFIED" not in spec.summary()) == spec.verified
    guessed = _write_tool(tmp_path, "guessed", "measured:\n  status: nominal\n")
    assert not guessed.verified
    assert "UNVERIFIED" in guessed.summary()


def test_the_yaml_subset_reads_block_scalars_and_refuses_what_it_cannot():
    """Provenance notes are prose and run long. Before block scalars existed
    here, a `>-` note was silently shredded into garbage keys — which is worse
    than any parse error, so the unsupported case now raises."""
    parsed = tool_spec.parse_simple_yaml(
        "measured:\n  note: >-\n    first line # not a comment\n    second line\n"
        "  after: 3\n")
    assert parsed["measured"]["note"] == "first line # not a comment second line"
    assert parsed["measured"]["after"] == 3

    literal = tool_spec.parse_simple_yaml("note: |\n  one\n  two\n")
    assert literal["note"] == "one\ntwo"

    with pytest.raises(ValueError, match="not a `key: value` pair"):
        tool_spec.parse_simple_yaml("tool_id: x\nthis line has no colon\n")


def test_the_fitted_tool_is_named_by_the_workspace():
    """Whatever is fitted, the workspace names it and the name resolves.

    Pinned one pen by name until 2026-08-26, which made a legitimate
    tool swap look like a test failure. What has to hold is the link — that
    the pointer exists and loads — not which tool happens to be in the
    gripper today.
    """
    workspace = tool_spec.read_workspace(REPO)
    fitted = tool_spec.active_tool_id(REPO, workspace=workspace)
    assert fitted in tool_spec.list_tools(REPO), "workspace names an unknown tool"
    assert tool_spec.load_active_tool(REPO, workspace=workspace).tool_id == fitted


def test_a_tool_without_a_mount_cannot_be_flown(tmp_path):
    wand = _write_tool(tmp_path, "wand", "mount: none\n")
    assert not wand.mounted
    with pytest.raises(tool_spec.ToolMountError, match="no mount"):
        wand.mount_frame("xarm")
    fitted = tool_spec.load_tool(FITTED, REPO)
    assert fitted.mount_frame("xarm") == "xarm/tool_mount"
    assert fitted.mount_frame("xarm") == "xarm/tool_mount"


def test_the_tool_axis_is_the_mount_z():
    """The mount origin sits on the bore axis, so the solved tip's direction
    from it is the axis; a crooked tool leans, and 5 deg is the line."""
    assert tool_spec.axis_lean_deg((0.0, 0.0, 0.060)) == pytest.approx(0.0)
    assert tool_spec.axis_lean_deg((0.003, 0.0, 0.060)) == pytest.approx(2.86, abs=0.01)
    assert tool_spec.axis_lean_deg((0.0, 0.010, 0.060)) > tool_spec.AXIS_TOLERANCE_DEG
    # and the URDF rpy that points local +z down that direction has no roll
    roll, pitch, yaw = tool_spec.axis_rpy((0.0, 0.0, 0.060))
    assert (roll, pitch, yaw) == (0.0, 0.0, 0.0)
    roll, pitch, _ = tool_spec.axis_rpy((0.060, 0.0, 0.0))
    assert roll == 0.0 and pitch == pytest.approx(1.5707963)


def test_a_datasheet_owns_its_seat_budgets(tmp_path):
    """A clearance-bore mount grants its seat freedom in the datasheet
    (sweep-20260831_082526: the clamp locates the tool, not the ~33 mm bore);
    a sheet that says nothing keeps the snug-seat defaults."""
    snug = _write_tool(tmp_path, "snug")
    assert snug.seat_tolerance_deg == tool_spec.AXIS_TOLERANCE_DEG
    assert snug.seat_residual_m == 0.0
    loose = _write_tool(tmp_path, "loose",
                        "seat_tolerance_deg: 15.0\nseat_residual_m: 0.0035\n")
    assert loose.seat_tolerance_deg == 15.0
    assert loose.seat_residual_m == pytest.approx(0.0035)
    with pytest.raises(ValueError, match="seat_tolerance_deg"):
        _write_tool(tmp_path, "wild", "seat_tolerance_deg: 60\n")
    with pytest.raises(ValueError, match="seat_residual_m"):
        _write_tool(tmp_path, "broken", "seat_residual_m: 0.05\n")
    # the fitted 3RL carries the clamp's seat freedom and claims no seat play
    fitted = tool_spec.load_tool(FITTED, REPO)
    assert fitted.seat_tolerance_deg == 15.0
    assert fitted.seat_residual_m == 0.0


def test_a_tip_that_does_not_match_the_datasheet_is_refused(spec):
    """The gate that catches a swapped pen nobody wrote down."""
    nominal = spec.touchoff_nominal_m
    assert tool_spec.tip_offset_error_m(spec, nominal) == pytest.approx(0.0)

    # The live measurement belongs to whichever tool the touch-off used, so
    # check it against THAT datasheet — pairing it with this fixture's tool
    # was only ever right while the two happened to be the same pen.
    workspace = tool_spec.read_workspace(REPO)
    fitted = tool_spec.load_active_tool(REPO, workspace=workspace)
    measured = tool_spec.tip_offset_m(workspace)
    if measured is not None:  # None until the first touch-off in the mount frame
        assert tool_spec.tip_offset_error_m(fitted, measured) <= fitted.tip_tolerance_m  # real fit passes

    far = (nominal[0], nominal[1], nominal[2] + 0.04)
    assert tool_spec.tip_offset_error_m(spec, far) > spec.tip_tolerance_m


def test_a_non_contact_tool_is_modelled_at_its_working_point(tmp_path):
    """End to end: what the touch-off plants is the aperture, but the link the
    URDF exposes as the TCP has to sit at the focus, standoff further along."""
    import tool_urdf

    laser = _write_tool(tmp_path, "beam", "contact: false\ntcp_z_m: 0.090\n")
    measured = (-0.004, 0.001, 0.0498)  # aperture, slightly off the bore axis
    # the gate judges it against the aperture; against the TCP it would refuse
    assert tool_spec.tip_offset_error_m(laser, measured) < laser.tip_tolerance_m
    off_by_standoff = sum(
        (a - b) ** 2 for a, b in zip(measured, (0.0, 0.0, laser.protrusion_m), strict=True)) ** 0.5
    assert off_by_standoff > laser.tip_tolerance_m

    block = tool_urdf.render_block("xarm", laser, measured, measured=True)
    reach = [float(v) for v in
             block.split('name="xarm/tattoo_needle_joint"')[1]
                  .split('xyz="')[1].split('"')[0].split()]
    # The body origin moves so its physical aperture lands on the measured
    # point. In body coordinates the virtual focus remains exactly the
    # datasheet's 90 mm working distance.
    assert reach == pytest.approx([0.0, 0.0, laser.protrusion_m])


def test_the_generated_tool_block_hangs_the_drawing_arms_tool_alone():
    """The xArm URDF carries the fitted tool."""
    import tool_urdf

    workspace = tool_spec.read_workspace(REPO)
    rendered = {path.name: tool_urdf.build(REPO, path, arms, workspace)
                for path, arms in tool_urdf.drawing_arms(REPO, workspace).items()}
    assert set(rendered) == {"xarm7.urdf"}
    for name, arm in (("xarm7.urdf", "xarm"),):
        assert f'<link name="{arm}/tattoo_pen">' in rendered[name]
        assert f'<parent link="{arm}/tool_mount"/>' in rendered[name]
    assert not any('"left/' in text for text in rendered.values())


def test_every_shipped_datasheet_loads():
    """A registry is only useful if every file in it is real. This is the guard
    that stops a broken datasheet reaching a commit."""
    names = tool_spec.list_tools(REPO)
    assert FITTED in names and len(names) >= 2
    for name in names:
        tool = tool_spec.load_tool(name, REPO)
        assert tool.tool_id == name
        assert tool.prompt_phrase and tool.display_name
        # A tool whose numbers nobody checked must SAY so. Which tools have
        # earned their way past that changes as they get measured — the laser
        # did on 2026-08-26 — so what is pinned here is that `verified` is an
        # honest boolean backed by a provenance note, not a fixed roster.
        assert isinstance(tool.verified, bool)
        if tool.verified:
            assert tool.measured.get("status") == "measured", name
            assert tool.measured.get("method"), f"{name}: verified without a method"
            assert tool.measured.get("utc"), f"{name}: verified without a date"


def test_every_fitted_tool_names_substrates_that_exist():
    """A tool and its substrates are a pair: the needle cartridges tattoo
    silicone or human skin, the laser works on the silicone skin. A tool naming
    a substrate nobody described would have the sim guessing its working area
    from context."""
    for tool_id in tool_spec.list_tools(REPO):
        spec = tool_spec.load_tool(tool_id, REPO)
        assert spec.substrates[0] == spec.substrate
        for name in spec.substrates:
            sub = tool_spec.load_substrate(name, REPO)
            assert sub.width_m > 0 and sub.height_m > 0 and sub.thickness_m > 0
        want = {"rotary_pen": ("silicon_skin", "human_skin")}.get(spec.kind, ("silicon_skin",))
        assert spec.substrates == want, (tool_id, spec.kind, spec.substrates)


def test_the_skin_substrates_are_the_registry():
    """The silicone practice skin the curved skin mount carries, as measured
    (140 x 185 x 2.5 mm, 2026-08-26), and a person's skin, nominal."""
    skin = tool_spec.load_substrate("silicon_skin", REPO)
    assert (skin.width_m, skin.height_m, skin.thickness_m) == (0.140, 0.185, 0.0025)
    r, g, b = skin.rgb("base_color", (0, 0, 0))
    assert r > g > b > 0.5  # pink/peach
    person = tool_spec.load_substrate("human_skin", REPO)
    assert person.thickness_m < skin.thickness_m


def test_a_substrate_is_a_measured_sheet_and_nothing_else(tmp_path):
    """A field the registry does not read (a fixture's shape, a printed grid)
    is refused, not carried as an unchecked claim; a missing size is refused."""
    (tmp_path / "config").mkdir()
    def write(body):
        (tmp_path / "config/substrates.yaml").write_text("schema_version: 1\n" + body)
    common = "  display_name: t\n  width_m: 0.14\n  height_m: 0.185\n"
    write("t:\n" + common + "  thickness_m: 0.0025\n")
    assert tool_spec.load_substrate("t", tmp_path).base_color is None
    for extra in ("  shape: cylinder\n", "  diameter_m: 0.085\n", "  grid_pitch_m: 0.00635\n"):
        write("t:\n" + common + "  thickness_m: 0.0025\n" + extra)
        with pytest.raises(ValueError, match="unknown field"):
            tool_spec.load_substrate("t", tmp_path)
    write("t:\n" + common)
    with pytest.raises(ValueError, match="thickness_m"):
        tool_spec.load_substrate("t", tmp_path)
    write("t:\n" + common + "  thickness_m: 0.0025\n  base_color: 2 0 0\n")
    with pytest.raises(ValueError, match="base_color"):
        tool_spec.load_substrate("t", tmp_path)


def test_an_unknown_substrate_says_which_ones_exist():
    with pytest.raises(ValueError, match="unknown substrate"):
        tool_spec.load_substrate("forearm", REPO)


@pytest.mark.parametrize("extra,message", [
    ("seat_tolerance_deg: 0\n", "seat_tolerance_deg"),
    ("tip_tolerance_m: 0\n", "tip_tolerance_m"),
    ("tip_tolerance_m: -0.005\n", "tip_tolerance_m"),
])
def test_zero_or_negative_tolerances_are_refused_not_replaced_with_defaults(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        _write_tool(tmp_path, "bad-tol", extra)


def test_rendered_tool_urdf_matches_relative_and_absolute_paths(monkeypatch):
    """tool_urdf.rendered() must not silently strip the tool block when `repo` and `path` differ in form."""
    import tool_urdf

    monkeypatch.chdir(REPO)
    relative = tool_urdf.rendered(REPO, Path("urdf/xarm7.urdf"))
    absolute = tool_urdf.rendered(REPO, REPO / "urdf/xarm7.urdf")
    assert '<link name="xarm/tattoo_pen">' in relative
    assert relative == absolute

    monkeypatch.setenv("HOME", str(REPO))
    assert tool_urdf.rendered(Path("~"), REPO / "urdf/xarm7.urdf") == absolute
    assert tool_urdf.rendered(REPO, Path("~/urdf/xarm7.urdf")) == absolute
