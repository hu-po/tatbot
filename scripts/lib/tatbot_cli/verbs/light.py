"""light — the rig's lamps: the end-effector lamp and the station lamp (config/lights.json, docs/lights.md)."""

from tatbot_cli.registry import OFFLINE, REMOTE, SENSOR, declare_noun, verb
from tatbot_cli.verbs._common import py_json

BACKEND = "scripts/lib/tatbot_light.py"
WRAPS = (BACKEND, "scripts/lib/tatbot_light_driver.py", "scripts/lib/tatbot_light_looks.py",
         "scripts/lib/tatbot_light_rules.py", "config/lights.json")
DOC = "docs/lights.md"
declare_noun("light", "operator", "the rig's lamps: switch, dim and colour them, and show them named looks")

INV = ("Each lamp is driven from the node holding its role in config/lights.json, the driver sent down ssh's "
       "stdin and run by the system python3; nothing is installed there.",
       "Lighting only: it moves nothing, and no motion verb waits on it.")
CLAIM = ("A lamp with rules is the light service's on its node: this claims the look there, where the lamp's "
         "rules place a claim (a reading still gets its white), until `tatbot light auto`, --for runs out or the "
         "service restarts. Where no service answers, and for a lamp without rules, it writes to the lamp directly.",)
PURE = ("Reads config/lights.json in this checkout and nothing else: no lamp, node or service is asked.",)
CHANGES = ("read_files", "network", "remote_exec", "remote_write")


def _names(p):
    p.add_argument("lamps", nargs="*", metavar="LAMP", help="lamps by id in config/lights.json (default: every lamp)")


def _ruled_names(p):
    p.add_argument("lamps", nargs="*", metavar="LAMP", help="lamps with rules, by id (default: every one)")


def _for(p):
    p.add_argument("--for", dest="for_s", metavar="TIME",
                   help="a lamp with rules: the claim ends itself after 90, 90s, 10m or 2h")


def _off_args(p):
    _names(p)
    _for(p)


def _on_args(p):
    _names(p)
    p.add_argument("--brightness", type=int, help="percent, 1-100 (default the lamp's configured white)")
    p.add_argument("--kelvin", type=int, help="white in kelvin (default the lamp's configured white)")
    p.add_argument("--hue", type=int, help="colour lamps: hue in degrees, 0-360")
    p.add_argument("--sat", type=int, help="colour lamps: saturation in percent (default 100)")
    _for(p)


def _show_args(p):
    p.add_argument("look", metavar="LOOK", help="a look by its name in config/lights.json (`tatbot light looks`)")
    _names(p)
    _for(p)


def _explain_args(p):
    _ruled_names(p)
    p.add_argument("--fact", action="append", default=[], metavar="K=V",
                   help="a fact as it would be reported: goal=true, latch_reason=8, stopped=stall (repeatable)")
    p.add_argument("--hour", type=float, help="the hour of the day, 0-24 (default: now)")


def _flags(ns, *names):
    """The stated options among `names`, as the backend spells them."""
    stated = ((name, getattr(ns, name)) for name in names)
    return [part for name, value in stated if value is not None
            for part in ("--" + name.removesuffix("_s"), str(value))]


@verb(effects=("read_files", "network", "remote_exec", "sensor_read"), noun="light", verb="status", tier=SENSOR,
      audience="primary", disposition="what each lamp shows and why, and whether it can be reached", output="json",
      args=_names, wraps=WRAPS, doc=DOC, example=(), invariants=INV,
      summary="each lamp's look, the rule that chose it, its link and any claim; a lamp without rules reads back "
              "its state, or for a Bluetooth lamp whether it advertises")
def light_status(ctx, ns, rest):
    return py_json(ctx, BACKEND, "status", *ns.lamps, *rest)


@verb(effects=CHANGES, noun="light", verb="on", tier=REMOTE,
      audience="primary", disposition="lights the scene the cameras read", output="json",
      args=_on_args, wraps=WRAPS, doc=DOC, example=("ee", "--brightness", "60"),
      invariants=INV + CLAIM + ("With no brightness or colour stated, a lamp goes to its configured white, never to "
                                "whatever it was last left at.",),
      summary="switch lamps on at their configured white, or at a stated brightness, white or colour")
def light_on(ctx, ns, rest):
    return py_json(ctx, BACKEND, "on", *ns.lamps, *_flags(ns, "brightness", "kelvin", "hue", "sat", "for_s"), *rest)


@verb(effects=CHANGES, noun="light", verb="off", tier=REMOTE,
      audience="primary", disposition="darkens the lamps at the end of a session", output="json",
      args=_off_args, wraps=WRAPS, doc=DOC, example=(), invariants=INV + CLAIM,
      summary="switch lamps off; a Bluetooth lamp keeps its radio up for the next on")
def light_off(ctx, ns, rest):
    return py_json(ctx, BACKEND, "off", *ns.lamps, *_flags(ns, "for_s"), *rest)


@verb(effects=CHANGES, noun="light", verb="show", tier=REMOTE,
      audience="primary", disposition="a named look on demand: a colour for a demo, a pattern to try", output="json",
      args=_show_args, wraps=WRAPS, doc=DOC, example=("stopped", "ee", "--for", "10m"),
      invariants=INV + CLAIM + ("A look of more than one tone needs the light service to play it: with none on the "
                                "lamp's node it is refused, exit 2, and nothing is sent.",),
      summary="show lamps a named look from config/lights.json")
def light_show(ctx, ns, rest):
    return py_json(ctx, BACKEND, "show", ns.look, *ns.lamps, *_flags(ns, "for_s"), *rest)


@verb(effects=CHANGES, noun="light", verb="auto", tier=REMOTE,
      audience="primary", disposition="hands a claimed lamp back to its rules", output="json",
      args=_ruled_names, wraps=WRAPS, doc=DOC, example=("ee",), invariants=INV,
      summary="release what on, off or show claimed: each lamp shows what its rules choose")
def light_auto(ctx, ns, rest):
    return py_json(ctx, BACKEND, "auto", *ns.lamps, *rest)


@verb(effects=("read_files",), noun="light", verb="looks", tier=OFFLINE,
      audience="primary", disposition="what each named look shows, before choosing one", output="json",
      wraps=WRAPS, doc=DOC, example=(), invariants=PURE,
      summary="the looks in config/lights.json, one line each")
def light_looks(ctx, ns, rest):
    return py_json(ctx, BACKEND, "looks", *rest)


@verb(effects=("read_files",), noun="light", verb="explain", tier=OFFLINE,
      audience="primary", disposition="why a lamp shows what it shows: try a rule change before it reaches the rig",
      output="json", args=_explain_args, wraps=WRAPS, doc=DOC, example=("ee", "--fact", "goal=true", "--hour", "19"),
      invariants=PURE + ("The facts are the ones stated, plus the hour: now, unless --hour or --fact hour=H.",),
      summary="which of a ruled lamp's rules wins for the stated facts, and what the lamp is sent as that look begins")
def light_explain(ctx, ns, rest):
    stated = [part for fact in ns.fact for part in ("--fact", fact)]
    return py_json(ctx, BACKEND, "explain", *ns.lamps, *stated, *_flags(ns, "hour"), *rest)
