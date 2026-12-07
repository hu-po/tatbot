"""light — the rig's lights: the end-effector light and the station light (config/lights.json, docs/lights.md)."""

from tatbot_cli.registry import REMOTE, SENSOR, declare_noun, verb
from tatbot_cli.verbs._common import py_json

BACKEND = "scripts/lib/tatbot_light.py"
WRAPS = (BACKEND, "scripts/lib/tatbot_light_driver.py", "config/lights.json")
DOC = "docs/lights.md"
declare_noun("light", "operator", "the rig's lights: switch, dim and colour them where they are attached")

INV = ("Each light is driven from the node holding its role in config/lights.json, the driver sent down ssh's "
       "stdin and run by the system python3; nothing is installed there.",
       "Lighting only: it moves nothing, and no motion verb waits on it.")


def _names(p):
    p.add_argument("lights", nargs="*", help="lights by id in config/lights.json (default: every light)")


def _on_args(p):
    _names(p)
    p.add_argument("--brightness", type=int, help="percent, 1-100 (default the light's configured white)")
    p.add_argument("--kelvin", type=int, help="white in kelvin (default the light's configured white)")
    p.add_argument("--hue", type=int, help="colour lights: hue in degrees, 0-360")
    p.add_argument("--sat", type=int, help="colour lights: saturation in percent (default 100)")


@verb(effects=("read_files", "network", "remote_exec", "sensor_read"), noun="light", verb="status", tier=SENSOR,
      audience="primary", disposition="is each light there, and what is it set to", output="json",
      args=_names, wraps=WRAPS, doc=DOC, example=(), invariants=INV,
      summary="each light's state as it reads it back, or for a Bluetooth light whether it advertises")
def light_status(ctx, ns, rest):
    return py_json(ctx, BACKEND, "status", *ns.lights, *rest)


@verb(effects=("read_files", "network", "remote_exec", "remote_write"), noun="light", verb="on", tier=REMOTE,
      audience="primary", disposition="lights the scene the cameras read", output="json",
      args=_on_args, wraps=WRAPS, doc=DOC, example=("ee", "--brightness", "60"),
      invariants=INV + ("With no brightness or colour stated, a light goes to its configured white, never to "
                        "whatever it was last left at.",),
      summary="switch lights on at their configured white, or at a stated brightness, white or colour")
def light_on(ctx, ns, rest):
    values = (("--brightness", ns.brightness), ("--kelvin", ns.kelvin), ("--hue", ns.hue), ("--sat", ns.sat))
    flags = [part for flag, value in values if value is not None for part in (flag, str(value))]
    return py_json(ctx, BACKEND, "on", *ns.lights, *flags, *rest)


@verb(effects=("read_files", "network", "remote_exec", "remote_write"), noun="light", verb="off", tier=REMOTE,
      audience="primary", disposition="darkens the lights at the end of a session", output="json",
      args=_names, wraps=WRAPS, doc=DOC, example=(), invariants=INV,
      summary="switch lights off; a Bluetooth light keeps its radio up for the next on")
def light_off(ctx, ns, rest):
    return py_json(ctx, BACKEND, "off", *ns.lights, *rest)
