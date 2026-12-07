"""Load the tracker measurements and resolve tracking modes against their evidence."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml
from tracker_context import CONTACTS as CONTACTS
from tracker_context import CONTEXT_FIELDS, MODES, OPTIONAL_FIELDS, Context, valid_context_value

REPO = Path(__file__).resolve().parents[2]
PATH = REPO / "config" / "trackers.yaml"
PROFILES_PATH = REPO / "config" / "tracking-profiles.yaml"
SCHEMA_VERSION = 1

MEASURES = {"print_pose", "print_motion", "skin_motion", "limb_pose", "head_pose"}
REFERENCES = {"absolute", "since_setup", "between_frames"}
SENSORS = {"wrist", "overhead"}
STATUSES = {"fused", "published", "replayed"}
COUNTS = {"markers", "matches", "landmarks"}
EVIDENCE = {"rig", "replay", "sim"}
_KEYS = {"display_name", "measures", "reference", "sensor", "needs_print", "status", "error", "filter",
         "measured_on", "wrong_when", "gate", "cost"}
_ERROR_KEYS = {"sigma_m", "median_m", "per", "min_count", "far"}


@dataclasses.dataclass(frozen=True)
class Tracker:
    id: str
    display_name: str
    measures: str
    reference: str
    sensor: str
    needs_print: bool
    status: str
    error: dict
    filter: dict            # page_filter.PageFilter parameters, a fused tracker's alone
    measured_on: tuple[Context, ...]
    evidence_in: dict[Context, str]
    sigma_in: dict          # Context -> the sigma measured there, where it differs from the entry's
    wrong_when: str
    gate: str
    cost: dict

    def evidence_for(self, context: Context) -> str | None:
        """Report the most specific compatible source. Sigma and fusion use their own stricter checks."""
        if self.needs_print and context.stencil == "none":
            return None
        if context in self.evidence_in:
            return self.evidence_in[context]
        if context.stencil is not None and context.tool is not None:
            sources = {
                self.evidence_in[row]
                for row in (dataclasses.replace(context, tool=None), dataclasses.replace(context, stencil=None))
                if row in self.evidence_in
            }
            if sources:
                # Equally specific rows can name different sources.
                return sources.pop() if len(sources) == 1 else None
        return self.evidence_in.get(dataclasses.replace(context, stencil=None, tool=None))

    def sigma_m(self, context: Context, count: int | None = None) -> float | None:
        """One reading's per-axis error in this context, or None where the catalogue has no measurement to offer:
        the context was never measured, the method gives a median and no sigma, or the reading's count (markers,
        matches) is under the count the number holds from."""
        if context not in self.measured_on or "sigma_m" not in self.error:
            return None
        if count is not None and count < self.error.get("min_count", 0):
            return None
        return float(self.sigma_in.get(context, self.error["sigma_m"]))


def _fail(tracker: str, why: str):
    raise ValueError(f"{PATH.name}: {tracker}: {why}")


def _one_of(tracker: str, key: str, value, allowed: set) -> None:
    if not isinstance(value, str) or value not in allowed:
        _fail(tracker, f"{key} is {value!r}, not one of {sorted(allowed)}")


def _surfaces() -> set[str]:
    substrates = yaml.safe_load((REPO / "config" / "substrates.yaml").read_text())
    return set(substrates) - {"schema_version"}


def _measurements(
    name: str, rows: list[dict], surfaces: set[str], *, needs_print: bool,
) -> tuple[dict[Context, str], dict[Context, float]]:
    evidence_in, sigma_in = {}, {}
    for row in rows:
        fields = dict(row)
        own = fields.pop("sigma_m", None)
        evidence = fields.pop("evidence", None)
        _one_of(name, "evidence", evidence, EVIDENCE)
        if set(fields) - CONTEXT_FIELDS or CONTEXT_FIELDS - OPTIONAL_FIELDS - fields.keys():
            _fail(name, f"invalid measured context fields {sorted(fields)}")
        if invalid := [key for key, value in fields.items() if not valid_context_value(key, value)]:
            _fail(name, f"invalid measured context values for {sorted(invalid)}")
        context = Context(**fields)
        _one_of(name, "surface", context.surface, surfaces)
        if needs_print and context.stencil == "none":
            _fail(name, "needs a print and cannot be measured with stencil 'none'")
        if context in evidence_in:
            _fail(name, f"duplicate measured context {context}")
        evidence_in[context] = evidence
        if own is not None:
            sigma_in[context] = float(own)
    return evidence_in, sigma_in


def _tracker(name: str, raw: dict, surfaces: set[str]) -> Tracker:
    if extra := set(raw) - _KEYS:
        _fail(name, f"unknown keys {sorted(extra)}")
    if missing := _KEYS - {"filter"} - set(raw):
        _fail(name, f"missing {sorted(missing)}")
    _one_of(name, "measures", raw["measures"], MEASURES)
    _one_of(name, "reference", raw["reference"], REFERENCES)
    _one_of(name, "sensor", raw["sensor"], SENSORS)
    _one_of(name, "status", raw["status"], STATUSES)
    error = raw["error"]
    if extra := set(error) - _ERROR_KEYS:
        _fail(name, f"unknown error keys {sorted(extra)}")
    if ("sigma_m" in error) == ("median_m" in error):
        _fail(name, "error gives exactly one of sigma_m and median_m")
    if "per" in error:
        _one_of(name, "error.per", error["per"], COUNTS)
    if (raw["status"] == "fused") != bool(raw.get("filter")):
        _fail(name, "a fused tracker, and no other, names its page-filter parameters")
    if not raw["measured_on"]:
        _fail(name, "no context: a number nobody measured anywhere is not an entry")
    needs_print = bool(raw["needs_print"])
    evidence_in, sigma_in = _measurements(name, raw["measured_on"], surfaces, needs_print=needs_print)
    return Tracker(id=name, display_name=raw["display_name"], measures=raw["measures"], reference=raw["reference"],
                   sensor=raw["sensor"], needs_print=needs_print, status=raw["status"], error=error,
                   filter=dict(raw.get("filter") or {}), measured_on=tuple(evidence_in),
                   evidence_in=evidence_in, sigma_in=sigma_in,
                   wrong_when=" ".join(str(raw["wrong_when"]).split()), gate=str(raw["gate"]), cost=dict(raw["cost"]))


def load(path: Path = PATH) -> dict[str, Tracker]:
    raw = yaml.safe_load(path.read_text())
    if raw.pop("schema_version", None) != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: schema_version is not {SCHEMA_VERSION}")
    surfaces = _surfaces()
    return {name: _tracker(name, entry, surfaces) for name, entry in raw.items()}


def offered(context: Context, *, print_allowed: bool = True, trackers: dict[str, Tracker] | None = None) -> dict:
    """tracker id -> its per-axis sigma in this context, None where it was never measured there or gives no
    sigma; a tracker that needs a print is left out where none may be applied."""
    trackers = load() if trackers is None else trackers
    return {t.id: t.sigma_m(context) for t in trackers.values() if print_allowed or not t.needs_print}


@dataclasses.dataclass(frozen=True)
class Rule:
    name: str
    match: dict[str, str | None]
    modes: dict[str, str]

    def matches(self, context: Context) -> bool:
        return all(getattr(context, key) == value for key, value in self.match.items())


@dataclasses.dataclass(frozen=True)
class Profiles:
    rules: tuple[Rule, ...]
    trackers: dict[str, Tracker]
    path: Path
    simulator: bool

    def _can_fuse_baseline(self, tracker: Tracker, context: Context) -> bool:
        """Trackers already fused on the rig today keep their printed-run coverage on surfaces and
        contacts they hold admissible evidence on; candidate trackers never use this path."""
        if tracker.status != "fused":
            return False
        admissible = [c for c, ev in tracker.evidence_in.items() if self.simulator or ev != "sim"]
        return (
            any(c.surface == context.surface for c in admissible)
            and any(c.contact == context.contact for c in admissible)
        )

    def _require_fusion_evidence(self, rule: Rule, name: str, context: Context) -> None:
        tracker = self.trackers[name]
        if tracker.needs_print and context.stencil == "none":
            raise ValueError(f"{self.path.name}: {rule.name}: {name} needs a print for {context}")
        evidence = tracker.evidence_in.get(context)
        if evidence is None:
            if not self._can_fuse_baseline(tracker, context):
                raise ValueError(f"{self.path.name}: {rule.name}: {name} has no measurement for {context}")
            return
        if evidence == "sim" and not self.simulator:
            raise ValueError(f"{self.path.name}: {rule.name}: {name} has only sim evidence for {context}")

    def resolve(self, context: Context) -> tuple[dict[str, str], Rule]:
        """Return all tracker modes and the first matching rule, or refuse fusion without evidence."""
        rule = next((rule for rule in self.rules if rule.matches(context)), None)
        if rule is None:
            raise ValueError(f"{self.path.name}: no rule matches {context}")
        for name, mode in rule.modes.items():
            if mode == "fused":
                self._require_fusion_evidence(rule, name, context)
        return dict(rule.modes), rule

    def validate(self) -> None:
        """Check every catalogue context and require a winning measured context for any rule that fuses."""
        contexts = {context for tracker in self.trackers.values() for context in tracker.measured_on}
        won: set[int] = set()
        for context in sorted(contexts, key=repr):
            _, rule = self.resolve(context)
            won.add(id(rule))
        for rule in self.rules:
            if "fused" in rule.modes.values() and id(rule) not in won:
                fused = sorted(tracker for tracker, mode in rule.modes.items() if mode == "fused")
                raise ValueError(
                    f"{self.path.name}: {rule.name}: no measured context resolves to the rule "
                    f"fusing {', '.join(fused)} for {rule.match}"
                )


def _rule(raw: dict, trackers: dict[str, Tracker], surfaces: set[str], path: Path) -> Rule:
    if not isinstance(raw, dict) or set(raw) != {"name", "match", "modes"}:
        raise ValueError(f"{path.name}: each rule needs name, match and modes")
    name, match, modes = raw["name"], raw["match"], raw["modes"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{path.name}: each rule needs a nonempty name")
    if not isinstance(match, dict) or set(match) - CONTEXT_FIELDS:
        raise ValueError(f"{path.name}: {name}: match must map context fields to values")
    if any(not valid_context_value(key, value) for key, value in match.items()):
        raise ValueError(f"{path.name}: {name}: invalid context pattern value")
    if "surface" in match and match["surface"] not in surfaces:
        raise ValueError(f"{path.name}: {name}: unknown surface {match['surface']!r}")
    if not isinstance(modes, dict) or modes.keys() != trackers.keys():
        raise ValueError(f"{path.name}: {name}: modes must name every catalogue tracker")
    if any(not isinstance(mode, str) or mode not in MODES for mode in modes.values()):
        raise ValueError(f"{path.name}: {name}: each mode must be off, shadow or fused")
    return Rule(name, match, modes)


def load_profiles(
    path: Path = PROFILES_PATH, *, trackers: dict[str, Tracker] | None = None, simulator: bool = False,
) -> Profiles:
    """Load and validate a profile for the rig, or explicitly for the simulator."""
    trackers = load() if trackers is None else trackers
    surfaces = _surfaces()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "rules"} or raw["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: expected schema_version {SCHEMA_VERSION} and rules")
    if not isinstance(raw["rules"], list) or not raw["rules"]:
        raise ValueError(f"{path.name}: expected an ordered, nonempty list of rules")
    rules = tuple(_rule(entry, trackers, surfaces, path) for entry in raw["rules"])
    profiles = Profiles(rules, trackers, path, simulator)
    profiles.validate()
    return profiles


def workspace_context(
    repo: Path = REPO,
    *,
    surface: str | None = None,
    site: str | None = None,
    contact: str | None = None,
    stencil: str | None = None,
    tool: str | None = None,
) -> Context:
    """Resolve a Context from workspace/stack defaults and any explicit overrides."""
    ws = yaml.safe_load((repo / "config" / "workspace.yaml").read_text()) or {}
    stack = yaml.safe_load((repo / "ros" / "tatbot_bringup" / "config" / "stack.yaml").read_text()) or {}
    surfaces = _surfaces()
    resolved_surface = surface or (ws.get("page") or {}).get("substrate")
    if resolved_surface not in surfaces:
        resolved_surface = "silicon_skin" if "silicon_skin" in surfaces else sorted(surfaces)[0]
    resolved_site = site or ("mount" if resolved_surface == "silicon_skin" else "forearm")
    motion_path = repo / "ros" / "tatbot_motion" / "config" / "motion.yaml"
    pen_mode = ((yaml.safe_load(motion_path.read_text()) or {}).get("pen") or {}).get("mode", "hover") if motion_path.exists() else "hover"
    resolved_contact = contact or ("hover" if pen_mode == "hover" else "ink")
    resolved_stencil = stencil if stencil is not None else ((stack.get("page") or {}).get("pattern_id") or None)
    resolved_tool = tool
    if resolved_tool is None:
        tool_id = (ws.get("xarm") or {}).get("tool_id")
        if tool_id:
            tool_path = repo / "config" / "tools" / f"{tool_id}.yaml"
            if tool_path.exists():
                resolved_tool = (yaml.safe_load(tool_path.read_text()) or {}).get("kind")
    return Context(
        surface=resolved_surface,
        site=resolved_site,
        contact=resolved_contact,
        stencil=resolved_stencil,
        tool=resolved_tool,
    )
