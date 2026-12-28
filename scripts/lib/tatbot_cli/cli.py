"""Root parser, dispatch, gates, node routing, --dry-run/--explain/--json."""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import io
import json
import os
import shlex
import sys

from tatbot_cli import (
    EXIT_BUSY,
    EXIT_GATE_REFUSED,
    EXIT_HW_UNREACHABLE,
    EXIT_NAMES,
    EXIT_OK,
    EXIT_USAGE,
    EXIT_WRONG_NODE,
    __version__,
    gates,
    nodes,
    rig,
)
from tatbot_cli.audience import visible as is_visible
from tatbot_cli.metadata import operation_effects, operation_metadata, output_capability
from tatbot_cli.registry import (
    GLOBAL_ORDER,
    MOTION_TIERS,
    OFFLINE,
    PREFER_LOCAL,
    TIER_MEANING,
    Ctx,
    Invocation,
    Plan,
    Verb,
    all_verbs,
    noun_summary,
    nouns,
    repo_root,
    verbs_of,
)

GLOBAL_HELP = """\
global flags (before `--`; valued flags accept `--flag value` or `--flag=value`):
  --json            machine-readable output; refusals are one JSON line on stderr
  --dry-run         resolve node, tool and gates, print the exact command, exec nothing
  --on <node>       run this command on another node over ssh (config/nodes.json);
                    a routed command already goes to its fleet role's owner
  --ee-tool <id>    the tool in the mount (or TATBOT_EE_TOOL); omitted, the
                    execution owner's configured fitted tool is used
  --explain         print the verb's tier, gates, invariants and docs, then exit
  --help-all        help including advanced, compatibility, internal and
                    experimental commands (nothing is hidden from the schema)
  -q                suppress routing and tool-selection notices
  -v                accepted globally without extra CLI output
                    In a backend remainder, -q and -v go to the backend.
  --version         before the noun only

exit codes:
  0 ok   1 tool failed   2 usage   3 safety gate refused   4 wrong node
  5 hardware unreachable   6 busy
"""


def _root_usage(out=sys.stdout, show_all: bool = False) -> None:
    print("usage: tatbot [global flags] <noun> [verb] [args] [-- passthrough]\n", file=out)
    hidden = 0
    for group, title in (("operator", "Operator work"), ("development", "Offline development"),
                         ("administration", "Administration")):
        print(title + ":", file=out)
        for n in nouns():
            if not any(v.group == group for v in verbs_of(n)):
                continue
            tiers = sorted({v.tier for v in verbs_of(n)}, key=lambda t: list(TIER_MEANING).index(t))
            print(f"  {n:<11} {noun_summary(n):<52} [{', '.join(tiers)}]", file=out)
            if not show_all:
                hidden += sum(1 for v in verbs_of(n) if not is_visible(v))
                continue
            # --help-all: every command, grouped under its noun, so the whole
            # tree is readable in one place without reading the JSON schema.
            for v in verbs_of(n):
                mark = "" if v.audience == "primary" else f"  ({v.audience})"
                print(f"      {v.verb or '(bare)':<24} {v.summary[:60]}{mark}", file=out)
        print(file=out)
    print("Examples: tatbot status; tatbot ros status; tatbot logs last ros-draw", file=out)
    print(file=out)
    print(GLOBAL_HELP, file=out)
    if hidden:
        print(f"Ordinary help shows everyday commands. {hidden} advanced, compatibility, internal and\n"
              "experimental commands are one flag away: `tatbot --help-all`, or `tatbot <noun> --help-all`.\n"
              "Every one of them is in `tatbot schema --json`.\n", file=out)
    print("`tatbot <noun> --help` lists its verbs; `tatbot <noun> <verb> --explain` says what it can do.", file=out)


BARE_GLOBALS = {"--json": "json", "--dry-run": "dry_run", "--explain": "explain", "--no-hop": "no_hop"}
VALUED_GLOBALS = {"--on": "on", "--ee-tool": "ee_tool"}
# -q/-v are extracted after the command too, except out of a remainder
# passthrough: there every unrecognized single-dash flag belongs to the backend,
# and short flags collide far more often than the long global spellings do.
SWITCH_GLOBALS = {"-q": "quiet", "-v": "verbose"}
_LEADING_FLAGS = {"-h": "help", "--help": "help", "--help-all": "help", "--version": "version", **SWITCH_GLOBALS}


def _set_bare(g: dict, token: str) -> None:
    g[BARE_GLOBALS[token]] = True
    _JSON_OUTPUT.set(g["json"])


def _take_valued(g: dict, key: str, equal: str, value: str, tokens: list[str], idx: int) -> int:
    """Read a valued global from `tokens[idx]` (inline `=value` or the next token) and return the new index."""
    if not equal and idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
        idx += 1
        value = tokens[idx]
    dest = VALUED_GLOBALS[key]
    previous = g[dest]
    if not value:
        g.setdefault("error", f"{key} needs a value")
    elif previous is not None and previous != value:
        g.setdefault("error", f"conflicting {key} values: '{previous}' and '{value}' (state {key} once)")
    else:
        g[dest] = value
    return idx


def _global_tokens(g: dict) -> tuple[list[str], list[str]]:
    """(non-routing globals, routing tokens) in one canonical spelling."""
    tokens = [flag for flag in GLOBAL_ORDER
              if g.get(BARE_GLOBALS.get(flag) or SWITCH_GLOBALS.get(flag, ""), False)]
    if g["ee_tool"]:
        tokens += ["--ee-tool", g["ee_tool"]]
    return tokens, (["--on", g["on"]] if g["on"] else [])


_JSON_OUTPUT = contextvars.ContextVar("cli_json_output", default=False)


class UsageError(ValueError):
    """A CLI-owned argument error, rendered once by main."""


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message):
        raise UsageError(f"{self.prog}: {message}")


def _scan_leading_globals(argv: list[str], g: dict) -> tuple[str | None, list[str]]:
    """Consume global flags before the noun; return (noun, remaining argv)."""
    i = 0
    while i < len(argv):
        token = argv[i]
        key, equal, value = token.partition("=")
        if token in BARE_GLOBALS:
            _set_bare(g, token)
        elif token in _LEADING_FLAGS:
            g[_LEADING_FLAGS[token]] = True
            g["help_all"] = g["help_all"] or token == "--help-all"
        elif key in VALUED_GLOBALS:
            i = _take_valued(g, key, equal, value, argv, i)
        elif token.startswith("-"):
            g.setdefault("error", f"unknown global flag {token} (`tatbot --help` lists them)")
            if token == "--":
                break
        else:
            return token, list(argv[i + 1:])
        i += 1
    return None, []


def _consume_trailing_global(g: dict, token: str, head: list[str], j: int,
                             remainder: bool) -> int | None:
    """If `head[j]` is a trailing global flag, record it and return the index consumed; else None."""
    key, equal, value = token.partition("=")
    if key in VALUED_GLOBALS:
        return _take_valued(g, key, equal, value, head, j)
    if token in BARE_GLOBALS:
        _set_bare(g, token)
        return j
    if token == "--help-all":
        g["help"] = g["help_all"] = True
        return j
    if token in SWITCH_GLOBALS and not remainder:
        g[SWITCH_GLOBALS[token]] = True
        return j
    return None


def _scan_command_tokens(head: list[str], noun: str | None, g: dict) -> list[str]:
    """Walk `noun`'s parser over `head` to separate trailing globals from command tokens."""
    kept: list[str] = []
    ownership_error = None
    # Walk the parser tree without executing handlers. A command-owned option
    # and its values take precedence over any global spelled the same way.
    parser = build_noun_parser(noun, show_all=True) if noun in nouns() else None
    remainder = _is_remainder_passthrough(parser)
    j = 0
    while j < len(head):
        token = head[j]
        key, equal, _ = token.partition("=")
        action = parser._option_string_actions.get(key) if parser else None
        if action is not None:
            kept.append(token)
            operands, error = ([], None) if equal else _option_operands(parser, action, key, head, j + 1)
            kept += operands
            j += 1 + len(operands)
            ownership_error = error or ownership_error
            continue
        consumed = _consume_trailing_global(g, token, head, j, remainder)
        if consumed is not None:
            j = consumed + 1
            continue
        kept.append(token)
        chosen = _subcommand(parser, token)
        if chosen is not parser:
            parser, remainder = chosen, _is_remainder_passthrough(chosen)
        j += 1
    if ownership_error and not g["explain"] and not g["help"] and not {"-h", "--help"}.intersection(head):
        g.setdefault("error", ownership_error)
    return kept


def parse_globals(argv: list[str]) -> tuple[dict, str | None, list[str]]:
    """Split an argv into globals, the command, and the backend tail.

    Globals may appear anywhere before the first ``--``: before the noun,
    between noun and verb, or after the verb, spelled ``--flag value`` or
    ``--flag=value``. Placement is resolved against the real parser tree, never
    by searching the raw string, so a filename that happens to equal a node
    name, a tool id, or an option spelling stays an operand of the command that
    declared it. A backend remainder also keeps ``-q`` and ``-v``.
    Everything after the first ``--`` is the backend's, in order.
    """
    g = {"json": False, "dry_run": False, "on": None, "ee_tool": None, "explain": False,
         "quiet": False, "verbose": False, "no_hop": False, "help": False, "help_all": False,
         "version": False}
    noun, rest = _scan_leading_globals(argv, g)
    head, tail = split_dashdash(rest)
    kept = _scan_command_tokens(head, noun, g)
    # Token ownership determines the output mode even for an earlier parse error.
    if "error" in g:
        raise UsageError(g["error"])
    globals_, routing = _global_tokens(g)
    g["invocation"] = Invocation(globals_, ([noun] if noun else []) + kept, tail,
                                 routing_tokens=routing, has_passthrough="--" in rest)
    return g, noun, kept + (["--", *tail] if "--" in rest else [])


def _option_operands(parser: argparse.ArgumentParser, action: argparse.Action, key: str, head: list[str],
                     j: int) -> tuple[list[str], str | None]:
    """The operands a declared option takes from head[j:], and the ownership
    error when it is short of them. argparse reports a missing or invalid value
    later; globals never get to steal a declared option's operand."""
    count = 1 if action.nargs is None else action.nargs
    if isinstance(count, int):
        taken = []
        while len(taken) < count and j + len(taken) < len(head) and not head[j + len(taken)].startswith("--"):
            taken.append(head[j + len(taken)])
        return taken, (f"{key} needs {count} value(s) before the next option" if len(taken) < count else None)
    if count not in ("?", "*", "+"):
        return [], None
    taken = []
    while j + len(taken) < len(head):
        token = head[j + len(taken)]
        # argparse treats negative numbers as operands only on parsers without numeric flags.
        if token.startswith("-") and (
            parser._has_negative_number_optionals or not parser._negative_number_matcher.match(token)
        ):
            break
        taken.append(token)
        if count == "?":
            break
    return taken, (f"{key} needs a value before the next option" if count == "+" and not taken else None)


def _subcommand(parser, token: str):
    """The subparser `token` selects under `parser`, else `parser` itself."""
    if not parser:
        return parser
    sub = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    return sub.choices[token] if sub and token in sub.choices else parser


def _is_remainder_passthrough(parser) -> bool:
    """True where the command declares no options of its own and forwards the
    remainder verbatim (`tatbot logs …`, `tatbot vision d …`)."""
    v = parser.get_default("_verb") if parser is not None else None
    return bool(v is not None and v.args is None and v.passthrough)


def _cli_error(code: int, msg: str) -> int:
    if _JSON_OUTPUT.get():
        print(json.dumps({"schema": "tatbot.cli-error/1", "code": code,
                          "status": EXIT_NAMES[code], "reason": msg}), file=sys.stderr)
    else:
        print(f"tatbot: {msg}", file=sys.stderr)
    return code


def _usage_error(msg: str) -> int:
    return _cli_error(EXIT_USAGE, msg)


def split_dashdash(args: list[str]) -> tuple[list[str], list[str]]:
    if "--" in args:
        i = args.index("--")
        return args[:i], args[i + 1:]
    return args, []


# --- noun parser ---------------------------------------------------------------

def _attach(parser: argparse.ArgumentParser, entries: list[tuple[list[str], Verb]],
            show_all: bool = False) -> None:
    """Build (possibly nested) subparsers from verb names split on spaces.

    A token can be both a verb and a prefix (bare `ink -- …` passes through,
    `ink status` reads): the leaf becomes the parser's default and
    its sub-verbs are optional. Subparser defaults win over the parent's, so a
    named sub-verb still resolves to itself.

    A command outside this help level gets no help entry rather than being
    removed: it still parses, still runs, and still appears in the schema and
    the full reference.
    """
    leaves = [v for toks, v in entries if not toks]
    deeper = [(toks, v) for toks, v in entries if toks]
    if leaves:
        v = leaves[0]
        v.argument_spec.install(parser)
        parser.set_defaults(_verb=v)
        if not deeper:
            return
    sub = parser.add_subparsers(dest="_sub", metavar="<verb>")
    # Never argparse-required: a bare noun should answer with what the noun is
    # FOR, not with "the following arguments are required: <verb>". `_verb`
    # stays unset and the dispatcher renders the everyday commands instead.
    sub.required = False
    groups: dict[str, list[tuple[list[str], Verb]]] = {}
    for toks, v in deeper:
        groups.setdefault(toks[0], []).append((toks[1:], v))
    for tok, group in groups.items():
        members = [v for _, v in group]
        shown = [v for v in members if is_visible(v, show_all=show_all)]
        summary = (f"[{members[0].tier}] {members[0].summary}" if len(group) == 1 else f"{tok} …")
        # A group nobody at this level should read gets NO help entry at all,
        # which is how argparse omits a choice while still parsing it (a
        # `help=SUPPRESS` renders the literal "==SUPPRESS==" instead).
        options = {} if not shown else {"help": summary}
        p = sub.add_parser(tok, description=summary,
                           formatter_class=argparse.RawDescriptionHelpFormatter, **options)
        _attach(p, group, show_all)


def suggest_noun(token: str) -> str | None:
    """The closest command, named but never run.

    A mistyped noun is often a verb of another one (`sweep`, `draw`), so the
    whole tree is searched, not just the first level.
    """
    import difflib
    # An exact verb token beats a fuzzy noun match.
    owners = sorted({v.name for v in all_verbs() if token in v.verb.split()})
    if owners:
        return " (did you mean: " + ", ".join(f"tatbot {name}" for name in owners[:2]) + "?)"
    close = difflib.get_close_matches(token, list(nouns()), n=2, cutoff=0.7)
    return f" (did you mean: {', '.join(close)}?)" if close else None


def missing_verb_help(noun: str) -> str:
    """What this noun is actually for, rather than a pointer to another page."""
    everyday = [v for v in verbs_of(noun) if is_visible(v)]
    if not everyday:
        return f" (`tatbot {noun} --help-all` lists its commands)"
    lines = [f"\n  tatbot {v.name}" + (f" {shlex.join(v.example)}" if v.example else "")
             + f"\n      {v.summary}" for v in everyday[:5]]
    more = f"\n  … `tatbot {noun} --help` for the rest" if len(everyday) > 5 else ""
    return "".join(lines) + more


def resolve_verb(noun: str, own: list[str]) -> Verb | None:
    """The verb whose (possibly multi-token) name is the longest prefix of `own`."""
    best = None
    for v in verbs_of(noun):
        toks = v.verb.split()
        if own[:len(toks)] == toks and (best is None or len(toks) > len(best.verb.split())):
            best = v
    return best


def build_noun_parser(noun: str, *, show_all: bool = False) -> argparse.ArgumentParser:
    """The parser for a noun and its verbs."""
    vs = verbs_of(noun)
    # A pure passthrough noun (logs, check) forwards --help to the tool it wraps.
    pure = len(vs) == 1 and vs[0].verb == "" and vs[0].args is None and vs[0].passthrough
    parser = Parser(
        prog=f"tatbot {noun}", description=noun_summary(noun), add_help=not pure,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="args after `--` pass through untouched to the underlying tool")
    entries = [(v.verb.split() if v.verb else [], v) for v in vs]
    _attach(parser, entries, show_all)
    hidden = sum(1 for v in vs if not is_visible(v, show_all=show_all))
    if hidden:
        parser.epilog = (f"{hidden} more command(s) here: `tatbot {noun} --help-all` "
                         "(all of them are in `tatbot schema --json`)\n\n" + (parser.epilog or ""))
    return parser


def example_role(v: Verb) -> str | None:
    """The role the verb's registered example needs — the declared one, or the
    one the example's own operands resolve — for the checks that dry-run every
    example on a node that owns it."""
    if v.role_for is None:
        return v.role
    own = [*v.verb.split(), *v.example]
    ns, _ = build_noun_parser(v.noun).parse_known_args(own)
    return v.required_role(ns)


# --- output helpers --------------------------------------------------------------

def refuse(ctx: Ctx, code: int, gate: str, reason: str, fix: str | None = None) -> int:
    if ctx.json:
        print(json.dumps({"schema": "tatbot.cli-error/1", "code": code, "status": EXIT_NAMES[code], "gate": gate,
                          "reason": reason, "fix": fix}), file=sys.stderr)
    else:
        print(f"tatbot: {EXIT_NAMES[code]} ({gate}): {reason}", file=sys.stderr)
        if fix:
            print(f"  {fix}", file=sys.stderr)
    return code


def _home_relative(arg: str) -> str:
    """A path under this node's HOME travels as `~/...` so it resolves under the remote HOME
    (every node keeps its checkout and logs at the same HOME-relative paths; the shell expanded ~
    before we saw it)."""
    flag, assigned, value = arg.partition("=")
    if arg.startswith("--") and assigned:
        return f"{flag}={_home_relative(value)}"
    home = os.path.expanduser("~")
    if home != "/" and (arg == home or arg.startswith(home + "/")):
        return "~" + arg[len(home):]
    return arg


def print_plan(ctx: Ctx, v: Verb, plan: Plan, *, hop_to: str | None = None,
               ns=None, passthrough=()) -> None:
    role = v.required_role(ns)
    if ctx.json:
        print(json.dumps({
            "schema": "tatbot.cli-plan/2", "kind": plan.kind,
            **operation_metadata(v, role, ns, passthrough, plan=plan, remote=bool(hop_to)),
            "passthrough": list(passthrough),
            "invocation": ctx.invocation.command_tokens if ctx.invocation else ctx.argv,
            "dry_run": True, "verb": v.name, "tier": v.tier, "node": ctx.node, "hop": hop_to,
            "role": role, "argv": plan.argv, "cwd": str(plan.cwd) if plan.cwd else None,
            "env": plan.env, "gates": list(v.gates), "wraps": list(v.wraps), "notes": plan.notes,
            "launch_id": None, "tool": tool_selection(ctx, v, hop_to),
        }))
        return
    role_note = ""
    if role:
        ok = role in nodes.roles_of(nodes.load(ctx.repo), ctx.node)
        role_note = f" (needs role {role}: {'ok' if ok else 'MISSING'})"
    target = f"→ {', '.join(v.wraps)}" if v.wraps else "(native)"
    print(f"tatbot {v.name} [{v.tier}] {target}   dry run: nothing executed")
    print(f"  node   {ctx.node}{role_note}" + (f" → hop to {hop_to}" if hop_to else ""))
    selection = tool_selection(ctx, v, hop_to)
    if selection:
        print(f"  tool   {selection['id'] or 'resolved on ' + str(selection['resolved_on'])}"
              + (f" ({selection['source_label']})" if selection["id"] else "")
              + ("  [deferred: nothing was asked of that node]" if selection["deferred"] else ""))
    if plan.cwd:
        print(f"  cwd    {plan.cwd}")
    for k, val in plan.env.items():
        print(f"  env    {k}={val}")
    for g in v.gates:
        print(f"  gate   {g}")
    print(f"  exec   {shlex.join(plan.argv)}" if plan.kind == "exec" else f"  native {v.name}")
    for n in plan.notes:
        print(f"  note   {n}")


def tool_selection(ctx: Ctx, v: Verb, hop_to: str | None = None) -> dict | None:
    """What tool this invocation uses, and on whose authority.

    Across a hop the answer belongs to the execution owner, so planning says so
    instead of sending this node's default as if the operator had chosen it, and
    instead of claiming to have checked anything over there.
    """
    if not v.needs_tool and not ctx.ee_tool:
        return None
    deferred = bool(hop_to) and not ctx.ee_tool
    return {"id": None if deferred else ctx.ee_tool,
            "source": None if deferred else ctx.tool_source,
            "source_label": gates.TOOL_SOURCES.get(ctx.tool_source or "", ctx.tool_source),
            "deferred": deferred, "resolved_on": hop_to if deferred else ctx.node}


def print_explain(ctx: Ctx, v: Verb) -> None:
    nmap = nodes.load(ctx.repo)
    where = (nodes.nodes_with(nmap, v.role) if v.role
             else [v.role_for.describe] if v.role_for else ["any node"])
    if ctx.json:
        print(json.dumps({
            "schema": "tatbot.cli-explain/2", **operation_metadata(v, v.role),
            "output": v.output,
            "audience": v.audience, "disposition": v.disposition,
            "verb": v.name, "tier": v.tier, "tier_meaning": TIER_MEANING[v.tier],
            "summary": v.summary, "role": v.role, "role_from": v.role_for.describe if v.role_for else None,
            "nodes": where, "gates": list(v.gates),
            "needs_tool": v.needs_tool, "launch_id": False, "passthrough": v.passthrough,
            "wraps": list(v.wraps), "doc": v.doc, "invariants": list(v.invariants),
            "example": f"tatbot {v.name} {shlex.join(v.example)}".strip(),
        }, indent=2))
        return
    print(f"tatbot {v.name} — {v.summary}")
    print(f"  tier       {v.tier}: {TIER_MEANING[v.tier]}")
    print(f"  audience   {v.audience}" + (f": {v.disposition}" if v.disposition else ""))
    print(f"  runs on    {', '.join(where)}" + (f"  (role {v.role})" if v.role else
                                               "  (a role resolved from the operands)" if v.role_for else ""))
    for g in v.gates:
        print(f"  gate       {g}")
    if v.passthrough:
        print(f"  after --   passes through to {v.passthrough}")
    if v.wraps:
        print(f"  wraps      {', '.join(v.wraps)}")
    if v.doc:
        print(f"  docs       {v.doc}")
    for inv in v.invariants:
        print(f"  invariant  {inv}")
    if v.example:
        print(f"  example    tatbot {v.name} {shlex.join(v.example)}")


# --- dispatch --------------------------------------------------------------------


def resolve_owner(nmap: dict, v: Verb, role: str, node: str, on: str | None):
    """(owner, reason, fix) — which node runs a command that declares a role.

    Ownership is a contract, not a preference: an `owner` command refuses when
    the role has no owner or several, even though some node carries the role,
    because "whichever node answered" is the wrong node to move an arm from.
    An explicit --on may name the owner; it may not appoint a different one.
    """
    owners = nodes.nodes_with(nmap, role)
    if v.routing == PREFER_LOCAL:
        # An explicit --on is the operator's choice among the owners: it wins
        # over this node, and naming a node without the role refuses rather
        # than quietly running somewhere else.
        if on in owners:
            return on, None, None
        if on is not None:
            return (None, f"{v.name} needs role \"{role}\", which {on} does not hold",
                    f"name one: tatbot --on <{'|'.join(owners)}> {v.name}" if owners else None)
        if node in owners:
            return node, None, None
        if len(owners) == 1:
            return owners[0], None, None
        if not owners:
            return None, f"{v.name} needs role \"{role}\"; no node in config/nodes.json has it", None
        return (None, f"{v.name} needs role \"{role}\", which {len(owners)} nodes share",
                f"name one: tatbot --on <{'|'.join(owners)}> {v.name}")
    if len(owners) != 1:
        return (None, f"{v.name} belongs to the single {role} owner; "
                      f"config/nodes.json describes {len(owners)}",
                f"eligible: {', '.join(owners)}" if owners else
                f"give exactly one node the \"{role}\" role in config/nodes.json")
    owner = owners[0]
    if on and on != owner:
        return (None, f"{v.name} belongs to role {role} on {owner}, not {on}",
                f"drop --on, or use: tatbot --on {owner} {v.name}")
    return owner, None, None


def routing_notice(ctx: Ctx, v: Verb, hop_to: str | None, tool_source: str | None = None,
                   role: str | None = None) -> None:
    """One line saying where this ran and which tool it used, when either was
    resolved rather than typed. Silent under -q, --json and --dry-run (the plan
    already states both)."""
    if ctx.quiet or ctx.json or ctx.dry_run:
        return
    parts = []
    if hop_to:
        parts.append(f"{v.name} runs on the {role or v.role} owner ({hop_to})")
    if ctx.ee_tool and tool_source:
        parts.append(f"tool {ctx.ee_tool} ({tool_source})")
    if parts:
        print("tatbot: " + "; ".join(parts), file=sys.stderr)



def _admit(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str]) -> tuple[str | None, int | None]:
    """What the operator asked for, checked against the command's own
    declarations before anything is routed: an impossible selection must not
    cost an ssh, and a question ("which capabilities?") must be answered here. Then
    the role this invocation needs — declared, or resolved from its operands
    (the xArm wrist camera owner for `vision capture`). Returns (role, exit code to stop with)."""
    if v.validate:
        try:
            stop = v.validate(ctx, ns, passthrough)
        except UsageError as error:
            return None, _usage_error(str(error))
        if stop is not None:
            return None, stop
    try:
        return v.required_role(ns), None
    except ValueError as error:
        return None, refuse(ctx, EXIT_WRONG_NODE, "node", str(error))


def _route_to_owner(ctx: Ctx, v: Verb, nmap: dict, role: str) -> tuple[bool, int | None]:
    """Point ctx.on at the owner of a role-declaring command. Returns (whether
    the CLI chose a hop the operator did not type, exit code to stop with)."""
    owner, reason, fix = resolve_owner(nmap, v, role, ctx.node, ctx.on)
    if owner is None:
        return False, refuse(ctx, EXIT_WRONG_NODE, "node", reason, fix)
    if owner == ctx.node:
        # An explicit --on naming this node is honoured by running here, not
        # refused as an unnecessary self-hop.
        ctx.on = None
        return False, None
    if ctx.no_hop:
        return False, refuse(ctx, EXIT_WRONG_NODE, "node",
                             f"{v.name} requires role {role}; refusing a second hop from {ctx.node}")
    resolved, ctx.on = owner != ctx.on, owner
    return resolved, None


def _route(ctx: Ctx, v: Verb, nmap: dict, role: str | None) -> tuple[bool, int | None]:
    """Settle ctx.on: the owner a routed command goes to, or the
    typed --on, validated. Runs before binding files or probing hardware, which
    belong to the execution node; the remote CLI repeats validation, a hop is no
    authority. Returns (whether the CLI chose the hop, exit code to stop with)."""
    resolved = False
    if v.auto_hop and role:
        resolved, stop = _route_to_owner(ctx, v, nmap, role)
        if stop is not None:
            return False, stop
    if not ctx.on:
        return resolved, None
    if v.needs_tool and (ctx.ee_tool or os.environ.get("TATBOT_EE_TOOL")) and gates.known_tools(ctx.repo):
        # A typo is refused here rather than after an ssh, stated by flag or
        # carried from TATBOT_EE_TOOL (which crosses the hop as --ee-tool); an
        # omitted tool is deliberately NOT resolved: the owner's configuration decides.
        _, _, err = gates.resolve_tool(ctx.repo, ctx.ee_tool)
        if err:
            return False, refuse(ctx, EXIT_GATE_REFUSED, "ee_tool", err, gates.FLAG_HINT)
    if ctx.on not in nmap:
        return False, _usage_error(f"unknown node '{ctx.on}' (known: {', '.join(nmap)})")
    if role and role not in nodes.roles_of(nmap, ctx.on):
        return False, refuse(ctx, EXIT_WRONG_NODE, "node", f"{ctx.on} does not own required role {role}")
    if ctx.on == ctx.node:
        ctx.on = None
    return resolved, None


def _state_tool_across_hop(ctx: Ctx, v: Verb, remote_argv: list[str]) -> list[str]:
    """Record the tool this hop states, adding a carried TATBOT_EE_TOOL to remote_argv; returns the plan's notes."""
    carried = os.environ.get("TATBOT_EE_TOOL")
    if ctx.ee_tool:
        ctx.tool_source = "flag"
    elif v.needs_tool and carried:
        # Valued globals lead, which every released parser accepts.
        remote_argv[:0] = ["--ee-tool", carried]
        ctx.ee_tool, ctx.tool_source = carried, "environment"
        return [f"TATBOT_EE_TOOL={carried} is carried over as an explicit --ee-tool"]
    elif v.needs_tool:
        return [f"no tool stated: {ctx.on} resolves its own configured fitted tool"]
    return []


def _hop(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str], nmap: dict,
         role: str | None, resolved: bool) -> int:
    """Re-run this invocation on ctx.on over ssh: plan it, or exec it."""
    if "checkout" in nmap[ctx.on] and nmap[ctx.on]["checkout"] is None:
        return refuse(ctx, EXIT_USAGE, "node", f"{ctx.on} has no git checkout to run in",
                      nmap[ctx.on].get("note"))
    if not nodes.ssh_target(nmap, ctx.on):
        return refuse(ctx, EXIT_WRONG_NODE, "node", f"{ctx.on} has no configured transport address")
    invocation = ctx.invocation or parse_globals(ctx.argv)[0]["invocation"]
    remote_argv = [_home_relative(a) for a in invocation.remote_tokens()]
    notes = [f"remote exit code is returned as-is; run ids carry the node ({ctx.on})"]
    notes += _state_tool_across_hop(ctx, v, remote_argv)
    if v.sync:
        notes.append(f"the {ctx.on} checkout is fast-forwarded to origin/main first")
    plan = Plan(argv=nodes.hop_argv(nmap, ctx.on, remote_argv, tty=v.tty or v.tier in MOTION_TIERS,
                                    sync=v.sync),
                notes=notes)
    if ctx.dry_run:
        print_plan(ctx, v, plan, hop_to=ctx.on, ns=ns, passthrough=passthrough)
        return EXIT_OK
    if ctx.json and output_capability(v, ns, passthrough) == "text":
        return refuse(ctx, EXIT_USAGE, "output", f"{v.name} has text-only execution; use --dry-run --json")
    if resolved:
        routing_notice(ctx, v, ctx.on, role=role)
    os.execvp(plan.argv[0], plan.argv)
    return EXIT_OK  # unreachable outside tests that stub the exec


def _rig_gate(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str],
              role: str | None) -> int | None:
    """`tatbot rig sleep` switched the cameras and trackers off, so a motion or
    sensor verb would only fail piecemeal; say why once. A read-only status
    survives it, and a dry run only notes it."""
    if v.noun == "rig":
        return None
    effects = set(operation_effects(v, ns, passthrough))
    diagnostic = (v.verb == "status" and v.tier == OFFLINE and
                  effects <= {"read_files", "network", "remote_exec"})
    if not (v.tier in MOTION_TIERS or (role and role in rig.SLEEPING_ROLES and not diagnostic)):
        return None
    asleep = rig.asleep()
    if not asleep:
        return None
    why = (f"the rig is asleep since {asleep.get('since')} "
           f"(rig sleep {asleep.get('run_id')} from {asleep.get('by')})")
    if not ctx.dry_run:
        return refuse(ctx, EXIT_HW_UNREACHABLE, "rig", why, "tatbot rig wake")
    print(f"tatbot: dry-run note (rig gate would refuse): {why}", file=sys.stderr)
    return None


def _motion_gates(ctx: Ctx, passthrough: list[str]) -> tuple[dict, int | None]:
    """A motion verb refuses an E-stop override and needs a complete hardware
    profile, resolved and validated before anything connects. A dry run only
    plans, so it reports a profile problem instead of refusing (the public tree
    has no default profile and must still --dry-run). Returns (the profile's
    environment, exit code to stop with)."""
    bad = gates.estop_overrides(passthrough)
    if bad:
        return {}, refuse(ctx, EXIT_GATE_REFUSED, "estop_guard",
                          f"refusing E-stop override in a production launcher: {' '.join(bad)}",
                          "use the lower-level component command for an intentional hardware-free bench run")
    import tatbot_profile
    try:
        profile = tatbot_profile.load(ctx.repo)
        perrs = tatbot_profile.hardware_errors(ctx.repo, profile)
        pwhy = (f"profile '{profile['name']}' cannot drive hardware: "
                + "; ".join(perrs)) if perrs else None
    except tatbot_profile.ProfileError as e:
        profile, pwhy = None, str(e)
    if pwhy:
        if not ctx.dry_run:
            return {}, refuse(ctx, EXIT_GATE_REFUSED, "profile", pwhy)
        print(f"tatbot: dry-run note (profile gate would refuse): {pwhy}", file=sys.stderr)
        return {}, None
    return (tatbot_profile.env_exports(profile) if profile is not None else {}), None


def _local_role(ctx: Ctx, v: Verb, nmap: dict, role: str | None) -> int | None:
    """A command that stays here still needs its role here, unless --no-hop
    (the remote side of a hop) says to warn and carry on."""
    if not role or role in nodes.roles_of(nmap, ctx.node):
        return None
    if ctx.no_hop:
        if not ctx.json:
            print(f"tatbot: warning: {ctx.node} lacks role {role} (continuing: --no-hop)", file=sys.stderr)
        return None
    cands = nodes.nodes_with(nmap, role)
    hint = f"tatbot --on {cands[0]} {shlex.join(ctx.argv)}" if cands else "no node in config/nodes.json has that role"
    return refuse(ctx, EXIT_WRONG_NODE, "node",
                  f"{v.name} needs role \"{role}\" — this node ({ctx.node}) has "
                  f"[{', '.join(nodes.roles_of(nmap, ctx.node)) or 'no roles'}]", hint)


def _gate(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str],
          role: str | None) -> tuple[dict, int | None]:
    """Gates the CLI enforces itself, in order. Returns (profile environment,
    exit code to stop with)."""
    stop = _rig_gate(ctx, v, ns, passthrough, role)
    if stop is not None:
        return {}, stop
    profile_env = {}
    if v.tier in MOTION_TIERS:
        profile_env, stop = _motion_gates(ctx, passthrough)
        if stop is not None:
            return {}, stop
    if v.needs_tool:
        tool, source, err = gates.resolve_tool(ctx.repo, ctx.ee_tool)
        if err:
            return {}, refuse(ctx, EXIT_GATE_REFUSED, "ee_tool", err, gates.FLAG_HINT)
        ctx.ee_tool, ctx.tool_source = tool, source
    elif ctx.ee_tool:
        ctx.tool_source = "flag"
    if ctx.json and not ctx.dry_run and output_capability(v, ns, passthrough) == "text":
        return {}, refuse(ctx, EXIT_USAGE, "output",
                          f"{v.name} executes a text-only tool; JSON execution is unsupported",
                          "use --dry-run --json or --explain --json, or run without global --json")
    return profile_env, None


def _execute(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str],
             profile_env: dict) -> int:
    """Build the verb's execution plan, enrich its environment, and run or print it."""
    def _run_native() -> int:
        res = v.run(ctx, ns, passthrough)
        return res if isinstance(res, int) else EXIT_OK

    res = (Plan(argv=[], kind="native", action=_run_native)
           if v.native else _call_native(ctx, v.name, lambda: v.run(ctx, ns, passthrough)))
    if isinstance(res, int):
        return res
    plan = res
    plan.env.update(profile_env)
    plan.env.setdefault("TATBOT_VIA_CLI", "1")
    # Propagate the canonical config/nodes.json identity to wrapped tools.
    # A host whose hostname differs from its node name cannot safely
    # reconstruct its canonical name from hostname alone.
    plan.env.setdefault("TATBOT_NODE", ctx.node)
    if ctx.ee_tool:
        plan.env.setdefault("TATBOT_EE_TOOL", ctx.ee_tool)
    if ctx.dry_run:
        print_plan(ctx, v, plan, ns=ns, passthrough=passthrough)
        return EXIT_OK
    if plan.kind == "native":
        return _call_native(ctx, v.name, plan.action)
    env = dict(os.environ)
    env.update(plan.env)
    if plan.cwd:
        os.chdir(plan.cwd)
    try:
        os.execvpe(plan.argv[0], plan.argv, env)
    except FileNotFoundError:
        return refuse(ctx, EXIT_USAGE, "exec", f"not found: {plan.argv[0]}",
                      "build it first (e.g. cd rust && cargo build --release --features rerun) or check the path")


def dispatch(ctx: Ctx, v: Verb, ns: argparse.Namespace, passthrough: list[str]) -> int:
    if ctx.explain:
        print_explain(ctx, v)
        return EXIT_OK

    role, stop = _admit(ctx, v, ns, passthrough)
    if stop is not None:
        return stop
    nmap = nodes.load(ctx.repo)
    resolved, stop = _route(ctx, v, nmap, role)
    if stop is not None:
        return stop
    if ctx.on:
        return _hop(ctx, v, ns, passthrough, nmap, role, resolved)
    stop = _local_role(ctx, v, nmap, role)
    if stop is not None:
        return stop
    profile_env, stop = _gate(ctx, v, ns, passthrough, role)
    if stop is not None:
        return stop
    if ctx.tool_source and ctx.tool_source != "flag":
        routing_notice(ctx, v, None, gates.TOOL_SOURCES[ctx.tool_source])
    return _execute(ctx, v, ns, passthrough, profile_env)


class _ResultStream:
    """stdout stand-in that records whether the handler wrote a result."""

    def __init__(self, raw):
        self._raw = raw
        self.wrote = False

    def write(self, data):
        if data:
            self.wrote = True
        return self._raw.write(data)

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _call_native(ctx, name, action):
    if not ctx.json:
        return action()
    # Only CLI-owned handlers run here. No workflow subprocess is captured or
    # interposed in the signal path. Existing domain JSON refusals pass through.
    # A result already on stdout stays the result: an incomplete status exits 1
    # with that report, and an empty stderr is not rewritten into a failure.
    stderr = io.StringIO()
    stdout = _ResultStream(sys.stdout)
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = action()
        except SystemExit as exc:
            result = exc.code if isinstance(exc.code, int) else EXIT_USAGE
            if not isinstance(exc.code, int) and exc.code is not None:
                print(str(exc.code), file=sys.stderr)
    message = stderr.getvalue()
    if isinstance(result, int) and result != 0 and not stdout.wrote:
        try:
            error = json.loads(message)
            assert isinstance(error, dict)
        except (ValueError, AssertionError):
            error = {"schema": "tatbot.cli-error/1", "code": result,
                     "status": EXIT_NAMES.get(result, "tool_failed"),
                     "reason": message.strip() or f"{name} failed"}
        print(json.dumps(error), file=sys.stderr)
    elif message:
        sys.stderr.write(message)
    return result


def main(argv: list[str]) -> int:
    token = _JSON_OUTPUT.set(False)
    try:
        return _main(argv)
    except UsageError as exc:
        return _usage_error(str(exc))
    except (OSError, ValueError) as exc:
        return _cli_error(EXIT_BUSY if isinstance(exc, BlockingIOError) else EXIT_USAGE, str(exc))
    finally:
        _JSON_OUTPUT.reset(token)


def _root_command(g: dict, noun: str | None) -> int | None:
    """Handle invocations that do not reach a known noun (--version, bare root, unknown noun)."""
    if g["version"]:
        print(json.dumps({"schema": "tatbot.version/1", "version": __version__})
              if g["json"] else f"tatbot {__version__}")
        return EXIT_OK
    if noun is None:
        if g["json"] and not g["help"]:
            return _usage_error("a command is required; tatbot --help lists them")
        _root_usage(sys.stdout if g["help"] else sys.stderr, show_all=g["help_all"])
        return EXIT_OK if g["help"] else EXIT_USAGE
    if noun not in nouns():
        return _usage_error(f"unknown command '{noun}'" + (suggest_noun(noun) or "")
                            + " — `tatbot --help` lists them")
    return None


def _parse_and_dispatch(ctx: Ctx, noun: str, own: list[str], passthrough: list[str],
                        *, show_all: bool, help_requested: bool) -> int:
    """Parse a noun's verb and operands, check unknown/passthrough rules, and dispatch."""
    if help_requested:
        own = [*own, "--help"]
    parser = build_noun_parser(noun, show_all=show_all)
    try:
        ns, unknown = parser.parse_known_args(own)
    except SystemExit as e:
        return EXIT_OK if e.code == 0 else EXIT_USAGE
    v: Verb | None = getattr(ns, "_verb", None)
    if v is None:
        return _usage_error(f"tatbot {noun}: which one?" + missing_verb_help(noun))
    if unknown and not (v.args is None and v.passthrough and v.tier not in MOTION_TIERS):
        return refuse(ctx, EXIT_USAGE, "args",
                      f"tatbot {v.name}: unknown argument(s) {' '.join(unknown)} — this {v.tier} verb forwards "
                      "only the flags it declares",
                      f"`tatbot {v.name} --help` lists them; {v.passthrough or 'launcher'} flags go after `--`")
    if passthrough and not v.passthrough:
        raise UsageError(f"tatbot {v.name}: this command has no passthrough arguments")
    return dispatch(ctx, v, ns, unknown + passthrough)


def _main(argv: list[str]) -> int:
    g, noun, rest = parse_globals(argv)
    stop = _root_command(g, noun)
    if stop is not None:
        return stop
    repo = repo_root()
    ctx = Ctx(repo=repo, node=nodes.this_node(nodes.load(repo)), json=g["json"], dry_run=g["dry_run"],
              on=g["on"], ee_tool=g["ee_tool"], explain=g["explain"], quiet=g["quiet"], verbose=g["verbose"],
              no_hop=g["no_hop"], argv=list(argv), invocation=g["invocation"])
    own, passthrough = split_dashdash(rest)
    if g["explain"]:
        # --explain needs only the verb, not its positionals.
        v = resolve_verb(noun, own)
        if v is None:
            return _usage_error(f"tatbot {noun}: which verb? (`tatbot {noun} --help`)")
        print_explain(ctx, v)
        return EXIT_OK
    return _parse_and_dispatch(ctx, noun, own, passthrough,
                               show_all=g["help_all"], help_requested=g["help"])
