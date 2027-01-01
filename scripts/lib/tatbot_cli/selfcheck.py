"""What `scripts/check cli` runs. Stdlib only, no pytest.

- every verb answers --help and its registered example answers --dry-run with
  the node and tool it needs; an unconfigured public fleet must refuse ownership;
- root help lists every noun; selected effects agree;
- no orphans: every executable under scripts/ is
  wrapped by a verb or listed with a reason in config/cli-orphans.txt, and every
  listed path still exists;
- docs/cli.md is what `schema --md` generates now (and, on a private tree, its complete table what `--md --full` does);
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

from tatbot_paths import repo_root

from tatbot_cli import EXIT_WRONG_NODE, nodes

_SELF_REPO = Path(__file__).resolve().parents[3]
_WORKERS = min(8, max(1, os.cpu_count() or 1))
AUDIENCES = ("primary", "advanced", "compatibility", "internal", "experimental")
GROUPS = ("operator", "development", "administration")
OUTPUT_MODES = ("text", "json", "json-lines")
VISIBILITIES = ("private", "public")
GLOBAL_FLAGS = ("--on", "--ee-tool", "--dry-run", "--explain", "--no-hop", "--json")


def _launcher(repo: Path) -> list[str]:
    cand = repo / "scripts" / "tatbot"
    return [str(cand if cand.is_file() else _SELF_REPO / "scripts" / "tatbot")]


def _run_subprocess(repo: Path, args: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(_launcher(repo) + list(args), capture_output=True, text=True, env=e, timeout=60)


def _run(repo: Path, args: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    """Invoke `scripts/tatbot` in a subprocess (honoring caller TATBOT_REPO)."""
    return _run_subprocess(repo, args, env)


def _schema(repo: Path) -> dict:
    result = _run_subprocess(repo, ["--json", "schema"])
    if result.returncode != 0:
        raise RuntimeError(f"schema --json exited {result.returncode}: {(result.stderr or result.stdout).strip()[:300]}")
    return json.loads(result.stdout)


def _catalog_dir(repo: Path) -> Path:
    cand = repo / "rust" / "tatbot-cli" / "src"
    if (cand / "commands.json").is_file():
        return cand
    return _SELF_REPO / "rust" / "tatbot-cli" / "src"


def _declared_catalog(repo: Path) -> tuple[dict[str, tuple[str, ...]], set[str], list[str]]:
    """Read declared commands (name -> wraps) and all wraps from the checkout's JSON catalogs."""
    cat = _catalog_dir(repo)
    commands: dict[str, tuple[str, ...]] = {}
    wraps: set[str] = set()
    problems: list[str] = []
    for filename in ("commands.json", "private_commands.json"):
        path = cat / filename
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        for row in data.get("commands", ()):
            name = row["name"]
            if name in commands:
                problems.append(f"duplicate command declaration: {name}")
            row_wraps = tuple(row.get("wraps", ()))
            commands[name] = row_wraps
            wraps.update(row_wraps)
    for noun, filename in (("art", "art.json"), ("art", "art_extra.json"), ("light", "light.json")):
        path = cat / filename
        if not path.is_file():
            continue
        for row in json.loads(path.read_text()):
            name = f"{noun} {row['verb']}".strip()
            if name in commands:
                problems.append(f"duplicate command declaration: {name}")
            row_wraps = tuple(row.get("wraps", ()))
            commands[name] = row_wraps
            wraps.update(row_wraps)
    return commands, wraps, problems


def example_role(repo: Path, verb: dict) -> str | None:
    """The role `verb`'s registered example needs, matching the CLI's dynamic owner rules."""
    if verb.get("role"):
        return verb["role"]
    if verb.get("name") == "vision capture":
        import wrist_cameras

        arm = "xarm"
        cameras = [camera for camera in wrist_cameras.registry(repo) if camera.get("arm") == arm]
        retained = wrist_cameras.CAPTURE_ROLES.get(arm, ())
        unretained = [camera["role"] for camera in cameras if camera["role"] not in retained]
        owners = {camera["owner_role"] for camera in cameras}
        if not cameras or unretained or len(owners) != 1:
            raise ValueError(
                f"the {arm} arm's wrist cameras have no single capture owner in the vision registry "
                f"(roles {[c['role'] for c in cameras] or 'none'}, retained {list(retained)}, "
                f"owner roles {sorted(owners) or 'none'})"
            )
        return owners.pop()
    return None


def _example_tokens(verb: dict) -> tuple[list[str], str | None]:
    example = verb.get("example") or ""
    if not example:
        return [], None
    tokens = shlex.split(example)
    prefix = ["tatbot", *verb["name"].split()]
    if tokens[:len(prefix)] != prefix:
        return [], f"{verb['name']}: malformed example {example!r} (expected prefix {' '.join(prefix)!r})"
    return tokens[len(prefix):], None


def check_root_help(repo: Path, *, schema_doc: dict | None = None) -> list[str]:
    """Compare rendered rows with the schema, independently of grouping tables."""
    result = _run(repo, ["--help"])
    if result.returncode:
        return [f"root help: exit {result.returncode}: {result.stderr.strip()[:200]}"]
    rows = re.findall(r"^  ([a-z][a-z0-9-]*)\s{2,}.*\[[^\n]+\]$", result.stdout, re.MULTILINE)
    doc = schema_doc if schema_doc is not None else _schema(repo)
    expected = {v["noun"] for v in doc["verbs"]}
    problems = [f"root help: missing noun {noun}" for noun in sorted(expected - set(rows))]
    problems += [f"root help: unexpected noun {noun}" for noun in sorted(set(rows) - expected)]
    problems += [f"root help: duplicate noun {noun}" for noun in sorted(set(rows)) if rows.count(noun) != 1]
    return problems


def check_plan_effects(repo: Path, *, schema_doc: dict | None = None) -> list[str]:
    """A few behavioral expectations, deliberately independent of effect callbacks."""
    cases = [
        # Always `uv run`: a verb that prefers an existing venv plans setup effects only on a node without one.
        ("vision tags print", ["--", "--help"], {"write_files", "network", "environment_setup"}, {"autonomous_motion"}),
        ("logs", ["list"], {"read_files"}, {"write_files", "delete_files"}),
        ("logs", ["prune", "--yes"], {"delete_files"}, set()),
        ("status", [], {"read_files"}, {"remote_exec"}),
        ("status", ["--fleet"], {"remote_exec", "network"}, {"write_files", "delete_files"}),
    ]
    doc = schema_doc if schema_doc is not None else _schema(repo)
    available = {v["name"] for v in doc["verbs"]}
    problems = []
    for name, args, required, forbidden in cases:
        if name not in available:
            continue  # Filtered exports need only qualify commands they provide.
        result = _run(repo, ["--json", "--dry-run", "--no-hop", *name.split(), *args],
                      {"TATBOT_NODE": "localnode"})
        label = " ".join([name, *args])
        try:
            if result.returncode:
                raise ValueError(f"exit {result.returncode}: {result.stderr.strip()[:200]}")
            plan = json.loads(result.stdout)
            effects = set(plan["effects"])
            missing, extra = required - effects, forbidden & effects
            if missing or extra:
                raise ValueError(f"missing effects {sorted(missing)}; forbidden effects {sorted(extra)}")
            network = bool(effects & {"network", "remote_exec", "remote_write"})
            if plan["requirements"]["network"] is not network:
                raise ValueError("network requirement disagrees with effects")
        except (ValueError, KeyError, TypeError) as error:
            problems.append(f"plan effects: {label}: {error}")
    return problems


def check_help_and_dry_run(repo: Path, *, schema_doc: dict | None = None) -> list[str]:
    """Every verb answers --help and its example dry-runs."""
    doc = schema_doc if schema_doc is not None else _schema(repo)
    nmap = nodes.load(repo)
    public_checkout = not (repo / "config" / "profiles" / "tatbot.json").is_file()
    with concurrent.futures.ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        grouped = list(pool.map(lambda v: _verb_problems(repo, v, nmap, public_checkout), doc["verbs"]))
    return [problem for batch in grouped for problem in batch]


def _verb_problems(repo: Path, v: dict, nmap: dict, public_checkout: bool) -> list[str]:
    problems = []
    name = v["name"]
    argv = name.split()
    example, example_error = _example_tokens(v)
    if example_error:
        problems.append(example_error)
    r = _run(repo, argv + ["--help"])
    if r.returncode != 0:
        problems.append(f"{name}: --help exit {r.returncode}: {r.stderr.strip()[:200]}")
    if example_error:
        return problems
    role = example_role(repo, v)
    role_nodes = nodes.nodes_with(nmap, role) if role else []
    node = role_nodes[0] if role_nodes else (next(iter(nmap), "") or "localnode")
    env = {"TATBOT_NODE": node, "TATBOT_EE_TOOL": "lutin-3rl-bugpin"}
    if public_checkout:
        env["TATBOT_PROFILE"] = "example"
    if any(a.startswith("<") for a in example):
        return problems  # placeholder example: no fleet described here to run it against
    if role and nmap and not role_nodes:
        return problems  # no node in this fleet holds the role (a retired owner): nothing to run it on
    routing = ["--no-hop"] if public_checkout and not nmap else []
    r = _run(repo, ["--json", "--dry-run", *routing, *argv, *example], env)
    auto_hop = bool(v.get("requirements", {}).get("auto_hop"))
    missing_owner = role if public_checkout and not nmap and auto_hop else None
    expected = {0, 3} if public_checkout and name == "profile check" else {0}
    if missing_owner:
        expected = {EXIT_WRONG_NODE}
    return problems + _example_result_problems(name, example, r, expected, missing_owner)


def _example_result_problems(
    name: str,
    example: list[str],
    r: subprocess.CompletedProcess,
    expected: set[int],
    missing_owner: str | None,
) -> list[str]:
    problems = []
    if r.returncode not in expected:
        problems.append(f"{name}: --dry-run {' '.join(example)} exit {r.returncode}: {(r.stderr or r.stdout).strip()[:300]}")
    elif missing_owner:
        try:
            error = json.loads(r.stderr)
            assert error["schema"] == "tatbot.cli-error/1"
            assert error["code"] == EXIT_WRONG_NODE and error["gate"] == "node"
            assert missing_owner in re.findall(r"[a-z][a-z0-9-]*", error["reason"])
        except (ValueError, KeyError, TypeError, AssertionError):
            problems.append(f"{name}: invalid missing-owner refusal contract")
    elif r.returncode == 0:
        try:
            plan = json.loads(r.stdout)
            assert plan["schema"] == "tatbot.cli-plan/2"
            assert plan["kind"] in ("native", "exec") and plan["effects"]
            assert isinstance(plan["requirements"]["network"], bool)
            assert plan["argv"] if plan["kind"] == "exec" else not plan["argv"]
        except (ValueError, KeyError, AssertionError, TypeError):
            problems.append(f"{name}: invalid JSON plan contract")
    return problems


def _tracked(repo: Path, *paths: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--", *paths], cwd=repo, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


def entry_points(repo: Path) -> list[str]:
    """Things a human could run: executables and *.sh/*.py under scripts/."""
    found = []
    for rel in _tracked(repo, "scripts"):
        if rel.startswith(("scripts/lib/", "scripts/tests/")) or "__pycache__" in rel or rel == "scripts/tatbot":
            continue
        p = repo / rel
        if rel.endswith((".sh", ".bash")) or (not rel.endswith(".py") and os.access(p, os.X_OK)):
            found.append(rel)
        elif rel.endswith(".py"):
            text = p.read_text(errors="replace")
            if "__main__" in text or "tyro.cli" in text:
                found.append(rel)
    return sorted(set(found))


def _read_orphans(repo: Path) -> tuple[dict[str, str], list[str]]:
    path = repo / "config" / "cli-orphans.txt"
    if not path.is_file():
        return {}, []
    listed = {}
    problems = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        entry, _, reason = line.partition(" ")
        if entry in listed:
            problems.append(f"config/cli-orphans.txt lists {entry} more than once")
        listed[entry] = reason.strip()
    return listed, problems


def check_orphans(repo: Path) -> list[str]:
    # A helper keeps its declared owner when a filtered checkout lacks another
    # launcher required by that verb. Help still lists only available commands.
    _, wrapped, _ = _declared_catalog(repo)
    listed, problems = _read_orphans(repo)
    for path in entry_points(repo):
        if path in wrapped or path in listed:
            continue
        problems.append(f"orphan: {path} — give it a `tatbot` verb or a line in config/cli-orphans.txt")
    for path, reason in listed.items():
        if not (repo / path).exists():
            problems.append(f"config/cli-orphans.txt lists {path}, which no longer exists")
        if not reason:
            problems.append(f"config/cli-orphans.txt: {path} has no reason")
        if path in wrapped and "listed for the scanner" not in reason:
            problems.append(f"config/cli-orphans.txt: {path} is wrapped by a verb; drop the line")
        for reference in re.findall(r"\b(?:scripts|config|python|cpp|rust|docs|internal)/[\w./-]+\.(?:md|py|sh|json|yaml|timer|service)\b", reason):
            if not (repo / reference).is_file():
                problems.append(f"config/cli-orphans.txt: {path} cites missing owner/reference {reference}")
    return problems


def _check_generated_doc(repo: Path, path: Path, schema_args: list[str], label: str) -> list[str]:
    rendered = _run(repo, ["schema", *schema_args])
    if rendered.returncode != 0:
        return [f"schema {' '.join(schema_args)}: exit {rendered.returncode}: {rendered.stderr.strip()[:200]}"]
    have = path.read_text() if path.is_file() else ""
    if have.rstrip("\n") != rendered.stdout.rstrip("\n"):
        return [f"{label} is stale — regenerate: scripts/tatbot schema {' '.join(schema_args)} > {label}"]
    return []


def check_docs(repo: Path, *, schema_doc: dict | None = None) -> list[str]:
    from tatbot_cli import doclinks

    doc = repo / "docs" / "cli.md"
    problems = _check_generated_doc(repo, doc, ["--md"], "docs/cli.md")
    # The command audit is generated from the registry and the audience table,
    # so it describes what this checkout provides rather than a past review.
    audit = repo / "internal" / "reference" / "cli-disposition.md"
    if audit.is_file():
        problems += _check_generated_doc(repo, audit, ["--disposition"], str(audit.relative_to(repo)))
    # A public export leaves the operations guides out, so there a verb may name one that is absent.
    exported = not (repo / "internal").is_dir()
    schema = schema_doc if schema_doc is not None else _schema(repo)
    guides = [
        v["doc"] for v in schema["verbs"]
        if v.get("doc") and not (exported and not (repo / v["doc"].split("#")[0]).is_file())
    ]
    paths = {repo / g.split("#")[0] for g in guides}
    paths.add(doc)
    if audit.is_file():
        paths.update((audit, audit.with_name("cli-contract.md")))
    problems.extend(doclinks.check(repo, paths))
    for guide in guides:
        problem = doclinks.target_problem(repo, repo / "registry.md", guide)
        if problem:
            problems.append(problem)
    return problems


def _declaration_problems(v: dict, nouns: set[str]) -> list[str]:
    """What a command must declare about itself."""
    name = v["name"]
    problems = []
    if v.get("noun") not in nouns:
        problems.append(f"{name}: missing noun declaration")
    if v.get("group") not in GROUPS:
        problems.append(f"{name}: unknown help group {v.get('group')}")
    if not v.get("effects"):
        problems.append(f"{name}: effects must be declared")
    output = (v.get("output") or {}).get("result")
    if output not in OUTPUT_MODES:
        problems.append(f"{name}: invalid output capability {output}")
    if v.get("visibility") not in VISIBILITIES:
        problems.append(f"{name}: invalid visibility {v.get('visibility')}")
    if v.get("audience") not in AUDIENCES:
        problems.append(f"{name}: unknown help audience {v.get('audience')!r}")
    if not v.get("disposition"):
        problems.append(f"{name}: no audience in the command declaration — every command needs a "
                        "stated audience and the reason it sits there")
    return problems


def _argument_problems(v: dict) -> list[str]:
    """A command's own options never collide with each other or with a global."""
    name = v["name"]
    arguments = v.get("arguments") or ()
    problems = []
    flags = [flag for arg in arguments for flag in arg.get("option_strings", ()) if flag.startswith("-")]
    if len(flags) != len(set(flags)):
        problems.append(f"{name}: duplicate owned option")
    destinations = [arg["name"] for arg in arguments]
    if len(destinations) != len(set(destinations)) or {"_verb", "_sub"}.intersection(destinations):
        problems.append(f"{name}: argument destination collision")
    for arg in arguments:
        for opt in arg.get("option_strings", ()):
            if opt in GLOBAL_FLAGS:
                problems.append(f"{name}: command option collides with global {opt}")
    return problems


def check_registry(repo: Path, *, schema_doc: dict | None = None) -> list[str]:
    """Require an explicit, serializable interface contract for every command."""
    declared, _, problems = _declared_catalog(repo)
    doc = schema_doc if schema_doc is not None else _schema(repo)
    verbs = doc["verbs"]
    noun_set = {entry["noun"] for entry in doc["nouns"]}
    counts = Counter(v["name"] for v in verbs)
    expected_available = {
        name for name, wraps in declared.items()
        if not wraps or all((repo / w).exists() for w in wraps)
    }
    for missing in sorted(expected_available - set(counts)):
        problems.append(f"schema omits declared available command: {missing}")
    for undeclared in sorted(set(counts) - set(declared)):
        problems.append(f"schema lists undeclared command: {undeclared}")
    for v in verbs:
        if counts[v["name"]] != 1:
            problems.append(f"duplicate command: {v['name']}")
        problems += _declaration_problems(v, noun_set)
        problems += _argument_problems(v)
    try:
        json.dumps(doc)
    except (TypeError, ValueError) as exc:
        problems.append(f"schema is not JSON serializable: {exc}")
    return problems


def main(argv: list[str]) -> int:
    repo = repo_root()
    smoke = _run_subprocess(repo, ["--help"])
    problems = (
        [f"cli subprocess smoke: exit {smoke.returncode}: {smoke.stderr.strip()[:200]}"]
        if smoke.returncode else []
    )
    verb_count = 0
    try:
        schema_doc = _schema(repo)
    except (RuntimeError, ValueError) as exc:
        problems.append(str(exc))
    else:
        problems += (
            check_root_help(repo, schema_doc=schema_doc)
            + check_plan_effects(repo, schema_doc=schema_doc)
            + check_help_and_dry_run(repo, schema_doc=schema_doc)
            + check_orphans(repo)
            + check_docs(repo, schema_doc=schema_doc)
            + check_registry(repo, schema_doc=schema_doc)
        )
        verb_count = len(schema_doc["verbs"])
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print(f"cli: {verb_count} command contracts, JSON plans, ownership and local documentation links pass")
    return 1 if problems else 0
