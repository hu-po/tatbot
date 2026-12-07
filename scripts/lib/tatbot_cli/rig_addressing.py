"""Rig addressing check: every rig-LAN address agrees with config/nodes.json.

`__rig__` in config/nodes.json names the rig's own subnet and gateway. The
addresses that have to live in it are spread over files that different tools
read, including the `ssh_lan`/`lan`
addresses the bulk paths dial. None of those files may carry an address the
map does not, so renumbering the rig is one edit to nodes.json followed by
this check naming every file that still disagrees. A node's `links` (its
addresses on direct cables) are the one address field held OUTSIDE the rig
subnet. `scripts/check nodes` runs it; a checkout without `__rig__` skips it.
"""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path

from tatbot_cli import nodes

ARMS = Path("config/arms.json")
PROFILES = Path("config/profiles")


def _addr(value: str) -> ipaddress.IPv4Address | None:
    try:
        return ipaddress.IPv4Address(value.strip())
    except ValueError:
        return None


class _Subnets:
    """The rig subnet plus, during a renumbering, the one it is leaving."""

    def __init__(self, stanza: dict):
        self.current = ipaddress.IPv4Network(stanza.get("subnet", ""), strict=True)
        old = stanza.get("migrating_from")
        self.old = ipaddress.IPv4Network(old, strict=True) if old else None

    def __contains__(self, addr: ipaddress.IPv4Address) -> bool:
        return addr in self.current or (self.old is not None and addr in self.old)

    def __str__(self) -> str:
        return f"{self.current} (or {self.old}, still migrating)" if self.old else str(self.current)


def _in(subnet, value: str) -> bool:
    addr = _addr(value)
    return addr is not None and addr in subnet


class Site:
    """One address-carrying field somewhere under the repo."""

    __slots__ = ("label", "value")

    def __init__(self, label: str, value: str):
        self.label, self.value = label, value


def _profiles(repo: Path):
    """(rel_path, profile) for every hardware profile that parses."""
    if not (repo / PROFILES).is_dir():
        return
    for path in sorted((repo / PROFILES).glob("*.json")):
        try:
            profile = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if profile.get("hardware") is True:
            yield path.relative_to(repo), profile


def _controller_ip_fields(repo: Path) -> tuple[str, ...]:
    """Controller IP field names under profile `driver`, from config/arms.json."""
    try:
        raw = json.loads((repo / ARMS).read_text()).get("arms")
    except (OSError, ValueError, AttributeError):
        return ()
    if not isinstance(raw, dict):
        return ()
    fields: list[str] = []
    for entry in raw.values():
        if isinstance(entry, dict):
            field = entry.get("profile_ip_field")
            if isinstance(field, str) and field.strip() and field not in fields:
                fields.append(field)
    return tuple(fields)


def sites(repo: Path) -> list[Site]:
    """Every field that has to hold a rig-LAN address, in reporting order.
    `check` holds each to the subnet; `remaining` lists the ones still on the
    old one. Both walk this list so neither can forget a file."""
    out: list[Site] = []
    for name, addr in nodes.cameras(repo).items():
        out.append(Site(f"__cameras__.{name}", addr))
    for node, rec in nodes.load(repo).items():
        for key in ("ssh_lan", "lan"):
            if rec.get(key):
                out.append(Site(f"{node}.{key}", str(rec[key]).split("@")[-1]))
    ip_fields = _controller_ip_fields(repo)
    for rel, profile in _profiles(repo):
        out += _profile_sites(rel, profile, ip_fields)
    return out


def _profile_sites(rel: Path, profile: dict, ip_fields: tuple[str, ...]) -> list[Site]:
    out = []
    for key, value in (profile.get("endpoints") or {}).items():
        if not key.startswith("//") and isinstance(value, str) and ":" in value:
            out.append(Site(f"{rel}: endpoints.{key}", value.rsplit(":", 1)[0]))
    out += _controller_sites(rel, profile, ip_fields)
    return out


def _controller_sites(rel: Path, profile: dict, ip_fields: tuple[str, ...]) -> list[Site]:
    driver = profile.get("driver")
    if not isinstance(driver, dict):
        return []
    return [
        Site(f"{rel}: driver.{field}", str(driver[field]))
        for field in ip_fields
        if driver.get(field) is not None
    ]


def remaining(repo: Path) -> list[str]:
    """What still sits on `__rig__.migrating_from`: the renumbering to-do list."""
    old = nodes.rig(repo).get("migrating_from")
    if not old:
        return []
    stale = _Subnets({"subnet": old})
    return [f"{site.label} {site.value}" for site in sites(repo) if _in(stale, site.value)]


def check(repo: Path) -> tuple[list[str], str | None]:
    """(problems, skip_reason). While `__rig__.migrating_from` names an old
    subnet, an address there is not a problem — `remaining()` lists those, so
    the renumbering can land device by device with the check green."""
    stanza = nodes.rig(repo)
    if not stanza:
        return [], "no __rig__ stanza in config/nodes.json (no rig subnet described)"
    try:
        subnet = _Subnets(stanza)
    except ValueError as e:
        return [f"__rig__: {e}"], None
    gateway = str(stanza.get("gateway", ""))
    problems = [f"__rig__.gateway {gateway!r} is not in {subnet}"] if not _in(subnet, gateway) else []
    for site in sites(repo):
        addr = _addr(site.value)
        if addr is None:
            problems.append(f"{site.label} {site.value!r} is not an IPv4 address")
        elif addr not in subnet:
            problems.append(f"{site.label} {site.value} is not in {subnet}")
    problems += _links_off_the_rig(repo, subnet)
    return problems, None


def _links_off_the_rig(repo: Path, subnet: _Subnets) -> list[str]:
    """A node's `links` (direct cables, by the peer's role) name a role some node
    holds and an address off the rig subnet: a "direct" address on the rig wire
    would carry the traffic the cable exists to keep off it (tatbot_cli.viewer_path)."""
    nmap = nodes.load(repo)
    held = {role for rec in nmap.values() for role in rec.get("roles", [])}
    out = []
    for node, rec in nmap.items():
        links = rec.get("links", {})
        if not isinstance(links, dict):
            out.append(f"{node}.links is not a role -> address map")
            continue
        for role, value in links.items():
            label = f"{node}.links.{role} {value!r}"
            if role not in held:
                out.append(f"{label}: no node holds role {role}")
            if _addr(str(value)) is None:
                out.append(f"{label} is not an IPv4 address")
            elif _in(subnet, str(value)):
                out.append(f"{label} is in the rig subnet {subnet}; a direct cable needs its own")
    return out
