"""Shared canonical body-site catalog loader and resolver (`config/body-sites.json`).

Pure stdlib so every consumer (`tatbot_sim2`, `tatbot_ink`, `tatbot_contracts.kiosk_scene`,
`tatbot_mcp`, and `web/kiosk` via direct JSON import) shares one source of truth for
anatomical site presets, SOMA anchors, compliance profiles, and sim2 setup specs.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA = "tatbot.body-sites/1"
REL_PATH = Path("config/body-sites.json")
SETUP_INDEX_SCHEMA = "tatbot.body-site-setup-index/1"
SETUP_INDEX_REL_PATH = Path("config/body-site-setup-index.json")
EMPIRICAL_SCHEMA = "tatbot.body-site-empirical/2"
EMPIRICAL_REL_PATH = Path("config/body-site-empirical.json")


def _catalog_path(repo: Path | str | None = None) -> Path:
    if repo is not None:
        candidate = Path(repo) / REL_PATH
        if candidate.is_file():
            return candidate.resolve()
    env_repo = os.environ.get("TATBOT_REPO")
    if env_repo:
        candidate = Path(env_repo) / REL_PATH
        if candidate.is_file():
            return candidate.resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / REL_PATH
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"cannot locate {REL_PATH} from {repo or here}")


@lru_cache(maxsize=4)
def _load_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: expected schema {SCHEMA!r}, got {data.get('schema')!r}")
    return data


def load_catalog(repo: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed `config/body-sites.json` document."""
    return _load_file(_catalog_path(repo))


def sim_site_catalog(repo: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Build the sim2 `BODY_SITE_CATALOG` dict (with tuples) from `config/body-sites.json`."""
    raw = load_catalog(repo).get("sim_sites") or {}
    out: dict[str, dict[str, Any]] = {}
    for site_id, entry in raw.items():
        out[site_id] = {
            "label": entry["label"],
            **({"group": entry["group"]} if entry.get("group") else {}),
            "regions": tuple(entry["regions"]),
            "aspect": tuple(float(v) for v in entry["aspect"]),
            "clear_uv_m": (float(entry["clear_uv_m"][0]), float(entry["clear_uv_m"][1])),
            "profile": entry["profile"],
            **({"kiosk_site_id": entry["kiosk_site_id"]} if entry.get("kiosk_site_id") else {}),
        }
    return out


def _kiosk_site_aliases(kiosk: dict[str, Any], sim: dict[str, Any]) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    for site_id, entry in kiosk.items():
        candidates.append((site_id.lower(), site_id))
        candidates.extend((str(alias).lower(), site_id) for alias in (entry.get("aliases") or ()))
    for sim_id, entry in sim.items():
        mapped = entry.get("kiosk_site_id")
        if mapped in kiosk:
            candidates.append((sim_id.lower(), str(mapped)))
    candidates.sort(key=lambda pair: len(pair[0]), reverse=True)
    return candidates


def resolve_kiosk_site(text: str | None, repo: Path | str | None = None) -> str | None:
    """Resolve a canonical site ID, sim site ID, or free-form token string to a kiosk site ID."""
    if not text or not isinstance(text, str):
        return None
    norm = " ".join(text.lower().split())
    if not norm:
        return None
    catalog = load_catalog(repo)
    kiosk = catalog.get("kiosk_sites") or {}
    sim = catalog.get("sim_sites") or {}
    if norm in kiosk:
        return norm
    if norm in sim and sim[norm].get("kiosk_site_id") in kiosk:
        return str(sim[norm]["kiosk_site_id"])
    for token, site_id in _kiosk_site_aliases(kiosk, sim):
        if token and token in norm:
            return site_id
    return None


def compliance_profile(site: str | None, repo: Path | str | None = None) -> str | None:
    """Look up the compliance profile for an exact kiosk site ID, sim site ID, or alias."""
    if not site or not isinstance(site, str):
        return None
    key = site.strip().lower()
    if not key:
        return None
    catalog = load_catalog(repo)
    kiosk = catalog.get("kiosk_sites") or {}
    sim = catalog.get("sim_sites") or {}
    if key in kiosk:
        return str(kiosk[key]["compliance_profile"])
    if key in sim:
        return str(sim[key]["profile"])
    for entry in kiosk.values():
        if key in (str(a).lower() for a in entry.get("aliases") or ()):
            return str(entry["compliance_profile"])
    return None


# The catalog's sim-site groups that are limbs. A limb carries its fiducial stickers in a patch at each end of the
# drawing, along it, rather than around the drawing.
LIMB_GROUPS = ("arms", "legs")


def is_limb(site: str | None, repo: Path | str | None = None) -> bool:
    """Whether a kiosk site ID, sim site ID or alias is on a limb (forearm, upper arm, wrist, thigh, calf, ...): a sim
    site in one of LIMB_GROUPS, or the kiosk site one of them maps to."""
    if not site or not isinstance(site, str) or not site.strip():
        return False
    key = site.strip().lower()
    sim = load_catalog(repo).get("sim_sites") or {}
    if key in sim:
        return sim[key].get("group") in LIMB_GROUPS
    kiosk_id = resolve_kiosk_site(key, repo)
    return kiosk_id is not None and any(
        entry.get("kiosk_site_id") == kiosk_id and entry.get("group") in LIMB_GROUPS for entry in sim.values()
    )


@lru_cache(maxsize=4)
def _load_setup_index_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SETUP_INDEX_SCHEMA:
        raise ValueError(f"{path}: expected schema {SETUP_INDEX_SCHEMA!r}, got {data.get('schema')!r}")
    return data


def load_site_setup_index(repo: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed `config/body-site-setup-index.json` document."""
    root = _catalog_path(repo).parent.parent
    return _load_setup_index_file(root / SETUP_INDEX_REL_PATH)


@lru_cache(maxsize=4)
def _load_empirical_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("schema") == "tatbot.body-site-empirical/1":
        return {"schema": EMPIRICAL_SCHEMA, "evidence_id": None, "runs_scanned": 0, "sites": {}}
    if not isinstance(data, dict) or data.get("schema") != EMPIRICAL_SCHEMA:
        raise ValueError(f"{path}: expected schema {EMPIRICAL_SCHEMA!r}, got {data.get('schema')!r}")
    return data


def load_site_empirical(repo: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed `config/body-site-empirical.json` document, or an empty shell if absent."""
    root = _catalog_path(repo).parent.parent
    path = root / EMPIRICAL_REL_PATH
    if not path.is_file():
        return {"schema": EMPIRICAL_SCHEMA, "evidence_id": None, "runs_scanned": 0, "sites": {}}
    return _load_empirical_file(path)


def canonical_site_id(site: str | None, repo: Path | str | None = None) -> str | None:
    """Resolve any 40-site ID, kiosk site ID, or alias to its canonical setup-index site ID."""
    entry = lookup_site_setup(site, repo=repo)
    return str(entry["site_id"]) if entry and entry.get("site_id") else None


def lookup_site_empirical(site: str | None, repo: Path | str | None = None) -> dict[str, Any] | None:
    """Return empirical run metrics for a body site (or `None` if sim-only / unmeasured)."""
    if not site or not isinstance(site, str):
        return None
    sites = load_site_empirical(repo).get("sites") or {}
    cid = canonical_site_id(site, repo=repo)
    if cid and cid in sites:
        return sites[cid]
    norm = " ".join(site.lower().split())
    return sites.get(norm)


# Bare words that name a setup-index site without being one. Kiosk sites name theirs as `setup_site`.
_INDEX_SITE_WORDS: dict[str, str] = {"forearm": "forearm.inner", "thigh": "thigh.front", "abdomen": "stomach"}


def lookup_site_setup(site: str | None, repo: Path | str | None = None) -> dict[str, Any] | None:
    """Resolve any 40-site ID, kiosk site ID, or alias to its setup-index entry."""
    if not site or not isinstance(site, str):
        return None
    norm = " ".join(site.lower().split())
    if not norm:
        return None
    sites = load_site_setup_index(repo).get("sites") or {}
    if norm in sites:
        return sites[norm]
    if norm in _INDEX_SITE_WORDS:
        return sites.get(_INDEX_SITE_WORDS[norm])
    kiosk_id = resolve_kiosk_site(norm, repo=repo)
    if not kiosk_id:
        return None
    kiosk = (load_catalog(repo).get("kiosk_sites") or {})[kiosk_id]
    entry = sites.get(kiosk["setup_site"])
    if entry is None or not kiosk.get("setup_pose"):
        return entry
    # Used in another pose than the index solved (a neck is tattooed on the side and scanned on the back): the solved
    # rig, stickers' grade and reach hold only in their own pose.
    solved = ("rig_geometry", "arm_feasibility", "feasibility")
    return {**{k: v for k, v in entry.items() if k not in solved}, "recommended_pose": kiosk["setup_pose"]}


_SUPPORTED_ASPECTS: tuple[tuple[str, float], ...] = (
    ("9:16", 9.0 / 16.0),
    ("3:4", 3.0 / 4.0),
    ("1:1", 1.0),
    ("4:3", 4.0 / 3.0),
    ("16:9", 16.0 / 9.0),
)


def site_clear_canvas_aspect(
    site: str | None,
    repo: Path | str | None = None,
) -> tuple[str, tuple[float, float]] | None:
    """Map a site's clear-canvas (u_m, v_m) envelope to the closest image aspect ratio.

    Returns ``(aspect_ratio, (clear_width_mm, clear_height_mm))`` where ``v_m`` is across-limb
    width and ``u_m`` is along-limb height (full clear zone = 2 * half-extent), or ``None`` if
    the site is unknown or lacks clear-zone dimensions.
    """
    import math

    entry = lookup_site_setup(site, repo=repo)
    if not entry:
        return None
    uv = (entry.get("constellation") or {}).get("clear_zone_uv_m")
    if not isinstance(uv, list) or len(uv) != 2:
        return None
    u_m, v_m = float(uv[0]), float(uv[1])
    if u_m <= 0 or v_m <= 0:
        return None
    ratio = v_m / u_m
    best = min(_SUPPORTED_ASPECTS, key=lambda pair: abs(math.log(ratio / pair[1])))
    return best[0], (round(v_m * 2000.0, 1), round(u_m * 2000.0, 1))
