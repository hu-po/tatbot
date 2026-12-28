"""Typed, fail-closed loader for the shared fiducial inventory."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

REPO = Path(__file__).resolve().parents[3]
_stated_inventory = os.environ.get("TATBOT_FIDUCIAL_CONFIG")
_private_inventory = REPO / "config" / "fiducials.json"
DEFAULT_INVENTORY_PATH = (
    Path(_stated_inventory)
    if _stated_inventory
    else _private_inventory
    if _private_inventory.is_file()
    else REPO / "config" / "examples" / "fiducials.json"
)
FAMILY_CAPACITY = {"apriltag_16h5": 30, "apriltag_36h11": 587}
SUPPORTED_FAMILIES = frozenset(FAMILY_CAPACITY)
_DECIMAL_ID = re.compile(r"0|[1-9][0-9]*")   # a JSON key naming a tag id, as Rust's loader reads one


@dataclasses.dataclass(frozen=True)
class DetectorProfile:
    scale: float = 1.0
    adaptive_window_max: int = 45
    min_side_px: float = 12.0
    corner_refinement: bool = True


@dataclasses.dataclass(frozen=True)
class TargetSpec:
    name: str
    role: str
    ids: tuple[int, ...]
    edge_m: float
    family: str
    layout: str | None = None
    parent_frame: str | None = None
    minimum_acquisition_ids: int | None = None
    ambiguity_group: str | None = None
    minimum_calibration_observations: int | None = None
    minimum_calibration_poses_per_id: int | None = None
    max_calibration_corner_px: float | None = None
    max_calibration_residual_mm: float | None = None
    max_calibration_parent_distance_mm: float | None = None
    # The black edges of the ids whose edge differs from edge_m: one rigid target can carry tags of several sizes.
    edge_m_by_id: Mapping[int, float] = dataclasses.field(
        default_factory=lambda: MappingProxyType({}), hash=False)

    def edge_of(self, tag_id: int) -> float:
        """One tag's black edge: its own in edge_m_by_id, else the target's edge_m."""
        return self.edge_m_by_id.get(tag_id, self.edge_m)


@dataclasses.dataclass(frozen=True)
class FiducialInventory:
    schema_version: int
    family: str
    targets: dict[str, TargetSpec]
    detector_profiles: dict[str, DetectorProfile]
    spare_ids: tuple[int, ...]
    inventory_hash: str
    source: Path

    def target(self, name: str) -> TargetSpec:
        try:
            return self.targets[name]
        except KeyError as error:
            raise ValueError(f"{self.source}: no fiducial target named {name!r}") from error

    def ids_by_family(self, target_name: str | None = None, *, include_spares: bool = False) -> dict[str, frozenset[int]]:
        targets = [self.target(target_name)] if target_name else self.targets.values()
        result: dict[str, set[int]] = {}
        for target in targets:
            result.setdefault(target.family, set()).update(target.ids)
        if target_name is None and include_spares:
            result.setdefault(self.family, set()).update(self.spare_ids)
        return {family: frozenset(ids) for family, ids in result.items() if ids}

    def owners(self, tag_id: int, family: str | None = None) -> tuple[str, ...]:
        """Physical target instances that carry one decoded numeric id."""
        return tuple(name for name, target in self.targets.items()
                     if tag_id in target.ids and (family is None or target.family == family))


def viewer_asset_stem(family: str, tag_id: int, edge_m: float) -> str:
    """A tag's viewer asset name: family, id and black edge in whole or tenth millimetres (36h11_418_19.5mm)."""
    tenths = round(edge_m * 1e4)
    if tenths <= 0 or abs(edge_m * 1e4 - tenths) > 1e-6:
        raise ValueError(f"viewer assets need a black edge in tenths of a millimetre, got {edge_m * 1e3:g} mm")
    return f"{family.removeprefix('apriltag_')}_{tag_id:03d}_{tenths / 10:g}mm"


def _validate_owners(path, targets):
    owners: dict[int, list[TargetSpec]] = {}
    for target in targets.values():
        for tag_id in target.ids:
            owners.setdefault(tag_id, []).append(target)
    for tag_id, matching in owners.items():
        if len(matching) < 2:
            continue
        for family in {target.family for target in matching}:
            instances = [target for target in matching if target.family == family]
            groups = {target.ambiguity_group for target in instances}
            if len(instances) > 1 and (None in groups or len(groups) != 1):
                names = ", ".join(target.name for target in instances)
                raise ValueError(
                    f"{path}: id {tag_id} is shared by {names} without one explicit ambiguity_group"
                )
    return owners


def _profile(name: str, raw: dict) -> DetectorProfile:
    profile = DetectorProfile(
        scale=float(raw.get("scale", 1.0)),
        adaptive_window_max=int(raw.get("adaptive_window_max", 45)),
        min_side_px=float(raw.get("min_side_px", 12.0)),
        corner_refinement=bool(raw.get("corner_refinement", True)),
    )
    if not math.isfinite(profile.scale) or not 0 < profile.scale <= 1:
        raise ValueError(f"detector.{name}.scale must be in (0, 1]")
    if (
        profile.adaptive_window_max < 3
        or not math.isfinite(profile.min_side_px)
        or profile.min_side_px <= 0
    ):
        raise ValueError(f"detector.{name} window and minimum side must be positive")
    return profile


def _parse_positive_float(path: Path, name: str, entry: dict, field_name: str) -> float | None:
    value = entry.get(field_name)
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{path}: targets.{name}.{field_name} must be positive")
    return val


def _is_length(value) -> bool:
    """A JSON number that is a positive, finite length (true and false are not numbers here)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _parse_edges_by_id(path: Path, name: str, entry: dict, ids: tuple[int, ...]) -> Mapping[int, float]:
    """targets.<name>.edge_m_by_id: each key one of the target's ids in decimal, each value that tag's black edge."""
    raw = entry.get("edge_m_by_id", {})
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: targets.{name}.edge_m_by_id must map ids to edges")
    edges = {}
    for key, edge in raw.items():
        if not _DECIMAL_ID.fullmatch(key) or int(key) not in ids:
            raise ValueError(f"{path}: targets.{name}.edge_m_by_id names {key!r}, which is not one of its ids")
        if not _is_length(edge):
            raise ValueError(f"{path}: targets.{name}.edge_m_by_id[{key}] must be a positive length")
        edges[int(key)] = float(edge)
    return MappingProxyType(edges)


def _parse_target(path: Path, name: str, entry: dict, default_family: str | None) -> TargetSpec:
    target_family = entry.get("family", default_family)
    if target_family not in SUPPORTED_FAMILIES:
        raise ValueError(f"{path}: targets.{name}.family must explicitly name a supported family")
    ids = tuple(int(tag_id) for tag_id in entry.get("ids", ()))
    if not ids or len(set(ids)) != len(ids) or any(tag_id < 0 for tag_id in ids):
        raise ValueError(f"{path}: targets.{name}.ids must be unique non-negative ids")
    if any(tag_id >= FAMILY_CAPACITY[target_family] for tag_id in ids):
        raise ValueError(f"{path}: targets.{name}.ids exceed {target_family} capacity")
    edge_m = float(entry.get("edge_m", 0))
    if not math.isfinite(edge_m) or edge_m <= 0:
        raise ValueError(f"{path}: targets.{name}.edge_m must be positive")
    parent_frame = entry.get("parent_frame")
    if parent_frame is not None and (not isinstance(parent_frame, str) or not parent_frame.strip()):
        raise ValueError(f"{path}: targets.{name}.parent_frame must be a link name")
    return _build_target_spec(path, name, entry, target_family, ids, edge_m, parent_frame)


def _build_target_spec(path: Path, name: str, entry: dict, target_family: str, ids: tuple[int, ...],
                       edge_m: float, parent_frame: str | None) -> TargetSpec:
    minimum = entry.get("minimum_acquisition_ids")
    if minimum is not None and not 1 <= int(minimum) <= len(ids):
        raise ValueError(f"{path}: targets.{name}.minimum_acquisition_ids is invalid")
    minimum_observations = entry.get("minimum_calibration_observations")
    if minimum_observations is not None and int(minimum_observations) < 4:
        raise ValueError(f"{path}: targets.{name}.minimum_calibration_observations must be >=4")
    minimum_poses_per_id = entry.get("minimum_calibration_poses_per_id")
    if minimum_poses_per_id is not None and int(minimum_poses_per_id) < 2:
        raise ValueError(f"{path}: targets.{name}.minimum_calibration_poses_per_id must be >=2")
    spec = TargetSpec(
        name=name,
        role=str(entry.get("role", "")),
        ids=ids,
        edge_m=edge_m,
        family=target_family,
        layout=entry.get("layout"),
        parent_frame=parent_frame,
        minimum_acquisition_ids=int(minimum) if minimum is not None else None,
        ambiguity_group=entry.get("ambiguity_group"),
        minimum_calibration_observations=(
            int(minimum_observations) if minimum_observations is not None else None
        ),
        minimum_calibration_poses_per_id=(
            int(minimum_poses_per_id) if minimum_poses_per_id is not None else None
        ),
        max_calibration_corner_px=_parse_positive_float(path, name, entry, "max_calibration_corner_px"),
        max_calibration_residual_mm=_parse_positive_float(path, name, entry, "max_calibration_residual_mm"),
        max_calibration_parent_distance_mm=_parse_positive_float(
            path, name, entry, "max_calibration_parent_distance_mm"
        ),
        edge_m_by_id=_parse_edges_by_id(path, name, entry, ids),
    )
    if spec.role == "rigid_ee" and not spec.parent_frame:
        raise ValueError(f"{path}: targets.{name}.parent_frame is required for rigid_ee")
    return spec


def _parse_spare_ids(path: Path, family: str, data: dict, owners: dict) -> tuple[int, ...]:
    spare_ids = tuple(int(tag_id) for tag_id in data.get("printing", {}).get("spare_ids", ()))
    if (
        any(not 0 <= tag_id < FAMILY_CAPACITY[family] for tag_id in spare_ids)
        or len(set(spare_ids)) != len(spare_ids)
        or set(spare_ids) & set(owners)
    ):
        raise ValueError(
            f"{path}: spare ids must be non-negative, unique, and absent from mounted targets"
        )
    return spare_ids


def load_inventory(path: str | Path = DEFAULT_INVENTORY_PATH) -> FiducialInventory:
    path = Path(path).expanduser().resolve()
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes)
    if data.get("schema_version") not in (1, 2):
        raise ValueError(f"{path}: unsupported fiducial schema {data.get('schema_version')!r}")
    family = str(data.get("family", ""))
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"{path}: unsupported fiducial family {family!r}")

    default_family = family if data["schema_version"] == 1 else None
    targets = {
        name: _parse_target(path, name, entry, default_family)
        for name, entry in data.get("targets", {}).items()
    }
    if not targets:
        raise ValueError(f"{path}: at least one fiducial target is required")

    owners = _validate_owners(path, targets)
    detector_profiles = {
        name: _profile(name, entry) for name, entry in data.get("detector", {}).items()
    }
    missing_profiles = {"calibration", "live"} - detector_profiles.keys()
    if missing_profiles:
        raise ValueError(f"{path}: missing detector profiles {sorted(missing_profiles)}")
    spare_ids = _parse_spare_ids(path, family, data, owners)
    return FiducialInventory(
        schema_version=data["schema_version"],
        family=family,
        targets=targets,
        detector_profiles=detector_profiles,
        spare_ids=spare_ids,
        inventory_hash=hashlib.sha256(raw_bytes).hexdigest(),
        source=path,
    )
