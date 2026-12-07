"""Freeze the art studio's generated geometry and its recipe as acquired artwork."""
from tatbot_contracts.artwork import freeze_artwork
from tatbot_contracts.canonical import canonical_digest
from tatbot_contracts.paths import freeze_program


def _unsigned_zeros(value):
    """Copy the adapter's digest material, spelling floating zero canonically."""
    if isinstance(value, dict):
        return {k: _unsigned_zeros(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unsigned_zeros(v) for v in value]
    return 0.0 if isinstance(value, float) and value == 0.0 else value


def freeze_paths(geometry: dict, settings: dict, *, name: str, identifier: str, adapter: str,
                 source_sha256: str, tol_mm: float) -> dict:
    """Freeze locally generated paths and bind their adapter settings to the source image."""
    program, _ = freeze_program(_unsigned_zeros(geometry), source_sha256=source_sha256, name=name, adapter=adapter)
    recipe = canonical_digest({"adapter": adapter, "source_sha256": source_sha256, **_unsigned_zeros(settings)})
    source = {"kind": "imported", "identifier": identifier, "license": None, "attribution": None, "generation": None}
    # Unsimplified paths keep every point. Canvas coordinates are rounded to nanometres.
    conversion = {"adapter": adapter, "recipe_sha256": recipe, "chord_error_m": tol_mm / 1000.0 or 1e-9}
    return freeze_artwork(program, name=name, source=source, conversion=conversion)
