"""Head-referenced `SurfaceSource` backed by `headd` (`/tatbot/head`) + `DomePrior`.

Implements `tatbot_session.ports.SurfaceSource` so `ArmExecutor` can rehearse or
execute regional scalp patches without fiducial stencil markers while keeping
`collision.Guard` updated with the live head dome obstacle.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from tatbot_motion import collision, dome, surface


class HeadDomeSurfaceSource:
    """Provides a `PageSurface` for the active scalp patch anchored to live head pose."""

    def __init__(
        self,
        pose_provider: Callable[[], np.ndarray | None],
        prior: dome.DomePrior | None = None,
        patch: dome.DomePatch | None = None,
        guard: collision.Guard | None = None,
    ):
        self._pose_provider = pose_provider
        self.prior = prior or dome.DomePrior()
        self._patch = patch or dome.DomePatch("crown", 0.0, 0.0, 0.040)
        self._guard = guard
        self._frozen: surface.PageSurface | None = None

    @property
    def patch(self) -> dome.DomePatch:
        return self._patch

    def set_patch(self, patch: dome.DomePatch) -> None:
        """Select a new regional dome patch and clear any frozen continuation surface."""
        self._patch = patch
        self._frozen = None

    def snapshot(self, op=None) -> surface.PageSurface:
        """Return an immutable `PageSurface` for `op`, freezing continuation chains."""
        if op is not None and op.get("continues") and self._frozen is not None:
            return self._frozen
        base_from_head = self._pose_provider()
        if base_from_head is None:
            raise RuntimeError("head pose unavailable from headd (/tatbot/head)")
        base_from_head = np.asarray(base_from_head, dtype=float)
        if self._guard is not None:
            self._guard.set_obstacles(self.prior.obstacles(base_from_head))
        surf = self.prior.patch_surface(base_from_head, self._patch)
        if op is not None:
            self._frozen = surf
        return surf
