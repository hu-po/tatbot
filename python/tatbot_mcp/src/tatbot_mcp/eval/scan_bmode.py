"""Viewer-only B-mode frames on the recorded Sim 2 clock for SonoBench linear scans."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def painter(episode, folder, times, fps, eye, target):
    """Use the same posed anatomy, beam and lens contact rule as Sim 2 under-skin clips."""
    import numpy as np
    from tatbot_sim2 import resolve
    from tatbot_sim2.cinematic import export

    resolve.probe_python(Path.cwd())
    from tatbot_ultrasound.clip import Painter, Scan

    repo = Path.cwd()
    library = str(repo / "scripts/lib")
    if library not in sys.path:
        sys.path.insert(0, library)
    if not (folder / "frames.npz").exists():
        export.bench_bundle(episode, folder, times)
    scene = folder / "scene.json"
    doc = json.loads(scene.read_text())
    anatomy = export.export_anatomy(episode, folder, repo)
    anatomy.update(beam=export.export_beam(episode, folder, times), keys={"wash": [[0, 1], [0, 1]]})
    # Height is relative to a tangent plane. Even the parked wrist can cross
    # its extension far away from the subject. Only image the selected site.
    with np.load(folder / "beam.npz") as beam:
        poses, on = beam["poses"], beam["on"]
    anchor = np.asarray(episode.header["world_from_site"])[:3, 3]
    radius = episode.header["handpiece"]["face_diameter_m"] / 2
    on &= np.linalg.norm(poses[:, :3, 3] - anchor, axis=1) <= radius
    if not on.any():
        raise ValueError("no contact frames at the scan site")
    np.savez(folder / "beam.npz", poses=poses, on=on)
    doc.update(anatomy=anatomy, fps=fps)
    scene.write_text(json.dumps(doc))
    np.savez(folder / "cameras.npz", **{
        f"vertical/{key}": np.broadcast_to(point, (len(times), 3))
        for key, point in (("eye", eye), ("target", target))
    })
    return Painter(Scan.open(folder))
