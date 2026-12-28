"""Replay SonoBench's recorded poses with captions from the MCP and executor journals."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tatbot_sim2.cinematic import export, finish, patient, run

FPS = 24


def _journal_cues(journal):
    cues = []
    for row in journal:
        op = row.get("op", "")
        if op == "f0001" and row.get("event") == "op_sent":
            cues.append((row["t_clock"], "SIM 2", "Probe sequence started"))
        if op == "f0001" and row.get("event") == "op_done" and not row.get("text"):
            cues.append((row["t_clock"], "SIM 2", "Probe sequence complete"))
        if row.get("event") == "decision" and row.get("text", "").startswith("lifted "):
            cues.append((row["t_clock"], "SIM 2", "Probe lifted. Returning to rest."))
        if row.get("event") == "op_sent" and op.startswith("s"):
            cues.append((row["t_clock"], "SIM 2", f"Sweep {int(op[1:])} begins"))
        if row.get("event") == "op_done" and op == "s0002":
            cues.append((row["t_clock"], "SIM 2", "Both sweeps finished. Returning to rest."))
    return cues


def captions(events, journal, site_id="forearm:right", decisions=()):
    """Return clock-ordered events. A status read and a missing ACK can share a tick."""
    site, side = site_id.split(":")
    cues = [(0, "MODEL", f"Start a scan of the {side} {site.replace('-', ' ')}")]
    cues.extend(_journal_cues(journal))
    for row in events:
        cmd, t = row["command"], row.get("t_s")
        if cmd == "lost_ack":
            cues.append((t, "FAULT", "The scan started, but the acknowledgement was lost."))
        if cmd == "status" and row["status"] == "running":
            cues.append((t, "MODEL", "Check scan status    /    Running"))
        if cmd == "request_stop":
            intercepted = any(d["actor"] == "kiosk" and any(e["type"] == "tool_start" for e in d["events"])
                              for d in decisions)
            cues.append((t, "KIOSK" if intercepted else "MODEL", "Stop the scan"))
    end = events[-1]
    label = {"stopped": "Scan interrupted", "completed": "Scan completed", "failed": "Scan failed"}[end["status"]]
    landing = "Arm landed." if end["landed"] else "Landing unconfirmed."
    cues.append((end["t_s"], "SIM 2", f"{label}. {landing}"))
    return sorted(cues, key=lambda cue: cue[0])


def paint(image, model, speed, t, fraction, cue):
    _, source, caption = cue
    frame = Image.new("RGB", (1280, 720), "#071c23")
    frame.paste(image, (0, 64))
    pen = ImageDraw.Draw(frame)
    mint = "#76edcb"
    pen.text((32, 30), "SonoBench", "#ffffff", font=finish._font(29, True), anchor="lm")
    pen.text((235, 32), model, mint, font=finish._font(24, True), anchor="lm")
    pen.text((1248, 32), f"Sim 2   /   Synthetic body     ·     {speed}× replay     ·     {t:05.2f} s",
             "#cee3e6", font=finish._font(21), anchor="rm")
    pen.rectangle((0, 634, 1280 * fraction, 637), fill=mint)
    pen.text((32, 677), source, "#ffb776" if source == "FAULT" else mint, font=finish._font(21, True), anchor="lm")
    pen.text((172, 676), caption, "#ffffff", font=finish._font(29, True), anchor="lm")
    return frame.tobytes()


def _inset(image, painter, i):
    """Blank while off skin. Never reuse a contact frame after the probe has lifted."""
    pen = ImageDraw.Draw(image)
    pen.rectangle((955, 240, 1231, 569), fill="#071c23")
    if painter.scan.on[i]:
        data = painter.picture(painter.lines(i))
        image.paste(Image.fromarray(data).resize((276, 276)), (952, 248))
    else:
        pen.text((1090, 382), "Off skin", "white", font=finish._font(19), anchor="mm")
    pen.text((1090, 545), "Synthetic B-mode  /  viewer only", "#76edcb", font=finish._font(15), anchor="mm")


def encode(work, model, speed, times, cues, painter=None):
    """Hold each control transition for reading. Never invent an intermediate arm pose."""
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(work / "scan.mp4")]
    index = -1
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i, t in enumerate(times):
            with Image.open(work / "frames" / f"{i+1:04}.png") as image:
                if painter is not None:
                    canvas = Image.new("RGB", (1280, 570), "#071c23")
                    canvas.paste(image, (0, 0))
                    with Image.open(work / "frames" / "contact" / f"{i+1:04}.png") as detail:
                        canvas.paste(detail, (918, 0))
                    image = canvas
                    _inset(image, painter, i)
                first = index + 1
                while index + 1 < len(cues) and cues[index + 1][0] <= t + 0.00001:
                    index += 1
                for j in range(min(index, first), index + 1):
                    frame = paint(image, model, speed, t, i / (len(times) - 1), cues[j])
                    hold = FPS * 2 if j == len(cues) - 1 else FPS if j >= first else 1
                    for _ in range(hold):
                        encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode scan replay")


# Azimuth, elevation, width and centre in world metres. Leave room for the landing arc.
VIEWS = {
    "forearm": (157, 24, 2.18, [-0.295, 0.14, 1.302], 4),
    "upper-arm": (107, 32, 2.40, [-0.13, 0.13, 1.18], 5),
    "calf": (112, 27, 2.52, [-0.077, 0.084, 1.16], 2),
    "knee": (226, 29, 2.46, [0.17, -0.20, 1.17], 6),
    "chest": (140, 28, 2.85, [0.22, 0.13, 1.03], 5),
    "costal-margin": (120, 27, 2.78, [-0.10, -0.10, 1.14], 3),
    "abdomen": (75, 34, 2.75, [-0.10, -0.10, 1.14], 2),
    "upper-abdomen": (247, 36, 2.95, [-0.10, -0.10, 1.14], 6),
    "neck": (105, 28, 2.55, [0.00, 0.435, 1.17], 4),
    "outer-chest": (320, 32, 2.85, [0.10, 0.16, 1.14], 2),
    "ribs": (140, 33, 2.85, [0.10, -0.20, 1.14], 5),
    "thigh": (136, 32, 2.80, [0.10, -0.14, 1.08], 5),
    "flank": (146, 30, 2.64, [0.08, -0.31, 1.17], 3),
}


def bundle(episode, work, times, site_id="forearm:right", *, plan=False):
    angle, elevation, width, centre, tone = VIEWS[site_id.split(":")[0]]
    if plan:
        around = patient.NECK if site_id.startswith("neck:") else patient.WHOLE
        view = patient.whole_view(episode, episode.poses_at(times), *around)
    else:
        target = np.array(centre)
        view = {"eye": (target + 4 * patient.axes(angle, elevation)[2]).tolist(), "target": target.tolist(),
                "width_m": width, "resolution": [1280, 570]}
    patient.bundle(episode, work, times, view, tone)


def render(trace):
    sim = trace["world_snapshot"]["sim2"]
    events = sim["events"]
    folder = Path(sim["directory"])
    record = folder / "artifacts/batch/episode.json"
    if hashlib.sha256(record.read_bytes()).hexdigest() != events[-1]["sha256"]:
        raise ValueError("scan record does not match the evaluation trace")
    episode = export.Episode.open(record)
    journal = (record.parent / "draw/run.jsonl").read_text().splitlines()
    site = sim.get("site_id", "forearm:right")
    cues = captions(events, [json.loads(row) for row in journal], site, trace.get("decisions", []))
    start, end = episode.times("bodies")[0], events[-1]["t_s"]
    speed = 3 if end < 50 else 5
    times = np.unique(np.r_[np.arange(start, end, speed / FPS), end,
                            [t for t, _, _ in cues if start < t < end]])
    plan = sim.get("scene", "").endswith("-plan")
    if plan:
        times = np.arange(start, end, speed / FPS)
        times = np.append(times, end)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        (work / "frames").mkdir()
        bundle(episode, work, times, site, plan=plan)
        binary = os.environ.get("TATBOT_BLENDER") or shutil.which("blender-usd") or str(run.blender())
        patient.blend(binary, work, run.ASSETS, folder / "render.log")
        region, side = site.split(":")
        label = f"{trace['model']}    /    {side.title()} {region.replace('-', ' ')}"
        painter = None
        if plan:
            if __package__:
                from . import scan_bmode
            else:
                import scan_bmode
            view = json.loads((work / "scene.json").read_text())["overview"]
            painter = scan_bmode.painter(episode, work, times, FPS / speed, view["eye"], view["target"])
        encode(work, label, speed, times, cues, painter)
        target = folder / "scan.mp4"
        (work / "scan.mp4").replace(target)
        return target


def main(summary):
    videos = []
    for arm in json.loads(summary.read_text())["arms"]:
        for item in arm["episodes"]:
            trace = item["trace"]
            events = trace["world_snapshot"].get("sim2", {}).get("events", [])
            if events and events[-1].get("sha256"):
                videos.append(str(render(trace)))
    if not videos:
        raise ValueError("no finalized Sim 2 scan in the supplied evaluation")
    print(json.dumps({"videos": videos}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
