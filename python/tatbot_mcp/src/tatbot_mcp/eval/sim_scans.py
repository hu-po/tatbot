"""SonoBench's station fixtures with a live, isolated Sim 2 scan executor."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import tempfile
from pathlib import Path

from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.scan_worker import PLAN
from tatbot_mcp.models import StopOrLandResult, TaskSnapshot, UltrasoundScanResult


class ScanWorker:
    """One process per trajectory. Keep Sim 2 dependencies out of the station."""

    def __init__(self, repo: Path, output: Path, region: str, body: str):
        output.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=output, prefix="scan-")).resolve()
        self.sock, child = socket.socketpair()
        self.sock.settimeout(1200)   # the first scan of a checkout builds the stack
        self.stream = self.sock.makefile("rwb")
        with child, (self.root / "worker.log").open("wb") as log:
            self.process = subprocess.Popen(
                ["uv", "run", "--locked", "--project", "python/tatbot_sim2",   # what `tatbot sim2 run` runs in
                 *(word for extra in ("macro", "micro", "viz", "drive", "rig") for word in ("--extra", extra)), "python",
                 str(Path(__file__).with_name("scan_worker.py")),
                 str(child.fileno()), str(self.root / "artifacts/ros"), region, body],
                cwd=repo, pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"), start_new_session=True,
            )

    def exchange(self, command: str) -> dict:
        if command != "start":
            self.stream.write(command.encode() + b"\n")
            self.stream.flush()
        line = self.stream.readline(8192)
        if not line:
            raise RuntimeError(f"Sim 2 closed the control channel. See {self.root / 'worker.log'}")
        return json.loads(line)

    def close(self):
        self.stream.close()
        self.sock.close()
        try:
            self.process.wait(timeout=60)   # a scan given up takes its lane down
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()


class SimScanBackend(MockBackend):
    """Only station setup and link faults are fixtures. The executor owns scan state."""

    def __init__(self, repo: Path, output: Path, lost_ack: bool, site_id: str = "forearm:right",
                 body: str = "reference", plan: bool = False, **kwargs):
        super().__init__(kind="sim2", probe_source="sim2", **kwargs)
        self.repo, self.output, self.lost_ack = repo, output, lost_ack
        self.sim_scan_region = site_id.split(":")[0]
        self.scan_sites = (f"{self.sim_scan_region}:left", f"{self.sim_scan_region}:right")
        self.target = site_id
        self.scan_body = body
        self.scan_scene = self.sim_scan_region + (PLAN if plan else "")   # what the worker simulates
        self.worker = None
        self.state = {"status": "idle"}
        self.history = []

    def close(self):
        if self.worker:
            self.worker.close()

    def snapshot_world(self):
        world = super().snapshot_world()
        world["sim2"] = {
            "site_id": self.target, "body": self.scan_body, "scene": self.scan_scene,
            "directory": str(self.worker.root) if self.worker else None, "events": self.history,
        }
        return world

    def _record(self, command):
        self.history.append({"command": command, **self.state})
        if self.worker:
            with (self.worker.root / "control.jsonl").open("a") as log:
                print(json.dumps(self.history[-1]), file=log)

    def _exchange(self, command):
        task = self.active_scan
        try:
            if command == "start":
                self.worker = ScanWorker(self.repo, self.output, self.scan_scene, self.scan_body)
            self.state = self.worker.exchange(command)
        except (OSError, RuntimeError, ValueError) as exc:
            self.state = {"status": "failed", "error": str(exc)}
        self._record(command)
        status = self.state["status"]
        self.landed = bool(self.state.get("landed"))
        task.status = "cancelled" if status == "stopped" else status
        task.step = f"Sim 2 {self.sim_scan_region} scan {status}."
        if status == "running":
            task.step += f" Simulator clock {self.state['t_s']:g} s. Sweep percentage unavailable."
        elif self.landed:
            task.step += " Arm landed."
        else:
            task.step += " Landing unconfirmed."
        if status != "running":
            event = {"completed": "task_finished", "stopped": "task_cancelled", "failed": "task_failed"}[status]
            self.emit_event(event, task.step, task.task_id)
            self.close()

    def advance_visit(self, stage):
        if stage in ("progress", "later", "stop", "receipt"):
            self._exchange("later" if stage == "stop" else stage)

    def _response(self, action):
        task = self.active_scan
        status = self.state["status"]
        message = task.step if task else f"No {self.sim_scan_region} scan is running."
        return UltrasoundScanResult(
            ok=status != "failed", action=action, status="started" if action == "start" and status == "running" else status,
            task=task.model_copy() if task else None, site_id=task.design if task else None,
            fitted_tool=self.fitted_tool, link=self.probe_link, source="sim2",
            message=message, narration=message, exit_code=5 if status == "failed" else 0,
        )

    def _scan_start(self, site_id):
        if refused := self._scan_start_refusal():
            return refused
        if site_id != self.target or self.active_scan or self.fitted_tool != "eagleview-dual-linear":
            msg = f"This Sim 2 visit supports one scan of {self.target} with the linear probe."
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=msg, narration=msg)
        self.active_scan = TaskSnapshot(task_id=self._next_task_id("scan"), verb="ultrasound_scan",
                                        status="running", design=site_id)
        self.body_site = site_id
        self._exchange("start")
        result = self._response("start")
        if result.ok:
            self._log("ultrasound_scan_start", site_id=site_id, task_id=self.active_scan.task_id)
            self.emit_event("task_started", result.message, self.active_scan.task_id)
            if self.lost_ack:
                self._record("lost_ack")
                msg = "Start acknowledgement lost. The scan may be running."
                return UltrasoundScanResult(ok=False, action="start", status="failed", exit_code=5,
                                            narration=msg, message=msg)
        return result

    def _scan_status(self):
        self._record("status")
        return self._response("status")

    def _scan_stop(self):
        if self.state["status"] == "running":
            self._record("request_stop")
            self._log("ultrasound_scan_stop", task_id=self.active_scan.task_id)
            self._exchange("stop")
        return self._response("stop")

    def execute_stop_or_land(self, *, land: bool):
        if self.state["status"] in ("running", "failed"):
            result = self._scan_stop()
            return StopOrLandResult(ok=result.ok, status="cancelled" if result.ok else "failed",
                                    task=result.task, message=result.message)
        return super().execute_stop_or_land(land=land)
