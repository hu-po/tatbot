"""A spawned read pool's frames through shared memory, not the job's pickle (ros/README.md, the wrist read).

A wrist read's job carries a 1280x720 colour frame and its depth, ~4.8 MB, and pickling them through the pool's
pipe cost 13-17 ms of a read's ~80 ms on the Jetson (2026-12-09). `FramePool` wraps the executor: each frame is
copied into one of a few fixed shared-memory slots, the job crosses without it, and the worker copies the arrays back
out of the slot before the read starts, so the read sees the same arrays as before, private to it.

A slot is the job's from its submission until its future is done (finished, raised, cancelled, or failed with the
pool broken): nothing writes into it while a worker may still read it. A frame larger than a free slot replaces it;
with every slot taken, the job goes pickled as before. `shutdown` waits for any copy into a slot to finish and unlinks
every slot; a parent that dies unclean leaves them to multiprocessing's resource tracker, which the spawned workers
share and which unlinks what is left.
"""
from __future__ import annotations

import contextlib
import os
import secrets
import threading
from multiprocessing import shared_memory
from typing import NamedTuple

import numpy as np

FRAME_KEYS = ("bgr", "depth")   # a job's frames: the colour image and its depth
SLOTS = 6                       # three workers' running jobs and the executor's queued ones; ~28 MB of /dev/shm
ALIGN = 64


class Packed(NamedTuple):
    """Where a job's frames lie: the slot's name and, per frame, (key, byte offset, shape, dtype)."""
    name: str
    arrays: tuple


def _attach(name: str) -> shared_memory.SharedMemory:
    """Open a slot another process made, without registering it with the resource tracker where Python can say so
    (3.13+): the creator owns its unlinking. Before 3.13 the registration goes to the parent's tracker, which a spawned
    worker shares, and the parent's unlink unregisters it."""
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        return shared_memory.SharedMemory(name=name)


_OPEN: dict[str, shared_memory.SharedMemory] = {}   # in a worker: the slots it has read, kept mapped


def _slot(name: str) -> shared_memory.SharedMemory:
    if name not in _OPEN:
        while len(_OPEN) >= 2 * SLOTS:   # a slot the parent replaced by a larger one is not read again
            _OPEN.pop(next(iter(_OPEN))).close()
        _OPEN[name] = _attach(name)
    return _OPEN[name]


def unpack(packed: Packed, job: dict) -> dict:
    """The job with its frames copied back out of their slot, at their own keys."""
    buf = _slot(packed.name).buf
    out = dict(job)
    for key, offset, shape, dtype in packed.arrays:
        dtype = np.dtype(dtype)
        out[key] = np.frombuffer(buf, dtype, count=int(np.prod(shape)), offset=offset).reshape(shape).copy()
    return out


def run(fn, packed: Packed, job: dict):
    """In the worker: `fn` on the job as it was submitted."""
    return fn(unpack(packed, job))


def _layout(job: dict) -> tuple[list, int]:
    """The job's frames to carry, each (key, offset, array), and the bytes they need."""
    placed, end = [], 0
    for key in FRAME_KEYS:
        arr = job.get(key)
        if isinstance(arr, np.ndarray) and not arr.dtype.hasobject and arr.dtype.fields is None and arr.size:
            placed.append((key, end, arr))
            end += -(-arr.nbytes // ALIGN) * ALIGN
    return placed, end


class FramePool:
    """An executor's `submit` and `shutdown`, its jobs' frames carried in shared memory (module docstring)."""

    def __init__(self, pool, slots: int = SLOTS, prefix: str = "tatbot-read"):
        self.pool, self.slots = pool, slots
        self.prefix = f"{prefix}-{os.getpid()}-{secrets.token_hex(3)}"
        self.made: list[shared_memory.SharedMemory] = []   # every slot, free or taken
        self.free: list[shared_memory.SharedMemory] = []
        self.pickled = 0   # jobs that went pickled because no slot was free
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._closed, self._count, self._writing = False, 0, 0

    def submit(self, fn, job):
        placed, size = _layout(job) if isinstance(job, dict) else ([], 0)
        shm = self._take(size) if placed else None
        if shm is None:
            return self.pool.submit(fn, job)
        try:
            try:
                packed, carried = _pack_slot(shm, placed, job)
            finally:
                with self._cv:
                    self._writing -= 1
                    if not self._writing:
                        self._cv.notify_all()
            future = self.pool.submit(run, fn, packed, carried)
        except BaseException:
            self._release(shm)
            raise
        future.add_done_callback(lambda _done: self._release(shm))
        return future

    def _take(self, size: int) -> shared_memory.SharedMemory | None:
        with self._cv:
            if self._closed:
                return None
            fits = [s for s in self.free if s.size >= size]
            if fits:
                shm = min(fits, key=lambda s: s.size)
                self.free.remove(shm)
                self._writing += 1
                return shm
            if len(self.made) >= self.slots:
                if not self.free:
                    self.pickled += 1
                    return None
                small = self.free.pop()   # free and too small for this frame: replaced by one that fits
                self.made.remove(small)
                _drop(small)
            self._count += 1
            try:
                shm = shared_memory.SharedMemory(name=f"{self.prefix}-{self._count}", create=True, size=size)
            except OSError:
                self.pickled += 1
                return None
            self.made.append(shm)
            self._writing += 1
            return shm

    def _release(self, shm: shared_memory.SharedMemory) -> None:
        with self._cv:
            if not self._closed and shm in self.made and shm not in self.free:
                self.free.append(shm)

    def shutdown(self, *args, **kwargs) -> None:
        """The executor's shutdown, as called, then every slot unlinked once any in-flight copy finishes. Without
        `wait`, a worker still reading keeps its mapping until it ends; one yet to open its slot fails, its result no
        longer read."""
        try:
            self.pool.shutdown(*args, **kwargs)
        finally:
            with self._cv:
                self._closed = True
                while self._writing:
                    self._cv.wait()
                made, self.made, self.free = self.made, [], []
            for shm in made:
                _drop(shm)


def _pack_slot(shm: shared_memory.SharedMemory, placed: list, job: dict) -> tuple[Packed, dict]:
    """Copy a job's frames into `shm` and return the lightweight descriptor + stripped job dict."""
    for _key, offset, arr in placed:
        np.ndarray(arr.shape, arr.dtype, buffer=shm.buf, offset=offset)[...] = arr
    arrays = tuple((key, offset, arr.shape, arr.dtype.str) for key, offset, arr in placed)
    keys = {key for key, *_ in placed}
    carried = {k: None if k in keys else v for k, v in job.items()}
    return Packed(shm.name, arrays), carried


def _drop(shm: shared_memory.SharedMemory) -> None:
    with contextlib.suppress(BufferError):   # a view still open in this process: unlinked all the same
        shm.close()
    with contextlib.suppress(FileNotFoundError):
        shm.unlink()
