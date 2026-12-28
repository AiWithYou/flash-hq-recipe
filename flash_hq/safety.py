# SPDX-License-Identifier: Apache-2.0
"""Read-only GPU telemetry. Invalid or missing PDH counters are never treated as idle."""
from __future__ import annotations

import atexit
from contextlib import suppress
import ctypes as c
from ctypes import wintypes as w
from dataclasses import asdict, dataclass
import math
import os
import re
import subprocess
import sys
import threading
import time


class TelemetryError(RuntimeError):
    pass


class _Memory(c.Structure):
    _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]


class _Utilization(c.Structure):
    _fields_ = [("gpu", c.c_uint), ("memory", c.c_uint)]


class _Nvml:
    """One NVML initialization per process, with a handle per physical GPU."""
    def __init__(self):
        # LOAD_LIBRARY_SEARCH_SYSTEM32 keeps the Windows DLL lookup out of the working directory.
        api = c.CDLL("nvml.dll", winmode=0x800) if sys.platform == "win32" else c.CDLL("libnvidia-ml.so.1")
        api.nvmlInit_v2.argtypes = ()
        api.nvmlShutdown.argtypes = ()
        api.nvmlDeviceGetHandleByIndex_v2.argtypes = (c.c_uint, c.POINTER(c.c_void_p))
        api.nvmlDeviceGetMemoryInfo.argtypes = (c.c_void_p, c.POINTER(_Memory))
        api.nvmlDeviceGetUtilizationRates.argtypes = (c.c_void_p, c.POINTER(_Utilization))
        self.api = api
        self.handles = {}
        self._check(api.nvmlInit_v2())

    @staticmethod
    def _check(status):
        if status:
            raise TelemetryError(f"NVML returned {status}")

    def read(self, index):
        if index not in self.handles:
            handle = c.c_void_p()
            self._check(self.api.nvmlDeviceGetHandleByIndex_v2(index, c.byref(handle)))
            if not handle:
                raise TelemetryError("Invalid NVML handle")
            self.handles[index] = handle
        handle = self.handles[index]
        memory, utilization = _Memory(), _Utilization()
        self._check(self.api.nvmlDeviceGetMemoryInfo(handle, c.byref(memory)))
        self._check(self.api.nvmlDeviceGetUtilizationRates(handle, c.byref(utilization)))
        if not memory.total or memory.free > memory.total or utilization.gpu > 100:
            raise TelemetryError("Invalid NVML readings")
        return memory.free // 2**20, utilization.gpu


_nvml = None
_nvml_lock = threading.RLock()


@atexit.register
def _shutdown_nvml():
    global _nvml
    with _nvml_lock:
        if _nvml is not None:
            api, _nvml = _nvml.api, None
            with suppress(OSError, c.ArgumentError):
                api.nvmlShutdown()


def _physical(index):
    global _nvml
    with _nvml_lock:
        try:
            if _nvml is None:
                _nvml = _Nvml()
            return (*_nvml.read(index), "nvml")
        except (OSError, AttributeError, c.ArgumentError, TelemetryError):
            # Drop stale handles after a driver reset. Retry NVML on the next sample.
            _shutdown_nvml()
    raw = subprocess.check_output(["nvidia-smi", f"--id={index}", "--query-gpu=memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=8,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    free, utilization = (int(n.strip()) for n in raw.strip().split(","))
    if free < 0 or not 0 <= utilization <= 100:
        raise TelemetryError("Invalid physical GPU readings")
    return free, utilization, "nvidia-smi"


def physical(index=0):
    """Return free physical MiB and aggregate GPU utilization in percent."""
    return _physical(index)[:2]


class _Value(c.Structure):
    _fields_ = [("status", w.DWORD), ("value", c.c_double)]


class _Item(c.Structure):
    _fields_ = [("name", w.LPWSTR), ("counter", _Value)]


class _Counter:
    def __init__(self, pattern):
        if sys.platform != "win32":
            raise TelemetryError("PDH requires Windows")
        self.api = c.WinDLL("pdh")
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        try:
            self._ok(self.api.PdhOpenQueryW(None, 0, c.byref(self.query)), "open")
            self._ok(self.api.PdhAddEnglishCounterW(self.query, pattern, 0, c.byref(self.counter)), "add")
            self._ok(self.api.PdhCollectQueryData(self.query), "prime")
        except Exception:
            self.close()
            raise

    @staticmethod
    def _ok(code, op):
        if code:
            raise TelemetryError(f"PDH {op} returned 0x{code & 0xffffffff:08x}")

    def read(self):
        self._ok(self.api.PdhCollectQueryData(self.query), "collect")
        size, count = w.DWORD(), w.DWORD()
        status = self.api.PdhGetFormattedCounterArrayW(self.counter, 0x200, c.byref(size), c.byref(count), None)
        if (status & 0xffffffff) not in (0, 0x800007D2) or not 0 < size.value <= 32 * 1024 * 1024:
            raise TelemetryError("Invalid PDH size/status")
        buf = c.create_string_buffer(size.value)
        self._ok(self.api.PdhGetFormattedCounterArrayW(self.counter, 0x200, c.byref(size), c.byref(count), buf),
                 "read")
        if not 0 < count.value <= len(buf) // c.sizeof(_Item):
            raise TelemetryError("Empty or invalid PDH sample")
        values = [(x.name or "", x.counter.value) for x in (_Item * count.value).from_buffer(buf)
                  if x.counter.status in (0, 1) and math.isfinite(x.counter.value) and x.counter.value >= 0]
        if not values:
            raise TelemetryError("No valid PDH values")
        return values

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = None


_RECOVERABLE = (OSError, TelemetryError, subprocess.SubprocessError, ValueError, AttributeError)


class Activity:
    """Use process-aware PDH when available, aggregate GPU utilization otherwise."""
    def __init__(self, index=0, *, counter=_Counter, wait=time.sleep):
        self.index = index
        self.prefix = f"pid_{os.getpid()}_"
        self.recognized = re.compile(rf"_phys_{index}_.*_engtype_(?:3D|Compute|CUDA)", re.I)
        self.factory, self.wait = counter, wait
        self.engines = self.memory = None
        self.retries = self.fallbacks = 0
        self.reason = ""
        self._create()

    def _create(self):
        try:
            if self.engines is None:
                self.engines = self.factory(r"\GPU Engine(*)\Utilization Percentage")
            if self.memory is None:
                self.memory = self.factory(r"\GPU Process Memory(*)\Dedicated Usage")
        except _RECOVERABLE as err:
            self.reason = str(err)

    def external(self):
        for attempt in range(3):
            try:
                if self.engines is None:
                    self._create()
                if self.engines is None:
                    raise TelemetryError(self.reason or "PDH unavailable")
                data = [(key, value) for key, value in self.engines.read() if self.recognized.search(key)]
                if not data:
                    raise TelemetryError("No valid engine counters")
                return max((value for key, value in data if not key.startswith(self.prefix)), default=0.)
            except _RECOVERABLE as err:
                self.reason = str(err)
                if attempt < 2:
                    self.retries += 1
                    self.wait(.04 * (attempt + 1))
        self.fallbacks += 1
        return None

    def memory_mib(self):
        if self.memory is not None:
            try:
                vals = [v for k, v in self.memory.read()
                        if k.startswith(self.prefix) and f"_phys_{self.index}" in k]
                return sum(vals) / 2**20 if vals else None
            except _RECOVERABLE:
                return None
        return None

    def close(self):
        for counter in (self.engines, self.memory):
            if counter is not None:
                counter.close()
        self.engines = self.memory = None


@dataclass
class Sample:
    time_ns: int
    free_mib: int | None
    utilization: int | None
    external: float | None
    dedicated_mib: float | None
    source: str
    reason: str = ""


def sample(activity, reader=None):
    try:
        if reader is None:
            free, busy, source = _physical(activity.index)
        else:
            free, busy = reader(activity.index)
            source = "nvidia-smi"
    except _RECOVERABLE as exc:
        return Sample(time.time_ns(), None, None, None, None, "unavailable", str(exc))
    ext = activity.external()
    return Sample(time.time_ns(), free, busy, ext, activity.memory_mib(),
                  "pdh" if ext is not None else source, "" if ext is not None else activity.reason)


def pause_reason(row, *, minimum=9216, threshold=30.):
    if row.free_mib is None or row.utilization is None:
        return "missing physical sample"
    if row.free_mib < minimum:
        return "physical headroom"
    if (row.external if row.external is not None else row.utilization) >= threshold:
        return "competing activity" if row.external is not None else "aggregate utilization (PDH unavailable)"
    return ""


class Monitor:
    """Poll in the background and wait at safe stage, diffusion or token boundaries."""
    def __init__(self, index=0, *, interval=1., on_sample=None, on_pause=None):
        self.activity = Activity(index)
        self.interval = interval
        self.on_sample = on_sample
        self.on_pause = on_pause
        self.latest = None
        self.min_free = None
        self.max_dedicated = 0.
        self.peak_external = 0.
        self.samples = self.pauses = 0
        self.paused_seconds = 0.
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _poll(self):
        row = sample(self.activity)
        self.samples += 1
        if row.free_mib is not None:
            self.min_free = row.free_mib if self.min_free is None else min(self.min_free, row.free_mib)
        self.max_dedicated = max(self.max_dedicated, row.dedicated_mib or 0.)
        self.peak_external = max(self.peak_external, row.external or 0.)
        self.latest = row
        if self.on_sample:
            self.on_sample(asdict(row))

    def _loop(self):
        while not self.done.wait(self.interval):
            self._poll()

    def __enter__(self):
        self._poll()
        self.thread.start()
        return self

    def wait_ready(self, *, minimum=9216, deadline=None):
        reason = pause_reason(self.latest, minimum=minimum)
        if not reason:
            return
        self.pauses += 1
        start = time.monotonic()
        if self.on_pause:
            self.on_pause(reason, asdict(self.latest))
        try:
            while pause_reason(self.latest, minimum=minimum):
                if not self.thread.is_alive():
                    raise TelemetryError("Physical GPU sampler stopped")
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("GPU time limit reached while paused")
                time.sleep(.25)
        finally:
            self.paused_seconds += time.monotonic() - start

    def report(self):
        return dict(samples=self.samples, min_free_mib=self.min_free, peak_wddm_mib=self.max_dedicated,
                    peak_external=self.peak_external, pdh_retries=self.activity.retries,
                    pdh_fallbacks=self.activity.fallbacks, pauses=self.pauses, paused_seconds=self.paused_seconds)

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        try:
            self._poll()
        finally:
            self.activity.close()
