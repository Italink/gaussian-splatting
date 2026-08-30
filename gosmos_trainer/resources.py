from __future__ import annotations

import ctypes
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ResourceCollectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProcessMemorySnapshot:
    resident_bytes: int
    peak_resident_bytes: int


@dataclass(frozen=True)
class DeviceProcessMemorySnapshot:
    used_bytes: int | None
    source: str


def _windows_process_memory() -> ProcessMemorySnapshot:
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("page_fault_count", wintypes.DWORD),
            ("peak_working_set_size", ctypes.c_size_t),
            ("working_set_size", ctypes.c_size_t),
            ("quota_peak_paged_pool_usage", ctypes.c_size_t),
            ("quota_paged_pool_usage", ctypes.c_size_t),
            ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
            ("quota_non_paged_pool_usage", ctypes.c_size_t),
            ("pagefile_usage", ctypes.c_size_t),
            ("peak_pagefile_usage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    success = psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    )
    if not success:
        raise ResourceCollectionError("GetProcessMemoryInfo failed")
    return ProcessMemorySnapshot(
        resident_bytes=int(counters.working_set_size),
        peak_resident_bytes=int(counters.peak_working_set_size),
    )


def _posix_process_memory() -> ProcessMemorySnapshot:
    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != "darwin":
        peak *= 1024
    resident = peak
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            resident_pages = int(statm.read_text(encoding="ascii").split()[1])
            resident = resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, IndexError):
            resident = peak
    return ProcessMemorySnapshot(resident_bytes=resident, peak_resident_bytes=peak)


def process_memory_snapshot() -> ProcessMemorySnapshot:
    snapshot = _windows_process_memory() if os.name == "nt" else _posix_process_memory()
    if (
        snapshot.resident_bytes <= 0
        or snapshot.peak_resident_bytes <= 0
        or snapshot.peak_resident_bytes < snapshot.resident_bytes
    ):
        raise ResourceCollectionError("Process memory counters are invalid")
    return snapshot


def device_process_memory_snapshot() -> DeviceProcessMemorySnapshot:
    try:
        import pynvml
    except ImportError:
        return DeviceProcessMemorySnapshot(None, "unavailable:nvml_not_installed")

    try:
        pynvml.nvmlInit()
        process_id = os.getpid()
        used_bytes = 0
        matched = False
        for device_index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            processes = []
            for query in (
                pynvml.nvmlDeviceGetComputeRunningProcesses,
                pynvml.nvmlDeviceGetGraphicsRunningProcesses,
            ):
                try:
                    processes.extend(query(handle))
                except pynvml.NVMLError:
                    continue
            for process in processes:
                if process.pid != process_id:
                    continue
                value = getattr(process, "usedGpuMemory", None)
                unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
                if value is None or value == unavailable:
                    return DeviceProcessMemorySnapshot(
                        None, "unavailable:nvml_process_memory"
                    )
                used_bytes += int(value)
                matched = True
        if not matched:
            return DeviceProcessMemorySnapshot(None, "unavailable:nvml_process_absent")
        return DeviceProcessMemorySnapshot(used_bytes, "nvml_process")
    except (OSError, RuntimeError, ValueError, pynvml.NVMLError):
        return DeviceProcessMemorySnapshot(None, "unavailable:nvml_error")
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass


class TrainingResourceCollector:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        process_sampler: Callable[[], ProcessMemorySnapshot] = process_memory_snapshot,
        device_process_sampler: Callable[
            [], DeviceProcessMemorySnapshot
        ] = device_process_memory_snapshot,
    ):
        self._clock = clock
        self._process_sampler = process_sampler
        self._device_process_sampler = device_process_sampler
        self._started = clock()
        self._device_memory_baseline_bytes: int | None = None
        self._sampled_peak_device_memory_used_bytes: int | None = None
        self._peak_process_gpu_memory_used_bytes: int | None = None

    def initialize(self, torch: Any) -> None:
        try:
            free, total = torch.cuda.mem_get_info()
            used = int(total - free)
        except (OSError, RuntimeError, ValueError) as error:
            raise ResourceCollectionError(
                f"Unable to initialize resource collection: {error}"
            ) from error
        if used < 0:
            raise ResourceCollectionError("Device memory baseline is invalid")
        self._device_memory_baseline_bytes = used
        self._sampled_peak_device_memory_used_bytes = used

    def sample(self, torch: Any) -> dict[str, int | float | str | None]:
        if self._device_memory_baseline_bytes is None:
            self.initialize(torch)
        try:
            free, total = torch.cuda.mem_get_info()
            process = self._process_sampler()
            process_gpu = self._device_process_sampler()
            elapsed = self._clock() - self._started
            device_used = int(total - free)
            self._sampled_peak_device_memory_used_bytes = max(
                self._sampled_peak_device_memory_used_bytes or 0,
                device_used,
            )
            if process_gpu.used_bytes is not None:
                self._peak_process_gpu_memory_used_bytes = max(
                    self._peak_process_gpu_memory_used_bytes or 0,
                    process_gpu.used_bytes,
                )
            baseline = self._device_memory_baseline_bytes
            sampled_peak = self._sampled_peak_device_memory_used_bytes
            values: dict[str, int | float | str | None] = {
                "training_wall_seconds": float(elapsed),
                "gpu_memory_used_bytes": device_used,
                "gpu_memory_total_bytes": int(total),
                "gpu_memory_scope": "device_global_snapshot",
                "device_memory_baseline_bytes": baseline,
                "sampled_peak_device_memory_used_bytes": sampled_peak,
                "sampled_peak_device_memory_delta_bytes": max(
                    0, sampled_peak - baseline
                ),
                "process_gpu_memory_used_bytes": process_gpu.used_bytes,
                "peak_process_gpu_memory_used_bytes": (
                    self._peak_process_gpu_memory_used_bytes
                ),
                "process_gpu_memory_source": process_gpu.source,
                "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
                "peak_gpu_memory_allocated_bytes": int(
                    torch.cuda.max_memory_allocated()
                ),
                "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
                "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "pytorch_memory_scope": "process_allocator",
                "process_ram_bytes": process.resident_bytes,
                "peak_process_ram_bytes": process.peak_resident_bytes,
            }
        except (OSError, RuntimeError, ValueError) as error:
            raise ResourceCollectionError(f"Unable to collect resources: {error}") from error
        if values["training_wall_seconds"] < 0.0:
            raise ResourceCollectionError("Training wall time is invalid")
        return values
