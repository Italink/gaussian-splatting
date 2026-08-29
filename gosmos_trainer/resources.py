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


class TrainingResourceCollector:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        process_sampler: Callable[[], ProcessMemorySnapshot] = process_memory_snapshot,
    ):
        self._clock = clock
        self._process_sampler = process_sampler
        self._started = clock()

    def sample(self, torch: Any) -> dict[str, int | float]:
        try:
            free, total = torch.cuda.mem_get_info()
            process = self._process_sampler()
            elapsed = self._clock() - self._started
            values: dict[str, int | float] = {
                "training_wall_seconds": float(elapsed),
                "gpu_memory_used_bytes": int(total - free),
                "gpu_memory_total_bytes": int(total),
                "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
                "peak_gpu_memory_allocated_bytes": int(
                    torch.cuda.max_memory_allocated()
                ),
                "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
                "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "process_ram_bytes": process.resident_bytes,
                "peak_process_ram_bytes": process.peak_resident_bytes,
            }
        except (OSError, RuntimeError, ValueError) as error:
            raise ResourceCollectionError(f"Unable to collect resources: {error}") from error
        if values["training_wall_seconds"] < 0.0:
            raise ResourceCollectionError("Training wall time is invalid")
        return values
