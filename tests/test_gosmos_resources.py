from __future__ import annotations

import unittest

from gosmos_trainer.resources import (
    DeviceProcessMemorySnapshot,
    ProcessMemorySnapshot,
    TrainingResourceCollector,
    process_memory_snapshot,
)


class FakeCuda:
    @staticmethod
    def mem_get_info() -> tuple[int, int]:
        return 700, 1000

    @staticmethod
    def memory_allocated() -> int:
        return 100

    @staticmethod
    def max_memory_allocated() -> int:
        return 200

    @staticmethod
    def memory_reserved() -> int:
        return 300

    @staticmethod
    def max_memory_reserved() -> int:
        return 400


class FakeTorch:
    cuda = FakeCuda()


class ResourceCollectorTests(unittest.TestCase):
    def test_process_memory_snapshot_is_positive_and_ordered(self):
        snapshot = process_memory_snapshot()
        self.assertGreater(snapshot.resident_bytes, 0)
        self.assertGreaterEqual(snapshot.peak_resident_bytes, snapshot.resident_bytes)

    def test_collector_reports_process_scoped_and_device_counters(self):
        ticks = iter((10.0, 12.5))
        collector = TrainingResourceCollector(
            clock=lambda: next(ticks),
            process_sampler=lambda: ProcessMemorySnapshot(500, 600),
            device_process_sampler=lambda: DeviceProcessMemorySnapshot(
                used_bytes=250, source="test"
            ),
        )
        collector.initialize(FakeTorch())
        result = collector.sample(FakeTorch())
        self.assertEqual(2.5, result["training_wall_seconds"])
        self.assertEqual(300, result["gpu_memory_used_bytes"])
        self.assertEqual(300, result["device_memory_baseline_bytes"])
        self.assertEqual(300, result["sampled_peak_device_memory_used_bytes"])
        self.assertEqual(0, result["sampled_peak_device_memory_delta_bytes"])
        self.assertEqual(250, result["process_gpu_memory_used_bytes"])
        self.assertEqual(250, result["peak_process_gpu_memory_used_bytes"])
        self.assertEqual("test", result["process_gpu_memory_source"])
        self.assertEqual(200, result["peak_gpu_memory_allocated_bytes"])
        self.assertEqual(400, result["peak_gpu_memory_reserved_bytes"])
        self.assertEqual(500, result["process_ram_bytes"])
        self.assertEqual(600, result["peak_process_ram_bytes"])


if __name__ == "__main__":
    unittest.main()
