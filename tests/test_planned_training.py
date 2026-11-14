import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gosmos_trainer.training import _TrainingTargetCache


class MixedDataset:
    def __init__(self):
        self.cameras = (SimpleNamespace(width=3, height=2), SimpleNamespace(width=7, height=5))

    def load_view(self, index):
        height, width = ((2, 3), (5, 7))[index]
        return SimpleNamespace(
            premultiplied_color=np.zeros((height, width, 3), np.float32),
            coverage=np.ones((height, width), np.float32),
            premultiplied_inverse_depth=np.ones((height, width), np.float32),
            premultiplied_normal=np.zeros((height, width, 3), np.float32),
        )


class MixedPackedDataset(MixedDataset):
    def load_packed_view(self, index):
        height, width = ((2, 3), (5, 7))[index]
        return SimpleNamespace(
            record=SimpleNamespace(inverse_depth_scale=1.0, color_decode_scale=1.0),
            camera=SimpleNamespace(index=index),
            color=np.zeros((height, width, 3), np.uint16),
            coverage=np.full((height, width), 65535, np.uint16),
            geometry=np.full((height, width, 4), 32768, np.uint16),
        )


class PlannedTrainingTests(unittest.TestCase):
    def test_cache_accounts_for_each_view_independently_of_first_view(self):
        for order in ((0, 1), (1, 0)):
            cache = _TrainingTargetCache(MixedDataset(), order, torch, "cpu")
            self.assertEqual(1312, cache.decoded_bytes)
            self.assertEqual(1312, cache.resident_bytes)

    def test_cuda_cache_admission_and_packed_bytes_use_each_shape(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA is required for PlannedTraining")
        for order in ((0, 1), (1, 0)):
            packed = _TrainingTargetCache(MixedPackedDataset(), order, torch, "cuda", gpu_budget_bytes=0)
            self.assertEqual("cpu_packed", packed.strategy)
            self.assertEqual(1312, packed.decoded_bytes)
            self.assertEqual(656, packed.resident_bytes)
            resident = _TrainingTargetCache(MixedPackedDataset(), order, torch, "cuda", gpu_budget_bytes=1312)
            self.assertEqual("gpu_resident", resident.strategy)
            self.assertEqual(1312, resident.resident_bytes)
            for index, shape in enumerate(((3, 2, 3), (3, 5, 7))):
                self.assertEqual(shape, tuple(packed.get(index).color.shape))
                self.assertEqual(shape, tuple(resident.get(index).color.shape))


if __name__ == "__main__":
    unittest.main()
