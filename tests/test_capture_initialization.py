import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from gosmos_trainer.capture_initialization import initialize_capture
from gosmos_trainer.contract import SCENE_DATASET_SCHEMA
from gosmos_trainer.dataset import load_dataset
from gosmos_trainer.training import _TrainingTargetCache
from test_capture_camera_sampling import sampling_dataset


class CaptureInitializationTests(unittest.TestCase):
    def test_missing_depth_keeps_original_seed_without_inventing_dense_surface(self):
        self.assertTrue(torch.cuda.is_available(), 'CUDA is required')
        with tempfile.TemporaryDirectory() as temporary:
            dataset = load_dataset(sampling_dataset(Path(temporary)), expected_schema=SCENE_DATASET_SCHEMA)
            cache = _TrainingTargetCache(dataset, tuple(range(4)), torch, 'cuda')
            class MissingDepth:
                def get(self, index):
                    target = cache.get(index)
                    return replace(target, inverse_depth=torch.zeros_like(target.inverse_depth))
            pool, metadata = initialize_capture(dataset, MissingDepth(), 100, True, True)
            np.testing.assert_array_equal(pool.positions, dataset.candidates.positions.astype(np.float32))
            np.testing.assert_array_equal(pool.colors, dataset.candidates.colors.astype(np.float32))
            self.assertEqual(0, metadata['supported_candidates'])

    def test_same_pose_size_copies_do_not_claim_multiview_seed_support(self):
        self.assertTrue(torch.cuda.is_available(), 'CUDA is required')
        with tempfile.TemporaryDirectory() as temporary:
            dataset = load_dataset(sampling_dataset(Path(temporary)), expected_schema=SCENE_DATASET_SCHEMA)
            cache = _TrainingTargetCache(dataset, tuple(range(4)), torch, 'cuda')
            class SurfaceTargets:
                def get(self, index):
                    target = cache.get(index)
                    z = float(dataset.cameras[index].camera_point(dataset.candidates.positions[0])[2])
                    return replace(target, color=torch.full_like(target.color, .8), coverage=torch.ones_like(target.coverage),
                        inverse_depth=torch.full_like(target.inverse_depth, 1 / z))
            views = dataset.views_for_split('train')
            same_pose = SimpleNamespace(candidates=dataset.candidates, cameras=dataset.cameras,
                views_for_split=lambda _: tuple(view for view in views if view.camera_index != 2))
            original, metadata = initialize_capture(same_pose, SurfaceTargets(), 100, False, True)
            self.assertEqual(0, metadata['supported_candidates'])
            np.testing.assert_array_equal(original.colors, dataset.candidates.colors.astype(np.float32))
            supported, metadata = initialize_capture(dataset, SurfaceTargets(), 100, False, True)
            self.assertGreater(metadata['supported_candidates'], 0)
            np.testing.assert_allclose(supported.colors, .8, atol=1e-6)
            dense, metadata = initialize_capture(dataset, SurfaceTargets(), 5, True, True)
            self.assertGreater(len(dense.positions), len(dataset.candidates.positions))
            self.assertLessEqual(len(dense.positions), 5)
            self.assertTrue(np.isfinite(dense.positions).all() and np.isfinite(dense.normals).all())
            self.assertTrue(np.any(np.all(np.isclose(dense.positions, dataset.candidates.positions[0], atol=1e-6), axis=1)),
                'A denser initialization retains the original uncertainty seeds when the budget permits')
