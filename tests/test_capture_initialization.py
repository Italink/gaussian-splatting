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

    def test_rotating_at_one_optical_center_does_not_corroborate_a_seed(self):
        self.assertTrue(torch.cuda.is_available(), 'CUDA is required')
        source = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
        pool = SimpleNamespace(positions=source, colors=np.full_like(source, .35),
            normals=np.array([[0.0, 0.0, -1.0]], dtype=np.float32))
        cameras, targets = [], []
        for center_x, yaw in ((0.0, 0.0), (0.0, .10), (0.0, -.06), (.30, 0.0)):
            center = np.array([center_x, 0.0, 0.0])
            co, si = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[co, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, co]])
            camera = SimpleNamespace(center_training_meters=center, rotation_rows=rotation,
                translation=-rotation @ center, width=9, height=9, fx=9., fy=9., cx=4.5, cy=4.5)
            z = (rotation @ (source[0] - center))[2]
            mask = torch.ones((1, 9, 9), device='cuda')
            cameras.append(camera)
            targets.append(SimpleNamespace(coverage=mask, inverse_depth=mask / z,
                color=(.8 * mask).expand(3, -1, -1)))
        for indices, expected in (((0, 1, 2, 1), 0), ((1, 3, 0), 1)):
            dataset = SimpleNamespace(candidates=pool, cameras=cameras,
                views_for_split=lambda _: tuple(SimpleNamespace(camera_index=i) for i in indices))
            out, metadata = initialize_capture(dataset, SimpleNamespace(get=targets.__getitem__),
                maximum_points=10, dense_candidates=False, recolor=True)
            self.assertEqual(expected, metadata['supported_candidates'])
            np.testing.assert_allclose(out.colors, .8 if expected else .35, atol=1.0e-6)
