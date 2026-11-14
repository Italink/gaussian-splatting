import unittest
from types import SimpleNamespace

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the real Gaussian model")
class CaptureDensityTests(unittest.TestCase):
    def make_model(self):
        from gosmos_trainer.training import _training_arguments
        from scene.gaussian_model import GaussianModel
        from utils.graphics_utils import BasicPointCloud

        positions = np.array([[x * 0.05, y * 0.05, 0.0] for y in range(4) for x in range(8)], dtype=np.float32)
        colors = np.full_like(positions, 0.25)
        normals = np.tile([0.0, 0.0, 1.0], (len(positions), 1))
        model = GaussianModel(0)
        model.create_from_pcd(BasicPointCloud(positions, colors, normals), [SimpleNamespace(image_name="view")], 1.0)
        model.training_setup(_training_arguments(1000))
        model.xyz_gradient_accum.fill_(0.002)
        model.denom.fill_(1.0)
        return model

    def test_capture_can_grow_after_initialization(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        added, peak = _densify_capture(model, 64, 80, torch)
        self.assertGreater(added, 0)
        self.assertEqual(len(model.get_xyz), 32 + added)
        self.assertLessEqual(peak, 80)
        self.assertLessEqual(len(model.get_xyz), 64)
        self.assertTrue(torch.isfinite(model.get_xyz).all().item())
        for group in model.optimizer.param_groups:
            self.assertEqual(len(group["params"][0]), len(model.get_xyz))
        self.assertTrue(torch.allclose(model.get_features_dc, torch.full_like(model.get_features_dc, (0.25 - 0.5) / 0.28209479177387814)))

    def test_growth_obeys_both_final_and_transient_budgets(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        added, peak = _densify_capture(model, 34, 35, torch)
        self.assertEqual(added, 1)
        self.assertEqual(peak, 34)
        self.assertEqual(len(model.get_xyz), 33)

    def test_no_error_pressure_does_not_fill_the_budget(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        model.xyz_gradient_accum.zero_()
        added, peak = _densify_capture(model, 64, 80, torch)
        self.assertEqual(added, 0)
        self.assertEqual(peak, 32)
        self.assertEqual(len(model.get_xyz), 32)
