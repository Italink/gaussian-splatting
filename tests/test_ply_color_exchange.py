import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from gosmos_trainer.training import _write_ply
from scene.gaussian_model import GaussianModel


class PlyColorExchangeTests(unittest.TestCase):
    def test_linear_training_colors_survive_standard_ply_srgb_import(self):
        colors = torch.tensor([[0.3, 0.26, 0.19], [0.003, 0.0, 1.6], [-0.1, 0.5, 4.0]])
        model = GaussianModel(0)
        model._xyz = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        model._features_dc = ((colors - 0.5) / 0.28209479177387814).reshape(3, 1, 3)
        model._features_rest = torch.empty(3, 0, 3)
        model._scaling = torch.zeros(3, 3)
        model._rotation = torch.tensor([[1.0, 0, 0, 0]] * 3)
        model._opacity = torch.zeros(3, 1)
        original_dc = model._features_dc.clone()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "point_cloud.ply"
            _write_ply(model, output)
            vertices = PlyData.read(output, mmap=False)["vertex"].data
            encoded = np.stack([vertices[f"f_dc_{i}"] for i in range(3)], axis=-1).astype(np.float64)
            encoded = encoded * 0.28209479177387814 + 0.5
            imported = np.where(
                encoded <= 0.04045, encoded / 12.92, (np.maximum(encoded + 0.055, 0.0) / 1.055) ** 2.4)
            np.testing.assert_allclose(imported, colors.numpy(), atol=1.0e-6)
            fixture = PlyData.read(Path(__file__).parent / "fixtures/trainer_linear_color.ply", mmap=False)["vertex"].data
            for name in vertices.dtype.names:
                np.testing.assert_allclose(vertices[name], fixture[name], atol=1.0e-6)
            np.testing.assert_array_equal(vertices["x"], model._xyz[:, 0].numpy())
            np.testing.assert_array_equal(vertices["opacity"], model._opacity[:, 0].numpy())
        self.assertTrue(torch.equal(model._features_dc, original_dc))
