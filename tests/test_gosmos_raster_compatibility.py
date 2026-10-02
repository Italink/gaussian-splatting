import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
    from plyfile import PlyData, PlyElement

    from gaussian_renderer import render
    from gosmos_trainer.training import _free_space_evidence
    from scene.gaussian_model import GaussianModel
except (ImportError, OSError):
    torch = None


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available(), "CUDA stack required"
)
class RasterCompatibilityTests(unittest.TestCase):
    def test_standard_ply_loads_and_publishes_geometry_moments(self):
        properties = [
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ]
        vertex = np.zeros(1, dtype=[(name, "f4") for name in properties])
        vertex["z"] = 2.0
        vertex["opacity"] = 0.2
        vertex["scale_0"] = -1.4
        vertex["scale_1"] = -1.4
        vertex["scale_2"] = -2.3
        vertex["rot_0"] = 1.0

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "standard_graphdeco.ply"
            PlyData([PlyElement.describe(vertex, "vertex")]).write(path)
            model = GaussianModel(0)
            model.load_ply(path)

        view = torch.eye(4, dtype=torch.float32, device="cuda")
        projection = torch.zeros((4, 4), dtype=torch.float32, device="cuda")
        projection[0, 0] = 2.0
        projection[1, 1] = 2.0
        projection[3, 2] = 1.0
        projection[2, 2] = 100.0 / 99.99
        projection[2, 3] = -(100.0 * 0.01) / 99.99
        projection = projection.transpose(0, 1).contiguous()
        camera = SimpleNamespace(
            image_height=33,
            image_width=33,
            FoVx=2.0 * np.arctan(0.5),
            FoVy=2.0 * np.arctan(0.5),
            world_view_transform=view,
            full_proj_transform=view @ projection,
            camera_center=torch.zeros(3, dtype=torch.float32, device="cuda"),
        )
        pipeline = SimpleNamespace(
            debug=False,
            antialiasing=False,
            compute_cov3D_python=False,
            convert_SHs_python=False,
        )
        output = render(
            camera,
            model,
            pipeline,
            torch.zeros(3, dtype=torch.float32, device="cuda"),
            geometry_moments=True,
        )

        self.assertEqual(
            {
                "render",
                "viewspace_points",
                "visibility_filter",
                "radii",
                "depth",
                "geometry_moments",
                "alpha",
                "inverse_depth_moment",
                "normal_moment",
                "inverse_depth_second_moment",
                "attribution",
            },
            set(output),
        )
        self.assertEqual(output["render"].shape, (3, 33, 33))
        self.assertEqual(output["geometry_moments"].shape, (6, 33, 33))
        self.assertEqual(output["alpha"].shape, (1, 33, 33))
        self.assertEqual(output["inverse_depth_moment"].shape, (1, 33, 33))
        self.assertEqual(output["normal_moment"].shape, (3, 33, 33))
        self.assertEqual(
            output["inverse_depth_second_moment"].shape,
            (1, 33, 33),
        )
        self.assertEqual(
            {
                "visibility",
                "contribution",
                "projected_footprint",
                "means2D",
            },
            set(output["attribution"]),
        )
        self.assertGreater(output["radii"][0].item(), 0)

        with torch.no_grad():
            model._features_dc.fill_((4.0 - 0.5) / 0.28209479177387814)
            model._opacity.fill_(np.log(0.9 / 0.1))
        for geometry_moments in (False, True):
            with self.subTest(geometry_moments=geometry_moments):
                model._features_dc.grad = None
                hdr = render(camera, model, pipeline, torch.zeros(3, device="cuda"),
                             geometry_moments=geometry_moments)["render"]
                self.assertAlmostEqual(float(hdr[0, 16, 16]), 3.6, places=4)
                hdr[0, 16, 16].backward()
                self.assertGreater(float(model._features_dc.grad[0, 0, 0]), 0.0)

        for covered in (False, True):
            with self.subTest(covered=covered):
                rendered = render(camera, model, pipeline, torch.zeros(3, device="cuda"), geometry_moments=True)
                target = SimpleNamespace(coverage=torch.full((1, 33, 33), float(covered), device="cuda"))
                evidence = _free_space_evidence(model, rendered, target, torch)
                if covered:
                    torch.testing.assert_close(evidence, torch.zeros_like(evidence))
                else:
                    self.assertGreater(float(evidence[0]), 0.05)
                rendered["render"].sum().backward()

        for name in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation"):
            original = getattr(model, name)
            setattr(model, name, torch.nn.Parameter(original.detach().repeat(2, *([1] * (original.ndim - 1)))))
        with torch.no_grad():
            model._xyz[:, 0] = torch.tensor([-0.5, 0.5], device="cuda")
            model._scaling.fill_(np.log(0.01))
        rendered = render(camera, model, pipeline, torch.zeros(3, device="cuda"), geometry_moments=True)
        coverage = torch.ones((1, 33, 33), device="cuda")
        coverage[:, :, :16] = 0.0
        evidence = _free_space_evidence(model, rendered, SimpleNamespace(coverage=coverage), torch)
        self.assertGreater(float(evidence[0]), 0.05)
        self.assertEqual(0.0, float(evidence[1]))


if __name__ == "__main__":
    unittest.main()
