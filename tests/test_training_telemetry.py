import io
import math
import unittest
from types import SimpleNamespace

import torch

from gosmos_trainer.events import EventProtocolError, EventWriter
from gosmos_trainer.scene_training import capture_loss, capture_loss_components


class TrainingTelemetryTests(unittest.TestCase):
    def test_reported_capture_components_sum_to_the_optimized_loss(self):
        target = SimpleNamespace(color=torch.full((3, 2, 2), 0.4), coverage=torch.ones(1, 2, 2),
            inverse_depth=torch.ones(1, 2, 2), normal=torch.ones(3, 2, 2))
        rendered = {"render": torch.full((3, 2, 2), 0.2, requires_grad=True),
            "alpha": target.coverage * 0.8, "inverse_depth_moment": target.inverse_depth * 0.5,
            "normal_moment": target.normal * 0.7}
        loss, components = capture_loss_components(rendered, target, torch)
        self.assertEqual(set(components), {"rgb", "ssim", "coverage", "depth", "normal"})
        self.assertTrue(torch.equal(loss, sum(components.values())))
        self.assertTrue(torch.equal(loss, capture_loss(rendered, target, torch)))
        loss.backward()
        self.assertTrue(torch.isfinite(rendered["render"].grad).all())
        target.inverse_depth.zero_()
        target.normal.zero_()
        _, missing = capture_loss_components(rendered, target, torch)
        self.assertNotIn("depth", missing)
        self.assertNotIn("normal", missing)

        target.coverage[0, 0, 0] = 0.0
        loss, components = capture_loss_components(rendered, target, torch)
        self.assertIn("free_space", components)
        self.assertTrue(torch.equal(loss, sum(components.values())))

    def test_metric_stream_carries_counts_and_weighted_components(self):
        metric = {"update": 100, "loss": 0.15, "appearance_reference_penalty": 0,
            "appearance_gamut_penalty": 0, "phase": "capture_optimization", "gaussians": 12000,
            "active_sh_degree": 0, "peak_gaussians": 14000, "losses": {"rgb": 0.1, "ssim": 0.05}}
        event = EventWriter(io.StringIO()).emit("metric", metric)
        self.assertEqual(event["payload"], metric)
        for change in ({"peak_gaussians": 1}, {"losses": {"rgb": math.nan}}, {"losses": {}}, {"peak_gaussians": True}):
            with self.subTest(change=change), self.assertRaises(EventProtocolError):
                EventWriter(io.StringIO()).emit("metric", {**metric, **change})
        del metric["peak_gaussians"]
        del metric["losses"]
        EventWriter(io.StringIO()).emit("metric", metric)
