from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch

    from gosmos_trainer.contract import SUPERVISION_PROFILE
    from gosmos_trainer.supervision import load_supervision_profile
    from gosmos_trainer.training import (
        _DensityEvidenceAccumulator,
        _SurfaceBatchCache,
        _TrainingTargetCache,
        _density_evidence_update_indices,
    )
except (ImportError, OSError):
    torch = None


class _Dataset:
    def __init__(self):
        self.load_count = 0

    def load_view(self, camera_index: int):
        self.load_count += 1
        height = 2
        width = 3
        return SimpleNamespace(
            premultiplied_color=np.full(
                (height, width, 3), camera_index / 10.0, dtype=np.float32
            ),
            coverage=np.ones((height, width), dtype=np.float32),
            premultiplied_inverse_depth=np.ones(
                (height, width), dtype=np.float32
            ),
            premultiplied_normal=np.zeros(
                (height, width, 3), dtype=np.float32
            ),
        )


def _metadata(position: tuple[float, float, float]):
    return SimpleNamespace(
        stable_id=f"stable-{position[0]}",
        anchor=SimpleNamespace(position=position, normal=(0.0, 0.0, 1.0))
    )


class _GaussianEvidence:
    def __init__(self, visibility, contribution, footprint, pressure):
        self.visibility = visibility
        self.contribution = contribution
        self.projected_footprint = footprint
        self.hard_shell_eligible = torch.ones_like(visibility)
        self.surface_distance_meters = torch.tensor([0.1, 0.2])
        self._pressure = pressure

    def optimization_pressure(self):
        return self._pressure


def _evidence_result(visibility, contribution, footprint, pressure, value):
    terms = ("rgb_l1", "coverage", "depth_moment", "normal_moment", "free_space")
    diagnostics = {
        term: SimpleNamespace(value=torch.tensor(value), support_count=4)
        for term in terms
    }
    return SimpleNamespace(
        evidence=SimpleNamespace(
            gaussian=_GaussianEvidence(
                torch.tensor(visibility, dtype=torch.bool),
                torch.tensor(contribution, dtype=torch.float32),
                torch.tensor(footprint, dtype=torch.float32),
                torch.tensor(pressure, dtype=torch.float32),
            ),
            pixel_channels=tuple(SimpleNamespace(name=term) for term in terms),
        ),
        diagnostic=lambda term: diagnostics[term],
    )


@unittest.skipUnless(torch is not None, "PyTorch required")
class TrainingHotPathTests(unittest.TestCase):
    def test_density_evidence_is_only_collected_for_cycle_tail_views(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)
        updates = _density_evidence_update_indices(profile, 7000, 12)

        self.assertEqual(24, len(updates))
        self.assertEqual(tuple(range(1389, 1401)), updates[:12])
        self.assertEqual(tuple(range(5589, 5601)), updates[12:24])
        self.assertNotIn(6999, updates)

    def test_density_never_mutates_after_the_final_optimization_step(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)

        self.assertEqual((1,), _density_evidence_update_indices(profile, 3, 1))

    def test_target_cache_decodes_each_training_view_once(self):
        dataset = _Dataset()
        cache = _TrainingTargetCache(
            dataset,
            (0, 1),
            torch,
            torch.device("cpu"),
            gpu_budget_bytes=0,
        )

        first = cache.get(0)
        second = cache.get(0)

        self.assertEqual(2, dataset.load_count)
        self.assertIs(first, second)
        self.assertEqual("cpu_resident", cache.strategy)
        self.assertEqual(384, cache.decoded_bytes)

    def test_surface_cache_reuses_static_tensors_until_invalidated(self):
        model = SimpleNamespace(
            get_xyz=torch.zeros((2, 3), dtype=torch.float32),
            get_scaling=torch.ones((2, 3), dtype=torch.float32),
            get_rotation=torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                dtype=torch.float32,
            ),
        )
        metadata = (_metadata((0.0, 0.0, 0.0)), _metadata((1.0, 0.0, 0.0)))
        cache = _SurfaceBatchCache(torch)

        first = cache.get(model, metadata)
        second = cache.get(model, metadata)
        self.assertIs(first.closest_points, second.closest_points)
        self.assertIs(first.reference_normals, second.reference_normals)
        self.assertIs(first.valid, second.valid)

        updated = (_metadata((2.0, 0.0, 0.0)), _metadata((3.0, 0.0, 0.0)))
        cache.invalidate()
        third = cache.get(model, updated)
        self.assertIsNot(first.closest_points, third.closest_points)
        self.assertEqual(2.0, float(third.closest_points[0, 0]))

    def test_density_accumulator_compacts_views_before_python_materialization(self):
        accumulator = _DensityEvidenceAccumulator(torch)
        accumulator.add(
            _evidence_result(
                [True, False], [2.0, 9.0], [4.0, 9.0], [0.2, 0.4], 1.0
            ),
            0,
        )
        accumulator.add(
            _evidence_result(
                [True, True], [4.0, 6.0], [8.0, 10.0], [0.4, 0.8], 3.0
            ),
            1,
        )
        metadata = (_metadata((0.0, 0.0, 0.0)), _metadata((1.0, 0.0, 0.0)))

        compact = accumulator.aggregate(metadata)

        self.assertEqual(2, len(compact))
        self.assertEqual(2, compact[0].view_count)
        self.assertEqual(("global", "silhouette"), compact[0].strata)
        self.assertAlmostEqual(3.0, compact[0].contribution)
        self.assertAlmostEqual(6.0, compact[1].contribution)
        self.assertAlmostEqual(
            2.0, compact[0].channel("rgb").value
        )
        self.assertAlmostEqual(
            0.3, compact[0].channel("optimization_pressure").value
        )


if __name__ == "__main__":
    unittest.main()
