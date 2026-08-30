from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch

    import gosmos_trainer.training as training_module
    from gosmos_trainer.contract import SUPERVISION_PROFILE
    from gosmos_trainer.supervision import load_supervision_profile
    from gosmos_trainer.training import (
        _DensityEvidenceAccumulator,
        _SurfaceBatchCache,
        _TrainingTargetCache,
        _density_demand_update_indices,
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
    def test_compact_density_timing_starts_planning_after_aggregation(self):
        timings = training_module._density_stage_timings(
            density_started=1.0,
            aggregate_finished=2.0,
            planning_started=2.0,
            plan_finished=3.5,
            apply_finished=4.0,
            snapshot_seconds=0.0,
            window_seconds=0.0,
        )

        self.assertEqual(1.0, timings["aggregate_seconds"])
        self.assertEqual(1.5, timings["plan_seconds"])
        self.assertEqual(0.5, timings["apply_seconds"])
        self.assertEqual(0.0, timings["window_seconds"])

    def test_density_evidence_covers_complete_joint_allocation_epochs(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)
        updates = _density_evidence_update_indices(profile, 7000, 96)

        self.assertEqual(tuple(range(1400, 5528)), updates)
        self.assertEqual(43, len(updates) // 96)
        self.assertNotIn(1399, updates)
        self.assertNotIn(5528, updates)
        self.assertNotIn(6999, updates)

    def test_density_never_mutates_after_the_final_optimization_step(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)

        self.assertEqual((1,), _density_evidence_update_indices(profile, 3, 1))

    def test_surface_demand_queries_use_stratified_cycle_subsets(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)
        updates = _density_demand_update_indices(
            profile, 7000, 96, max_views_per_cycle=8
        )

        self.assertEqual(43 * 8, len(updates))
        self.assertEqual((1400, 1413, 1427, 1440, 1454, 1467, 1481, 1495), updates[:8])
        self.assertEqual(
            tuple(value + 96 for value in updates[:8]), updates[8:16]
        )
        self.assertNotIn(5528, updates)

    def test_persistent_exact_pixel_residual_becomes_surface_demand(self):
        accumulator = training_module._SurfaceDemandAccumulator(
            torch, max_per_view=1, nms_radius=0, barycentric_bins=256
        )
        height = 3
        width = 4
        coverage = torch.zeros((1, height, width), dtype=torch.float32)
        coverage[0, 1, 2] = 1.0
        color = torch.zeros((3, height, width), dtype=torch.float32)
        color[:, 1, 2] = torch.tensor([0.2, 0.4, 0.6])
        inverse_depth = torch.zeros((1, height, width), dtype=torch.float32)
        inverse_depth[0, 1, 2] = 0.5
        target = SimpleNamespace(
            color=color,
            coverage=coverage,
            inverse_depth=inverse_depth,
        )
        residual = torch.zeros((1, height, width), dtype=torch.float32)
        residual[0, 1, 2] = 0.2
        evidence = SimpleNamespace(
            pixel_channels=(
                SimpleNamespace(
                    name="rgb_l1",
                    values=residual,
                    valid=coverage > 0.0,
                ),
            )
        )
        camera = SimpleNamespace(
            fx=2.0,
            fy=2.0,
            cx=2.0,
            cy=1.5,
            rotation_rows=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )

        class _SurfaceQuery:
            @staticmethod
            def nearest(point):
                return SimpleNamespace(
                    closest_point=np.asarray(point, dtype=np.float64),
                    reference_normal=np.array([0.0, 0.0, 1.0]),
                    triangle_index=7,
                    barycentric=np.array([0.25, 0.25, 0.5]),
                    material_index=3,
                )

        for camera_index in (0, 1):
            accumulator.add(target, evidence, camera, _SurfaceQuery(), camera_index)
        first = accumulator.finish_cycle()
        for camera_index in (0, 1):
            accumulator.add(target, evidence, camera, _SurfaceQuery(), camera_index)
        second = accumulator.finish_cycle()

        self.assertEqual(1, len(first))
        self.assertEqual(1, first[0].persistence_cycles)
        self.assertEqual(1, len(second))
        self.assertEqual(2, second[0].persistence_cycles)
        self.assertEqual((0.5, 0.0, 2.0), second[0].source.position)
        np.testing.assert_allclose(
            (0.2, 0.4, 0.6), second[0].source.base_color, atol=1.0e-7
        )
        self.assertEqual(3, second[0].source.material_index)
        self.assertAlmostEqual(0.2, second[0].channel("rgb").value)

    def test_surface_demand_reserves_capacity_for_rgb_detail(self):
        accumulator = training_module._SurfaceDemandAccumulator(
            torch,
            max_per_view=2,
            nms_radius=0,
            barycentric_bins=256,
            minimum_views=1,
        )
        coverage = torch.ones((1, 1, 4), dtype=torch.float32)
        color = torch.zeros((3, 1, 4), dtype=torch.float32)
        color[:, 0, 3] = torch.tensor([0.2, 0.4, 0.6])
        inverse_depth = torch.full((1, 1, 4), 0.5, dtype=torch.float32)
        target = SimpleNamespace(
            color=color,
            coverage=coverage,
            inverse_depth=inverse_depth,
        )
        coverage_residual = torch.tensor(
            [[[0.9, 0.8, 0.7, 0.0]]], dtype=torch.float32
        )
        rgb_residual = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.2]]], dtype=torch.float32
        )
        evidence = SimpleNamespace(
            pixel_channels=(
                SimpleNamespace(
                    name="coverage",
                    values=coverage_residual,
                    valid=coverage > 0.0,
                ),
                SimpleNamespace(
                    name="rgb_l1",
                    values=rgb_residual,
                    valid=coverage > 0.0,
                ),
            )
        )
        camera = SimpleNamespace(
            fx=2.0,
            fy=2.0,
            cx=2.0,
            cy=0.5,
            rotation_rows=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )

        class _SurfaceQuery:
            @staticmethod
            def nearest(point):
                triangle_index = int(round(float(point[0]) * 100.0))
                return SimpleNamespace(
                    closest_point=np.asarray(point, dtype=np.float64),
                    reference_normal=np.array([0.0, 0.0, 1.0]),
                    triangle_index=triangle_index,
                    barycentric=np.array([0.25, 0.25, 0.5]),
                    material_index=0,
                )

        accumulator.add(target, evidence, camera, _SurfaceQuery(), 0)
        demands = accumulator.finish_cycle()

        self.assertEqual(2, len(demands))
        rgb_demands = [
            demand for demand in demands if demand.channel("rgb").value >= 0.2
        ]
        self.assertEqual(1, len(rgb_demands))
        self.assertEqual((1.5, 0.0, 2.0), rgb_demands[0].source.position)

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

        vectorized = accumulator.aggregate_compact(metadata)
        self.assertEqual(2, vectorized.view_count)
        self.assertEqual(("global", "silhouette"), vectorized.strata)
        np.testing.assert_allclose((0.3, 0.8), vectorized.pressure, atol=1.0e-7)
        np.testing.assert_allclose((6.0, 10.0), vectorized.projected_footprint, atol=1.0e-7)


if __name__ == "__main__":
    unittest.main()
