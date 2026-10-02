import unittest
from types import SimpleNamespace

import numpy as np

from gosmos_trainer.dataset import CandidatePool, Camera, ViewRecord, ViewTargets
from gosmos_trainer.training import (
    _appearance_initialized_pool,
    _candidate_sources,
    _texture_detail_augmented_pool,
)


def _camera(index: int) -> Camera:
    return Camera(
        index=index,
        center_training_meters=np.zeros(3, dtype=np.float64),
        rotation_rows=np.eye(3, dtype=np.float64),
        translation=np.zeros(3, dtype=np.float64),
        quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        width=2,
        height=2,
        fx=1.0,
        fy=1.0,
        cx=1.0,
        cy=1.0,
    )


def _target(index: int, split: str, color: tuple[float, float, float]) -> ViewTargets:
    coverage = np.zeros((2, 2), dtype=np.float32)
    coverage[1, 1] = 0.5
    premultiplied_color = np.zeros((2, 2, 3), dtype=np.float32)
    premultiplied_color[1, 1] = np.asarray(color, dtype=np.float32) * 0.5
    inverse_depth = np.zeros((2, 2), dtype=np.float32)
    inverse_depth[1, 1] = 0.25
    normal = np.zeros((2, 2, 3), dtype=np.float32)
    return ViewTargets(
        ViewRecord(index, "color.png", "coverage.png", "geometry.png", 1.0, split),
        _camera(index),
        premultiplied_color,
        coverage,
        inverse_depth,
        normal,
    )


class AppearanceInitializationTests(unittest.TestCase):
    def test_hdr_appearance_survives_candidate_initialization(self) -> None:
        from gosmos_trainer.density import BudgetEnvelope, load_density_policy
        from gosmos_trainer.contract import DENSITY_POLICY

        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 2.0]]),
            normals=np.array([[0.0, 0.0, -1.0]]),
            colors=np.full((1, 3), 0.5, dtype=np.float32),
            material_indices=np.zeros(1, dtype=np.int32),
            priorities=np.ones(1, dtype=np.float64),
        )
        target = _target(0, "train", (3.0, 0.4, 0.6))
        dataset = SimpleNamespace(candidates=pool, views=(target.record,), load_view=lambda _: target)
        initialized, observed, _ = _appearance_initialized_pool(dataset)
        self.assertEqual(observed, 1)
        np.testing.assert_allclose(initialized.colors[0], [3.0, 0.4, 0.6])
        snapshot = load_density_policy(DENSITY_POLICY).initialize(initialized, BudgetEnvelope(1, 2))
        self.assertAlmostEqual(snapshot.gaussians[0].trainable.sh_dc[0] * 0.28209479177387814 + 0.5, 3.0)

    def test_train_views_initialize_visible_color_and_fill_same_material(self) -> None:
        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 2.0]]),
            normals=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            colors=np.full((2, 3), 128 / 255.0, dtype=np.float32),
            material_indices=np.zeros(2, dtype=np.int32),
            priorities=np.ones(2, dtype=np.float64),
        )
        targets = {
            0: _target(0, "train", (0.2, 0.4, 0.6)),
            1: _target(1, "acceptance", (1.0, 0.0, 0.0)),
        }
        dataset = SimpleNamespace(
            candidates=pool,
            views=tuple(target.record for target in targets.values()),
            load_view=lambda index: targets[index],
        )

        initialized, observed, train_views = _appearance_initialized_pool(dataset)

        self.assertEqual(1, observed)
        self.assertEqual(1, train_views)
        np.testing.assert_allclose(
            initialized.colors,
            np.array([[0.2, 0.4, 0.6], [0.2, 0.4, 0.6]], dtype=np.float32),
        )

    def test_depth_mismatch_preserves_original_candidate_color(self) -> None:
        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 1.0]]),
            normals=np.array([[0.0, 0.0, -1.0]]),
            colors=np.array([[10, 20, 30]], dtype=np.float32) / 255.0,
            material_indices=np.zeros(1, dtype=np.int32),
            priorities=np.ones(1, dtype=np.float64),
        )
        target = _target(0, "train", (0.2, 0.4, 0.6))
        dataset = SimpleNamespace(
            candidates=pool,
            views=(target.record,),
            load_view=lambda _index: target,
        )

        initialized, observed, train_views = _appearance_initialized_pool(dataset)

        self.assertEqual(0, observed)
        self.assertEqual(1, train_views)
        np.testing.assert_array_equal(initialized.colors, pool.colors)

    def test_texture_gradient_candidates_attach_to_surface(self) -> None:
        size = 9
        coverage = np.ones((size, size), dtype=np.float32)
        color = np.zeros((size, size, 3), dtype=np.float32)
        color[:, size // 2 :, :] = 1.0
        inverse_depth = np.ones((size, size), dtype=np.float32)
        target = SimpleNamespace(
            camera=SimpleNamespace(
                fx=4.0,
                fy=4.0,
                cx=size / 2.0,
                cy=size / 2.0,
                rotation_rows=np.eye(3, dtype=np.float64),
                translation=np.zeros(3, dtype=np.float64),
            ),
            coverage=coverage,
            premultiplied_color=color,
            premultiplied_inverse_depth=inverse_depth,
        )
        record = ViewRecord(
            0, "color.png", "coverage.png", "geometry.png", 1.0, "train"
        )

        class _SurfaceQuery:
            @staticmethod
            def nearest_batch(points):
                return tuple(
                    SimpleNamespace(
                        closest_point=point,
                        reference_normal=np.array([0.0, 0.0, -1.0]),
                        triangle_index=index,
                        barycentric=np.array([0.25, 0.25, 0.5]),
                        material_index=0,
                    )
                    for index, point in enumerate(points)
                )

        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 1.0]]),
            normals=np.array([[0.0, 0.0, -1.0]]),
            colors=np.full((1, 3), 128 / 255.0, dtype=np.float32),
            material_indices=np.zeros(1, dtype=np.int32),
            priorities=np.ones(1, dtype=np.float64),
        )
        dataset = SimpleNamespace(
            candidates=pool,
            views=(record,),
            surface_query=_SurfaceQuery(),
        )

        (
            augmented,
            detail_count,
            sampled_views,
            local_spacing_caps,
        ) = _texture_detail_augmented_pool(
            dataset,
            lambda _index: target,
            pool,
            None,
            max_views=1,
            max_per_view=4,
        )

        self.assertEqual(1, sampled_views)
        self.assertGreater(detail_count, 0)
        self.assertLessEqual(detail_count, 4)
        self.assertEqual(1 + detail_count, len(augmented.positions))
        self.assertTrue((augmented.priorities[1:] > augmented.priorities[0]).all())
        self.assertFalse(augmented.positions.flags.writeable)
        self.assertTrue(np.isinf(local_spacing_caps[0]))
        self.assertTrue(np.isfinite(local_spacing_caps[1:]).all())
        self.assertTrue((local_spacing_caps[1:] > 0.0).all())

    def test_candidate_spacing_cap_bounds_single_detail_seed(self) -> None:
        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 1.0]]),
            normals=np.array([[0.0, 0.0, -1.0]]),
            colors=np.full((1, 3), 128 / 255.0, dtype=np.float32),
            material_indices=np.zeros(1, dtype=np.int32),
            priorities=np.ones(1, dtype=np.float64),
        )

        sources = _candidate_sources(
            pool,
            None,
            np.asarray([2.0e-4], dtype=np.float64),
        )

        self.assertEqual(1, len(sources))
        self.assertAlmostEqual(2.0e-4, sources[0].local_spacing_meters)


if __name__ == "__main__":
    unittest.main()
