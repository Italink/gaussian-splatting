import unittest
from types import SimpleNamespace

import numpy as np

from gosmos_trainer.dataset import CandidatePool, Camera, ViewRecord, ViewTargets
from gosmos_trainer.training import _appearance_initialized_pool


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
    def test_train_views_initialize_visible_color_and_fill_same_material(self) -> None:
        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 2.0]]),
            normals=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            colors=np.full((2, 3), 128, dtype=np.uint8),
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
        np.testing.assert_array_equal(
            initialized.colors,
            np.array([[51, 102, 153], [51, 102, 153]], dtype=np.uint8),
        )

    def test_depth_mismatch_preserves_original_candidate_color(self) -> None:
        pool = CandidatePool(
            positions=np.array([[0.0, 0.0, 1.0]]),
            normals=np.array([[0.0, 0.0, -1.0]]),
            colors=np.array([[10, 20, 30]], dtype=np.uint8),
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


if __name__ == "__main__":
    unittest.main()
