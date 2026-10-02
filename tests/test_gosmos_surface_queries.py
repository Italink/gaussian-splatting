import unittest

import numpy as np

from gosmos_trainer.surface import SurfaceMesh, SurfaceQuery


def make_square(duplicate_first_triangle: bool = False) -> SurfaceMesh:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), vertices.shape).copy()
    colors = np.zeros((4, 4), dtype=np.uint8)
    if duplicate_first_triangle:
        triangles = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
        materials = np.array([1, 0], dtype=np.int64)
    else:
        triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        materials = np.array([0, 1], dtype=np.int64)
    return SurfaceMesh(vertices, normals, colors, triangles, materials)


class SurfaceQueryTests(unittest.TestCase):
    def test_batched_bvh_matches_exact_queries_after_centers_cross_triangles(self):
        rng = np.random.default_rng(97)
        vertex_count = 90
        vertices = rng.normal(size=(vertex_count, 3))
        normals = rng.normal(size=vertices.shape)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        mesh = SurfaceMesh(vertices, normals, np.zeros((vertex_count, 4)),
                           np.arange(vertex_count).reshape(-1, 3), np.arange(vertex_count // 3))
        query = SurfaceQuery(mesh, leaf_size=4)
        points = rng.normal(size=(127, 3))
        seed = None
        for movement in (0.0, 0.4):
            current = points + movement
            reference = query.nearest_batch(current)
            closest, actual_normals, seed = query.nearest_arrays(current, initial_triangles=seed, chunk_size=17)
            np.testing.assert_array_equal([item.triangle_index for item in reference], seed)
            np.testing.assert_allclose([item.closest_point for item in reference], closest, atol=1.0e-12)
            np.testing.assert_allclose([item.reference_normal for item in reference], actual_normals, atol=1.0e-12)
        import torch
        if torch.cuda.is_available():
            from diff_gaussian_rasterization import _C
            self.assertTrue(hasattr(_C, "query_surface"), "Rebuild the native extension with Surface BVH support")
            for dtype in (torch.float32, torch.float64):
                tensor = torch.tensor(points, dtype=dtype, device="cuda")
                tensor_seed = None
                for movement in (0.0, 0.4):
                    current = tensor + movement
                    reference = query.nearest_batch(current.cpu().numpy())
                    closest, actual_normals, tensor_seed = query.nearest_tensors(
                        current, torch, initial_triangles=tensor_seed, chunk_size=17,
                    )
                    np.testing.assert_array_equal([item.triangle_index for item in reference], tensor_seed.cpu().numpy())
                    tolerance = 1.0e-6 if dtype == torch.float32 else 1.0e-12
                    np.testing.assert_allclose([item.closest_point for item in reference], closest.cpu().numpy(), atol=tolerance)
                    np.testing.assert_allclose([item.reference_normal for item in reference], actual_normals.cpu().numpy(), atol=tolerance)

    def test_batched_surface_query_handles_empty_inputs_and_invalid_seeds(self):
        import torch
        query = SurfaceQuery(make_square())
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            points = torch.empty((0, 3), dtype=torch.float32, device=device)
            closest, normals, indices = query.nearest_tensors(points, torch)
            self.assertEqual((0, 3), tuple(closest.shape))
            self.assertEqual((0, 3), tuple(normals.shape))
            self.assertEqual((0,), tuple(indices.shape))
            with self.assertRaisesRegex(ValueError, "seed"):
                query.nearest_tensors(torch.zeros((1, 3), device=device), torch,
                                      initial_triangles=torch.tensor([99], device=device))

    def test_batched_bvh_preserves_ties_and_face_normal_fallback(self):
        mesh = make_square(duplicate_first_triangle=True)
        mesh = SurfaceMesh(mesh.vertices, np.zeros_like(mesh.normals), mesh.colors, mesh.triangles, mesh.material_indices)
        query = SurfaceQuery(mesh, leaf_size=1)
        closest, normals, indices = query.nearest_arrays(np.array([[0.25, 0.25, 0.1], [-0.2, 0.0, 0.0]]),
                                                        initial_triangles=np.ones(2, dtype=np.int64))
        np.testing.assert_array_equal([0, 0], indices)
        np.testing.assert_allclose([[0.25, 0.25, 0.0], [0., 0., 0.]], closest, atol=1.0e-14)
        np.testing.assert_array_equal([[0., 0., 1.], [0., 0., 1.]], normals)
        import torch
        if torch.cuda.is_available():
            gpu_closest, gpu_normals, gpu_indices = query.nearest_tensors(
                torch.tensor([[0.25, 0.25, 0.1], [-0.2, 0., 0.]], dtype=torch.float64, device="cuda"),
                torch, initial_triangles=torch.ones(2, dtype=torch.int64, device="cuda"),
            )
            np.testing.assert_array_equal(indices, gpu_indices.cpu().numpy())
            np.testing.assert_allclose(closest, gpu_closest.cpu().numpy(), atol=1.0e-14)
            np.testing.assert_array_equal(normals, gpu_normals.cpu().numpy())

    def test_bvh_matches_brute_force_on_faces_edges_and_vertices(self) -> None:
        query = SurfaceQuery(make_square(), leaf_size=1)
        points = np.array(
            [
                [0.25, 0.25, 0.5],
                [0.5, 0.5, -0.25],
                [1.0, 0.5, 0.1],
                [0.0, 0.0, 1.0],
                [-0.25, 0.75, 0.0],
            ]
        )
        for point in points:
            accelerated = query.nearest(point)
            reference = query.nearest_brute_force(point)
            self.assertEqual(reference.triangle_index, accelerated.triangle_index)
            self.assertEqual(reference.material_index, accelerated.material_index)
            self.assertAlmostEqual(
                reference.distance_meters, accelerated.distance_meters, places=14
            )
            np.testing.assert_allclose(
                reference.closest_point, accelerated.closest_point, atol=1.0e-14
            )
            np.testing.assert_allclose(
                reference.barycentric, accelerated.barycentric, atol=1.0e-14
            )
            np.testing.assert_allclose(
                [1.0], [accelerated.barycentric.sum()], atol=1.0e-14
            )
            np.testing.assert_allclose(
                [1.0], [np.linalg.norm(accelerated.reference_normal)], atol=1.0e-14
            )

    def test_equal_distance_tie_break_uses_lowest_triangle_index(self) -> None:
        query = SurfaceQuery(make_square(duplicate_first_triangle=True), leaf_size=1)
        result = query.nearest(np.array([0.25, 0.25, 0.5]))
        self.assertEqual(0, result.triangle_index)
        self.assertEqual(1, result.material_index)

    def test_batch_results_are_deterministic(self) -> None:
        query = SurfaceQuery(make_square(), leaf_size=1)
        points = np.random.default_rng(17).uniform(-0.5, 1.5, size=(64, 3))
        first = query.nearest_batch(points)
        second = query.nearest_batch(points)
        self.assertEqual(
            tuple(result.triangle_index for result in first),
            tuple(result.triangle_index for result in second),
        )
        np.testing.assert_array_equal(
            np.array([result.distance_meters for result in first]),
            np.array([result.distance_meters for result in second]),
        )

    def test_cuda_batch_matches_cpu_results_when_available(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        query = SurfaceQuery(make_square(duplicate_first_triangle=True), leaf_size=1)
        points = np.vstack(
            (
                np.random.default_rng(31).uniform(-0.5, 1.5, size=(64, 3)),
                np.array([[0.25, 0.25, 0.5], [0.5, 0.5, 0.0]]),
            )
        )

        reference = query.nearest_batch(points)
        accelerated = query.nearest_batch_accelerated(
            points, torch, chunk_size=1, candidate_count=2
        )

        self.assertEqual(
            tuple(result.triangle_index for result in reference),
            tuple(result.triangle_index for result in accelerated),
        )
        np.testing.assert_array_equal(
            np.array([result.distance_meters for result in reference]),
            np.array([result.distance_meters for result in accelerated]),
        )

    def test_degenerate_and_non_finite_geometry_are_rejected(self) -> None:
        mesh = make_square()
        degenerate = SurfaceMesh(
            mesh.vertices,
            mesh.normals,
            mesh.colors,
            np.array([[0, 0, 1]], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )
        with self.assertRaisesRegex(ValueError, "degenerate"):
            SurfaceQuery(degenerate)
        with self.assertRaisesRegex(ValueError, "finite"):
            SurfaceQuery(make_square()).nearest(np.array([np.nan, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
