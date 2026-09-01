from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SurfaceMesh:
    vertices: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    triangles: np.ndarray
    material_indices: np.ndarray


@dataclass(frozen=True)
class SurfaceQueryResult:
    distance_meters: float
    triangle_index: int
    closest_point: np.ndarray
    barycentric: np.ndarray
    reference_normal: np.ndarray
    material_index: int


@dataclass(frozen=True)
class _BvhNode:
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    left: int
    right: int
    triangle_indices: tuple[int, ...]


def _aabb_distance_squared(
    point: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray
) -> float:
    delta = np.maximum(np.maximum(bounds_min - point, point - bounds_max), 0.0)
    return float(np.dot(delta, delta))


def _closest_point_triangle(
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        closest = a
        barycentric = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        closest = b
        barycentric = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        closest = a + v * ab
        barycentric = np.array([1.0 - v, v, 0.0], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        closest = c
        barycentric = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        closest = a + w * ac
        barycentric = np.array([1.0 - w, 0.0, w], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        bc = c - b
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        closest = b + w * bc
        barycentric = np.array([0.0, 1.0 - w, w], dtype=np.float64)
        return closest, barycentric, float(np.dot(point - closest, point - closest))

    denominator = 1.0 / (va + vb + vc)
    v = vb * denominator
    w = vc * denominator
    barycentric = np.array([1.0 - v - w, v, w], dtype=np.float64)
    closest = a * barycentric[0] + b * barycentric[1] + c * barycentric[2]
    return closest, barycentric, float(np.dot(point - closest, point - closest))


def _triangle_distance_squared_torch(
    points: Any, triangle_vertices: Any, torch: Any
) -> Any:
    a = triangle_vertices[None, :, 0]
    b = triangle_vertices[None, :, 1]
    c = triangle_vertices[None, :, 2]
    point = points[:, None]
    ab = b - a
    ac = c - a
    ap = point - a

    d00 = (ab * ab).sum(dim=-1)
    d01 = (ab * ac).sum(dim=-1)
    d11 = (ac * ac).sum(dim=-1)
    d20 = (ap * ab).sum(dim=-1)
    d21 = (ap * ac).sum(dim=-1)
    denominator = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    inside = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    normal = torch.linalg.cross(ab, ac, dim=-1)
    plane_numerator = (ap * normal).sum(dim=-1)
    plane_distance = plane_numerator.square() / normal.square().sum(dim=-1)
    best = torch.where(inside, plane_distance, torch.inf)

    for start, delta in ((a, ab), (b, c - b), (c, a - c)):
        offset = point - start
        parameter = (
            (offset * delta).sum(dim=-1) / delta.square().sum(dim=-1)
        ).clamp(0.0, 1.0)
        residual = offset - parameter[..., None] * delta
        best = torch.minimum(best, residual.square().sum(dim=-1))
    return best


class SurfaceQuery:
    def __init__(self, mesh: SurfaceMesh, leaf_size: int = 8):
        if leaf_size < 1:
            raise ValueError("leaf_size must be positive")
        self.mesh = mesh
        self._validate_mesh()
        self._triangle_vertices = self.mesh.vertices[self.mesh.triangles]
        self._triangle_bounds_min = self._triangle_vertices.min(axis=1)
        self._triangle_bounds_max = self._triangle_vertices.max(axis=1)
        self._triangle_centroids = self._triangle_vertices.mean(axis=1)
        self._leaf_size = leaf_size
        self._nodes: list[_BvhNode] = []
        self._root = self._build(tuple(range(len(self.mesh.triangles))))
        self._torch_triangle_vertices: dict[str, Any] = {}

    def _validate_mesh(self) -> None:
        vertices = np.asarray(self.mesh.vertices)
        normals = np.asarray(self.mesh.normals)
        triangles = np.asarray(self.mesh.triangles)
        material_indices = np.asarray(self.mesh.material_indices)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError("Surface vertices must have shape [N,3]")
        if normals.shape != vertices.shape:
            raise ValueError("Surface normals must match vertices")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
            raise ValueError("Surface triangles must have shape [M,3]")
        if material_indices.shape != (len(triangles),):
            raise ValueError("Surface material indices must match triangles")
        if not np.isfinite(vertices).all() or not np.isfinite(normals).all():
            raise ValueError("Surface contains non-finite values")
        if (triangles < 0).any() or (triangles >= len(vertices)).any():
            raise ValueError("Surface triangle index is out of range")
        triangle_vertices = vertices[triangles]
        double_areas = np.linalg.norm(
            np.cross(
                triangle_vertices[:, 1] - triangle_vertices[:, 0],
                triangle_vertices[:, 2] - triangle_vertices[:, 0],
            ),
            axis=1,
        )
        if not np.isfinite(double_areas).all() or (double_areas <= 1.0e-15).any():
            raise ValueError("Surface contains a degenerate triangle")

    def _build(self, triangle_indices: tuple[int, ...]) -> int:
        index_array = np.fromiter(triangle_indices, dtype=np.int64)
        bounds_min = self._triangle_bounds_min[index_array].min(axis=0)
        bounds_max = self._triangle_bounds_max[index_array].max(axis=0)
        node_index = len(self._nodes)
        self._nodes.append(_BvhNode(bounds_min, bounds_max, -1, -1, ()))
        if len(triangle_indices) <= self._leaf_size:
            self._nodes[node_index] = _BvhNode(
                bounds_min,
                bounds_max,
                -1,
                -1,
                tuple(sorted(triangle_indices)),
            )
            return node_index

        centroid_bounds = self._triangle_centroids[index_array]
        axis = int(np.argmax(centroid_bounds.max(axis=0) - centroid_bounds.min(axis=0)))
        ordered = tuple(
            sorted(
                triangle_indices,
                key=lambda triangle_index: (
                    float(self._triangle_centroids[triangle_index, axis]),
                    triangle_index,
                ),
            )
        )
        middle = len(ordered) // 2
        left = self._build(ordered[:middle])
        right = self._build(ordered[middle:])
        self._nodes[node_index] = _BvhNode(bounds_min, bounds_max, left, right, ())
        return node_index

    def _result(
        self,
        point: np.ndarray,
        triangle_index: int,
    ) -> tuple[SurfaceQueryResult, float]:
        triangle = self.mesh.triangles[triangle_index]
        a, b, c = self.mesh.vertices[triangle]
        closest, barycentric, distance_squared = _closest_point_triangle(point, a, b, c)
        normal = (
            self.mesh.normals[triangle[0]] * barycentric[0]
            + self.mesh.normals[triangle[1]] * barycentric[1]
            + self.mesh.normals[triangle[2]] * barycentric[2]
        )
        normal_length = float(np.linalg.norm(normal))
        if normal_length <= 1.0e-15:
            normal = np.cross(b - a, c - a)
            normal_length = float(np.linalg.norm(normal))
        normal = normal / normal_length
        return (
            SurfaceQueryResult(
                distance_meters=math.sqrt(max(distance_squared, 0.0)),
                triangle_index=triangle_index,
                closest_point=closest.copy(),
                barycentric=barycentric,
                reference_normal=normal,
                material_index=int(self.mesh.material_indices[triangle_index]),
            ),
            distance_squared,
        )

    @staticmethod
    def _is_better(
        distance_squared: float,
        triangle_index: int,
        best_squared: float,
        best_index: int,
    ) -> bool:
        tolerance = 1.0e-15 * max(1.0, abs(distance_squared), abs(best_squared))
        return distance_squared < best_squared - tolerance or (
            abs(distance_squared - best_squared) <= tolerance
            and triangle_index < best_index
        )

    def nearest(self, point: np.ndarray) -> SurfaceQueryResult:
        query_point = np.asarray(point, dtype=np.float64)
        if query_point.shape != (3,) or not np.isfinite(query_point).all():
            raise ValueError("Surface query point must be a finite 3-vector")
        best_result: SurfaceQueryResult | None = None
        best_squared = math.inf
        best_index = len(self.mesh.triangles)
        queue: list[tuple[float, int]] = [(0.0, self._root)]
        while queue:
            bounds_distance, node_index = heapq.heappop(queue)
            if bounds_distance > best_squared + 1.0e-15:
                continue
            node = self._nodes[node_index]
            if node.triangle_indices:
                for triangle_index in node.triangle_indices:
                    result, distance_squared = self._result(query_point, triangle_index)
                    if self._is_better(
                        distance_squared, triangle_index, best_squared, best_index
                    ):
                        best_result = result
                        best_squared = distance_squared
                        best_index = triangle_index
                continue
            for child_index in (node.left, node.right):
                child = self._nodes[child_index]
                distance_squared = _aabb_distance_squared(
                    query_point, child.bounds_min, child.bounds_max
                )
                if distance_squared <= best_squared + 1.0e-15:
                    heapq.heappush(queue, (distance_squared, child_index))
        if best_result is None:
            raise RuntimeError("Surface BVH contains no queryable triangle")
        return best_result

    def nearest_brute_force(self, point: np.ndarray) -> SurfaceQueryResult:
        query_point = np.asarray(point, dtype=np.float64)
        if query_point.shape != (3,) or not np.isfinite(query_point).all():
            raise ValueError("Surface query point must be a finite 3-vector")
        best_result: SurfaceQueryResult | None = None
        best_squared = math.inf
        best_index = len(self.mesh.triangles)
        for triangle_index in range(len(self.mesh.triangles)):
            result, distance_squared = self._result(query_point, triangle_index)
            if self._is_better(
                distance_squared, triangle_index, best_squared, best_index
            ):
                best_result = result
                best_squared = distance_squared
                best_index = triangle_index
        if best_result is None:
            raise RuntimeError("Surface contains no queryable triangle")
        return best_result

    def nearest_batch(self, points: np.ndarray) -> tuple[SurfaceQueryResult, ...]:
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError(
                "Surface query batch must have shape [N,3] with finite values"
            )
        return tuple(self.nearest(point) for point in values)

    def nearest_batch_accelerated(
        self,
        points: np.ndarray,
        torch: Any,
        *,
        device: Any = "cuda",
        chunk_size: int = 1024,
        candidate_count: int = 4,
    ) -> tuple[SurfaceQueryResult, ...]:
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError(
                "Surface query batch must have shape [N,3] with finite values"
            )
        if chunk_size < 1 or candidate_count < 1:
            raise ValueError("Accelerated Surface query settings must be positive")
        if len(values) == 0:
            return ()
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda" or not torch.cuda.is_available():
            return self.nearest_batch(values)

        cache_key = str(resolved_device)
        triangle_vertices = self._torch_triangle_vertices.get(cache_key)
        if triangle_vertices is None:
            triangle_vertices = torch.tensor(
                self._triangle_vertices,
                dtype=torch.float32,
                device=resolved_device,
            )
            self._torch_triangle_vertices[cache_key] = triangle_vertices
        point_tensor = torch.tensor(
            values, dtype=torch.float32, device=resolved_device
        )
        candidate_count = min(candidate_count, len(self._triangle_vertices))
        best_distance = torch.full(
            (len(values), candidate_count),
            torch.inf,
            dtype=torch.float32,
            device=resolved_device,
        )
        best_index = torch.full(
            (len(values), candidate_count),
            len(self._triangle_vertices),
            dtype=torch.int64,
            device=resolved_device,
        )
        with torch.inference_mode():
            for start in range(0, len(self._triangle_vertices), chunk_size):
                distances = _triangle_distance_squared_torch(
                    point_tensor,
                    triangle_vertices[start : start + chunk_size],
                    torch,
                )
                count = min(candidate_count, distances.shape[1])
                chunk_distance, chunk_index = torch.topk(
                    distances,
                    count,
                    dim=1,
                    largest=False,
                    sorted=True,
                )
                if count < candidate_count:
                    padding = candidate_count - count
                    chunk_distance = torch.nn.functional.pad(
                        chunk_distance, (0, padding), value=torch.inf
                    )
                    chunk_index = torch.nn.functional.pad(
                        chunk_index,
                        (0, padding),
                        value=len(self._triangle_vertices) - start,
                    )
                merged_distance = torch.cat((best_distance, chunk_distance), dim=1)
                merged_index = torch.cat((best_index, chunk_index + start), dim=1)
                best_distance, order = torch.topk(
                    merged_distance,
                    candidate_count,
                    dim=1,
                    largest=False,
                    sorted=True,
                )
                best_index = merged_index.gather(1, order)
            candidate_indices = best_index.cpu().numpy()

        results = []
        for point, indices in zip(values, candidate_indices):
            best_result = None
            best_squared = math.inf
            best_triangle_index = len(self.mesh.triangles)
            for triangle_index in sorted(set(int(value) for value in indices)):
                result, distance_squared = self._result(point, triangle_index)
                if self._is_better(
                    distance_squared,
                    triangle_index,
                    best_squared,
                    best_triangle_index,
                ):
                    best_result = result
                    best_squared = distance_squared
                    best_triangle_index = triangle_index
            if best_result is None:
                raise RuntimeError("Accelerated Surface query found no triangle")
            results.append(best_result)
        return tuple(results)
