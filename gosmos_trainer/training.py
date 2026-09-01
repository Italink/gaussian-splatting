from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .contract import (
    BASECOLOR_SH_DEGREE,
    CHECKPOINT_SCHEMA,
    DENSITY_POLICY,
    OUTPUT_PROFILE,
    ContractError,
    sha256_json,
)
from .dataset import CandidatePool, GosmosDataset
from .density import (
    CHANNEL_COVERAGE,
    CHANNEL_DEPTH,
    CHANNEL_FREE_SPACE,
    CHANNEL_NORMAL,
    CHANNEL_PRESSURE,
    CHANNEL_RGB,
    CHANNEL_SHELL,
    AggregatedGaussianEvidence,
    BudgetEnvelope,
    CandidateSource,
    CompactAggregatedEvidence,
    GaussianMetadata,
    GaussianObservation,
    SignalSample,
    SurfaceDemand,
    candidate_sources_from_pool,
    load_density_policy,
    phase_from_supervision,
)
from .events import EventWriter
from .initialization import (
    SeedSetError,
    attach_candidates_to_surface,
    attach_snapshot_to_surface,
    load_seed_set,
)
from .resources import ResourceCollectionError, TrainingResourceCollector
from .supervision import (
    ExactGeometrySupervisionProfile,
    RasterAttribution,
    RenderMoments,
    SupervisionResult,
    SurfaceBatch,
    TERM_COVERAGE,
    TERM_DEPTH_MOMENT,
    TERM_NORMAL_MOMENT,
    TERM_RGB_L1,
    TargetMoments,
    load_supervision_profile,
)

TRAINER_RESULT_SCHEMA = "gosmos-trainer-result/v1"
TRAINING_CHECKPOINT_PAYLOAD = "gosmos-training-checkpoint-payload/v1"


def _advance_sh_degree(model: Any, completed_update: int) -> bool:
    if completed_update % 1000 != 0:
        return False
    if int(model.active_sh_degree) >= int(model.max_sh_degree):
        return False
    model.oneupSHdegree()
    return True


class TrainingError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True)
class TrainingSummary:
    output_directory: Path
    ply_path: Path
    checkpoint_path: Path
    result_path: Path
    updates: int
    gaussian_count: int
    peak_gaussian_count: int
    final_loss: float
    dataset_sha256: str
    supervision_fingerprint: str
    density_fingerprint: str
    resources: dict[str, int | float | str | None]


def _training_arguments(total_updates: int) -> SimpleNamespace:
    return SimpleNamespace(
        percent_dense=0.0,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=total_updates,
        feature_lr=0.0025,
        opacity_lr=0.025,
        scaling_lr=0.005,
        rotation_lr=0.001,
        exposure_lr_init=0.0,
        exposure_lr_final=0.0,
        exposure_lr_delay_steps=0,
        exposure_lr_delay_mult=0.0,
        iterations=total_updates,
    )


def _pipeline_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False,
    )


def _asset_extent(dataset: GosmosDataset) -> float:
    bounds = np.ptp(dataset.surface.vertices.astype(np.float64), axis=0)
    extent = float(np.linalg.norm(bounds))
    if not math.isfinite(extent) or extent <= 0.0:
        raise TrainingError(
            "dataset_geometry_invalid", "Dataset surface extent is invalid"
        )
    return extent


_APPEARANCE_COVERAGE_FLOOR = 0.05
_APPEARANCE_RELATIVE_INVERSE_DEPTH_TOLERANCE = 0.05
_SH_C0 = 0.28209479177387814
_APPEARANCE_REFERENCE_WEIGHT = 0.01
_APPEARANCE_GAMUT_WEIGHT = 0.002
_TEXTURE_DETAIL_MAX_VIEWS = 32
_TEXTURE_DETAIL_MAX_PER_VIEW = 256
_TEXTURE_DETAIL_GRADIENT_THRESHOLD = 0.01
_TEXTURE_DETAIL_SUPPRESSION_RADIUS = 2
_TEXTURE_DETAIL_BARYCENTRIC_BINS = 8192


def _reference_color_map(sources: tuple[Any, ...]) -> dict[str, tuple[float, ...]]:
    return {source.source_id: source.base_color for source in sources}


def _reference_color_tensor(
    metadata: tuple[GaussianMetadata, ...],
    reference_colors: dict[str, tuple[float, ...]],
    model: Any,
    torch: Any,
) -> Any:
    current = (
        model.get_features_dc[:, 0, :].detach() * _SH_C0 + 0.5
    ).clamp(0.0, 1.0)
    current_cpu = current.cpu().numpy()
    values = np.empty((len(metadata), 3), dtype=np.float32)
    for index, item in enumerate(metadata):
        values[index] = reference_colors.get(
            item.anchor.source_id, current_cpu[index]
        )
    return torch.as_tensor(values, device=current.device, dtype=current.dtype)


def _reference_color_map_from_tensor(
    metadata: tuple[GaussianMetadata, ...], reference_colors: Any
) -> dict[str, tuple[float, ...]]:
    values = reference_colors.detach().cpu().numpy()
    return {
        item.anchor.source_id: tuple(float(value) for value in values[index])
        for index, item in enumerate(metadata)
    }


def _appearance_regularization(
    model: Any, reference_colors: Any, torch: Any
) -> tuple[Any, Any, Any]:
    dc_color = model.get_features_dc[:, 0, :] * _SH_C0 + 0.5
    reference = torch.nn.functional.smooth_l1_loss(
        dc_color, reference_colors, beta=0.05
    )
    gamut = (
        torch.relu(-dc_color).square() + torch.relu(dc_color - 1.0).square()
    ).mean()
    total = (
        _APPEARANCE_REFERENCE_WEIGHT * reference
        + _APPEARANCE_GAMUT_WEIGHT * gamut
    )
    return total, reference.detach(), gamut.detach()


def _appearance_initialized_pool(
    dataset: GosmosDataset,
    view_loader: Any | None = None,
    pool: CandidatePool | None = None,
) -> tuple[CandidatePool, int, int]:
    source_pool = pool or dataset.candidates
    positions = source_pool.positions.astype(np.float64, copy=False)
    count = len(positions)
    accumulated_color = np.zeros((count, 3), dtype=np.float64)
    accumulated_weight = np.zeros(count, dtype=np.float64)
    train_views = tuple(view for view in dataset.views if view.split == "train")
    if not train_views:
        train_views = dataset.views
    load_view = view_loader or dataset.load_view

    for record in train_views:
        target = load_view(record.camera_index)
        camera = target.camera
        camera_points = positions @ camera.rotation_rows.T + camera.translation
        depth = camera_points[:, 2]
        front = np.flatnonzero(depth > 0.0)
        if len(front) == 0:
            continue
        projected_x = (
            camera.fx * camera_points[front, 0] / depth[front] + camera.cx
        )
        projected_y = (
            camera.fy * camera_points[front, 1] / depth[front] + camera.cy
        )
        finite = np.isfinite(projected_x) & np.isfinite(projected_y)
        front = front[finite]
        pixel_x = np.floor(projected_x[finite]).astype(np.int64)
        pixel_y = np.floor(projected_y[finite]).astype(np.int64)
        inside = (
            (pixel_x >= 0)
            & (pixel_x < camera.width)
            & (pixel_y >= 0)
            & (pixel_y < camera.height)
        )
        candidate_indices = front[inside]
        pixel_x = pixel_x[inside]
        pixel_y = pixel_y[inside]
        if len(candidate_indices) == 0:
            continue

        coverage = target.coverage[pixel_y, pixel_x].astype(np.float64)
        target_inverse_depth = (
            target.premultiplied_inverse_depth[pixel_y, pixel_x]
            / np.maximum(coverage, 1.0e-12)
        )
        candidate_inverse_depth = 1.0 / depth[candidate_indices]
        relative_depth_error = np.abs(
            candidate_inverse_depth - target_inverse_depth
        ) / np.maximum(target_inverse_depth, 1.0e-12)
        visible = (
            (coverage > _APPEARANCE_COVERAGE_FLOOR)
            & (
                relative_depth_error
                <= _APPEARANCE_RELATIVE_INVERSE_DEPTH_TOLERANCE
            )
        )
        candidate_indices = candidate_indices[visible]
        if len(candidate_indices) == 0:
            continue
        weights = coverage[visible]
        conditional_color = (
            target.premultiplied_color[pixel_y[visible], pixel_x[visible]]
            / weights[:, None]
        )
        accumulated_color[candidate_indices] += conditional_color * weights[:, None]
        accumulated_weight[candidate_indices] += weights

    observed = accumulated_weight > 0.0
    colors = source_pool.colors.astype(np.float64) / 255.0
    colors[observed] = (
        accumulated_color[observed] / accumulated_weight[observed, None]
    )
    for material_index in np.unique(source_pool.material_indices[~observed]):
        fallback = (~observed) & (source_pool.material_indices == material_index)
        references = observed & (source_pool.material_indices == material_index)
        if references.any():
            colors[fallback] = np.average(
                colors[references],
                axis=0,
                weights=accumulated_weight[references],
            )

    quantized = np.clip(np.rint(colors * 255.0), 0.0, 255.0).astype(np.uint8)
    quantized.setflags(write=False)
    initialized = CandidatePool(
        positions=source_pool.positions,
        normals=source_pool.normals,
        colors=quantized,
        material_indices=source_pool.material_indices,
        priorities=source_pool.priorities,
    )
    return initialized, int(observed.sum()), len(train_views)


def _texture_detail_augmented_pool(
    dataset: GosmosDataset,
    view_loader: Any,
    pool: CandidatePool,
    torch: Any | None,
    *,
    max_views: int = _TEXTURE_DETAIL_MAX_VIEWS,
    max_per_view: int = _TEXTURE_DETAIL_MAX_PER_VIEW,
    gradient_threshold: float = _TEXTURE_DETAIL_GRADIENT_THRESHOLD,
) -> tuple[CandidatePool, int, int, np.ndarray]:
    if (
        max_views < 1
        or max_per_view < 1
        or not math.isfinite(gradient_threshold)
        or gradient_threshold <= 0.0
    ):
        raise ValueError("Texture detail candidate settings are invalid")
    train_views = tuple(view for view in dataset.views if view.split == "train")
    if not train_views:
        train_views = dataset.views
    sample_count = min(max_views, len(train_views))
    if sample_count == len(train_views):
        sampled_ordinals = tuple(range(len(train_views)))
    elif sample_count == 1:
        sampled_ordinals = (len(train_views) // 2,)
    else:
        sampled_ordinals = tuple(
            index * (len(train_views) - 1) // (sample_count - 1)
            for index in range(sample_count)
        )

    import cv2

    world_points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    scores: list[float] = []
    local_spacings: list[float] = []
    suppression_radius = _TEXTURE_DETAIL_SUPPRESSION_RADIUS
    candidate_multiplier = 32
    kernel = np.ones(
        (2 * suppression_radius + 1, 2 * suppression_radius + 1),
        dtype=np.uint8,
    )
    for ordinal in sampled_ordinals:
        target = view_loader(train_views[ordinal].camera_index)
        coverage = np.asarray(target.coverage, dtype=np.float32)
        core = cv2.erode(
            (coverage >= 1.0 - 4.0 / 65535.0).astype(np.uint8), kernel
        ).astype(bool)
        conditional_color = np.divide(
            target.premultiplied_color,
            np.maximum(coverage[..., None], 1.0e-12),
        ).astype(np.float32, copy=False)
        gradient_x = cv2.Sobel(conditional_color, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(conditional_color, cv2.CV_32F, 0, 1, ksize=3)
        gradient = np.sqrt(
            gradient_x * gradient_x + gradient_y * gradient_y
        ).max(axis=2)
        eligible = np.flatnonzero(
            (core & (gradient >= gradient_threshold)).reshape(-1)
        )
        if len(eligible) == 0:
            continue
        ranked_limit = min(len(eligible), max_per_view * candidate_multiplier)
        eligible_scores = gradient.reshape(-1)[eligible]
        if len(eligible) > ranked_limit:
            partition = np.argpartition(-eligible_scores, ranked_limit - 1)[
                :ranked_limit
            ]
            eligible = eligible[partition]
            eligible_scores = eligible_scores[partition]
        order = np.lexsort((eligible, -eligible_scores))
        blocked = np.zeros(core.shape, dtype=bool)
        selected = []
        width = core.shape[1]
        for ranked_index in order:
            flat_index = int(eligible[ranked_index])
            pixel_y, pixel_x = divmod(flat_index, width)
            if blocked[pixel_y, pixel_x]:
                continue
            selected.append(flat_index)
            y0 = max(0, pixel_y - suppression_radius)
            y1 = min(core.shape[0], pixel_y + suppression_radius + 1)
            x0 = max(0, pixel_x - suppression_radius)
            x1 = min(core.shape[1], pixel_x + suppression_radius + 1)
            blocked[y0:y1, x0:x1] = True
            if len(selected) >= max_per_view:
                break
        if not selected:
            continue
        flat_indices = np.asarray(selected, dtype=np.int64)
        pixel_y, pixel_x = np.divmod(flat_indices, width)
        conditional_inverse_depth = (
            target.premultiplied_inverse_depth[pixel_y, pixel_x]
            / np.maximum(coverage[pixel_y, pixel_x], 1.0e-12)
        )
        valid = np.isfinite(conditional_inverse_depth) & (
            conditional_inverse_depth > 0.0
        )
        if not valid.any():
            continue
        pixel_y = pixel_y[valid]
        pixel_x = pixel_x[valid]
        depths = 1.0 / conditional_inverse_depth[valid]
        camera = target.camera
        camera_points = np.column_stack(
            (
                (pixel_x + 0.5 - camera.cx) * depths / camera.fx,
                (pixel_y + 0.5 - camera.cy) * depths / camera.fy,
                depths,
            )
        )
        world_points.extend(
            (
                camera.rotation_rows.T
                @ (camera_points - camera.translation).T
            ).T
        )
        colors.extend(conditional_color[pixel_y, pixel_x])
        scores.extend(gradient[pixel_y, pixel_x].astype(np.float64))
        local_spacings.extend(
            np.maximum(depths / float(camera.fx), depths / float(camera.fy))
        )

    if not world_points:
        return (
            pool,
            0,
            sample_count,
            np.full(len(pool.positions), np.inf, dtype=np.float64),
        )
    query_points = np.asarray(world_points, dtype=np.float64)
    if torch is not None and hasattr(
        dataset.surface_query, "nearest_batch_accelerated"
    ):
        queries = dataset.surface_query.nearest_batch_accelerated(
            query_points, torch, device="cuda"
        )
    elif hasattr(dataset.surface_query, "nearest_batch"):
        queries = dataset.surface_query.nearest_batch(query_points)
    else:
        queries = tuple(
            dataset.surface_query.nearest(point) for point in query_points
        )

    detail_by_surface: dict[
        tuple[int, int, int, int], tuple[Any, np.ndarray, float, float]
    ] = {}
    for query, color, score, local_spacing in zip(
        queries, colors, scores, local_spacings
    ):
        barycentric_bins = tuple(
            int(round(float(value) * _TEXTURE_DETAIL_BARYCENTRIC_BINS))
            for value in query.barycentric
        )
        key = (int(query.triangle_index), *barycentric_bins)
        previous = detail_by_surface.get(key)
        if previous is None or score > previous[2]:
            detail_by_surface[key] = (
                query,
                np.asarray(color),
                score,
                local_spacing,
            )
    ordered_details = tuple(detail_by_surface[key] for key in sorted(detail_by_surface))
    if not ordered_details:
        return (
            pool,
            0,
            sample_count,
            np.full(len(pool.positions), np.inf, dtype=np.float64),
        )

    detail_positions = np.asarray(
        [item[0].closest_point for item in ordered_details], dtype=np.float64
    )
    detail_normals = np.asarray(
        [item[0].reference_normal for item in ordered_details], dtype=np.float64
    )
    detail_colors = np.clip(
        np.rint(
            np.asarray([item[1] for item in ordered_details], dtype=np.float64)
            * 255.0
        ),
        0.0,
        255.0,
    ).astype(np.uint8)
    detail_materials = np.asarray(
        [item[0].material_index for item in ordered_details], dtype=np.int32
    )
    priority_base = float(pool.priorities.max(initial=0.0))
    detail_priorities = priority_base + np.asarray(
        [item[2] for item in ordered_details], dtype=np.float64
    )
    local_spacing_caps = np.concatenate(
        (
            np.full(len(pool.positions), np.inf, dtype=np.float64),
            np.asarray([item[3] for item in ordered_details], dtype=np.float64),
        )
    )
    augmented = CandidatePool(
        positions=np.concatenate((pool.positions, detail_positions), axis=0),
        normals=np.concatenate((pool.normals, detail_normals), axis=0),
        colors=np.concatenate((pool.colors, detail_colors), axis=0),
        material_indices=np.concatenate(
            (pool.material_indices, detail_materials), axis=0
        ),
        priorities=np.concatenate((pool.priorities, detail_priorities), axis=0),
    )
    for value in (
        augmented.positions,
        augmented.normals,
        augmented.colors,
        augmented.material_indices,
        augmented.priorities,
    ):
        value.setflags(write=False)
    local_spacing_caps.setflags(write=False)
    return augmented, len(ordered_details), sample_count, local_spacing_caps


def _candidate_sources(
    pool: CandidatePool,
    torch: Any,
    local_spacing_caps: np.ndarray | None = None,
) -> tuple[Any, ...]:
    if local_spacing_caps is not None and (
        local_spacing_caps.shape != (len(pool.positions),)
        or np.isnan(local_spacing_caps).any()
        or (local_spacing_caps <= 0.0).any()
    ):
        raise TrainingError(
            "candidate_spacing_failed",
            "Candidate local spacing caps are invalid",
        )
    if len(pool.positions) == 1:
        spacing = np.asarray([1.0e-3], dtype=np.float64)
        if local_spacing_caps is not None:
            spacing = np.minimum(spacing, local_spacing_caps)
        return candidate_sources_from_pool(
            pool, spacing
        )
    try:
        from simple_knn._C import distCUDA2

        positions = torch.tensor(
            np.array(pool.positions, copy=True),
            device="cuda",
            dtype=torch.float32,
        ).contiguous()
        squared = distCUDA2(positions)
        spacings = (
            torch.sqrt(torch.clamp_min(squared, 1.0e-12)).detach().cpu().numpy()
        )
        if local_spacing_caps is not None:
            spacings = np.minimum(spacings, local_spacing_caps)
    except Exception as error:
        raise TrainingError(
            "candidate_spacing_failed",
            f"Unable to compute scalable candidate spacing: {error}",
            retryable=True,
        ) from error
    return candidate_sources_from_pool(pool, spacings)


def _build_render_cameras(
    dataset: GosmosDataset, extent: float, torch: Any
) -> tuple[Any, ...]:
    from utils.graphics_utils import getProjectionMatrix

    result = []
    for camera in dataset.cameras:
        expected_cx = camera.width * 0.5
        expected_cy = camera.height * 0.5
        if not math.isclose(camera.cx, expected_cx, abs_tol=1.0e-8) or not math.isclose(
            camera.cy, expected_cy, abs_tol=1.0e-8
        ):
            raise TrainingError(
                "camera_unsupported",
                "The native rasterizer requires centered PINHOLE principal points",
            )
        fov_x = 2.0 * math.atan(camera.width / (2.0 * camera.fx))
        fov_y = 2.0 * math.atan(camera.height / (2.0 * camera.fy))
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3, :3] = camera.rotation_rows.astype(np.float32)
        world_to_camera[:3, 3] = camera.translation.astype(np.float32)
        world_view = torch.tensor(world_to_camera, device="cuda").transpose(0, 1)
        distance = float(np.linalg.norm(camera.center_training_meters))
        far = max(10.0, distance + extent * 8.0)
        projection = (
            getProjectionMatrix(
                znear=max(1.0e-4, extent * 1.0e-5),
                zfar=far,
                fovX=fov_x,
                fovY=fov_y,
            )
            .transpose(0, 1)
            .cuda()
        )
        result.append(
            SimpleNamespace(
                uid=camera.index,
                image_name=f"view_{camera.index:06d}",
                image_width=camera.width,
                image_height=camera.height,
                FoVx=fov_x,
                FoVy=fov_y,
                world_view_transform=world_view,
                full_proj_transform=world_view @ projection,
                camera_center=world_view.inverse()[3, :3],
            )
        )
    return tuple(result)


def _target_from_view(
    view: Any, torch: Any, *, pin_memory: bool = False
) -> TargetMoments:

    def chw(value: np.ndarray) -> Any:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 2:
            array = array[..., None]
        if pin_memory:
            tensor = torch.empty(
                (array.shape[2], array.shape[0], array.shape[1]),
                dtype=torch.float32,
                pin_memory=True,
            )
            tensor.copy_(torch.from_numpy(array).permute(2, 0, 1))
            return tensor
        return torch.tensor(
            array.transpose(2, 0, 1),
            dtype=torch.float32,
        )

    return TargetMoments(
        color=chw(view.premultiplied_color),
        coverage=chw(view.coverage),
        inverse_depth=chw(view.premultiplied_inverse_depth),
        normal=chw(view.premultiplied_normal),
    )


def _move_target(
    target: TargetMoments, device: Any, *, non_blocking: bool = False
) -> TargetMoments:
    def move(value: Any | None) -> Any | None:
        if value is None:
            return None
        return value.to(device=device, non_blocking=non_blocking)

    return TargetMoments(
        color=move(target.color),
        coverage=move(target.coverage),
        inverse_depth=move(target.inverse_depth),
        normal=move(target.normal),
        boundary_mask=move(target.boundary_mask),
        depth_discontinuity_mask=move(target.depth_discontinuity_mask),
    )


def _target(
    dataset: GosmosDataset,
    camera_index: int,
    torch: Any,
    device: Any = "cuda",
) -> TargetMoments:
    return _move_target(
        _target_from_view(dataset.load_view(camera_index), torch), device
    )


class _TrainingTargetCache:
    _GPU_CACHE_FRACTION = 0.25
    _GPU_CACHE_LIMIT_BYTES = 8 * 1024**3

    def __init__(
        self,
        dataset: GosmosDataset,
        camera_indices: tuple[int, ...],
        torch: Any,
        device: Any,
        *,
        gpu_budget_bytes: int | None = None,
    ):
        self._torch = torch
        self._device = torch.device(device)
        if gpu_budget_bytes is None:
            if self._device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(self._device)
                gpu_budget_bytes = min(
                    int(free * self._GPU_CACHE_FRACTION),
                    self._GPU_CACHE_LIMIT_BYTES,
                )
            else:
                gpu_budget_bytes = 0
        self._packed_targets = None
        if self._device.type == "cuda" and hasattr(dataset, "load_packed_view"):
            first_packed = dataset.load_packed_view(camera_indices[0])
            logical_bytes = (
                int(first_packed.coverage.size)
                * 8
                * torch.tensor([], dtype=torch.float32).element_size()
                * len(camera_indices)
            )
            if logical_bytes > gpu_budget_bytes:
                self.decoded_bytes = logical_bytes
                self._source_views = None
                self._view_metadata = {}
                self._targets = None
                self._packed_targets = {}
                self._view_metadata[camera_indices[0]] = (
                    first_packed.record,
                    first_packed.camera,
                )
                packed_target = self._pack_view(
                    first_packed, torch
                )
                packed_bytes = self._packed_target_bytes(packed_target)
                self.resident_bytes = packed_bytes * len(camera_indices)
                self._packed_targets[camera_indices[0]] = packed_target
                del first_packed
                for index in camera_indices[1:]:
                    view = dataset.load_packed_view(index)
                    self._view_metadata[index] = (view.record, view.camera)
                    self._packed_targets[index] = self._pack_view(view, torch)
                self.strategy = "cpu_packed_mixed_precision"
                self.retained_source_view_count = 0
                return
        first_index = camera_indices[0]
        first_view = dataset.load_view(first_index)
        first_bytes = sum(
            int(value.nbytes)
            for value in (
                first_view.premultiplied_color,
                first_view.coverage,
                first_view.premultiplied_inverse_depth,
                first_view.premultiplied_normal,
            )
        )
        self.decoded_bytes = first_bytes * len(camera_indices)
        self.resident_bytes = self.decoded_bytes
        use_gpu = (
            self._device.type == "cuda"
            and self.decoded_bytes <= gpu_budget_bytes
        )
        if use_gpu:
            self._source_views = {first_index: first_view}
            self._targets = {
                first_index: _move_target(
                    _target_from_view(first_view, torch), self._device
                )
            }
            for index in camera_indices[1:]:
                view = dataset.load_view(index)
                self._source_views[index] = view
                self._targets[index] = _move_target(
                    _target_from_view(view, torch), self._device
                )
            self.strategy = "gpu_resident"
        else:
            pin_memory = self._device.type == "cuda"
            self._source_views = None
            self._view_metadata = {
                first_index: (
                    getattr(first_view, "record", None),
                    getattr(first_view, "camera", None),
                )
            }
            self._targets = {
                first_index: _target_from_view(
                    first_view, torch, pin_memory=pin_memory
                )
            }
            del first_view
            for index in camera_indices[1:]:
                view = dataset.load_view(index)
                self._view_metadata[index] = (
                    getattr(view, "record", None),
                    getattr(view, "camera", None),
                )
                self._targets[index] = _target_from_view(
                    view, torch, pin_memory=pin_memory
                )
            self.strategy = "cpu_resident"
        self.retained_source_view_count = (
            len(self._source_views) if self._source_views is not None else 0
        )

    @staticmethod
    def _pack_view(view: Any, torch: Any) -> Any:
        def pinned_chw(value: np.ndarray, dtype: Any) -> Any:
            array = np.asarray(value)
            if array.ndim == 2:
                array = array[..., None]
            if not array.flags.writeable:
                array.setflags(write=True)
            tensor = torch.empty(
                (array.shape[2], array.shape[0], array.shape[1]),
                dtype=dtype,
                pin_memory=True,
            )
            tensor.copy_(torch.from_numpy(array).permute(2, 0, 1))
            return tensor

        geometry = np.asarray(view.geometry, dtype=np.uint16)
        normal = np.right_shift(geometry[..., :3], 8).astype(np.uint8)
        return SimpleNamespace(
            color=pinned_chw(view.color, torch.uint16),
            coverage=pinned_chw(view.coverage, torch.uint16),
            normal=pinned_chw(normal, torch.uint8),
            inverse_depth=pinned_chw(geometry[..., 3], torch.uint16),
            inverse_depth_scale=float(view.record.inverse_depth_scale),
        )

    @staticmethod
    def _packed_target_bytes(target: Any) -> int:
        return sum(
            int(value.numel() * value.element_size())
            for value in (
                target.color,
                target.coverage,
                target.normal,
                target.inverse_depth,
            )
        )

    def get(self, camera_index: int) -> TargetMoments:
        if self._packed_targets is not None:
            packed = self._packed_targets[camera_index]
            unit = 1.0 / 65535.0
            color = packed.color.to(
                device=self._device,
                dtype=self._torch.float32,
                non_blocking=True,
            ).mul_(unit)
            coverage = packed.coverage.to(
                device=self._device,
                dtype=self._torch.float32,
                non_blocking=True,
            ).mul_(unit)
            normal = packed.normal.to(
                device=self._device,
                dtype=self._torch.float32,
                non_blocking=True,
            )
            normal.mul_(2.0 / 255.0).sub_(1.0)
            normal.mul_((coverage > 0.0).to(normal.dtype))
            inverse_depth = packed.inverse_depth.to(
                device=self._device,
                dtype=self._torch.float32,
                non_blocking=True,
            ).mul_(unit * packed.inverse_depth_scale)
            return TargetMoments(
                color=color,
                coverage=coverage,
                inverse_depth=inverse_depth,
                normal=normal,
            )
        target = self._targets[camera_index]
        if target.color.device == self._device:
            return target
        return _move_target(target, self._device, non_blocking=True)

    def source_view(self, camera_index: int) -> Any:
        if self._packed_targets is not None:
            record, camera = self._view_metadata[camera_index]
            packed = self._packed_targets[camera_index]
            unit = 1.0 / 65535.0
            coverage = packed.coverage[0].numpy().astype(np.float32) * unit
            normal = (
                packed.normal
                .permute(1, 2, 0)
                .numpy()
                .astype(np.float32)
                * (2.0 / 255.0)
                - 1.0
            )
            normal[coverage == 0.0] = 0.0
            return SimpleNamespace(
                record=record,
                camera=camera,
                premultiplied_color=(
                    packed.color.permute(1, 2, 0).numpy().astype(np.float32)
                    * unit
                ),
                coverage=coverage,
                premultiplied_inverse_depth=(
                    packed.inverse_depth[0].numpy().astype(np.float32)
                    * unit
                    * packed.inverse_depth_scale
                ),
                premultiplied_normal=normal,
            )
        if self._source_views is not None:
            return self._source_views[camera_index]
        record, camera = self._view_metadata[camera_index]
        target = self._targets[camera_index]
        return SimpleNamespace(
            record=record,
            camera=camera,
            premultiplied_color=target.color.permute(1, 2, 0).numpy(),
            coverage=target.coverage[0].numpy(),
            premultiplied_inverse_depth=target.inverse_depth[0].numpy(),
            premultiplied_normal=target.normal.permute(1, 2, 0).numpy(),
        )

    def release_source_views(self) -> None:
        if self._source_views is not None:
            self._source_views.clear()
            self.retained_source_view_count = 0


class _SurfaceBatchCache:
    def __init__(self, torch: Any):
        self._torch = torch
        self._closest_points = None
        self._reference_normals = None
        self._valid = None

    def invalidate(self) -> None:
        self._closest_points = None
        self._reference_normals = None
        self._valid = None

    def _rebuild(
        self, model: Any, metadata: tuple[GaussianMetadata, ...]
    ) -> None:
        if len(metadata) != int(model.get_xyz.shape[0]):
            raise TrainingError(
                "density_state_invalid", "Gaussian metadata row count changed"
            )
        device = model.get_xyz.device
        dtype = model.get_xyz.dtype
        self._closest_points = self._torch.tensor(
            [item.anchor.position for item in metadata],
            device=device,
            dtype=dtype,
        )
        self._reference_normals = self._torch.tensor(
            [item.anchor.normal for item in metadata],
            device=device,
            dtype=dtype,
        )
        self._valid = self._torch.ones(
            len(metadata), device=device, dtype=self._torch.bool
        )

    def get(
        self, model: Any, metadata: tuple[GaussianMetadata, ...]
    ) -> SurfaceBatch:
        if self._closest_points is None:
            self._rebuild(model, metadata)
        elif len(metadata) != int(model.get_xyz.shape[0]):
            raise TrainingError(
                "density_state_invalid", "Gaussian metadata row count changed"
            )
        return SurfaceBatch(
            centers=model.get_xyz,
            scales=model.get_scaling,
            rotations=model.get_rotation,
            closest_points=self._closest_points,
            reference_normals=self._reference_normals,
            valid=self._valid,
        )


def _surface_batch(
    model: Any, metadata: tuple[GaussianMetadata, ...], torch: Any
) -> SurfaceBatch:
    return _SurfaceBatchCache(torch).get(model, metadata)


def _density_cycle_update_indices(
    profile: ExactGeometrySupervisionProfile,
    total_updates: int,
    train_view_count: int,
) -> tuple[int, ...]:
    if train_view_count < 1:
        raise TrainingError("training_plan_invalid", "Training views are empty")
    cycle_updates = []
    epoch_start = None
    for update in range(total_updates):
        phase = profile.phase_for_update(update, total_updates)
        if not phase.allows_net_densification:
            epoch_start = None
            continue
        if epoch_start is None:
            epoch_start = update
        if update - epoch_start + 1 == train_view_count:
            cycle_updates.append(update)
            epoch_start = update + 1
    return tuple(cycle_updates)


def _density_evidence_update_indices(
    profile: ExactGeometrySupervisionProfile,
    total_updates: int,
    train_view_count: int,
    *,
    max_views_per_cycle: int = 16,
) -> tuple[int, ...]:
    if max_views_per_cycle < 3:
        raise TrainingError(
            "training_plan_invalid", "Density evidence requires three views"
        )
    cycle_updates = _density_cycle_update_indices(
        profile, total_updates, train_view_count
    )

    evidence_updates = []
    sample_count = min(train_view_count, max_views_per_cycle)
    previous_cycle = -1
    for cycle_update in cycle_updates:
        start = max(previous_cycle + 1, cycle_update - train_view_count + 1)
        count = cycle_update - start + 1
        if count <= sample_count:
            evidence_updates.extend(range(start, cycle_update + 1))
        else:
            evidence_updates.extend(
                start + index * (count - 1) // (sample_count - 1)
                for index in range(sample_count)
            )
        previous_cycle = cycle_update
    return tuple(evidence_updates)


def _density_demand_update_indices(
    profile: ExactGeometrySupervisionProfile,
    total_updates: int,
    train_view_count: int,
    *,
    max_views_per_cycle: int = 8,
) -> tuple[int, ...]:
    if max_views_per_cycle < 2:
        raise TrainingError(
            "training_plan_invalid", "Surface demand sampling requires two views"
        )
    cycle_updates = _density_cycle_update_indices(
        profile, total_updates, train_view_count
    )
    sample_count = min(train_view_count, max_views_per_cycle)
    result = []
    previous_cycle = -1
    for cycle_update in cycle_updates:
        start = max(previous_cycle + 1, cycle_update - train_view_count + 1)
        count = cycle_update - start + 1
        if count <= sample_count:
            result.extend(range(start, cycle_update + 1))
        else:
            result.extend(
                start + index * (count - 1) // (sample_count - 1)
                for index in range(sample_count)
            )
        previous_cycle = cycle_update
    return tuple(result)


def _density_stage_timings(
    *,
    density_started: float,
    aggregate_finished: float,
    planning_started: float,
    plan_finished: float,
    apply_finished: float,
    snapshot_seconds: float,
    window_seconds: float,
) -> dict[str, float]:
    return {
        "snapshot_seconds": snapshot_seconds,
        "aggregate_seconds": aggregate_finished - density_started,
        "window_seconds": window_seconds,
        "plan_seconds": plan_finished - planning_started,
        "apply_seconds": apply_finished - plan_finished,
    }


class _SurfaceDemandAccumulator:
    _TERM_CHANNELS = {
        TERM_RGB_L1: CHANNEL_RGB,
        TERM_COVERAGE: CHANNEL_COVERAGE,
        TERM_DEPTH_MOMENT: CHANNEL_DEPTH,
        TERM_NORMAL_MOMENT: CHANNEL_NORMAL,
    }
    _CHANNEL_ORDER = (
        CHANNEL_COVERAGE,
        CHANNEL_DEPTH,
        CHANNEL_NORMAL,
        CHANNEL_RGB,
    )
    _SAMPLING_CHANNEL_ORDER = (
        CHANNEL_RGB,
        CHANNEL_COVERAGE,
        CHANNEL_DEPTH,
        CHANNEL_NORMAL,
    )
    _SAMPLING_CHANNEL_WEIGHTS = {
        CHANNEL_RGB: 3,
        CHANNEL_COVERAGE: 1,
        CHANNEL_DEPTH: 1,
        CHANNEL_NORMAL: 1,
    }
    _RGB_NMS_RADIUS = 1

    def __init__(
        self,
        torch: Any,
        *,
        max_per_view: int = 256,
        nms_radius: int = 4,
        barycentric_bins: int = 4096,
        minimum_views: int = 1,
        score_threshold: float = 0.05,
    ):
        if (
            max_per_view < 1
            or nms_radius < 0
            or barycentric_bins < 1
            or minimum_views < 1
            or not math.isfinite(score_threshold)
            or score_threshold <= 0.0
        ):
            raise ValueError("Surface Demand accumulator settings are invalid")
        self._torch = torch
        self._max_per_view = max_per_view
        self._nms_radius = nms_radius
        self._barycentric_bins = barycentric_bins
        self._minimum_views = minimum_views
        self._score_threshold = score_threshold
        self._pending: dict[str, dict[str, Any]] = {}
        self._history: dict[str, tuple[int, int]] = {}
        self._cycle = 0

    def _source_id(self, query: Any) -> str:
        bins = tuple(
            int(round(float(value) * self._barycentric_bins))
            for value in query.barycentric
        )
        return (
            f"surface-demand/v1:{int(query.triangle_index)}:"
            f"{bins[0]}:{bins[1]}:{bins[2]}"
        )

    def _top_indices(
        self,
        score_plane: Any,
        valid_plane: Any,
        limit: int,
        nms_radius: int | None = None,
    ) -> list[int]:
        if limit <= 0:
            return []
        radius = self._nms_radius if nms_radius is None else nms_radius
        if radius > 0:
            pooled = self._torch.nn.functional.max_pool2d(
                score_plane[None, None],
                kernel_size=2 * radius + 1,
                stride=1,
                padding=radius,
            )[0, 0]
            eligible = score_plane >= pooled
        else:
            eligible = self._torch.ones_like(valid_plane)
        eligible &= valid_plane & (score_plane >= self._score_threshold)
        eligible_count = int(eligible.sum().item())
        if eligible_count == 0:
            return []
        flat_score = self._torch.where(
            eligible,
            score_plane,
            self._torch.full_like(score_plane, -self._torch.inf),
        ).reshape(-1)
        count = min(limit, eligible_count)
        return (
            self._torch.topk(flat_score, count, sorted=True)
            .indices.detach()
            .cpu()
            .tolist()
        )

    def _sampling_limits(self, channel_names: list[str]) -> dict[str, int]:
        limits = {name: 0 for name in channel_names}
        if self._max_per_view <= len(channel_names):
            for name in channel_names[: self._max_per_view]:
                limits[name] = 1
            return limits
        for name in channel_names:
            limits[name] = 1
        remaining = self._max_per_view - len(channel_names)
        total_weight = sum(self._SAMPLING_CHANNEL_WEIGHTS[name] for name in channel_names)
        extra_weights = {
            name: max(
                0,
                self._max_per_view * self._SAMPLING_CHANNEL_WEIGHTS[name]
                - total_weight,
            )
            for name in channel_names
        }
        total_extra_weight = sum(extra_weights.values())
        if total_extra_weight == 0:
            return limits
        fractional = []
        assigned = 0
        for order, name in enumerate(channel_names):
            weighted = remaining * extra_weights[name]
            quotient, remainder = divmod(weighted, total_extra_weight)
            limits[name] += quotient
            assigned += quotient
            fractional.append((-remainder, order, name))
        for _, _, name in sorted(fractional)[: remaining - assigned]:
            limits[name] += 1
        return limits

    def add(
        self,
        target: TargetMoments,
        evidence: Any,
        camera: Any,
        surface_query: Any,
        camera_index: int,
    ) -> None:
        channels = {
            self._TERM_CHANNELS[channel.name]: channel
            for channel in evidence.pixel_channels
            if channel.name in self._TERM_CHANNELS
        }
        if not channels:
            return
        foreground = target.coverage > 0.0
        score = self._torch.zeros_like(target.coverage)
        for channel in channels.values():
            valid = channel.valid & foreground
            score = self._torch.maximum(
                score,
                self._torch.where(valid, channel.values, self._torch.zeros_like(score)),
            )
        score_plane = score[0]
        foreground_plane = foreground[0]
        sampling_channel_names = [
            name for name in self._SAMPLING_CHANNEL_ORDER if name in channels
        ]
        sampling_limits = self._sampling_limits(sampling_channel_names)
        selected_indices: set[int] = set()
        for channel_name in sampling_channel_names:
            channel = channels[channel_name]
            channel_valid = channel.valid[0] & foreground_plane
            channel_score = self._torch.where(
                channel_valid,
                channel.values[0],
                self._torch.zeros_like(score_plane),
            )
            selected_indices.update(
                self._top_indices(
                    channel_score,
                    channel_valid,
                    sampling_limits[channel_name],
                    nms_radius=(
                        min(self._nms_radius, self._RGB_NMS_RADIUS)
                        if channel_name == CHANNEL_RGB
                        else self._nms_radius
                    ),
                )
            )
        for flat_index in self._top_indices(
            score_plane,
            foreground_plane,
            self._max_per_view,
        ):
            selected_indices.add(flat_index)
            if len(selected_indices) >= self._max_per_view:
                break
        if not selected_indices:
            return
        selected_index = self._torch.tensor(
            sorted(selected_indices),
            device=score_plane.device,
            dtype=self._torch.int64,
        )
        selected_score_values = score_plane.reshape(-1).index_select(
            0, selected_index
        ).detach().cpu().tolist()
        selected_index_values = selected_index.detach().cpu().tolist()
        width = int(score_plane.shape[1])
        ranked = sorted(
            zip(selected_score_values, selected_index_values),
            key=lambda item: (-item[0], item[1]),
        )
        ranked_index = self._torch.tensor(
            [flat_index for _, flat_index in ranked],
            device=score_plane.device,
            dtype=self._torch.int64,
        )
        channel_items = tuple(channels.items())
        sample_rows = [
            target.coverage.reshape(1, -1),
            target.inverse_depth.reshape(1, -1),
            target.color.reshape(3, -1),
        ]
        for _, channel in channel_items:
            sample_rows.extend(
                (
                    channel.valid.reshape(1, -1).to(target.color.dtype),
                    channel.values.reshape(1, -1),
                )
            )
        samples = (
            self._torch.cat(sample_rows, dim=0)
            .index_select(1, ranked_index)
            .detach()
            .cpu()
            .numpy()
        )
        coverage_values = samples[0]
        inverse_depth_values = samples[1] / np.maximum(
            coverage_values, 1.0e-12
        )
        valid_samples = np.flatnonzero(
            np.isfinite(inverse_depth_values) & (inverse_depth_values > 0.0)
        )
        if len(valid_samples) == 0:
            return
        depths = 1.0 / inverse_depth_values[valid_samples]
        flat_indices = np.asarray(
            [ranked[index][1] for index in valid_samples], dtype=np.int64
        )
        pixel_y, pixel_x = np.divmod(flat_indices, width)
        camera_points = np.column_stack(
            (
                (pixel_x + 0.5 - camera.cx) * depths / camera.fx,
                (pixel_y + 0.5 - camera.cy) * depths / camera.fy,
                depths,
            )
        )
        world_points = (
            camera.rotation_rows.T
            @ (camera_points - camera.translation).T
        ).T
        if hasattr(surface_query, "nearest_batch_accelerated"):
            queries = surface_query.nearest_batch_accelerated(
                world_points,
                self._torch,
                device=target.color.device,
            )
        elif hasattr(surface_query, "nearest_batch"):
            queries = surface_query.nearest_batch(world_points)
        else:
            queries = tuple(surface_query.nearest(point) for point in world_points)

        for sample_index, depth, query in zip(valid_samples, depths, queries):
            residual_score, _ = ranked[int(sample_index)]
            coverage = float(coverage_values[sample_index])
            source_id = self._source_id(query)
            conditional_color = samples[2:5, sample_index] / max(
                coverage, 1.0e-12
            )
            source = CandidateSource(
                source_id=source_id,
                position=tuple(float(value) for value in query.closest_point),
                normal=tuple(float(value) for value in query.reference_normal),
                tangent=None,
                base_color=tuple(
                    float(value) for value in np.clip(conditional_color, 0.0, 1.0)
                ),
                material_index=int(query.material_index),
                priority=float(residual_score),
                valid=True,
                local_spacing_meters=float(
                    max(
                        depth / float(camera.fx),
                        depth / float(camera.fy),
                        1.0e-6,
                    )
                ),
            )
            pending = self._pending.setdefault(
                source_id,
                {
                    "source": source,
                    "views": set(),
                    "channels": {},
                    "color_sum": np.zeros(3, dtype=np.float64),
                    "color_support": 0,
                },
            )
            if source.priority > pending["source"].priority:
                pending["source"] = source
            pending["color_sum"] += np.asarray(source.base_color, dtype=np.float64)
            pending["color_support"] += 1
            pending["views"].add(int(camera_index))
            channel_offset = 5
            for channel_name, _ in channel_items:
                valid = samples[channel_offset, sample_index] > 0.5
                value = float(samples[channel_offset + 1, sample_index])
                channel_offset += 2
                if not valid:
                    continue
                total, support = pending["channels"].get(channel_name, (0.0, 0))
                pending["channels"][channel_name] = (total + value, support + 1)

    def finish_cycle(self) -> tuple[SurfaceDemand, ...]:
        demands = []
        for source_id in sorted(self._pending):
            pending = self._pending[source_id]
            if len(pending["views"]) < self._minimum_views:
                continue
            last_cycle, previous_persistence = self._history.get(
                source_id, (-2, 0)
            )
            persistence = (
                previous_persistence + 1
                if last_cycle == self._cycle - 1
                else 1
            )
            self._history[source_id] = (self._cycle, persistence)
            source = pending["source"]
            if pending["color_support"] > 0:
                source = replace(
                    source,
                    base_color=tuple(
                        float(value)
                        for value in np.clip(
                            pending["color_sum"] / pending["color_support"],
                            0.0,
                            1.0,
                        )
                    ),
                )
            samples = []
            for channel_name in self._CHANNEL_ORDER:
                total, support = pending["channels"].get(channel_name, (0.0, 0))
                samples.append(
                    (
                        channel_name,
                        SignalSample(total / support if support else 0.0, support),
                    )
                )
            demands.append(
                SurfaceDemand(
                    source=source,
                    persistence_cycles=persistence,
                    channels=tuple(samples),
                )
            )
        self._pending.clear()
        self._history = {
            source_id: state
            for source_id, state in self._history.items()
            if state[0] >= self._cycle - 1
        }
        self._cycle += 1
        return tuple(demands)


def _render_moments(rendered: dict[str, Any]) -> RenderMoments:
    return RenderMoments(
        color=rendered["render"],
        alpha=rendered["alpha"],
        inverse_depth=rendered["inverse_depth_moment"],
        normal=rendered["normal_moment"],
        inverse_depth_squared=rendered["inverse_depth_second_moment"],
    )


def _attribution(rendered: dict[str, Any]) -> RasterAttribution:
    value = rendered["attribution"]
    return RasterAttribution(
        visibility=value["visibility"],
        contribution=value["contribution"],
        projected_footprint=value["projected_footprint"],
        means2d=value["means2D"],
    )


def _diagnostic_value(result: SupervisionResult, name: str) -> SignalSample:
    diagnostic = result.diagnostic(name)
    return SignalSample(float(diagnostic.value.item()), diagnostic.support_count)


def _observations(
    result: SupervisionResult,
    metadata: tuple[GaussianMetadata, ...],
    camera_index: int,
) -> tuple[GaussianObservation, ...]:
    gaussian = result.evidence.gaussian
    pressure = gaussian.optimization_pressure().cpu().numpy()
    visibility = gaussian.visibility.cpu().numpy()
    contribution = gaussian.contribution.cpu().numpy()
    footprint = gaussian.projected_footprint.cpu().numpy()
    hard_shell = gaussian.hard_shell_eligible.cpu().numpy()
    surface_distance = gaussian.surface_distance_meters.cpu().numpy()
    evidence_terms = {channel.name for channel in result.evidence.pixel_channels}

    def evidence_value(term: str) -> SignalSample:
        if term not in evidence_terms:
            return SignalSample(0.0, 0)
        return _diagnostic_value(result, term)

    channels = (
        ("rgb", evidence_value("rgb_l1")),
        ("coverage", evidence_value("coverage")),
        ("depth", evidence_value("depth_moment")),
        ("normal", evidence_value("normal_moment")),
    )
    observations = []
    for index, item in enumerate(metadata):
        row_channels = channels + (
            ("shell", SignalSample(float(surface_distance[index]), 1)),
            ("free_space", evidence_value("free_space")),
            ("optimization_pressure", SignalSample(float(pressure[index]), 1)),
        )
        observations.append(
            GaussianObservation(
                view_id=f"view_{camera_index:06d}",
                stratum="silhouette" if camera_index % 2 else "global",
                stable_id=item.stable_id,
                visible=bool(visibility[index]),
                contribution=float(contribution[index]),
                projected_footprint=float(footprint[index]),
                hard_shell_eligible=bool(hard_shell[index]),
                invalid=False,
                redundant=False,
                free_space_cycles=0,
                hard_shell_cycles=0,
                low_utility_cycles=0,
                channels=row_channels,
            )
        )
    return tuple(observations)


class _DensityEvidenceAccumulator:
    _DIAGNOSTIC_TERMS = (
        (CHANNEL_RGB, "rgb_l1"),
        (CHANNEL_COVERAGE, "coverage"),
        (CHANNEL_DEPTH, "depth_moment"),
        (CHANNEL_NORMAL, "normal_moment"),
        (CHANNEL_FREE_SPACE, "free_space"),
    )

    def __init__(self, torch: Any):
        self._torch = torch
        self._records: list[dict[str, Any]] = []

    def add(self, result: SupervisionResult, camera_index: int) -> None:
        if result.evidence is None:
            raise TrainingError(
                "density_evidence_missing", "Supervision evidence was not collected"
            )
        gaussian = result.evidence.gaussian
        evidence_terms = {
            channel.name for channel in result.evidence.pixel_channels
        }
        diagnostics = []
        channels = []
        for channel, term in self._DIAGNOSTIC_TERMS:
            if term not in evidence_terms:
                channels.append((channel, SignalSample(0.0, 0)))
                continue
            diagnostic = result.diagnostic(term)
            diagnostics.append((channel, diagnostic))
        values = (
            self._torch.stack(
                [diagnostic.value for _, diagnostic in diagnostics]
            )
            .detach()
            .cpu()
            .tolist()
            if diagnostics
            else []
        )
        channels.extend(
            (
                channel,
                SignalSample(float(value), diagnostic.support_count),
            )
            for value, (channel, diagnostic) in zip(values, diagnostics)
        )
        self._records.append(
            {
                "camera_index": camera_index,
                "stratum": "silhouette" if camera_index % 2 else "global",
                "visibility": gaussian.visibility.detach(),
                "contribution": gaussian.contribution.detach(),
                "projected_footprint": gaussian.projected_footprint.detach(),
                "hard_shell_eligible": gaussian.hard_shell_eligible.detach(),
                "surface_distance": gaussian.surface_distance_meters.detach(),
                "pressure": gaussian.optimization_pressure(),
                "channels": dict(channels),
            }
        )

    def aggregate(
        self, metadata: tuple[GaussianMetadata, ...]
    ) -> tuple[AggregatedGaussianEvidence, ...]:
        if not self._records:
            raise TrainingError(
                "density_evidence_missing", "Density cycle has no evidence"
            )
        count = len(metadata)
        for record in self._records:
            if record["visibility"].shape != (count,):
                raise TrainingError(
                    "density_state_invalid", "Density evidence row count changed"
                )

        visibility = self._torch.stack(
            [record["visibility"] for record in self._records]
        )
        visible_weights = visibility.to(self._records[0]["contribution"].dtype)
        visible_count = visible_weights.sum(dim=0).clamp_min(1.0)
        contribution = (
            self._torch.stack(
                [record["contribution"] for record in self._records]
            )
            * visible_weights
        ).sum(dim=0) / visible_count
        footprint = (
            self._torch.stack(
                [record["projected_footprint"] for record in self._records]
            )
            * visible_weights
        ).sum(dim=0) / visible_count
        surface_distance = self._torch.stack(
            [record["surface_distance"] for record in self._records]
        ).mean(dim=0)
        pressure = (
            self._torch.stack([record["pressure"] for record in self._records])
            * visible_weights
        ).sum(dim=0) / visible_count
        hard_shell = self._torch.stack(
            [record["hard_shell_eligible"] for record in self._records]
        ).all(dim=0)
        compact = (
            self._torch.stack(
                (contribution, footprint, surface_distance, pressure), dim=1
            )
            .detach()
            .cpu()
            .numpy()
        )
        hard_shell_values = hard_shell.detach().cpu().numpy()

        global_samples = {}
        for channel, _ in self._DIAGNOSTIC_TERMS:
            samples = [record["channels"][channel] for record in self._records]
            support = sum(sample.support_count for sample in samples)
            value = (
                math.fsum(
                    sample.value * sample.support_count for sample in samples
                )
                / support
                if support
                else 0.0
            )
            global_samples[channel] = SignalSample(value, support)

        view_count = len(self._records)
        strata = tuple(sorted({record["stratum"] for record in self._records}))
        result = []
        for index, item in enumerate(metadata):
            result.append(
                AggregatedGaussianEvidence(
                    stable_id=item.stable_id,
                    view_count=view_count,
                    strata=strata,
                    contribution=float(compact[index, 0]),
                    projected_footprint=float(compact[index, 1]),
                    hard_shell_eligible=bool(hard_shell_values[index]),
                    invalid=False,
                    redundant=False,
                    free_space_cycles=0,
                    hard_shell_cycles=0,
                    low_utility_cycles=0,
                    channels=(
                        (CHANNEL_RGB, global_samples[CHANNEL_RGB]),
                        (CHANNEL_COVERAGE, global_samples[CHANNEL_COVERAGE]),
                        (CHANNEL_DEPTH, global_samples[CHANNEL_DEPTH]),
                        (CHANNEL_NORMAL, global_samples[CHANNEL_NORMAL]),
                        (
                            CHANNEL_SHELL,
                            SignalSample(float(compact[index, 2]), view_count),
                        ),
                        (CHANNEL_FREE_SPACE, global_samples[CHANNEL_FREE_SPACE]),
                        (
                            CHANNEL_PRESSURE,
                            SignalSample(float(compact[index, 3]), view_count),
                        ),
                    ),
                )
            )
        return tuple(result)

    def aggregate_compact(
        self, metadata: tuple[GaussianMetadata, ...]
    ) -> CompactAggregatedEvidence:
        if not self._records:
            raise TrainingError(
                "density_evidence_missing", "Density cycle has no evidence"
            )
        count = len(metadata)
        for record in self._records:
            if record["visibility"].shape != (count,):
                raise TrainingError(
                    "density_state_invalid", "Density evidence row count changed"
                )
        visibility = self._torch.stack(
            [record["visibility"] for record in self._records]
        )
        visible_weights = visibility.to(self._records[0]["contribution"].dtype)
        visible_count = visible_weights.sum(dim=0).clamp_min(1.0)
        contribution = (
            self._torch.stack(
                [record["contribution"] for record in self._records]
            )
            * visible_weights
        ).sum(dim=0) / visible_count
        footprint = (
            self._torch.stack(
                [record["projected_footprint"] for record in self._records]
            )
            * visible_weights
        ).sum(dim=0) / visible_count
        pressure = (
            self._torch.stack([record["pressure"] for record in self._records])
            * visible_weights
        ).sum(dim=0) / visible_count
        compact = (
            self._torch.stack((contribution, footprint, pressure), dim=1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        return CompactAggregatedEvidence(
            view_count=len(self._records),
            strata=tuple(
                sorted({record["stratum"] for record in self._records})
            ),
            contribution=compact[:, 0],
            projected_footprint=compact[:, 1],
            pressure=compact[:, 2],
        )

    def clear(self) -> None:
        self._records.clear()


def _compatibility(
    document: dict[str, Any],
    dataset: GosmosDataset,
    profile_fingerprint: str,
    density_fingerprint: str,
    initialization: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "dataset_sha256": dataset.dataset_sha256,
        "trainer_fingerprint": document["trainer_fingerprint"],
        "supervision_fingerprint": profile_fingerprint,
        "density_fingerprint": density_fingerprint,
        "initialization": initialization,
        "seed": document["training"]["seed"],
        "fixed_updates": document["training"]["fixed_updates"],
        "budget": document["training"]["budget"],
    }


def _save_checkpoint(
    path: Path,
    model: Any,
    metadata: tuple[GaussianMetadata, ...],
    update: int,
    compatibility: dict[str, Any],
    peak_gaussians: int,
    final_loss: float,
    appearance_reference_colors: Any,
    torch: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": TRAINING_CHECKPOINT_PAYLOAD,
        "compatibility": compatibility,
        "compatibility_sha256": sha256_json(compatibility),
        "update": update,
        "model": model.capture(),
        "metadata": metadata,
        "appearance_reference_colors": appearance_reference_colors.detach().cpu(),
        "exposure": model._exposure.detach(),
        "exposure_mapping": dict(model.exposure_mapping),
        "peak_gaussians": peak_gaussians,
        "final_loss": final_loss,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.random.get_rng_state(),
        "cuda_random_state": torch.cuda.get_rng_state_all(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path,
    model: Any,
    camera_infos: tuple[Any, ...],
    training_arguments: SimpleNamespace,
    compatibility: dict[str, Any],
    total_updates: int,
    torch: Any,
) -> tuple[tuple[GaussianMetadata, ...], int, int, float, Any]:
    if not path.is_file():
        raise TrainingError("checkpoint_missing", f"Checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cuda", weights_only=False)
    except Exception as error:
        raise TrainingError(
            "checkpoint_invalid", f"Unable to read checkpoint: {error}"
        ) from error
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != TRAINING_CHECKPOINT_PAYLOAD
    ):
        raise TrainingError(
            "checkpoint_invalid", "Checkpoint payload schema is invalid"
        )
    if (
        payload.get("compatibility_sha256") != sha256_json(compatibility)
        or payload.get("compatibility") != compatibility
    ):
        raise TrainingError(
            "checkpoint_incompatible",
            "Checkpoint fingerprints do not match the request",
        )
    update = payload.get("update")
    if (
        isinstance(update, bool)
        or not isinstance(update, int)
        or not 0 <= update <= total_updates
    ):
        raise TrainingError("checkpoint_invalid", "Checkpoint update is invalid")
    metadata = payload.get("metadata")
    if not isinstance(metadata, tuple) or not all(
        isinstance(item, GaussianMetadata) for item in metadata
    ):
        raise TrainingError("checkpoint_invalid", "Checkpoint metadata is invalid")
    exposure = payload.get("exposure")
    if not isinstance(exposure, torch.Tensor) or exposure.shape != (
        len(camera_infos),
        3,
        4,
    ):
        raise TrainingError(
            "checkpoint_invalid", "Checkpoint exposure state is invalid"
        )
    model._exposure = torch.nn.Parameter(exposure.cuda().requires_grad_(True))
    model.exposure_mapping = dict(payload.get("exposure_mapping", {}))
    model.pretrained_exposures = None
    try:
        model.restore(payload["model"], training_arguments)
        random.setstate(payload["python_random_state"])
        np.random.set_state(payload["numpy_random_state"])
        torch.random.set_rng_state(payload["torch_random_state"].cpu())
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in payload["cuda_random_state"]]
        )
    except Exception as error:
        raise TrainingError(
            "checkpoint_invalid", f"Unable to restore checkpoint state: {error}"
        ) from error
    appearance_reference_colors = payload.get("appearance_reference_colors")
    if appearance_reference_colors is None:
        appearance_reference_colors = (
            model.get_features_dc[:, 0, :].detach() * _SH_C0 + 0.5
        ).clamp(0.0, 1.0)
    elif (
        not isinstance(appearance_reference_colors, torch.Tensor)
        or appearance_reference_colors.shape != (len(metadata), 3)
        or not torch.isfinite(appearance_reference_colors).all().item()
        or (appearance_reference_colors < 0.0).any().item()
        or (appearance_reference_colors > 1.0).any().item()
    ):
        raise TrainingError(
            "checkpoint_invalid", "Checkpoint appearance reference is invalid"
        )
    else:
        appearance_reference_colors = appearance_reference_colors.cuda()
    return (
        metadata,
        update,
        int(payload.get("peak_gaussians", len(metadata))),
        float(payload.get("final_loss", math.nan)),
        appearance_reference_colors,
    )


def _write_ply(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.ply")
    model.save_ply(str(temporary))
    os.replace(temporary, path)


def validate_standard_ply(path: Path, target: int, peak: int) -> int:
    try:
        from plyfile import PlyData

        ply = PlyData.read(path)
    except Exception as error:
        raise TrainingError(
            "output_ply_invalid", f"Unable to read output PLY: {error}"
        ) from error
    if not ply.elements or ply.elements[0].name != "vertex":
        raise TrainingError("output_ply_invalid", "PLY has no vertex element")
    vertex = ply.elements[0]
    names = {property_value.name for property_value in vertex.properties}
    required = {
        "x",
        "y",
        "z",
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
    }
    if not required.issubset(names):
        raise TrainingError(
            "output_ply_invalid", "PLY is missing standard 3DGS attributes"
        )
    count = int(vertex.count)
    if count < 1 or count > target or count > peak:
        raise TrainingError(
            "budget_violation", "Output Gaussian count violates the Budget Envelope"
        )
    for name in names:
        values = np.asarray(vertex.data[name])
        if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
            raise TrainingError(
                "output_ply_invalid", f"PLY attribute {name} contains non-finite values"
            )
    return count


def execute_training(
    document: dict[str, Any],
    dataset: GosmosDataset,
    capabilities: dict[str, Any],
    writer: EventWriter,
) -> TrainingSummary:
    if document["output"]["profile"] != OUTPUT_PROFILE:
        raise ContractError("unsupported_capability", "Unsupported output profile")
    environment = capabilities.get("environment", {})
    if not capabilities.get("ready") or not environment.get("cuda_available"):
        raise TrainingError(
            "environment_not_ready",
            "CUDA Trainer environment is not ready",
            retryable=True,
        )

    resource_collector = TrainingResourceCollector()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch

        from gaussian_renderer import render
        from scene.gaussian_model import GaussianModel

        from .density_torch import (
            apply_compact_plan_to_gaussian_model,
            apply_plan_to_gaussian_model,
            install_initial_snapshot,
            snapshot_from_gaussian_model,
        )
    except Exception as error:
        raise TrainingError(
            "trainer_import_failed",
            f"Unable to import Trainer runtime: {error}",
            retryable=True,
        ) from error

    training = document["training"]
    total_updates = int(training["fixed_updates"])
    if total_updates < 3:
        raise TrainingError(
            "training_plan_invalid", "Exact supervision requires at least three updates"
        )
    target_budget = int(training["budget"]["target"])
    peak_budget = int(training["budget"]["peak"])
    budget = BudgetEnvelope(target_budget, peak_budget)
    seed = int(training["seed"])
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        resource_collector.initialize(torch)
    except ResourceCollectionError as error:
        raise TrainingError("resource_collection_failed", str(error)) from error

    extent = _asset_extent(dataset)
    profile: ExactGeometrySupervisionProfile = load_supervision_profile(
        training["supervision_profile"],
        float(training["surface_shell_tolerance_multiplier"]),
    )
    profile.validate_capabilities(capabilities)
    density = load_density_policy(training["density_policy"])
    try:
        seed_set = load_seed_set(
            document.get("extensions", {}), dataset, target_budget
        )
    except SeedSetError as error:
        raise TrainingError(error.code, str(error)) from error
    initialization_compatibility = (
        seed_set.compatibility()
        if seed_set is not None
        else {
            "schema": "gosmos-dataset-candidate-initialization/v1",
            "dataset_sha256": dataset.dataset_sha256,
            "target_count": target_budget,
            "texture_detail_strategy": (
                "exact_basecolor_depth_gradient_surface_seeds_v1"
            ),
        }
    )
    if seed_set is not None:
        writer.emit(
            "lifecycle",
            {
                "state": "seed_set_validated",
                "strategy": seed_set.strategy,
                "seed_set_sha256": seed_set.fingerprint,
                "payload_profile": seed_set.payload_profile,
                "gaussians": seed_set.target_count,
            },
        )
    profile_fingerprint = profile.fingerprint(extent, total_updates)
    compatibility = _compatibility(
        document,
        dataset,
        profile_fingerprint,
        density.fingerprint,
        initialization_compatibility,
    )
    cameras = _build_render_cameras(dataset, extent, torch)
    train_indices = tuple(
        view.camera_index for view in dataset.views if view.split == "train"
    )
    if not train_indices:
        train_indices = tuple(range(len(dataset.views)))
    target_cache = _TrainingTargetCache(
        dataset, train_indices, torch, torch.device("cuda")
    )
    writer.emit(
        "lifecycle",
        {
            "state": "targets_cached",
            "strategy": target_cache.strategy,
            "decoded_bytes": target_cache.decoded_bytes,
            "resident_bytes": target_cache.resident_bytes,
            "views": len(train_indices),
        },
    )
    arguments = _training_arguments(total_updates)
    model = GaussianModel(BASECOLOR_SH_DEGREE, optimizer_type="default")
    resume = document["resume"]["checkpoint"]
    reference_colors_by_source: dict[str, tuple[float, ...]] = {}
    if resume is None:
        if seed_set is None or seed_set.candidates is not None:
            source_pool = (
                dataset.candidates
                if seed_set is None
                else attach_candidates_to_surface(seed_set.candidates, dataset)
            )
            (
                source_pool,
                texture_detail_candidates,
                texture_detail_views,
                local_spacing_caps,
            ) = _texture_detail_augmented_pool(
                dataset,
                target_cache.source_view,
                source_pool,
                torch,
            )
            writer.emit(
                "lifecycle",
                {
                    "state": "texture_detail_candidates_initialized",
                    "strategy": "exact_basecolor_depth_gradient_surface_seeds_v1",
                    "candidates": texture_detail_candidates,
                    "sampled_train_views": texture_detail_views,
                },
            )
            appearance_pool, observed_candidates, appearance_views = (
                _appearance_initialized_pool(
                    dataset, target_cache.source_view, source_pool
                )
            )
            writer.emit(
                "lifecycle",
                {
                    "state": "appearance_initialized",
                    "strategy": (
                        "DatasetCandidates" if seed_set is None else seed_set.strategy
                    ),
                    "observed_candidates": observed_candidates,
                    "fallback_candidates": len(appearance_pool.positions)
                    - observed_candidates,
                    "train_views": appearance_views,
                },
            )
            initial_sources = _candidate_sources(
                appearance_pool, torch, local_spacing_caps
            )
            reference_colors_by_source = _reference_color_map(initial_sources)
            initial = density.initialize(
                initial_sources, budget, max_sh_degree=BASECOLOR_SH_DEGREE
            )
            if seed_set is not None:
                initial = attach_snapshot_to_surface(initial, dataset)
        else:
            if seed_set.snapshot is None:
                raise TrainingError(
                    "seed_set_payload_invalid", "SeedSet has no initialization payload"
                )
            initial = seed_set.snapshot
            writer.emit(
                "lifecycle",
                {
                    "state": "seed_set_loaded",
                    "strategy": seed_set.strategy,
                    "seed_set_sha256": seed_set.fingerprint,
                    "payload_profile": seed_set.payload_profile,
                    "gaussians": len(initial.gaussians),
                },
            )
        if seed_set is not None and len(initial.gaussians) != target_budget:
            raise TrainingError(
                "seed_set_count_mismatch",
                f"SeedSet produced {len(initial.gaussians)} initial Gaussians; expected {target_budget}",
            )
        metadata = install_initial_snapshot(model, initial, cameras)
        model.training_setup(arguments)
        appearance_reference_colors = _reference_color_tensor(
            metadata, reference_colors_by_source, model, torch
        )
        start_update = 0
        peak_gaussians = len(metadata)
        final_loss = math.nan
    else:
        (
            metadata,
            start_update,
            peak_gaussians,
            final_loss,
            appearance_reference_colors,
        ) = _load_checkpoint(
            Path(resume), model, cameras, arguments, compatibility, total_updates, torch
        )
        reference_colors_by_source = _reference_color_map_from_tensor(
            metadata, appearance_reference_colors
        )
        writer.emit("lifecycle", {"state": "resumed", "completed": start_update})
    target_cache.release_source_views()
    if len(metadata) > target_budget or len(metadata) > peak_budget:
        raise TrainingError(
            "budget_violation", "Initial Gaussian count violates the Budget Envelope"
        )

    output_directory = Path(document["output"]["path"]).resolve()
    checkpoint_path = output_directory / "checkpoints" / f"iteration_{total_updates}.pt"
    ply_path = (
        output_directory
        / "point_cloud"
        / f"iteration_{total_updates}"
        / "point_cloud.ply"
    )
    result_path = output_directory / "trainer-result.json"
    output_directory.mkdir(parents=True, exist_ok=True)
    writer.emit(
        "lifecycle",
        {
            "state": "training",
            "completed": start_update,
            "total": total_updates,
            "gaussians": len(metadata),
            "profile_fingerprint": profile_fingerprint,
            "density_fingerprint": density.fingerprint,
        },
    )

    pipe = _pipeline_arguments()
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    surface_cache = _SurfaceBatchCache(torch)
    evidence_accumulator = _DensityEvidenceAccumulator(torch)
    demand_accumulator = _SurfaceDemandAccumulator(torch)
    evidence_updates = set(
        _density_evidence_update_indices(profile, total_updates, len(train_indices))
    )
    demand_updates = set(
        _density_demand_update_indices(profile, total_updates, len(train_indices))
    )
    density_cycle_update_sequence = _density_cycle_update_indices(
        profile, total_updates, len(train_indices)
    )
    density_cycle_indices = {
        update: cycle for cycle, update in enumerate(density_cycle_update_sequence)
    }
    density_cycle_updates = set(density_cycle_update_sequence)
    validated_target_indices: set[int] = set()
    validate_surface = True
    event_interval = max(1, total_updates // 100)
    for update in range(start_update, total_updates):
        camera_index = train_indices[(seed + update) % len(train_indices)]
        collect_evidence = update in evidence_updates
        validate_values = (
            camera_index not in validated_target_indices or validate_surface
        )
        completed_update = update + 1
        model.update_learning_rate(completed_update)
        sh_degree_changed = _advance_sh_degree(model, completed_update)
        if sh_degree_changed:
            writer.emit(
                "lifecycle",
                {
                    "state": "sh_degree_advanced",
                    "completed": completed_update,
                    "active_sh_degree": int(model.active_sh_degree),
                },
            )
        training_target = target_cache.get(camera_index)
        exact_supervision = (
            validate_values
            or collect_evidence
            or update in demand_updates
            or update % 8 == 0
            or completed_update == total_updates
        )
        collect_details = collect_evidence or update in demand_updates
        rendered = render(
            cameras[camera_index],
            model,
            pipe,
            background,
            geometry_moments=exact_supervision,
        )
        if exact_supervision:
            result = profile.evaluate(
                training_target,
                _render_moments(rendered),
                surface_cache.get(model, metadata),
                _attribution(rendered),
                update,
                total_updates,
                extent,
                validate_values=validate_values,
                collect_support=collect_details,
                collect_evidence=collect_details,
            )
            validated_target_indices.add(camera_index)
            validate_surface = False
        else:
            result = profile.evaluate_rgb_fast(
                training_target,
                rendered["render"],
                update,
                total_updates,
                extent,
            )
        (
            appearance_regularization,
            appearance_reference_penalty,
            appearance_gamut_penalty,
        ) = _appearance_regularization(model, appearance_reference_colors, torch)
        training_loss = result.total_loss + appearance_regularization
        final_loss = float(training_loss.detach().item())
        if not math.isfinite(final_loss):
            raise TrainingError(
                "nonfinite_loss", f"Loss became non-finite at update {update + 1}"
            )
        training_loss.backward()
        if collect_evidence:
            evidence_accumulator.add(result, camera_index)
        if update in demand_updates:
            demand_accumulator.add(
                training_target,
                result.evidence,
                dataset.cameras[camera_index],
                dataset.surface_query,
                camera_index,
            )
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        final_update = update + 1 == total_updates
        density_update = update in density_cycle_updates
        if density_update:
            surface_demands = demand_accumulator.finish_cycle()
            actionable_demands = tuple(
                demand
                for demand in surface_demands
                if demand.persistence_cycles >= 1
                and any(
                    sample.support_count > 0
                    and sample.value >= 0.05
                    for _, sample in demand.channels
                )
            )
            surface_demands = actionable_demands
        if density_update:
            for demand in surface_demands:
                reference_colors_by_source[demand.source.source_id] = (
                    demand.source.base_color
                )
            density_started = time.perf_counter()
            aggregated_evidence = (
                evidence_accumulator.aggregate_compact(metadata)
                if density.policy_id == DENSITY_POLICY
                else evidence_accumulator.aggregate(metadata)
            )
            aggregate_finished = time.perf_counter()
            if density.policy_id == DENSITY_POLICY:
                planning_started = aggregate_finished
                plan = density.plan_compact_growth(
                    metadata,
                    aggregated_evidence,
                    surface_demands,
                    phase_from_supervision(result.phase),
                    budget,
                    cycle=density_cycle_indices[update],
                    environment_fingerprint=document["trainer_fingerprint"][
                        "capability_sha256"
                    ],
                    torch=torch,
                    max_sh_degree=BASECOLOR_SH_DEGREE,
                    trusted_inputs=True,
                )
                plan_finished = time.perf_counter()
                metadata = apply_compact_plan_to_gaussian_model(
                    model, metadata, plan
                )
                snapshot_seconds = 0.0
                window_seconds = 0.0
            else:
                snapshot = snapshot_from_gaussian_model(
                    model, metadata, cycle=density_cycle_indices[update]
                )
                snapshot_finished = time.perf_counter()
                window = density.prepared_evidence_window(
                    snapshot, aggregated_evidence, surface_demands
                )
                window_finished = time.perf_counter()
                planning_started = window_finished
                plan = density.plan(
                    snapshot,
                    window,
                    phase_from_supervision(result.phase),
                    budget,
                    environment_fingerprint=document["trainer_fingerprint"][
                        "capability_sha256"
                    ],
                    trusted_inputs=True,
                )
                plan_finished = time.perf_counter()
                metadata = apply_plan_to_gaussian_model(
                    model, metadata, plan, trusted=True
                )
                snapshot_seconds = snapshot_finished - aggregate_finished
                window_seconds = window_finished - snapshot_finished
            appearance_reference_colors = _reference_color_tensor(
                metadata, reference_colors_by_source, model, torch
            )
            if (
                plan.active_after != plan.active_before
                or plan.diagnostics.ordinary_mutations > 0
                or plan.diagnostics.mandatory_mutations > 0
            ):
                torch.cuda.empty_cache()
            apply_finished = time.perf_counter()
            if plan.active_after != plan.active_before:
                surface_cache.invalidate()
                validate_surface = True
            peak_gaussians = max(peak_gaussians, plan.peak_during_apply, len(metadata))
            if peak_gaussians > peak_budget or len(metadata) > target_budget:
                raise TrainingError(
                    "budget_violation", "Density mutation violated the Budget Envelope"
                )
            writer.emit(
                "density",
                {
                    "cycle": plan.cycle,
                    "phase": plan.phase,
                    "active_before": plan.active_before,
                    "active_after": plan.active_after,
                    "peak": plan.peak_during_apply,
                    "plan_sha256": plan.plan_sha256,
                    "ordinary_mutations": plan.diagnostics.ordinary_mutations,
                    "mandatory_mutations": plan.diagnostics.mandatory_mutations,
                    "saturation": plan.diagnostics.saturation,
                    "reason_counts": dict(plan.diagnostics.reason_counts),
                    **_density_stage_timings(
                        density_started=density_started,
                        aggregate_finished=aggregate_finished,
                        planning_started=planning_started,
                        plan_finished=plan_finished,
                        apply_finished=apply_finished,
                        snapshot_seconds=snapshot_seconds,
                        window_seconds=window_seconds,
                    ),
                },
            )
            evidence_accumulator.clear()

        completed = update + 1
        emit_update = (
            completed == start_update + 1
            or final_update
            or density_update
            or completed % event_interval == 0
        )
        if emit_update:
            writer.emit(
                "progress", {"completed": completed, "total": total_updates}
            )
            writer.emit(
                "metric",
                {
                    "update": completed,
                    "loss": final_loss,
                    "appearance_reference_penalty": float(
                        appearance_reference_penalty.item()
                    ),
                    "appearance_gamut_penalty": float(
                        appearance_gamut_penalty.item()
                    ),
                    "phase": result.phase.name,
                    "gaussians": len(metadata),
                    "active_sh_degree": int(model.active_sh_degree),
                },
            )
        if completed == total_updates or completed % max(1, total_updates // 10) == 0:
            try:
                resources = resource_collector.sample(torch)
            except ResourceCollectionError as error:
                raise TrainingError("resource_collection_failed", str(error)) from error
            writer.emit(
                "resource",
                {
                    "update": completed,
                    "gaussians": len(metadata),
                    "peak_gaussians": peak_gaussians,
                    **resources,
                },
            )

    _save_checkpoint(
        checkpoint_path,
        model,
        metadata,
        total_updates,
        compatibility,
        peak_gaussians,
        final_loss,
        appearance_reference_colors,
        torch,
    )
    _write_ply(model, ply_path)
    gaussian_count = validate_standard_ply(ply_path, target_budget, peak_budget)
    if seed_set is not None and gaussian_count != target_budget:
        raise TrainingError(
            "budget_violation",
            f"Fixed-capacity SeedSet run ended with {gaussian_count} Gaussians; expected {target_budget}",
        )
    try:
        final_resources = resource_collector.sample(torch)
    except ResourceCollectionError as error:
        raise TrainingError("resource_collection_failed", str(error)) from error
    result_document = {
        "schema": TRAINER_RESULT_SCHEMA,
        "status": "succeeded",
        "job_id": document["job_id"],
        "request_sha256": document["request_sha256"],
        "dataset_sha256": dataset.dataset_sha256,
        "trainer_fingerprint": document["trainer_fingerprint"],
        "supervision_profile": training["supervision_profile"],
        "supervision_fingerprint": profile_fingerprint,
        "density_policy": training["density_policy"],
        "density_fingerprint": density.fingerprint,
        "initialization": initialization_compatibility,
        "output_profile": OUTPUT_PROFILE,
        "fixed_updates": total_updates,
        "gaussian_count": gaussian_count,
        "peak_gaussian_count": peak_gaussians,
        "active_sh_degree": int(model.active_sh_degree),
        "final_loss": final_loss,
        "resources": final_resources,
        "ply": str(ply_path),
        "checkpoint": str(checkpoint_path),
    }
    temporary_result = result_path.with_suffix(".tmp.json")
    temporary_result.write_text(
        json.dumps(
            result_document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_result, result_path)
    writer.emit(
        "lifecycle",
        {
            "state": "artifacts_validated",
            "ply": str(ply_path),
            "checkpoint": str(checkpoint_path),
            "result": str(result_path),
            "gaussians": gaussian_count,
        },
    )
    return TrainingSummary(
        output_directory=output_directory,
        ply_path=ply_path,
        checkpoint_path=checkpoint_path,
        result_path=result_path,
        updates=total_updates,
        gaussian_count=gaussian_count,
        peak_gaussian_count=peak_gaussians,
        final_loss=final_loss,
        dataset_sha256=dataset.dataset_sha256,
        supervision_fingerprint=profile_fingerprint,
        density_fingerprint=density.fingerprint,
        resources=final_resources,
    )
