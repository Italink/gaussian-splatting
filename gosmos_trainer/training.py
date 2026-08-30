from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .contract import CHECKPOINT_SCHEMA, OUTPUT_PROFILE, ContractError, sha256_json
from .dataset import CandidatePool, GosmosDataset
from .density import (
    BudgetEnvelope,
    GaussianMetadata,
    GaussianObservation,
    SignalSample,
    candidate_sources_from_pool,
    load_density_policy,
    phase_from_supervision,
)
from .events import EventWriter
from .resources import ResourceCollectionError, TrainingResourceCollector
from .supervision import (
    ExactGeometrySupervisionProfile,
    RasterAttribution,
    RenderMoments,
    SupervisionResult,
    SurfaceBatch,
    TargetMoments,
    load_supervision_profile,
)

TRAINER_RESULT_SCHEMA = "gosmos-trainer-result/v1"
TRAINING_CHECKPOINT_PAYLOAD = "gosmos-training-checkpoint-payload/v1"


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
    resources: dict[str, int | float]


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


def _appearance_initialized_pool(
    dataset: GosmosDataset,
) -> tuple[CandidatePool, int, int]:
    pool = dataset.candidates
    positions = pool.positions.astype(np.float64, copy=False)
    count = len(positions)
    accumulated_color = np.zeros((count, 3), dtype=np.float64)
    accumulated_weight = np.zeros(count, dtype=np.float64)
    train_views = tuple(view for view in dataset.views if view.split == "train")
    if not train_views:
        train_views = dataset.views

    for record in train_views:
        target = dataset.load_view(record.camera_index)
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
    colors = pool.colors.astype(np.float64) / 255.0
    colors[observed] = (
        accumulated_color[observed] / accumulated_weight[observed, None]
    )
    for material_index in np.unique(pool.material_indices[~observed]):
        fallback = (~observed) & (pool.material_indices == material_index)
        references = observed & (pool.material_indices == material_index)
        if references.any():
            colors[fallback] = np.average(
                colors[references],
                axis=0,
                weights=accumulated_weight[references],
            )

    quantized = np.clip(np.rint(colors * 255.0), 0.0, 255.0).astype(np.uint8)
    quantized.setflags(write=False)
    initialized = CandidatePool(
        positions=pool.positions,
        normals=pool.normals,
        colors=quantized,
        material_indices=pool.material_indices,
        priorities=pool.priorities,
    )
    return initialized, int(observed.sum()), len(train_views)


def _candidate_sources(pool: CandidatePool, torch: Any) -> tuple[Any, ...]:
    if len(pool.positions) == 1:
        return candidate_sources_from_pool(
            pool, np.asarray([1.0e-3], dtype=np.float64)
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


def _target(dataset: GosmosDataset, camera_index: int, torch: Any) -> TargetMoments:
    view = dataset.load_view(camera_index)

    def chw(value: np.ndarray) -> Any:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 2:
            array = array[..., None]
        return torch.from_numpy(np.array(array.transpose(2, 0, 1), copy=True)).cuda()

    return TargetMoments(
        color=chw(view.premultiplied_color),
        coverage=chw(view.coverage),
        inverse_depth=chw(view.premultiplied_inverse_depth),
        normal=chw(view.premultiplied_normal),
    )


def _surface_batch(
    model: Any, metadata: tuple[GaussianMetadata, ...], torch: Any
) -> SurfaceBatch:
    if len(metadata) != int(model.get_xyz.shape[0]):
        raise TrainingError(
            "density_state_invalid", "Gaussian metadata row count changed"
        )
    closest = torch.tensor(
        [item.anchor.position for item in metadata],
        device="cuda",
        dtype=model.get_xyz.dtype,
    )
    normals = torch.tensor(
        [item.anchor.normal for item in metadata],
        device="cuda",
        dtype=model.get_xyz.dtype,
    )
    return SurfaceBatch(
        centers=model.get_xyz,
        scales=model.get_scaling,
        rotations=model.get_rotation,
        closest_points=closest,
        reference_normals=normals,
        valid=torch.ones(len(metadata), device="cuda", dtype=torch.bool),
    )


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


def _compatibility(
    document: dict[str, Any],
    dataset: GosmosDataset,
    profile_fingerprint: str,
    density_fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "dataset_sha256": dataset.dataset_sha256,
        "trainer_fingerprint": document["trainer_fingerprint"],
        "supervision_fingerprint": profile_fingerprint,
        "density_fingerprint": density_fingerprint,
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
) -> tuple[tuple[GaussianMetadata, ...], int, int, float]:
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
    return (
        metadata,
        update,
        int(payload.get("peak_gaussians", len(metadata))),
        float(payload.get("final_loss", math.nan)),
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

    extent = _asset_extent(dataset)
    profile: ExactGeometrySupervisionProfile = load_supervision_profile(
        training["supervision_profile"],
        float(training["surface_shell_tolerance_multiplier"]),
    )
    profile.validate_capabilities(capabilities)
    density = load_density_policy(training["density_policy"])
    profile_fingerprint = profile.fingerprint(extent, total_updates)
    compatibility = _compatibility(
        document, dataset, profile_fingerprint, density.fingerprint
    )
    cameras = _build_render_cameras(dataset, extent, torch)
    train_indices = tuple(
        view.camera_index for view in dataset.views if view.split == "train"
    )
    if not train_indices:
        train_indices = tuple(range(len(dataset.views)))
    arguments = _training_arguments(total_updates)
    model = GaussianModel(3, optimizer_type="default")
    resume = document["resume"]["checkpoint"]
    if resume is None:
        appearance_pool, observed_candidates, appearance_views = (
            _appearance_initialized_pool(dataset)
        )
        writer.emit(
            "lifecycle",
            {
                "state": "appearance_initialized",
                "observed_candidates": observed_candidates,
                "fallback_candidates": len(appearance_pool.positions)
                - observed_candidates,
                "train_views": appearance_views,
            },
        )
        initial = density.initialize(
            _candidate_sources(appearance_pool, torch), budget, max_sh_degree=3
        )
        metadata = install_initial_snapshot(model, initial, cameras)
        model.training_setup(arguments)
        start_update = 0
        peak_gaussians = len(metadata)
        final_loss = math.nan
    else:
        metadata, start_update, peak_gaussians, final_loss = _load_checkpoint(
            Path(resume), model, cameras, arguments, compatibility, total_updates, torch
        )
        writer.emit("lifecycle", {"state": "resumed", "completed": start_update})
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
    observation_by_view: dict[str, tuple[GaussianObservation, ...]] = {}
    last_phase = None
    for update in range(start_update, total_updates):
        camera_index = train_indices[(seed + update) % len(train_indices)]
        model.update_learning_rate(update + 1)
        rendered = render(
            cameras[camera_index],
            model,
            pipe,
            background,
            geometry_moments=True,
        )
        result = profile.evaluate(
            _target(dataset, camera_index, torch),
            _render_moments(rendered),
            _surface_batch(model, metadata, torch),
            _attribution(rendered),
            update,
            total_updates,
            extent,
        )
        if not torch.isfinite(result.total_loss).item():
            raise TrainingError(
                "nonfinite_loss", f"Loss became non-finite at update {update + 1}"
            )
        result.total_loss.backward()
        final_loss = float(result.total_loss.detach().item())
        observation_by_view[f"view_{camera_index:06d}"] = _observations(
            result, metadata, camera_index
        )
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        phase_changed = last_phase is not None and last_phase != result.phase.name
        final_update = update + 1 == total_updates
        if phase_changed or final_update:
            snapshot = snapshot_from_gaussian_model(
                model, metadata, cycle=result.phase.index
            )
            observations = tuple(
                observation
                for view_id in sorted(observation_by_view)
                for observation in observation_by_view[view_id]
            )
            window = density.evidence_window(snapshot, observations, ())
            plan = density.plan(
                snapshot,
                window,
                phase_from_supervision(result.phase),
                budget,
                environment_fingerprint=document["trainer_fingerprint"][
                    "capability_sha256"
                ],
            )
            metadata = apply_plan_to_gaussian_model(model, metadata, plan)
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
                },
            )
            observation_by_view.clear()
        last_phase = result.phase.name

        completed = update + 1
        writer.emit("progress", {"completed": completed, "total": total_updates})
        writer.emit(
            "metric",
            {
                "update": completed,
                "loss": final_loss,
                "phase": result.phase.name,
                "gaussians": len(metadata),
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
        torch,
    )
    _write_ply(model, ply_path)
    gaussian_count = validate_standard_ply(ply_path, target_budget, peak_budget)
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
        "output_profile": OUTPUT_PROFILE,
        "fixed_updates": total_updates,
        "gaussian_count": gaussian_count,
        "peak_gaussian_count": peak_gaussians,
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
