from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .contract import SCENE_DATASET_SCHEMA, SCENE_DENSITY_POLICY, SCENE_SUPERVISION_PROFILE, sha256_json
from .resources import TrainingResourceCollector
from .training import (
    TRAINER_RESULT_SCHEMA, TrainingError, TrainingSummary, _TrainingTargetCache,
    _build_render_cameras, _compatibility, _pipeline_arguments, _training_arguments,
    _write_ply, validate_standard_ply,
)

CHECKPOINT_PAYLOAD = "gosmos-capture-checkpoint-payload/v2"
SUPERVISION = {
    "schema": SCENE_SUPERVISION_PROFILE,
    "rgb_weight": 1.0, "coverage_weight": 0.5,
    "free_space_weight": 8.0,
    "camera_sampling": "all-observations-then-same-pose-detail/v1",
    "detail_refinement_start_fraction": 0.75,
    "depth_weight": 0.1, "normal_weight": 0.05,
    "missing_geometry": "zero-moment-masked",
    "structural_similarity": "nonnegative-variance-cauchy-bounded-ssim/v1",
}
DENSITY = {
    "schema": SCENE_DENSITY_POLICY,
    "allocation": "capture-gradient-ranked-budgeted-split",
    "maximum_initial_points": 65536,
    "gradient_threshold": 0.0002,
    "maximum_round_growth_fraction": 0.25,
    "allocation_end_fraction": 0.8,
}


def _detail_refinement_indices(dataset: Any, train_indices: tuple[int, ...]) -> tuple[int, ...]:
    models = {index: (camera.fx / camera.width, camera.fy / camera.height,
        camera.cx / camera.width, camera.cy / camera.height)
        for index in train_indices for camera in (dataset.cameras[index],)}
    return tuple(index for index in train_indices if not any(
        other != index
        and dataset.cameras[other].width * dataset.cameras[other].height > dataset.cameras[index].width * dataset.cameras[index].height
        and np.array_equal(dataset.cameras[other].center_training_meters, dataset.cameras[index].center_training_meters)
        and np.array_equal(dataset.cameras[other].rotation_rows, dataset.cameras[index].rotation_rows)
        and np.allclose(models[other], models[index], rtol=1.0e-9, atol=1.0e-12)
        for other in train_indices))


def capture_loss_components(rendered: dict[str, Any], target: Any, torch: Any) -> tuple[Any, dict[str, Any]]:
    difference = (rendered["render"] - target.color).abs()
    foreground = (target.coverage > 1.0 / 255.0).to(difference.dtype)
    foreground_l1 = (difference * foreground).sum() / (foreground.sum() * 3.0).clamp_min(1.0)
    source, estimate = target.color, rendered["render"]
    pool = torch.nn.functional.avg_pool2d
    mean_source = pool(source, 3, 1, 1, count_include_pad=False)
    mean_estimate = pool(estimate, 3, 1, 1, count_include_pad=False)
    variance_source = (pool(source.square(), 3, 1, 1, count_include_pad=False) - mean_source.square()).clamp_min(0.0)
    variance_estimate = (pool(estimate.square(), 3, 1, 1, count_include_pad=False) - mean_estimate.square()).clamp_min(0.0)
    covariance = pool(source * estimate, 3, 1, 1, count_include_pad=False) - mean_source * mean_estimate
    variance_product = variance_source * variance_estimate
    covariance_limit = torch.where(variance_product > 0.0, variance_product.clamp_min(1.0e-12).sqrt(),
                                   torch.zeros_like(variance_product))
    covariance = torch.minimum(torch.maximum(covariance, -covariance_limit), covariance_limit)
    ssim = ((2.0 * mean_source * mean_estimate + 0.01**2) * (2.0 * covariance + 0.03**2)) / (
        (mean_source.square() + mean_estimate.square() + 0.01**2)
        * (variance_source + variance_estimate + 0.03**2)).clamp_min(1.0e-12)
    components = {
        "rgb": 0.8 * (0.75 * foreground_l1 + 0.25 * difference.mean()),
        "ssim": 0.2 * (1.0 - ssim.clamp(-1.0, 1.0)).mean(),
        "coverage": SUPERVISION["coverage_weight"] * (rendered["alpha"] - target.coverage).abs().mean(),
    }
    loss = components["rgb"] + components["ssim"]
    loss = loss + components["coverage"]
    free_space = target.coverage == 0.0
    if free_space.any():
        components["free_space"] = SUPERVISION["free_space_weight"] * rendered["alpha"][free_space].mean()
        loss = loss + components["free_space"]
    depth_mask = target.inverse_depth > 0.0
    if depth_mask.any():
        relative = (rendered["inverse_depth_moment"] - target.inverse_depth).abs() / target.inverse_depth.clamp_min(1.0e-6)
        components["depth"] = SUPERVISION["depth_weight"] * relative[depth_mask].mean()
        loss = loss + components["depth"]
    normal_mask = torch.linalg.vector_norm(target.normal, dim=0) > 1.0e-4
    if normal_mask.any():
        delta = (rendered["normal_moment"] - target.normal).abs().mean(dim=0)
        components["normal"] = SUPERVISION["normal_weight"] * delta[normal_mask].mean()
        loss = loss + components["normal"]
    return loss, components


def capture_loss(rendered: dict[str, Any], target: Any, torch: Any) -> Any:
    return capture_loss_components(rendered, target, torch)[0]


def _densify_capture(model: Any, target: int, peak: int, torch: Any) -> tuple[int, int]:
    count = len(model.get_xyz)
    capacity = min(target - count, (peak - count) // 2, max(1, count // 4))
    if capacity <= 0:
        return 0, count
    pressure = torch.nan_to_num((model.xyz_gradient_accum / model.denom.clamp_min(1.0)).squeeze(1), nan=0.0)
    eligible = torch.nonzero(pressure >= DENSITY["gradient_threshold"], as_tuple=True)[0]
    if eligible.numel() == 0:
        return 0, count
    order = torch.argsort(pressure[eligible], descending=True, stable=True)
    selected = eligible[order[:capacity]]
    mask = torch.zeros(count, device=model.get_xyz.device)
    mask[selected] = 1.0
    model.tmp_radii = model.max_radii2D.clone()
    model.densify_and_split(mask, 0.5, 1.0)
    model.tmp_radii = None
    return len(selected), count + len(selected) * 2


def _save(path: Path, model: Any, update: int, compatibility: dict[str, Any], loss: float, torch: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_PAYLOAD, "compatibility": compatibility,
        "compatibility_sha256": sha256_json(compatibility),
        "model": model.capture(), "update": update, "final_loss": loss,
        "exposure": model._exposure.detach(), "exposure_mapping": model.exposure_mapping,
        "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.random.get_rng_state(), "cuda_random_state": torch.cuda.get_rng_state_all(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _restore(path: Path, model: Any, arguments: Any, compatibility: dict[str, Any], torch: Any) -> tuple[int, float]:
    try:
        payload = torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=False)
    except Exception as error:
        raise TrainingError("checkpoint_invalid", f"Unable to read Capture checkpoint: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_PAYLOAD:
        raise TrainingError("checkpoint_incompatible", "Checkpoint is not a Capture Training checkpoint")
    if payload.get("compatibility") != compatibility or payload.get("compatibility_sha256") != sha256_json(compatibility):
        raise TrainingError("checkpoint_incompatible", "Capture checkpoint fingerprints do not match the request")
    update, loss = payload.get("update"), payload.get("final_loss")
    if isinstance(update, bool) or not isinstance(update, int) or not 0 <= update <= compatibility["fixed_updates"]:
        raise TrainingError("checkpoint_invalid", "Capture checkpoint update is invalid")
    if not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
        raise TrainingError("checkpoint_invalid", "Capture checkpoint loss is invalid")
    try:
        model._exposure = torch.nn.Parameter(payload["exposure"].cuda().requires_grad_(True))
        model.exposure_mapping = payload["exposure_mapping"]
        model.pretrained_exposures = None
        model.restore(payload["model"], arguments)
        random.setstate(payload["python_random_state"])
        np.random.set_state(payload["numpy_random_state"])
        torch.random.set_rng_state(payload["torch_random_state"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_random_state"]])
    except Exception as error:
        raise TrainingError("checkpoint_invalid", f"Unable to restore Capture checkpoint: {error}") from error
    count = len(model.get_xyz)
    if not 1 <= count <= min(compatibility["budget"]["target"], compatibility["budget"]["peak"]):
        raise TrainingError("checkpoint_invalid", "Capture checkpoint exceeds the Gaussian budget")
    return update, float(loss)


def execute_scene_training(document: dict[str, Any], dataset: Any, capabilities: Any, writer: Any) -> TrainingSummary:
    import torch
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import BasicPointCloud

    settings = document["training"]
    if dataset.schema != SCENE_DATASET_SCHEMA or dataset.surface is not None:
        raise TrainingError("dataset_incompatible", "Capture Training requires a scene Dataset without a source surface")
    if settings["supervision_profile"] != SCENE_SUPERVISION_PROFILE or settings["density_policy"] != SCENE_DENSITY_POLICY:
        raise TrainingError("profile_incompatible", "Capture Training requires its matching supervision and density profiles")
    if document.get("extensions", {}).get("initialization") is not None:
        raise TrainingError("initialization_unsupported", "Capture Training initializes from captured foreground seeds")
    if not torch.cuda.is_available():
        raise TrainingError("cuda_unavailable", "Capture Training requires CUDA")
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    torch.cuda.reset_peak_memory_stats()
    resources = TrainingResourceCollector()
    resources.initialize(torch)
    pool = dataset.candidates
    count = min(len(pool.positions), settings["budget"]["target"], settings["budget"]["peak"], DENSITY["maximum_initial_points"])
    indices = np.linspace(0, len(pool.positions) - 1, count, dtype=np.int64)
    positions = pool.positions[indices].astype(np.float32)
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 0.01)
    cameras = _build_render_cameras(dataset, extent, torch)
    train_indices = tuple(view.camera_index for view in dataset.views_for_split("train"))
    refinement_indices = _detail_refinement_indices(dataset, train_indices)
    refinement_start_update = math.floor(settings["fixed_updates"] * SUPERVISION["detail_refinement_start_fraction"]) + 1
    targets = _TrainingTargetCache(dataset, train_indices, torch, "cuda")
    model = GaussianModel(0)
    model.create_from_pcd(BasicPointCloud(positions, pool.colors[indices], pool.normals[indices]), cameras, extent)
    with torch.no_grad():
        initial_scale = max(extent / max(math.sqrt(count), 1.0), 1.0e-4)
        model._scaling.nan_to_num_(nan=math.log(initial_scale), posinf=math.log(initial_scale), neginf=math.log(initial_scale))
        model._scaling.clamp_(min=math.log(extent * 1.0e-5), max=math.log(extent))
        normals = torch.nn.functional.normalize(torch.tensor(pool.normals[indices], dtype=torch.float32, device="cuda"), dim=1)
        rotations = torch.stack((1.0 + normals[:, 2], -normals[:, 1], normals[:, 0], torch.zeros_like(normals[:, 0])), dim=1)
        antipodal = rotations.square().sum(1) < 1.0e-12
        rotations[antipodal] = torch.tensor([0.0, 1.0, 0.0, 0.0], device="cuda")
        model._rotation.copy_(torch.nn.functional.normalize(rotations, dim=1))
        model._scaling[:, 2] -= math.log(4.0)
    arguments = _training_arguments(settings["fixed_updates"])
    model.training_setup(arguments)
    profile_fingerprint, density_fingerprint = sha256_json(SUPERVISION), sha256_json(DENSITY)
    initialization = {"strategy": "CapturedForeground", "gaussians": count}
    compatibility = _compatibility(document, dataset, profile_fingerprint, density_fingerprint, initialization)
    completed, final_loss = 0, 0.0
    if document["resume"]["checkpoint"]:
        completed, final_loss = _restore(Path(document["resume"]["checkpoint"]), model, arguments, compatibility, torch)
        writer.emit("lifecycle", {"state": "resumed", "completed": completed})
    count = len(model.get_xyz)
    peak_count = count
    allocation_start = min(500, max(50, settings["fixed_updates"] // 20))
    allocation_interval = min(100, max(10, settings["fixed_updates"] // 50))
    writer.emit("lifecycle", {"state": "training", "completed": completed, "total": settings["fixed_updates"],
        "gaussians": count, "profile_fingerprint": profile_fingerprint, "density_fingerprint": density_fingerprint})
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    pipeline = _pipeline_arguments()
    view_updates = {index: 0 for index in train_indices}
    refinement_updates = {index: 0 for index in train_indices}
    last_metric_time = time.monotonic()
    for update in range(completed + 1, settings["fixed_updates"] + 1):
        refining = update >= refinement_start_update
        active_indices = refinement_indices if refining else train_indices
        camera_index = active_indices[random.randrange(len(active_indices))]
        view_updates[camera_index] += 1
        if refining:
            refinement_updates[camera_index] += 1
        model.update_learning_rate(update)
        rendered = render(cameras[camera_index], model, pipeline, background, geometry_moments=True)
        loss, components = capture_loss_components(rendered, targets.get(camera_index), torch)
        if not torch.isfinite(loss).item():
            raise TrainingError("training_nonfinite", "Capture Training produced a non-finite loss")
        loss.backward()
        for parameter in (model._xyz, model._features_dc, model._scaling, model._rotation, model._opacity):
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise TrainingError("training_nonfinite", "Capture Training produced a non-finite gradient")
        with torch.no_grad():
            if rendered["viewspace_points"].grad is not None:
                visible = rendered["radii"] > 0
                model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], rendered["radii"][visible].float())
                model.add_densification_stats(rendered["viewspace_points"], visible)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            model._scaling.clamp_(min=math.log(extent * 1.0e-5), max=math.log(extent))
            model._opacity.clamp_(-12.0, 12.0)
            model._features_dc.clamp_(min=-0.5 / 0.28209479177387814)
            if allocation_start <= update < settings["fixed_updates"] * DENSITY["allocation_end_fraction"] and update % allocation_interval == 0:
                _, live_count = _densify_capture(model, settings["budget"]["target"], settings["budget"]["peak"], torch)
                peak_count = max(peak_count, live_count)
                count = len(model.get_xyz)
        final_loss = float(loss.detach())
        metric_time = time.monotonic()
        if update == completed + 1 or metric_time - last_metric_time >= 0.5 or update == settings["fixed_updates"]:
            last_metric_time = metric_time
            writer.emit("progress", {"completed": update, "total": settings["fixed_updates"]})
            writer.emit("metric", {"update": update, "loss": final_loss, "appearance_reference_penalty": 0.0,
                "appearance_gamut_penalty": 0.0, "phase": "capture_optimization", "gaussians": count, "active_sh_degree": 0,
                "peak_gaussians": peak_count,
                "losses": dict(zip(components, torch.stack(tuple(components.values())).detach().cpu().tolist()))})
            writer.emit("resource", {"update": update, "gaussians": count, "peak_gaussians": peak_count, **resources.sample(torch)})
    output = Path(document["output"]["path"])
    checkpoint = output / "checkpoints" / f"iteration_{settings['fixed_updates']}.pt"
    ply = output / "point_cloud" / f"iteration_{settings['fixed_updates']}" / "point_cloud.ply"
    result = output / "trainer-result.json"
    _save(checkpoint, model, settings["fixed_updates"], compatibility, final_loss, torch)
    _write_ply(model, ply)
    count = validate_standard_ply(ply, settings["budget"]["target"], settings["budget"]["peak"])
    resource_values = resources.sample(torch)
    result_document = {
        "schema": TRAINER_RESULT_SCHEMA, "status": "succeeded", "job_id": document["job_id"],
        "request_sha256": document["request_sha256"], "dataset_sha256": dataset.dataset_sha256,
        "capture_plan_identity": dataset.capture_plan_identity,
        "camera_usage": [{"index": index, "width": dataset.cameras[index].width,
                          "height": dataset.cameras[index].height, "updates": updates,
                          "refinement_updates": refinement_updates[index]}
                         for index, updates in view_updates.items()],
        "camera_sampling": {"policy": SUPERVISION["camera_sampling"],
                            "refinement_start_update": refinement_start_update,
                            "refinement_camera_indices": list(refinement_indices)},
        "target_cache": {"strategy": targets.strategy, "decoded_bytes": targets.decoded_bytes,
                         "resident_bytes": targets.resident_bytes},
        "trainer_fingerprint": document["trainer_fingerprint"], "supervision_profile": SCENE_SUPERVISION_PROFILE,
        "supervision_fingerprint": profile_fingerprint, "density_policy": SCENE_DENSITY_POLICY,
        "density_fingerprint": density_fingerprint, "initialization": initialization,
        "output_profile": document["output"]["profile"], "fixed_updates": settings["fixed_updates"],
        "gaussian_count": count, "peak_gaussian_count": peak_count, "active_sh_degree": 0,
        "final_loss": final_loss, "resources": resource_values, "ply": str(ply), "checkpoint": str(checkpoint),
    }
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(result_document, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(temporary, result)
    writer.emit("lifecycle", {"state": "artifacts_validated", "ply": str(ply), "checkpoint": str(checkpoint),
        "result": str(result), "gaussians": count})
    return TrainingSummary(output, ply, checkpoint, result, settings["fixed_updates"], count, peak_count,
        final_loss, dataset.dataset_sha256, profile_fingerprint, density_fingerprint, resource_values)
