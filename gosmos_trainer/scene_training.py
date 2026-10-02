from __future__ import annotations

import json
import math
import os
import random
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

CHECKPOINT_PAYLOAD = "gosmos-capture-checkpoint-payload/v1"
SUPERVISION = {
    "schema": SCENE_SUPERVISION_PROFILE,
    "rgb_weight": 1.0, "coverage_weight": 0.5,
    "depth_weight": 0.1, "normal_weight": 0.05,
    "missing_geometry": "zero-moment-masked",
}
DENSITY = {
    "schema": SCENE_DENSITY_POLICY,
    "allocation": "fixed-capture-seeds-within-target-and-peak",
    "maximum_initial_points": 65536,
}


def capture_loss(rendered: dict[str, Any], target: Any, torch: Any) -> Any:
    loss = (rendered["render"] - target.color).abs().mean()
    loss = loss + SUPERVISION["coverage_weight"] * (rendered["alpha"] - target.coverage).abs().mean()
    depth_mask = target.inverse_depth > 0.0
    if depth_mask.any():
        relative = (rendered["inverse_depth_moment"] - target.inverse_depth).abs() / target.inverse_depth.clamp_min(1.0e-6)
        loss = loss + SUPERVISION["depth_weight"] * relative[depth_mask].mean()
    normal_mask = torch.linalg.vector_norm(target.normal, dim=0) > 1.0e-4
    if normal_mask.any():
        delta = (rendered["normal_moment"] - target.normal).abs().mean(dim=0)
        loss = loss + SUPERVISION["normal_weight"] * delta[normal_mask].mean()
    return loss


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
    targets = _TrainingTargetCache(dataset, train_indices, torch, "cuda")
    model = GaussianModel(0)
    model.create_from_pcd(BasicPointCloud(positions, pool.colors[indices], pool.normals[indices]), cameras, extent)
    with torch.no_grad():
        initial_scale = max(extent / max(math.sqrt(count), 1.0), 1.0e-4)
        model._scaling.nan_to_num_(nan=math.log(initial_scale), posinf=math.log(initial_scale), neginf=math.log(initial_scale))
        model._scaling.clamp_(min=math.log(extent * 1.0e-5), max=math.log(extent))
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
    writer.emit("lifecycle", {"state": "training", "completed": completed, "total": settings["fixed_updates"],
        "gaussians": count, "profile_fingerprint": profile_fingerprint, "density_fingerprint": density_fingerprint})
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    pipeline = _pipeline_arguments()
    for update in range(completed + 1, settings["fixed_updates"] + 1):
        camera_index = train_indices[random.randrange(len(train_indices))]
        model.update_learning_rate(update)
        rendered = render(cameras[camera_index], model, pipeline, background, geometry_moments=True)
        loss = capture_loss(rendered, targets.get(camera_index), torch)
        if not torch.isfinite(loss).item():
            raise TrainingError("training_nonfinite", "Capture Training produced a non-finite loss")
        loss.backward()
        for parameter in (model._xyz, model._features_dc, model._scaling, model._rotation, model._opacity):
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise TrainingError("training_nonfinite", "Capture Training produced a non-finite gradient")
        with torch.no_grad():
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            model._scaling.clamp_(min=math.log(extent * 1.0e-5), max=math.log(extent))
            model._opacity.clamp_(-12.0, 12.0)
            model._features_dc.clamp_(min=-0.5 / 0.28209479177387814)
        final_loss = float(loss.detach())
        if update == 1 or update % 100 == 0 or update == settings["fixed_updates"]:
            writer.emit("progress", {"completed": update, "total": settings["fixed_updates"]})
            writer.emit("metric", {"update": update, "loss": final_loss, "appearance_reference_penalty": 0.0,
                "appearance_gamut_penalty": 0.0, "phase": "capture_optimization", "gaussians": count, "active_sh_degree": 0})
            writer.emit("resource", {"update": update, "gaussians": count, "peak_gaussians": count, **resources.sample(torch)})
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
        "trainer_fingerprint": document["trainer_fingerprint"], "supervision_profile": SCENE_SUPERVISION_PROFILE,
        "supervision_fingerprint": profile_fingerprint, "density_policy": SCENE_DENSITY_POLICY,
        "density_fingerprint": density_fingerprint, "initialization": initialization,
        "output_profile": document["output"]["profile"], "fixed_updates": settings["fixed_updates"],
        "gaussian_count": count, "peak_gaussian_count": count, "active_sh_degree": 0,
        "final_loss": final_loss, "resources": resource_values, "ply": str(ply), "checkpoint": str(checkpoint),
    }
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(result_document, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(temporary, result)
    writer.emit("lifecycle", {"state": "artifacts_validated", "ply": str(ply), "checkpoint": str(checkpoint),
        "result": str(result), "gaussians": count})
    return TrainingSummary(output, ply, checkpoint, result, settings["fixed_updates"], count, count,
        final_loss, dataset.dataset_sha256, profile_fingerprint, density_fingerprint, resource_values)
