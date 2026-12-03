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
from .capture_density import CAPTURE_DENSITY_CONFIG
from .training import (
    TRAINER_RESULT_SCHEMA, TrainingError, TrainingSummary,
    _build_render_cameras, _compatibility, _pipeline_arguments, _training_arguments,
    validate_standard_ply,
)
from .capture_color import capture_target_cache, write_capture_ply

CHECKPOINT_PAYLOAD = "gosmos-capture-checkpoint-payload/v5"
SUPERVISION = {
    "schema": SCENE_SUPERVISION_PROFILE,
    "rgb_weight": 1.0, "coverage_weight": 0.5,
    "free_space_weight": 8.0,
    "camera_sampling": "uniform-floor-geometry-replay/v2",
    "geometry_replay_fraction": 0.25,
    "detail_refinement_start_fraction": 0.75,
    "depth_weight": 0.1, "normal_weight": 0.05,
    "depth_normalization": "premultiplied-error-over-conditional-inverse-depth/v2",
    "concentration_weight": 0.1,
    "scale_prior_weight": 0.01,
    "scale_prior_normalization": "absolute-spill-floor-bounded-normalization/v3",
    "scale_prior_minimum_spill_mass": .001,
    "minimum_normal_scale_fraction": 1e-7,
    "position_step_reference": "frozen-tangent-footprint/v1",
    "maximum_position_step_fraction": .05,
    "feature_lr": 0.005,
    "missing_geometry": "zero-moment-masked",
    "structural_similarity": "nonnegative-variance-cauchy-bounded-ssim/v1",
}
DENSITY = {
    "schema": SCENE_DENSITY_POLICY,
    "allocation": "validated-pixel-surface-clone-cooldown-allocation/v3",
    "evidence_interval": 1,
    "screen_pressure_evidence": "positive-alpha-contribution/v1",
    **CAPTURE_DENSITY_CONFIG,
    "maximum_initial_points": 500000,
    "recolor_seeds": True,
    "dense_initialization": True,
    "allocation_end_fraction": 0.8,
}


def _capture_density_for_schedule(
    total_updates: int, train_view_count: int, allocation_start: int, allocation_interval: int,
) -> dict[str, Any]:
    last_growth_update = min(
        math.ceil(total_updates * DENSITY['allocation_end_fraction']) - 1,
        total_updates - DENSITY['grace_updates'],
    )
    last_growth_cycle = last_growth_update // allocation_interval * allocation_interval
    legacy_repeat_visit = 1 + DENSITY['surface_observe_interval']
    # Revisit early only if uniform draws cannot average a second observation before growth ends.
    if allocation_start <= last_growth_cycle < train_view_count * legacy_repeat_visit:
        return {**DENSITY, 'surface_observe_interval': 3}
    return DENSITY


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
        conditional_depth = target.inverse_depth / target.coverage.clamp_min(1e-6)
        relative = (rendered["inverse_depth_moment"] - target.inverse_depth).abs() / conditional_depth.clamp_min(1.0e-6)
        components["depth"] = SUPERVISION["depth_weight"] * relative[depth_mask].mean()
        loss = loss + components["depth"]
        if 'inverse_depth_second_moment' in rendered and SUPERVISION['concentration_weight'] > 0:
            q = target.inverse_depth / target.coverage.clamp_min(1e-6)
            pool_max = torch.nn.functional.max_pool2d
            core = (target.coverage > .999) & depth_mask
            core = -pool_max(-core.float(), 3, 1, 1) > .5
            maximum = pool_max(q, 3, 1, 1)
            minimum = -pool_max(-q, 3, 1, 1)
            core &= (maximum - minimum) < .05 * q
            if core.any():
                concentration = (rendered['inverse_depth_second_moment'] - 2 * q * rendered['inverse_depth_moment']
                    + q.square() * rendered['alpha']).clamp_min(0) / q.square().clamp_min(1e-12)
                components['concentration'] = SUPERVISION['concentration_weight'] * (
                    (concentration + 1e-6).sqrt() - .001)[core].mean()
                loss = loss + components['concentration']
    normal_mask = torch.linalg.vector_norm(target.normal, dim=0) > 1.0e-4
    if normal_mask.any():
        delta = (rendered["normal_moment"] - target.normal).abs().mean(dim=0)
        components["normal"] = SUPERVISION["normal_weight"] * delta[normal_mask].mean()
        loss = loss + components["normal"]
    return loss, components


def capture_loss(rendered: dict[str, Any], target: Any, torch: Any) -> Any:
    return capture_loss_components(rendered, target, torch)[0]


def capture_scale_prior(model: Any, evidence: Any, torch: Any) -> Any:
    growth = torch.relu((model._scaling - evidence.reference_log_scales).exp() - 2).square().mean(1)
    return (growth*evidence.spill_weights).sum()/evidence.spill_weights.sum().clamp_min(SUPERVISION['scale_prior_minimum_spill_mass'])


def capture_budget_limits(budget):
    return tuple(math.inf if budget[key] is None else budget[key] for key in ('target', 'peak'))


def capture_optimizer_step(model: Any, evidence: Any, torch: Any) -> None:
    with torch.no_grad():
        previous = model.get_xyz.detach().clone()
        model.optimizer.step()
        displacement = model.get_xyz - previous
        limit = evidence.reference_log_scales[:, :2].amin(1).exp()*SUPERVISION['maximum_position_step_fraction']
        factor = (limit/displacement.norm(dim=1).clamp_min(1e-12)).clamp_max(1)
        model._xyz.copy_(previous+displacement*factor[:, None])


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
    from .capture_density import tangent_split
    return len(selected), tangent_split(model, selected)


def _save(path: Path, model: Any, update: int, compatibility: dict[str, Any], loss: float, torch: Any, runtime: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_PAYLOAD, "compatibility": compatibility,
        "compatibility_sha256": sha256_json(compatibility),
        "model": model.capture(), "update": update, "final_loss": loss,
        "exposure": model._exposure.detach(), "exposure_mapping": model.exposure_mapping,
        "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.random.get_rng_state(), "cuda_random_state": torch.cuda.get_rng_state_all(),
        "runtime": runtime,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _restore(path: Path, model: Any, arguments: Any, compatibility: dict[str, Any], torch: Any, runtime: Any = None) -> tuple[int, float]:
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
        if runtime is not None:
            runtime.update(payload['runtime'])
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
    if not 1 <= count <= min(capture_budget_limits(compatibility['budget'])):
        raise TrainingError("checkpoint_invalid", "Capture checkpoint exceeds the Gaussian budget")
    parameters = (model._xyz, model._features_dc, model._features_rest, model._scaling, model._rotation, model._opacity)
    if any(not torch.isfinite(parameter).all() for parameter in parameters):
        raise TrainingError('checkpoint_invalid', 'Capture checkpoint contains non-finite Gaussian parameters')
    if not math.isfinite(model.spatial_lr_scale) or model.spatial_lr_scale <= 0:
        raise TrainingError('checkpoint_invalid', 'Capture checkpoint has an invalid spatial scale')
    return update, float(loss)


def execute_scene_training(document: dict[str, Any], dataset: Any, capabilities: Any, writer: Any) -> TrainingSummary:
    import torch
    from .capture_density import CaptureAllocation
    from .capture_sampling import CaptureSampler
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import BasicPointCloud

    settings = document["training"]
    target_limit, peak_limit = capture_budget_limits(settings['budget'])
    color_adapter = document.get('extensions', {}).get('capture_color_adapter')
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
    count = min(len(pool.positions), target_limit, peak_limit, DENSITY["maximum_initial_points"])
    indices = np.linspace(0, len(pool.positions) - 1, count, dtype=np.int64)
    positions = pool.positions[indices].astype(np.float32)
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 0.01)
    cameras = _build_render_cameras(dataset, extent, torch)
    train_indices = tuple(view.camera_index for view in dataset.views_for_split("train"))
    pose_keys = {}
    pose_ids = {}
    for index in train_indices:
        camera = dataset.cameras[index]
        key = (camera.center_training_meters.tobytes(), camera.rotation_rows.tobytes())
        pose_ids[index] = pose_keys.setdefault(key, len(pose_keys))
    refinement_indices = _detail_refinement_indices(dataset, train_indices)
    refinement_start_update = math.floor(settings["fixed_updates"] * SUPERVISION["detail_refinement_start_fraction"]) + 1
    targets = capture_target_cache(dataset, train_indices, torch, "cuda", color_adapter)
    initialization = {'strategy': 'CapturedForeground', 'gaussians': count}
    if DENSITY['recolor_seeds'] or DENSITY['dense_initialization']:
        from .capture_initialization import initialize_capture
        pool, initialization = initialize_capture(dataset, targets, min(DENSITY['maximum_initial_points'],
            target_limit, peak_limit), DENSITY['dense_initialization'], DENSITY['recolor_seeds'])
        count = len(pool.positions)
        positions = pool.positions
        indices = np.arange(count)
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
    arguments.feature_lr = SUPERVISION['feature_lr']
    model.training_setup(arguments)
    supervision_identity = dict(SUPERVISION)
    if color_adapter is not None:
        supervision_identity['capture_color_adapter'] = color_adapter
    total_updates = settings["fixed_updates"]
    allocation_start = min(500, max(50, total_updates // 20))
    allocation_interval = min(100, max(10, total_updates // 50))
    density = _capture_density_for_schedule(total_updates, len(train_indices), allocation_start, allocation_interval)
    profile_fingerprint, density_fingerprint = sha256_json(supervision_identity), sha256_json(density)
    compatibility = _compatibility(document, dataset, profile_fingerprint, density_fingerprint, initialization)
    completed, final_loss = 0, 0.0
    allocation = CaptureAllocation(model,density,cameras=cameras,targets=targets,pose_ids=pose_ids)
    sampler = CaptureSampler(train_indices, refinement_indices, settings['seed'], settings['fixed_updates'],
        SUPERVISION['geometry_replay_fraction'], SUPERVISION['detail_refinement_start_fraction'])
    runtime = {}
    if document["resume"]["checkpoint"]:
        completed, final_loss = _restore(Path(document["resume"]["checkpoint"]), model, arguments, compatibility, torch, runtime)
        try:
            allocation.load_state_dict(runtime['allocation'])
            sampler.load_state_dict(runtime['sampler'])
            if len(allocation.ids) != len(model.get_xyz) or sum(sampler.usage.values()) != completed:
                raise ValueError('Capture runtime rows or update counts do not match the model')
            if ((allocation.birth>completed).any() or (allocation.last_mutation>completed).any() or (allocation.last_pose>=len(pose_keys)).any()
                    or (allocation.last_geometry_support_pose >= len(pose_keys)).any()
                    or (allocation.last_spill_pose >= len(pose_keys)).any()):
                raise ValueError('Capture checkpoint birth or pose metadata is invalid')
            if (not len(model.get_xyz) <= runtime['peak_count'] <= peak_limit or
                    not math.isfinite(runtime['loss_ema']) or runtime['loss_ema'] < 0 or
                    any(not isinstance(value, int) or value < 0 for value in runtime['mutation_totals'].values())):
                raise ValueError('Capture checkpoint diagnostics are invalid')
        except (ValueError, KeyError, TypeError) as error:
            raise TrainingError('checkpoint_invalid', str(error)) from error
        writer.emit("lifecycle", {"state": "resumed", "completed": completed})
    count = len(model.get_xyz)
    peak_count = runtime.get('peak_count', count)
    loss_ema = runtime.get('loss_ema', final_loss)
    mutation_totals = runtime.get('mutation_totals', {})
    writer.emit("lifecycle", {"state": "training", "completed": completed, "total": settings["fixed_updates"],
        "gaussians": count, "profile_fingerprint": profile_fingerprint, "density_fingerprint": density_fingerprint})
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    pipeline = _pipeline_arguments()
    view_updates = sampler.usage
    refinement_updates = sampler.refinement_usage
    checkpoint_interval = min(1000, max(50, settings['fixed_updates'] // 10))
    output = Path(document['output']['path'])
    last_metric_time = time.monotonic()
    last_phase = None
    for update in range(completed + 1, settings["fixed_updates"] + 1):
        refining = update >= refinement_start_update
        phase = ('bootstrap' if update < allocation_start else
            'allocation' if update < settings['fixed_updates'] * DENSITY['allocation_end_fraction'] else 'refinement')
        camera_index = sampler.draw(update)
        model.update_learning_rate(update)
        target = targets.get(camera_index)
        rendered = render(cameras[camera_index], model, pipeline, background, geometry_moments=True,
            attribution_mask=(target.coverage == 0).float() if update % DENSITY['evidence_interval'] == 0 else None)
        loss, components = capture_loss_components(rendered, target, torch)
        scale_evidence = allocation.scale_evidence()
        components['scale_prior'] = SUPERVISION['scale_prior_weight']*capture_scale_prior(model,scale_evidence,torch)
        loss = loss+components['scale_prior']
        if not torch.isfinite(loss).item():
            raise TrainingError("training_nonfinite", "Capture Training produced a non-finite loss")
        loss.backward()
        for parameter in (model._xyz, model._features_dc, model._scaling, model._rotation, model._opacity):
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise TrainingError("training_nonfinite", "Capture Training produced a non-finite gradient")
        with torch.no_grad():
            geometry_score = float(torch.stack([value.detach() for name, value in components.items()
                if name in {'coverage','free_space','depth','normal'}]).sum())
            sampler.observe(camera_index, geometry_score)
            if update % DENSITY['evidence_interval'] == 0:
                allocation.observe(model, rendered, target, cameras[camera_index], pose_ids[camera_index])
            if rendered["viewspace_points"].grad is not None:
                visible = rendered["radii"] > 0
                model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], rendered["radii"][visible].float())
                contributors = visible & (rendered["attribution"]["contribution"].reshape(-1) > 0)
                model.add_densification_stats(rendered["viewspace_points"], contributors)
            capture_optimizer_step(model, scale_evidence, torch)
            model.optimizer.zero_grad(set_to_none=True)
            model._scaling[:,:2].clamp_(min=math.log(extent*1e-5),max=math.log(extent))
            model._scaling[:,2].clamp_(min=math.log(extent*SUPERVISION['minimum_normal_scale_fraction']),max=math.log(extent))
            model._opacity.clamp_(-12.0, 12.0)
            model._features_dc.clamp_(min=-0.5 / 0.28209479177387814)
            if (phase != 'bootstrap' and update % allocation_interval == 0
                    and update <= settings['fixed_updates'] - DENSITY['grace_updates']):
                plan_started = time.perf_counter()
                plan = allocation.plan(model, update, phase, target_limit, peak_limit)
                plan_hash = sha256_json(dict(split=allocation.ids[plan.split].tolist(),clone=allocation.ids[plan.clone].tolist(),
                    prune=allocation.ids[plan.prune].tolist(),
                    surface=plan.surface['xyz'].tolist() if plan.surface is not None else [],update=update,unmet=plan.unmet))
                plan_seconds = time.perf_counter() - plan_started
                apply_started = time.perf_counter()
                active_before = len(model.get_xyz)
                live_count = allocation.apply(model, plan, update, target_limit, peak_limit)
                apply_seconds = time.perf_counter() - apply_started
                peak_count = max(peak_count, live_count)
                count = len(model.get_xyz)
                reasons = dict(plan.reason_counts, unmet_demand=plan.unmet)
                for reason, value in reasons.items():
                    mutation_totals[reason] = mutation_totals.get(reason, 0) + value
                writer.emit('density', dict(cycle=update, phase=phase, active_before=active_before,
                    active_after=count,peak=live_count,plan_sha256=plan_hash,
                    ordinary_mutations=len(plan.split)+len(plan.clone)+len(plan.prune)+reasons['validated_surface_reseed'],
                    mandatory_mutations=0,saturation=reasons['budget_limited_demand']>0,reason_counts=reasons,snapshot_seconds=0.,aggregate_seconds=0.,
                    window_seconds=0., plan_seconds=plan_seconds, apply_seconds=apply_seconds))
        final_loss = float(loss.detach())
        loss_ema = final_loss if update == 1 else .9 * loss_ema + .1 * final_loss
        if update % checkpoint_interval == 0:
            _save(output / 'checkpoints' / f'iteration_{update}.pt', model, update, compatibility, final_loss, torch,
                dict(allocation=allocation.state_dict(), sampler=sampler.state_dict(), peak_count=peak_count,
                    loss_ema=loss_ema, mutation_totals=mutation_totals))
        metric_time = time.monotonic()
        if update == completed + 1 or phase != last_phase or metric_time - last_metric_time >= 0.5 or update == settings["fixed_updates"]:
            last_metric_time = metric_time
            writer.emit("progress", {"completed": update, "total": settings["fixed_updates"]})
            writer.emit("metric", {"update": update, "loss": final_loss, "appearance_reference_penalty": 0.0,
                "appearance_gamut_penalty": 0.0, "phase": phase, "gaussians": count, "active_sh_degree": 0,
                "camera_index": camera_index, "loss_ema": loss_ema, "ema_old_weight": .9,
                "peak_gaussians": peak_count,
                "losses": dict(zip(components, torch.stack(tuple(components.values())).detach().cpu().tolist()))})
            writer.emit("resource", {"update": update, "gaussians": count, "peak_gaussians": peak_count, **resources.sample(torch)})
        last_phase = phase
    output = Path(document["output"]["path"])
    checkpoint = output / "checkpoints" / f"iteration_{settings['fixed_updates']}.pt"
    ply = output / "point_cloud" / f"iteration_{settings['fixed_updates']}" / "point_cloud.ply"
    result = output / "trainer-result.json"
    _save(checkpoint, model, settings["fixed_updates"], compatibility, final_loss, torch,
        dict(allocation=allocation.state_dict(), sampler=sampler.state_dict(), peak_count=peak_count,
            loss_ema=loss_ema, mutation_totals=mutation_totals))
    write_capture_ply(model, ply, color_adapter)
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
                            "draws": sampler.draws, "geometry_ema": sampler.ema,
                            "refinement_start_update": refinement_start_update,
                            "refinement_camera_indices": list(refinement_indices)},
        "target_cache": {"strategy": targets.strategy, "decoded_bytes": targets.decoded_bytes,
                         "resident_bytes": targets.resident_bytes},
        "trainer_fingerprint": document["trainer_fingerprint"], "supervision_profile": SCENE_SUPERVISION_PROFILE,
        "supervision_fingerprint": profile_fingerprint, "density_policy": SCENE_DENSITY_POLICY,
        "capture_color_adapter": color_adapter,
        "density_fingerprint": density_fingerprint, "initialization": initialization,
        "mutation_totals": mutation_totals,
        "allocation_evidence": {
            "surface_observed_cameras": len(allocation.surface.view_observations),
            "surface_sampling_draws": sum(1+(visits-1)//density['surface_observe_interval']
                for visits in allocation.surface.view_observations.values()),
            "scope": "recent decayed multi-view evidence; contribution is not reconstruction utility",
            "observed_gaussians": int((allocation.state['observations'] > 0).sum()),
            "geometry_supported_gaussians": int((allocation.state['geometry_support'] >= DENSITY['minimum_support']).sum()),
            "positive_contribution_gaussians": int((allocation.state['utility'] > 0).sum()),
            "mean_observations": float(allocation.state['observations'].mean()),
            "mean_coverage_demand": float((allocation.state['coverage'] / allocation.state['observations'].clamp_min(1)).mean()),
            "mean_rgb_demand": float((allocation.state['rgb'] / allocation.state['observations'].clamp_min(1)).mean()),
        },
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
