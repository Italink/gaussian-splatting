from __future__ import annotations

import math
from dataclasses import replace
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn

from .density import (
    COMPACT_MUTATION_PLAN_SCHEMA,
    MUTATION_PLAN_SCHEMA,
    PRUNE,
    RESEED,
    SPLIT,
    CompactMutationPlan,
    DensityContractError,
    GaussianMetadata,
    GaussianSnapshot,
    GaussianState,
    GaussianTrainable,
    MutationPlan,
    validate_mutation_plan,
)

_GROUP_ATTRIBUTES = {
    "xyz": "_xyz",
    "f_dc": "_features_dc",
    "f_rest": "_features_rest",
    "opacity": "_opacity",
    "scaling": "_scaling",
    "rotation": "_rotation",
}


def install_initial_snapshot(
    model: Any,
    snapshot: GaussianSnapshot,
    camera_infos: list[Any] | tuple[Any, ...],
    *,
    device: str | torch.device = "cuda",
    spatial_lr_scale: float = 1.0,
) -> tuple[GaussianMetadata, ...]:
    if model.optimizer is not None:
        raise DensityContractError(
            "atomic_state_invalid",
            "Initial snapshot must be installed before training setup",
        )
    ordered = tuple(
        sorted(snapshot.gaussians, key=lambda item: item.metadata.stable_id)
    )
    if not ordered:
        raise DensityContractError("initialization_failed", "Initial snapshot is empty")
    target_device = torch.device(device)
    rows = _all_parameter_rows(ordered, target_device, torch.float32)
    for name, attribute in _GROUP_ATTRIBUTES.items():
        setattr(model, attribute, nn.Parameter(rows[name].requires_grad_(True)))
    count = len(ordered)
    model.max_radii2D = torch.zeros(count, device=target_device)
    model.xyz_gradient_accum = torch.zeros((count, 1), device=target_device)
    model.denom = torch.zeros((count, 1), device=target_device)
    model.tmp_radii = torch.zeros(count, device=target_device)
    model.spatial_lr_scale = float(spatial_lr_scale)
    model.exposure_mapping = {
        camera.image_name: index for index, camera in enumerate(camera_infos)
    }
    model.pretrained_exposures = None
    exposure = torch.eye(3, 4, device=target_device)[None].repeat(
        len(camera_infos), 1, 1
    )
    model._exposure = nn.Parameter(exposure.requires_grad_(True))
    return tuple(item.metadata for item in ordered)


def snapshot_from_gaussian_model(
    model: Any,
    metadata: tuple[GaussianMetadata, ...],
    *,
    cycle: int,
) -> GaussianSnapshot:
    count = int(model.get_xyz.shape[0])
    if len(metadata) != count:
        raise DensityContractError(
            "atomic_state_invalid", "Gaussian metadata does not match model rows"
        )
    position = model.get_xyz.detach().cpu()
    sh_dc = model.get_features_dc.detach().reshape(count, 3).cpu()
    sh_rest = (
        model.get_features_rest.detach()
        .transpose(1, 2)
        .flatten(start_dim=1)
        .cpu()
    )
    opacity = model._opacity.detach().reshape(count).cpu()
    scale = model.get_scaling.detach().cpu()
    rotation = model.get_rotation.detach().cpu()
    gaussians = []
    for index, item_metadata in enumerate(metadata):
        gaussians.append(
            GaussianState(
                trainable=GaussianTrainable(
                    position=tuple(float(value) for value in position[index]),
                    sh_dc=tuple(float(value) for value in sh_dc[index]),
                    sh_rest=tuple(float(value) for value in sh_rest[index]),
                    opacity_logit=float(opacity[index]),
                    scale=tuple(float(value) for value in scale[index]),
                    rotation_wxyz=tuple(float(value) for value in rotation[index]),
                ),
                metadata=item_metadata,
            )
        )
    return GaussianSnapshot(cycle=cycle, gaussians=tuple(gaussians))


def apply_plan_to_gaussian_model(
    model: Any,
    metadata: tuple[GaussianMetadata, ...],
    plan: MutationPlan,
    *,
    commit_hook: Callable[[int, str], None] | None = None,
    trusted: bool = False,
) -> tuple[GaussianMetadata, ...]:
    if plan.schema != MUTATION_PLAN_SCHEMA or model.optimizer is None:
        raise DensityContractError(
            "plan_invalid", "Torch mutation apply is unavailable"
        )
    if len(metadata) != plan.active_before:
        raise DensityContractError(
            "plan_invalid", "Mutation Plan does not match Gaussian metadata"
        )
    final = (
        tuple(sorted(plan.final_gaussians, key=lambda item: item.metadata.stable_id))
        if trusted
        else validate_mutation_plan(
            plan, tuple(item.stable_id for item in metadata)
        )
    )
    current_ids = tuple(item.stable_id for item in metadata)
    final_ids = tuple(item.metadata.stable_id for item in final)
    if not plan.operations and final_ids == current_ids:
        return metadata
    old_index = {item.stable_id: index for index, item in enumerate(metadata)}
    previous_indices = torch.tensor(
        [old_index.get(item.metadata.stable_id, -1) for item in final],
        device=model.get_xyz.device,
        dtype=torch.int64,
    )
    retained_final_indices = (previous_indices >= 0).nonzero().flatten()
    retained_old_indices = previous_indices.index_select(
        0, retained_final_indices
    )
    new_final_indices = (previous_indices < 0).nonzero().flatten()
    new_gaussians = tuple(
        final[index] for index in new_final_indices.detach().cpu().tolist()
    )

    groups = {group.get("name"): group for group in model.optimizer.param_groups}
    if set(groups) != set(_GROUP_ATTRIBUTES) or any(
        len(group["params"]) != 1 for group in groups.values()
    ):
        raise DensityContractError(
            "atomic_state_invalid", "Optimizer parameter groups are invalid"
        )
    candidates = {}
    candidate_states = {}
    for name in _GROUP_ATTRIBUTES:
        group = groups[name]
        old_parameter = group["params"][0]
        values = torch.empty(
            (len(final), *old_parameter.shape[1:]),
            device=old_parameter.device,
            dtype=old_parameter.dtype,
        )
        if retained_final_indices.numel() > 0:
            values.index_copy_(
                0,
                retained_final_indices,
                old_parameter.detach().index_select(0, retained_old_indices),
            )
        if new_final_indices.numel() > 0:
            new_rows = torch.cat(
                tuple(
                    _parameter_row(name, gaussian, old_parameter)
                    for gaussian in new_gaussians
                ),
                dim=0,
            )
            values.index_copy_(0, new_final_indices, new_rows)
        candidate = nn.Parameter(values.contiguous().requires_grad_(True))
        candidates[name] = candidate
        candidate_states[name] = _migrate_optimizer_state(
            model.optimizer.state.get(old_parameter),
            old_parameter,
            candidate,
            retained_final_indices,
            retained_old_indices,
        )

    old_parameters = {
        name: groups[name]["params"][0] for name in _GROUP_ATTRIBUTES
    }
    old_attributes = {
        attribute: getattr(model, attribute)
        for attribute in _GROUP_ATTRIBUTES.values()
    }
    old_optimizer_state = dict(model.optimizer.state)
    old_auxiliary = {
        name: getattr(model, name, None)
        for name in ("max_radii2D", "xyz_gradient_accum", "denom", "tmp_radii")
    }
    try:
        for index, (name, attribute) in enumerate(_GROUP_ATTRIBUTES.items()):
            old_parameter = old_parameters[name]
            model.optimizer.state.pop(old_parameter, None)
            groups[name]["params"][0] = candidates[name]
            if candidate_states[name] is not None:
                model.optimizer.state[candidates[name]] = candidate_states[name]
            setattr(model, attribute, candidates[name])
            if commit_hook is not None:
                commit_hook(index, name)
        count = len(final)
        device = candidates["xyz"].device
        dtype = candidates["xyz"].dtype
        model.max_radii2D = torch.zeros(count, device=device, dtype=dtype)
        model.xyz_gradient_accum = torch.zeros((count, 1), device=device, dtype=dtype)
        model.denom = torch.zeros((count, 1), device=device, dtype=dtype)
        model.tmp_radii = torch.zeros(count, device=device, dtype=dtype)
    except Exception:
        for name, attribute in _GROUP_ATTRIBUTES.items():
            groups[name]["params"][0] = old_parameters[name]
            setattr(model, attribute, old_attributes[attribute])
        model.optimizer.state.clear()
        model.optimizer.state.update(old_optimizer_state)
        for name, value in old_auxiliary.items():
            setattr(model, name, value)
        raise
    return tuple(item.metadata for item in final)


def apply_compact_plan_to_gaussian_model(
    model: Any,
    metadata: tuple[GaussianMetadata, ...],
    plan: CompactMutationPlan,
    *,
    commit_hook: Callable[[int, str], None] | None = None,
    surface_query: Any = None,
) -> tuple[GaussianMetadata, ...]:
    if plan.schema != COMPACT_MUTATION_PLAN_SCHEMA or model.optimizer is None:
        raise DensityContractError(
            "plan_invalid", "Compact Torch mutation apply is unavailable"
        )
    if len(metadata) != plan.active_before:
        raise DensityContractError(
            "plan_invalid", "Compact plan does not match Gaussian metadata"
        )
    if not plan.mutations:
        if plan.active_after != len(metadata):
            raise DensityContractError(
                "plan_invalid", "Empty compact plan changes the active count"
            )
        return metadata

    old_index = {item.stable_id: index for index, item in enumerate(metadata)}
    removed_ids = {
        mutation.parent_id for mutation in plan.mutations if mutation.kind in (PRUNE, RESEED, SPLIT)
    }
    outputs = tuple(
        output for mutation in plan.mutations for output in mutation.outputs
    )
    output_ids = [output.state.metadata.stable_id for output in outputs]
    if (
        any(mutation.parent_id not in old_index for mutation in plan.mutations)
        or len(output_ids) != len(set(output_ids))
        or set(output_ids) & (set(old_index) - removed_ids)
        or any(
            not math.isfinite(output.geometry_scale_divisor)
            or output.geometry_scale_divisor < 1.0
            or not math.isfinite(output.geometry_tangent_offset_ratio)
            or abs(output.geometry_tangent_offset_ratio) > 1.0
            or (
                output.geometry_tangent_offset_ratio != 0.0
                and output.inherit_geometry_from is None
            )
            for output in outputs
        )
    ):
        raise DensityContractError(
            "plan_invalid", "Compact mutation identities are inconsistent"
        )
    retained_old_values = [
        index for index, item in enumerate(metadata) if item.stable_id not in removed_ids
    ]
    final_metadata = tuple(metadata[index] for index in retained_old_values) + tuple(
        output.state.metadata for output in outputs
    )
    if (
        len(final_metadata) != plan.active_after
        or len(final_metadata) > plan.budget.target
        or plan.peak_during_apply > plan.budget.peak
    ):
        raise DensityContractError(
            "plan_invalid", "Compact mutation count violates the Budget Envelope"
        )

    device = model.get_xyz.device
    retained_old_indices = torch.tensor(
        retained_old_values, device=device, dtype=torch.int64
    )
    retained_final_indices = torch.arange(
        len(retained_old_values), device=device, dtype=torch.int64
    )
    groups = {group.get("name"): group for group in model.optimizer.param_groups}
    if set(groups) != set(_GROUP_ATTRIBUTES) or any(
        len(group["params"]) != 1 for group in groups.values()
    ):
        raise DensityContractError(
            "atomic_state_invalid", "Optimizer parameter groups are invalid"
        )

    candidates = {}
    candidate_states = {}
    appearance_groups = {"f_dc", "f_rest", "opacity"}
    geometry_groups = {"xyz", "scaling", "rotation"}
    source_rows = _all_parameter_rows(
        tuple(output.state for output in outputs), device, model.get_xyz.dtype
    ) if outputs else {
        name: groups[name]["params"][0].new_empty((0, *groups[name]["params"][0].shape[1:]))
        for name in _GROUP_ATTRIBUTES
    }
    for name in _GROUP_ATTRIBUTES:
        group = groups[name]
        old_parameter = group["params"][0]
        retained = old_parameter.detach().index_select(0, retained_old_indices)
        inherited_final_indices = []
        inherited_old_indices = []
        for output_index, output in enumerate(outputs):
            inherited_id = (
                output.inherit_appearance_from
                if name in appearance_groups
                else output.inherit_geometry_from
                if name in geometry_groups
                else None
            )
            use_source_base_color = (
                name == "f_dc" and output.initialize_base_color_from_source
            )
            if inherited_id is not None and not use_source_base_color:
                inherited_index = old_index.get(inherited_id)
                if inherited_index is None:
                    raise DensityContractError(
                        "plan_invalid", "Compact inheritance parent is missing"
                    )
                inherited_final_indices.append(output_index)
                inherited_old_indices.append(inherited_index)
        new_values = source_rows[name]
        if inherited_final_indices:
            destination = torch.tensor(
                inherited_final_indices, device=device, dtype=torch.int64
            )
            source = torch.tensor(
                inherited_old_indices, device=device, dtype=torch.int64
            )
            new_values.index_copy_(
                0,
                destination,
                old_parameter.detach().index_select(0, source),
            )
        if name == "scaling":
            divisors = torch.tensor(
                [output.geometry_scale_divisor for output in outputs],
                device=device,
                dtype=new_values.dtype,
            ).log_()
            new_values = new_values - divisors[:, None]
        elif name == "xyz":
            parent_indices = torch.tensor(
                [
                    old_index.get(output.inherit_geometry_from, 0)
                    for output in outputs
                ],
                device=device,
                dtype=torch.int64,
            )
            ratios = torch.tensor(
                [output.geometry_tangent_offset_ratio for output in outputs],
                device=device,
                dtype=new_values.dtype,
            )
            parent_scaling = model._scaling.detach().index_select(
                0, parent_indices
            )
            parent_rotation = model._rotation.detach().index_select(
                0, parent_indices
            )
            tangent_axis = torch.argmax(parent_scaling[:, :2], dim=1, keepdim=True)
            selected_scale = parent_scaling[:, :2].exp().gather(
                1, tangent_axis
            )
            local_offset = torch.zeros_like(new_values)
            local_offset.scatter_(1, tangent_axis, selected_scale * ratios[:, None])
            new_values = new_values + _rotate_vectors_wxyz(
                local_offset, parent_rotation
            )
            if surface_query is not None and outputs:
                closest, normals, triangles = surface_query.nearest_arrays(new_values.detach().cpu().numpy())
                new_values = torch.as_tensor(closest, device=device, dtype=new_values.dtype)
                final_metadata = tuple(metadata[index] for index in retained_old_values) + tuple(
                    replace(output.state.metadata, anchor=replace(
                        output.state.metadata.anchor,
                        position=tuple(float(value) for value in closest[index]),
                        normal=tuple(float(value) for value in normals[index]),
                        material_index=int(surface_query.mesh.material_indices[triangles[index]]),
                    )) for index, output in enumerate(outputs)
                )
        values = torch.cat((retained, new_values), dim=0)
        candidate = nn.Parameter(values.contiguous().requires_grad_(True))
        candidates[name] = candidate
        candidate_states[name] = _migrate_optimizer_state(
            model.optimizer.state.get(old_parameter),
            old_parameter,
            candidate,
            retained_final_indices,
            retained_old_indices,
        )

    old_parameters = {
        name: groups[name]["params"][0] for name in _GROUP_ATTRIBUTES
    }
    old_attributes = {
        attribute: getattr(model, attribute)
        for attribute in _GROUP_ATTRIBUTES.values()
    }
    old_optimizer_state = dict(model.optimizer.state)
    old_auxiliary = {
        name: getattr(model, name, None)
        for name in ("max_radii2D", "xyz_gradient_accum", "denom", "tmp_radii")
    }
    try:
        for index, (name, attribute) in enumerate(_GROUP_ATTRIBUTES.items()):
            old_parameter = old_parameters[name]
            model.optimizer.state.pop(old_parameter, None)
            groups[name]["params"][0] = candidates[name]
            if candidate_states[name] is not None:
                model.optimizer.state[candidates[name]] = candidate_states[name]
            setattr(model, attribute, candidates[name])
            if commit_hook is not None:
                commit_hook(index, name)
        count = len(final_metadata)
        dtype = candidates["xyz"].dtype
        model.max_radii2D = torch.zeros(count, device=device, dtype=dtype)
        model.xyz_gradient_accum = torch.zeros((count, 1), device=device, dtype=dtype)
        model.denom = torch.zeros((count, 1), device=device, dtype=dtype)
        model.tmp_radii = torch.zeros(count, device=device, dtype=dtype)
    except Exception:
        for name, attribute in _GROUP_ATTRIBUTES.items():
            groups[name]["params"][0] = old_parameters[name]
            setattr(model, attribute, old_attributes[attribute])
        model.optimizer.state.clear()
        model.optimizer.state.update(old_optimizer_state)
        for name, value in old_auxiliary.items():
            setattr(model, name, value)
        raise
    return final_metadata


def _rotate_vectors_wxyz(vectors: Tensor, quaternions: Tensor) -> Tensor:
    normalized = torch.nn.functional.normalize(quaternions, dim=1)
    real = normalized[:, :1]
    imaginary = normalized[:, 1:]
    return vectors + 2.0 * torch.cross(
        imaginary,
        torch.cross(imaginary, vectors, dim=1) + real * vectors,
        dim=1,
    )


def _all_parameter_rows(
    gaussians: tuple[GaussianState, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    trainables = tuple(gaussian.trainable for gaussian in gaussians)
    rest_lengths = {len(trainable.sh_rest) for trainable in trainables}
    if len(rest_lengths) != 1 or next(iter(rest_lengths)) % 3 != 0:
        raise DensityContractError("invalid_snapshot", "SH rest shape is invalid")
    coefficients = next(iter(rest_lengths)) // 3
    rest = torch.tensor(
        [trainable.sh_rest for trainable in trainables],
        device=device,
        dtype=dtype,
    ).reshape(len(trainables), 3, coefficients).transpose(1, 2).contiguous()
    return {
        "xyz": torch.tensor(
            [trainable.position for trainable in trainables],
            device=device,
            dtype=dtype,
        ),
        "f_dc": torch.tensor(
            [trainable.sh_dc for trainable in trainables],
            device=device,
            dtype=dtype,
        ).unsqueeze(1),
        "f_rest": rest,
        "opacity": torch.tensor(
            [trainable.opacity_logit for trainable in trainables],
            device=device,
            dtype=dtype,
        ).unsqueeze(1),
        "scaling": torch.tensor(
            [
                [_log_scale(scale) for scale in trainable.scale]
                for trainable in trainables
            ],
            device=device,
            dtype=dtype,
        ),
        "rotation": torch.tensor(
            [trainable.rotation_wxyz for trainable in trainables],
            device=device,
            dtype=dtype,
        ),
    }


def _parameter_row(name: str, gaussian: GaussianState, like: Any) -> Tensor:
    trainable = gaussian.trainable
    if name == "xyz":
        value = [trainable.position]
    elif name == "f_dc":
        value = [[trainable.sh_dc]]
    elif name == "f_rest":
        coefficients = len(trainable.sh_rest) // 3
        if coefficients * 3 != len(trainable.sh_rest):
            raise DensityContractError("invalid_snapshot", "SH rest shape is invalid")
        value = torch.tensor(
            trainable.sh_rest, device=like.device, dtype=like.dtype
        ).reshape(1, 3, coefficients).transpose(1, 2)
        return value.contiguous()
    elif name == "opacity":
        value = [[trainable.opacity_logit]]
    elif name == "scaling":
        value = [[_log_scale(scale) for scale in trainable.scale]]
    elif name == "rotation":
        value = [trainable.rotation_wxyz]
    else:
        raise DensityContractError(
            "atomic_state_invalid", f"Unknown tensor group {name}"
        )
    return torch.tensor(value, device=like.device, dtype=like.dtype)


def _log_scale(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise DensityContractError("invalid_snapshot", "Gaussian scale is invalid")
    return math.log(value)


def _migrate_optimizer_state(
    state: dict[str, Any] | None,
    old_parameter: Tensor,
    new_parameter: Tensor,
    retained_final_indices: Tensor,
    retained_old_indices: Tensor,
) -> dict[str, Any] | None:
    if state is None:
        return None
    migrated = {}
    for key, value in state.items():
        if isinstance(value, Tensor) and value.shape == old_parameter.shape:
            result = torch.zeros_like(new_parameter)
            if retained_final_indices.numel() > 0:
                result.index_copy_(
                    0,
                    retained_final_indices,
                    value.index_select(0, retained_old_indices),
                )
            migrated[key] = result
        elif isinstance(value, Tensor):
            migrated[key] = value.clone()
        else:
            migrated[key] = value
    return migrated
