from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

try:
    from fused_ssim import FusedSSIMMap as _FusedSSIMMap
except (ImportError, OSError):
    _FusedSSIMMap = None

from .contract import (
    DATASET_SCHEMA,
    RASTERIZER_CONTRACT,
    RGB_ONLY_SUPERVISION_PROFILE,
    SUPERVISION_PROFILE,
)

PROFILE_SCHEMA = "gosmos-supervision-profile/v1"
PROFILE_FINGERPRINT_SCHEMA = "gosmos-supervision-fingerprint/v1"

GEOMETRY_BOOTSTRAP = "geometry_bootstrap"
JOINT_ALLOCATION = "joint_allocation"
SURFACE_REFINEMENT = "surface_refinement"

TERM_RGB_L1 = "rgb_l1"
TERM_RGB_DSSIM = "rgb_dssim"
TERM_COVERAGE = "coverage"
TERM_FREE_SPACE = "free_space"
TERM_DEPTH_MOMENT = "depth_moment"
TERM_DEPTH_CONDITIONAL = "depth_conditional"
TERM_RAY_CONCENTRATION = "ray_concentration"
TERM_NORMAL_MOMENT = "normal_moment"
TERM_NORMAL_DIRECTION = "normal_direction"
TERM_AXIS_ALIGNMENT = "axis_alignment"
TERM_NORMAL_THICKNESS = "normal_thickness"
TERM_SURFACE_SHELL = "surface_shell"

ALL_TERMS = (
    TERM_RGB_L1,
    TERM_RGB_DSSIM,
    TERM_COVERAGE,
    TERM_FREE_SPACE,
    TERM_DEPTH_MOMENT,
    TERM_DEPTH_CONDITIONAL,
    TERM_RAY_CONCENTRATION,
    TERM_NORMAL_MOMENT,
    TERM_NORMAL_DIRECTION,
    TERM_AXIS_ALIGNMENT,
    TERM_NORMAL_THICKNESS,
    TERM_SURFACE_SHELL,
)


class SupervisionContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PhaseDefinition:
    name: str
    end_numerator: int
    end_denominator: int
    allows_net_densification: bool
    allows_budget_neutral_reallocation: bool
    weights: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ProfileDefinition:
    schema: str
    profile_id: str
    lifecycle: str
    required_dataset: str
    required_rasterizer: str
    required_features: tuple[str, ...]
    evidence_terms: tuple[str, ...]
    hard_shell_evidence: bool
    phases: tuple[PhaseDefinition, ...]
    coverage_epsilon: str
    core_coverage: str
    predicted_alpha_floor: str
    relative_huber_beta: str
    charbonnier_epsilon: str
    free_space_tail_weight: str
    depth_relative_floor: str
    depth_discontinuity_relative: str
    depth_discontinuity_absolute: str
    shell_soft_extent_ratio: str
    shell_soft_floor_meters: str
    shell_soft_ceiling_meters: str
    shell_hard_multiplier: str
    shell_hard_ceiling_meters: str
    thickness_extent_ratio: str
    thickness_floor_meters: str
    thickness_ceiling_meters: str


@dataclass(frozen=True)
class PhaseState:
    name: str
    index: int
    start_update: int
    end_update: int
    allows_net_densification: bool
    allows_budget_neutral_reallocation: bool
    weights: tuple[tuple[str, float], ...]

    def weight(self, term: str) -> float:
        for name, value in self.weights:
            if name == term:
                return value
        raise KeyError(term)


@dataclass(frozen=True)
class ShellBands:
    soft_meters: float
    hard_meters: float
    normal_thickness_meters: float


@dataclass(frozen=True)
class TargetMoments:
    color: Tensor
    coverage: Tensor
    inverse_depth: Tensor
    normal: Tensor
    boundary_mask: Tensor | None = None
    depth_discontinuity_mask: Tensor | None = None
    coverage_quantum: float = 0.0
    inverse_depth_quantum: float = 0.0


@dataclass(frozen=True)
class RenderMoments:
    color: Tensor
    alpha: Tensor
    inverse_depth: Tensor
    normal: Tensor
    inverse_depth_squared: Tensor


@dataclass(frozen=True)
class SurfaceBatch:
    centers: Tensor
    scales: Tensor
    rotations: Tensor
    closest_points: Tensor
    reference_normals: Tensor
    valid: Tensor


@dataclass(frozen=True)
class RasterAttribution:
    visibility: Tensor
    contribution: Tensor
    projected_footprint: Tensor
    means2d: Tensor


@dataclass(frozen=True)
class TermDiagnostic:
    name: str
    value: Tensor
    weighted_value: Tensor
    weight: float
    support_count: int
    unit: str


@dataclass(frozen=True)
class EvidenceChannel:
    name: str
    values: Tensor
    valid: Tensor
    support_count: int
    unit: str


@dataclass(frozen=True)
class GaussianEvidence:
    visibility: Tensor
    contribution: Tensor
    projected_footprint: Tensor
    means2d: Tensor
    hard_shell_eligible: Tensor
    surface_distance_meters: Tensor
    axis_error: Tensor
    normal_thickness_ratio: Tensor

    def optimization_pressure(self) -> Tensor:
        if self.means2d.grad is None:
            raise RuntimeError("means2d.grad is unavailable before backward")
        return self.means2d.grad[:, :2].norm(dim=1).detach()


@dataclass(frozen=True)
class DensityEvidence:
    pixel_channels: tuple[EvidenceChannel, ...]
    gaussian: GaussianEvidence

    def pixel(self, name: str) -> EvidenceChannel:
        for channel in self.pixel_channels:
            if channel.name == name:
                return channel
        raise KeyError(name)


@dataclass(frozen=True)
class SupervisionResult:
    total_loss: Tensor
    diagnostics: tuple[TermDiagnostic, ...]
    evidence: DensityEvidence | None
    phase: PhaseState
    shell_bands: ShellBands
    profile_fingerprint: str

    def diagnostic(self, name: str) -> TermDiagnostic:
        for diagnostic in self.diagnostics:
            if diagnostic.name == name:
                return diagnostic
        raise KeyError(name)


def _weights(**values: str) -> tuple[tuple[str, str], ...]:
    missing = set(ALL_TERMS) - set(values)
    extra = set(values) - set(ALL_TERMS)
    if missing or extra:
        raise RuntimeError(
            f"Invalid profile term set: missing={missing}, extra={extra}"
        )
    return tuple((name, values[name]) for name in ALL_TERMS)


_DRAFT_DEFINITION = ProfileDefinition(
    schema=PROFILE_SCHEMA,
    profile_id=SUPERVISION_PROFILE,
    lifecycle="draft",
    required_dataset=DATASET_SCHEMA,
    required_rasterizer=RASTERIZER_CONTRACT,
    required_features=(
        "native_dataset_adapter",
        "raw_png16_moments",
        "deterministic_surface_queries",
        "native_raster_geometry_moments",
        "raster_attribution_v1",
        "exact_geometry_supervision_draft",
        "typed_density_evidence",
        "dual_band_surface_shell",
        "fused_masked_ssim_v1",
        "sparse_exact_supervision_v1",
        "basecolor_sh0_v1",
        "packed_mixed_precision_target_cache_v1",
        "free_space_tail_regularization_v1",
    ),
    evidence_terms=(
        TERM_RGB_L1,
        TERM_COVERAGE,
        TERM_FREE_SPACE,
        TERM_DEPTH_MOMENT,
        TERM_DEPTH_CONDITIONAL,
        TERM_RAY_CONCENTRATION,
        TERM_NORMAL_MOMENT,
        TERM_NORMAL_DIRECTION,
    ),
    hard_shell_evidence=True,
    phases=(
        PhaseDefinition(
            name=GEOMETRY_BOOTSTRAP,
            end_numerator=1,
            end_denominator=5,
            allows_net_densification=False,
            allows_budget_neutral_reallocation=False,
            weights=_weights(
                rgb_l1="0.15",
                rgb_dssim="0.05",
                coverage="1.0",
                free_space="1.0",
                depth_moment="1.0",
                depth_conditional="0.5",
                ray_concentration="0.25",
                normal_moment="0.5",
                normal_direction="0.25",
                axis_alignment="0.5",
                normal_thickness="0.5",
                surface_shell="1.0",
            ),
        ),
        PhaseDefinition(
            name=JOINT_ALLOCATION,
            end_numerator=4,
            end_denominator=5,
            allows_net_densification=True,
            allows_budget_neutral_reallocation=True,
            weights=_weights(
                rgb_l1="0.8",
                rgb_dssim="0.2",
                coverage="0.8",
                free_space="1.0",
                depth_moment="0.7",
                depth_conditional="0.3",
                ray_concentration="0.2",
                normal_moment="0.35",
                normal_direction="0.2",
                axis_alignment="0.25",
                normal_thickness="0.25",
                surface_shell="0.75",
            ),
        ),
        PhaseDefinition(
            name=SURFACE_REFINEMENT,
            end_numerator=1,
            end_denominator=1,
            allows_net_densification=False,
            allows_budget_neutral_reallocation=True,
            weights=_weights(
                rgb_l1="0.8",
                rgb_dssim="0.2",
                coverage="0.8",
                free_space="1.0",
                depth_moment="0.5",
                depth_conditional="0.3",
                ray_concentration="0.15",
                normal_moment="0.3",
                normal_direction="0.2",
                axis_alignment="0.2",
                normal_thickness="0.25",
                surface_shell="0.6",
            ),
        ),
    ),
    coverage_epsilon="0.0000152587890625",
    core_coverage="0.95",
    predicted_alpha_floor="0.05",
    relative_huber_beta="0.05",
    charbonnier_epsilon="0.001",
    free_space_tail_weight="2.0",
    depth_relative_floor="0.0001",
    depth_discontinuity_relative="0.05",
    depth_discontinuity_absolute="0.001",
    shell_soft_extent_ratio="0.0025",
    shell_soft_floor_meters="0.00025",
    shell_soft_ceiling_meters="0.01",
    shell_hard_multiplier="3.0",
    shell_hard_ceiling_meters="0.03",
    thickness_extent_ratio="0.001",
    thickness_floor_meters="0.0001",
    thickness_ceiling_meters="0.005",
)


def _rgb_only_phase(definition: PhaseDefinition) -> PhaseDefinition:
    weights = dict(definition.weights)
    return replace(
        definition,
        weights=tuple(
            (term, weights[term] if term in {TERM_RGB_L1, TERM_RGB_DSSIM} else "0.0")
            for term in ALL_TERMS
        ),
    )


_RGB_ONLY_DEFINITION = replace(
    _DRAFT_DEFINITION,
    profile_id=RGB_ONLY_SUPERVISION_PROFILE,
    evidence_terms=(TERM_RGB_L1,),
    hard_shell_evidence=False,
    phases=tuple(_rgb_only_phase(phase) for phase in _DRAFT_DEFINITION.phases),
)


def _canonical_value(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _canonical_value(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    if isinstance(value, tuple):
        return [_canonical_value(item) for item in value]
    return value


def _sha256(value: Any) -> str:
    encoded = json.dumps(
        _canonical_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def _float(value: str) -> float:
    return float(value)


def _require_finite(name: str, tensor: Tensor) -> None:
    if not tensor.is_floating_point():
        raise SupervisionContractError(
            "invalid_tensor", f"{name} must be floating point"
        )
    if not torch.isfinite(tensor).all().item():
        raise SupervisionContractError(
            "invalid_tensor", f"{name} contains non-finite values"
        )


def _require_chw(
    name: str,
    tensor: Tensor,
    channels: int,
    shape: tuple[int, int] | None = None,
    *,
    validate_values: bool = True,
) -> tuple[int, int]:
    if tensor.ndim != 3 or tensor.shape[0] != channels:
        raise SupervisionContractError(
            "invalid_tensor", f"{name} must have shape ({channels}, height, width)"
        )
    if validate_values:
        _require_finite(name, tensor)
    actual = (tensor.shape[1], tensor.shape[2])
    if shape is not None and actual != shape:
        raise SupervisionContractError(
            "invalid_tensor", f"{name} dimensions do not match"
        )
    return actual


def _require_bool_mask(name: str, tensor: Tensor, shape: tuple[int, int]) -> None:
    if tensor.dtype != torch.bool or tensor.shape != (1, *shape):
        raise SupervisionContractError(
            "invalid_tensor", f"{name} must have bool shape (1, height, width)"
        )


def _require_tensor_domain(
    reference_name: str,
    reference: Tensor,
    tensors: tuple[tuple[str, Tensor], ...],
) -> None:
    for name, tensor in tensors:
        if tensor.device != reference.device:
            raise SupervisionContractError(
                "invalid_tensor",
                f"{name} must be on the same device as {reference_name}",
            )
        if tensor.is_floating_point() and tensor.dtype != reference.dtype:
            raise SupervisionContractError(
                "invalid_tensor", f"{name} must have the same dtype as {reference_name}"
            )


def _masked_mean(
    values: Tensor, valid: Tensor, *, collect_support: bool = True
) -> tuple[Tensor, int]:
    if values.shape != valid.shape:
        raise RuntimeError("Masked reduction shapes do not match")
    weights = valid.to(values.dtype)
    support_tensor = weights.sum()
    support = int(support_tensor.item()) if collect_support else -1
    denominator = support_tensor.clamp_min(1.0)
    return (values * weights).sum() / denominator, support


def _charbonnier(values: Tensor, epsilon: float) -> Tensor:
    return torch.sqrt(values.square() + epsilon * epsilon) - epsilon


def _relative_huber(residual: Tensor, beta: float) -> Tensor:
    absolute = residual.abs()
    return torch.where(
        absolute < beta,
        0.5 * residual.square() / beta,
        absolute - 0.5 * beta,
    )


def _masked_dssim(
    prediction: Tensor, target: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    if prediction.is_cuda and _FusedSSIMMap is not None:
        mask_values = mask.to(prediction.dtype)
        ssim = _FusedSSIMMap.apply(
            0.01**2,
            0.03**2,
            (prediction * mask_values).unsqueeze(0),
            (target * mask_values).unsqueeze(0),
            "same",
            True,
        )
        loss = ((1.0 - ssim) * 0.5).mean(dim=1).squeeze(0).unsqueeze(0)
        return loss, mask

    prediction_batch = prediction.unsqueeze(0)
    target_batch = target.unsqueeze(0)
    mask_batch = mask.unsqueeze(0).to(prediction.dtype)
    kernel = torch.ones((1, 1, 3, 3), dtype=prediction.dtype, device=prediction.device)
    channel_kernel = kernel.expand(3, 1, 3, 3)
    counts = F.conv2d(mask_batch, kernel, padding=1)
    safe_counts = counts.clamp_min(1.0)

    def local_sum(values: Tensor) -> Tensor:
        return F.conv2d(values * mask_batch, channel_kernel, padding=1, groups=3)

    mean_prediction = local_sum(prediction_batch) / safe_counts
    mean_target = local_sum(target_batch) / safe_counts
    variance_prediction = (
        local_sum(prediction_batch.square()) / safe_counts - mean_prediction.square()
    ).clamp_min(0.0)
    variance_target = (
        local_sum(target_batch.square()) / safe_counts - mean_target.square()
    ).clamp_min(0.0)
    covariance = (
        local_sum(prediction_batch * target_batch) / safe_counts
        - mean_prediction * mean_target
    )
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2.0 * mean_prediction * mean_target + c1) * (2.0 * covariance + c2)) / (
        (mean_prediction.square() + mean_target.square() + c1)
        * (variance_prediction + variance_target + c2)
    )
    loss = ((1.0 - ssim) * 0.5).mean(dim=1, keepdim=True).squeeze(0)
    return loss, (counts > 0).squeeze(0)


def _derive_depth_discontinuity(
    conditional_inverse_depth: Tensor,
    core: Tensor,
    relative_threshold: float,
    absolute_threshold: float,
) -> Tensor:
    discontinuity = torch.zeros_like(core)

    left = conditional_inverse_depth[:, :, :-1]
    right = conditional_inverse_depth[:, :, 1:]
    pair_valid = core[:, :, :-1] & core[:, :, 1:]
    threshold = absolute_threshold + relative_threshold * torch.maximum(left, right)
    pair = pair_valid & ((left - right).abs() > threshold)
    discontinuity[:, :, :-1] |= pair
    discontinuity[:, :, 1:] |= pair

    top = conditional_inverse_depth[:, :-1, :]
    bottom = conditional_inverse_depth[:, 1:, :]
    pair_valid = core[:, :-1, :] & core[:, 1:, :]
    threshold = absolute_threshold + relative_threshold * torch.maximum(top, bottom)
    pair = pair_valid & ((top - bottom).abs() > threshold)
    discontinuity[:, :-1, :] |= pair
    discontinuity[:, 1:, :] |= pair
    return discontinuity


def _local_z(rotations: Tensor) -> Tensor:
    quaternion = F.normalize(rotations, dim=1)
    w, x, y, z = quaternion.unbind(dim=1)
    return torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x.square() + y.square()),
        ),
        dim=1,
    )


class ExactGeometrySupervisionProfile:
    def __init__(self, definition: ProfileDefinition, shell_multiplier: float):
        self._definition = definition
        self._shell_multiplier = shell_multiplier
        self._definition_sha256 = _sha256(definition)
        self._phase_cache: dict[int, tuple[PhaseState, ...]] = {}
        self._fingerprint_cache: dict[tuple[float, int], str] = {}

    @property
    def profile_id(self) -> str:
        return self._definition.profile_id

    @property
    def lifecycle(self) -> str:
        return self._definition.lifecycle

    @property
    def definition_sha256(self) -> str:
        return self._definition_sha256

    @property
    def shell_multiplier(self) -> float:
        return self._shell_multiplier

    def validate_capabilities(self, capabilities: Mapping[str, Any]) -> None:
        contracts = capabilities.get("contracts")
        features = capabilities.get("features")
        if not isinstance(contracts, Mapping) or not isinstance(features, list):
            raise SupervisionContractError(
                "capability_invalid", "Trainer capabilities are incomplete"
            )
        requirements = (
            ("datasets", self._definition.required_dataset),
            ("rasterizers", self._definition.required_rasterizer),
            ("supervision_profiles", self.profile_id),
        )
        for category, requirement in requirements:
            supported = contracts.get(category)
            if not isinstance(supported, list) or requirement not in supported:
                raise SupervisionContractError(
                    "capability_missing", f"Missing {category} capability {requirement}"
                )
        missing_features = sorted(
            set(self._definition.required_features) - set(features)
        )
        if missing_features:
            raise SupervisionContractError(
                "capability_missing",
                f"Missing supervision features: {', '.join(missing_features)}",
            )

    def _phase_states(self, total_updates: int) -> tuple[PhaseState, ...]:
        if isinstance(total_updates, bool) or not isinstance(total_updates, int):
            raise SupervisionContractError("phase_invalid", "Updates must be integers")
        if total_updates < len(self._definition.phases):
            raise SupervisionContractError(
                "phase_invalid", "total_updates must cover every supervision phase"
            )
        cached = self._phase_cache.get(total_updates)
        if cached is not None:
            return cached

        start = 0
        states = []
        for index, definition in enumerate(self._definition.phases):
            remaining_phases = len(self._definition.phases) - index - 1
            end = (
                total_updates * definition.end_numerator
                + definition.end_denominator
                - 1
            ) // definition.end_denominator
            end = min(
                max(end, start + 1),
                total_updates - remaining_phases,
            )
            states.append(
                PhaseState(
                    name=definition.name,
                    index=index,
                    start_update=start,
                    end_update=end,
                    allows_net_densification=definition.allows_net_densification,
                    allows_budget_neutral_reallocation=(
                        definition.allows_budget_neutral_reallocation
                    ),
                    weights=tuple(
                        (name, _float(value)) for name, value in definition.weights
                    ),
                )
            )
            start = end
        if start != total_updates:
            raise RuntimeError("Phase definition does not cover total_updates")
        result = tuple(states)
        self._phase_cache[total_updates] = result
        return result

    def phase_for_update(self, update: int, total_updates: int) -> PhaseState:
        if isinstance(update, bool) or not isinstance(update, int):
            raise SupervisionContractError("phase_invalid", "Updates must be integers")
        states = self._phase_states(total_updates)
        if update < 0 or update >= total_updates:
            raise SupervisionContractError("phase_invalid", "update is out of range")
        for state in states:
            if update < state.end_update:
                return state
        raise RuntimeError("Phase definition does not cover total_updates")

    def shell_bands(self, asset_extent_meters: float) -> ShellBands:
        if not isinstance(asset_extent_meters, (int, float)) or isinstance(
            asset_extent_meters, bool
        ):
            raise SupervisionContractError(
                "shell_invalid", "asset_extent_meters must be numeric"
            )
        if not math.isfinite(asset_extent_meters) or asset_extent_meters <= 0.0:
            raise SupervisionContractError(
                "shell_invalid", "asset_extent_meters must be finite and positive"
            )

        soft = asset_extent_meters * _float(self._definition.shell_soft_extent_ratio)
        soft = min(
            max(
                soft * self.shell_multiplier,
                _float(self._definition.shell_soft_floor_meters),
            ),
            _float(self._definition.shell_soft_ceiling_meters),
        )
        hard = min(
            soft * _float(self._definition.shell_hard_multiplier),
            _float(self._definition.shell_hard_ceiling_meters),
        )
        thickness = asset_extent_meters * _float(
            self._definition.thickness_extent_ratio
        )
        thickness = min(
            max(
                thickness * self.shell_multiplier,
                _float(self._definition.thickness_floor_meters),
            ),
            _float(self._definition.thickness_ceiling_meters),
        )
        return ShellBands(soft, hard, thickness)

    def fingerprint(self, asset_extent_meters: float, total_updates: int) -> str:
        bands = self.shell_bands(asset_extent_meters)
        if total_updates < len(self._definition.phases):
            raise SupervisionContractError(
                "phase_invalid", "total_updates must cover every supervision phase"
            )
        cache_key = (float(asset_extent_meters), total_updates)
        cached = self._fingerprint_cache.get(cache_key)
        if cached is not None:
            return cached
        transitions = [
            {
                "name": state.name,
                "start_update": state.start_update,
                "end_update": state.end_update,
            }
            for state in self._phase_states(total_updates)
        ]
        surface = {
            "schema": PROFILE_FINGERPRINT_SCHEMA,
            "profile_id": self.profile_id,
            "definition_sha256": self.definition_sha256,
            "shell_multiplier": format(self.shell_multiplier, ".17g"),
            "asset_extent_meters": format(float(asset_extent_meters), ".17g"),
            "shell_bands": {
                "soft_meters": format(bands.soft_meters, ".17g"),
                "hard_meters": format(bands.hard_meters, ".17g"),
                "normal_thickness_meters": format(
                    bands.normal_thickness_meters, ".17g"
                ),
            },
            "total_updates": total_updates,
            "phases": transitions,
        }
        result = _sha256(surface)
        self._fingerprint_cache[cache_key] = result
        return result

    def evaluate(
        self,
        target: TargetMoments,
        render: RenderMoments,
        surface: SurfaceBatch,
        attribution: RasterAttribution,
        update: int,
        total_updates: int,
        asset_extent_meters: float,
        *,
        validate_values: bool = True,
        collect_support: bool = True,
        collect_evidence: bool = True,
    ) -> SupervisionResult:
        phase = self.phase_for_update(update, total_updates)
        bands = self.shell_bands(asset_extent_meters)
        image_shape = _require_chw(
            "target.color", target.color, 3, validate_values=validate_values
        )
        _require_chw(
            "target.coverage",
            target.coverage,
            1,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "target.inverse_depth",
            target.inverse_depth,
            1,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "target.normal",
            target.normal,
            3,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "render.color",
            render.color,
            3,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "render.alpha",
            render.alpha,
            1,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "render.inverse_depth",
            render.inverse_depth,
            1,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "render.normal",
            render.normal,
            3,
            image_shape,
            validate_values=validate_values,
        )
        _require_chw(
            "render.inverse_depth_squared",
            render.inverse_depth_squared,
            1,
            image_shape,
            validate_values=validate_values,
        )
        if target.boundary_mask is not None:
            _require_bool_mask(
                "target.boundary_mask", target.boundary_mask, image_shape
            )
        if target.depth_discontinuity_mask is not None:
            _require_bool_mask(
                "target.depth_discontinuity_mask",
                target.depth_discontinuity_mask,
                image_shape,
            )
        if validate_values and (
            (target.coverage < 0.0).any().item()
            or (target.coverage > 1.0).any().item()
        ):
            raise SupervisionContractError(
                "target_invalid", "target.coverage must be within [0, 1]"
            )
        if validate_values and (target.inverse_depth < 0.0).any().item():
            raise SupervisionContractError(
                "target_invalid", "target.inverse_depth must be nonnegative"
            )

        point_count = surface.centers.shape[0]
        for name, tensor, columns in (
            ("surface.centers", surface.centers, 3),
            ("surface.scales", surface.scales, 3),
            ("surface.rotations", surface.rotations, 4),
            ("surface.closest_points", surface.closest_points, 3),
            ("surface.reference_normals", surface.reference_normals, 3),
        ):
            if tensor.ndim != 2 or tensor.shape != (point_count, columns):
                raise SupervisionContractError(
                    "invalid_tensor", f"{name} has invalid shape"
                )
            if validate_values:
                _require_finite(name, tensor)
        if surface.valid.dtype != torch.bool or surface.valid.shape != (point_count,):
            raise SupervisionContractError(
                "invalid_tensor", "surface.valid must have bool shape (num_points,)"
            )
        if validate_values and (surface.scales <= 0.0).any().item():
            raise SupervisionContractError(
                "invalid_tensor", "surface.scales must be positive"
            )
        for name, tensor, dtype in (
            ("attribution.visibility", attribution.visibility, torch.bool),
            ("attribution.contribution", attribution.contribution, None),
            ("attribution.projected_footprint", attribution.projected_footprint, None),
        ):
            if tensor.shape != (point_count,):
                raise SupervisionContractError(
                    "invalid_tensor", f"{name} must have shape (num_points,)"
                )
            if dtype is not None and tensor.dtype != dtype:
                raise SupervisionContractError(
                    "invalid_tensor", f"{name} has invalid dtype"
                )
            if dtype is None and validate_values:
                _require_finite(name, tensor)
        if attribution.means2d.shape != (point_count, 3):
            raise SupervisionContractError(
                "invalid_tensor", "attribution.means2d must have shape (num_points, 3)"
            )
        if validate_values:
            _require_finite("attribution.means2d", attribution.means2d)

        float_tensors = (
            ("target.coverage", target.coverage),
            ("target.inverse_depth", target.inverse_depth),
            ("target.normal", target.normal),
            ("render.color", render.color),
            ("render.alpha", render.alpha),
            ("render.inverse_depth", render.inverse_depth),
            ("render.normal", render.normal),
            ("render.inverse_depth_squared", render.inverse_depth_squared),
            ("surface.centers", surface.centers),
            ("surface.scales", surface.scales),
            ("surface.rotations", surface.rotations),
            ("surface.closest_points", surface.closest_points),
            ("surface.reference_normals", surface.reference_normals),
            ("attribution.contribution", attribution.contribution),
            ("attribution.projected_footprint", attribution.projected_footprint),
            ("attribution.means2d", attribution.means2d),
        )
        bool_tensors = [
            ("surface.valid", surface.valid),
            ("attribution.visibility", attribution.visibility),
        ]
        if target.boundary_mask is not None:
            bool_tensors.append(("target.boundary_mask", target.boundary_mask))
        if target.depth_discontinuity_mask is not None:
            bool_tensors.append(
                (
                    "target.depth_discontinuity_mask",
                    target.depth_discontinuity_mask,
                )
            )
        _require_tensor_domain("target.color", target.color, float_tensors)
        _require_tensor_domain("target.color", target.color, tuple(bool_tensors))

        epsilon = _float(self._definition.coverage_epsilon)
        core_threshold = _float(self._definition.core_coverage)
        alpha_floor = _float(self._definition.predicted_alpha_floor)
        depth_floor = _float(self._definition.depth_relative_floor)
        huber_beta = _float(self._definition.relative_huber_beta)
        charbonnier_epsilon = _float(self._definition.charbonnier_epsilon)
        free_space_tail_weight = _float(self._definition.free_space_tail_weight)
        if validate_values and (
            surface.rotations.norm(dim=1) <= epsilon
        ).any().item():
            raise SupervisionContractError(
                "invalid_tensor", "surface.rotations must be nonzero quaternions"
            )
        if validate_values and (
            (surface.valid & (surface.reference_normals.norm(dim=1) <= epsilon))
            .any()
            .item()
        ):
            raise SupervisionContractError(
                "invalid_tensor", "valid surface.reference_normals must be nonzero"
            )

        foreground = target.coverage > epsilon
        free_space = target.coverage == 0.0
        core = target.coverage >= core_threshold
        conditional_target_depth = torch.where(
            foreground,
            target.inverse_depth / target.coverage.clamp_min(epsilon),
            torch.zeros_like(target.inverse_depth),
        )
        boundary = (
            target.boundary_mask
            if target.boundary_mask is not None
            else foreground & ~core
        )
        discontinuity = (
            target.depth_discontinuity_mask
            if target.depth_discontinuity_mask is not None
            else _derive_depth_discontinuity(
                conditional_target_depth,
                core,
                _float(self._definition.depth_discontinuity_relative),
                _float(self._definition.depth_discontinuity_absolute),
            )
        )

        loss_maps: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        units: dict[str, str] = {}

        loss_maps[TERM_RGB_L1] = (
            (render.color - target.color).abs().mean(dim=0, keepdim=True)
        )
        masks[TERM_RGB_L1] = foreground
        units[TERM_RGB_L1] = "linear_color"

        dssim, dssim_valid = _masked_dssim(render.color, target.color, foreground)
        loss_maps[TERM_RGB_DSSIM] = dssim
        masks[TERM_RGB_DSSIM] = dssim_valid
        units[TERM_RGB_DSSIM] = "dimensionless"

        loss_maps[TERM_COVERAGE] = _charbonnier(
            render.alpha - target.coverage, charbonnier_epsilon
        )
        masks[TERM_COVERAGE] = torch.ones_like(foreground)
        units[TERM_COVERAGE] = "coverage"

        free_space_alpha = render.alpha.clamp_min(0.0)
        loss_maps[TERM_FREE_SPACE] = (
            free_space_alpha + free_space_tail_weight * free_space_alpha.square()
        )
        masks[TERM_FREE_SPACE] = free_space
        units[TERM_FREE_SPACE] = "coverage"

        depth_scale = target.inverse_depth.abs().clamp_min(depth_floor)
        depth_moment_residual = (
            render.inverse_depth - target.inverse_depth
        ) / depth_scale
        loss_maps[TERM_DEPTH_MOMENT] = _relative_huber(
            depth_moment_residual, huber_beta
        )
        masks[TERM_DEPTH_MOMENT] = foreground & (target.inverse_depth > 0.0)
        units[TERM_DEPTH_MOMENT] = "relative_inverse_depth"

        predicted_depth_valid = render.alpha > alpha_floor
        conditional_render_depth = render.inverse_depth / render.alpha.clamp_min(
            alpha_floor
        )
        conditional_depth_residual = (
            conditional_render_depth - conditional_target_depth
        ) / conditional_target_depth.abs().clamp_min(depth_floor)
        loss_maps[TERM_DEPTH_CONDITIONAL] = _relative_huber(
            conditional_depth_residual, huber_beta
        )
        masks[TERM_DEPTH_CONDITIONAL] = (
            core & predicted_depth_valid & (conditional_target_depth > 0.0)
        )
        units[TERM_DEPTH_CONDITIONAL] = "relative_inverse_depth"

        concentration = (
            render.inverse_depth_squared
            - 2.0 * conditional_target_depth * render.inverse_depth
            + conditional_target_depth.square() * render.alpha
        ).clamp_min(0.0)
        normalized_concentration = (
            concentration
            / conditional_target_depth.square().clamp_min(depth_floor * depth_floor)
        )
        loss_maps[TERM_RAY_CONCENTRATION] = normalized_concentration
        masks[TERM_RAY_CONCENTRATION] = (
            core & ~boundary & ~discontinuity & (conditional_target_depth > 0.0)
        )
        units[TERM_RAY_CONCENTRATION] = "dimensionless"

        loss_maps[TERM_NORMAL_MOMENT] = _charbonnier(
            render.normal - target.normal, charbonnier_epsilon
        ).mean(dim=0, keepdim=True)
        masks[TERM_NORMAL_MOMENT] = foreground
        units[TERM_NORMAL_MOMENT] = "normal_moment"

        target_direction = F.normalize(target.normal, dim=0, eps=epsilon)
        render_direction = F.normalize(render.normal, dim=0, eps=epsilon)
        normal_direction_loss = (
            1.0 - (target_direction * render_direction).sum(dim=0, keepdim=True)
        ).clamp_min(0.0)
        target_normal_valid = target.normal.norm(dim=0, keepdim=True) > epsilon
        render_normal_valid = render.normal.norm(dim=0, keepdim=True) > epsilon
        loss_maps[TERM_NORMAL_DIRECTION] = normal_direction_loss
        masks[TERM_NORMAL_DIRECTION] = (
            core
            & ~boundary
            & ~discontinuity
            & target_normal_valid
            & render_normal_valid
        )
        units[TERM_NORMAL_DIRECTION] = "dimensionless"

        reference_normals = F.normalize(surface.reference_normals, dim=1)
        local_z = _local_z(surface.rotations)
        axis_error = 1.0 - (local_z * reference_normals).sum(dim=1).abs().clamp(max=1.0)
        axis_map = axis_error.reshape(-1)
        axis_valid = surface.valid.reshape(-1)
        loss_maps[TERM_AXIS_ALIGNMENT] = axis_map
        masks[TERM_AXIS_ALIGNMENT] = axis_valid
        units[TERM_AXIS_ALIGNMENT] = "dimensionless"

        normal_scale = surface.scales[:, 2]
        thickness_ratio = normal_scale / bands.normal_thickness_meters
        thickness_loss = F.relu(thickness_ratio - 1.0).square()
        loss_maps[TERM_NORMAL_THICKNESS] = thickness_loss
        masks[TERM_NORMAL_THICKNESS] = surface.valid
        units[TERM_NORMAL_THICKNESS] = "normalized_sigma"

        surface_distance = (surface.centers - surface.closest_points).norm(dim=1)
        shell_excess = F.relu(
            (surface_distance - bands.soft_meters) / bands.soft_meters
        ).square()
        loss_maps[TERM_SURFACE_SHELL] = shell_excess
        masks[TERM_SURFACE_SHELL] = surface.valid
        units[TERM_SURFACE_SHELL] = "normalized_distance"

        diagnostics = []
        total_loss = render.color.sum() * 0.0 + surface.centers.sum() * 0.0
        evidence_channels = []
        evidence_names = set(self._definition.evidence_terms)
        for term in ALL_TERMS:
            value, support = _masked_mean(
                loss_maps[term], masks[term], collect_support=collect_support
            )
            weight = phase.weight(term)
            weighted = value * weight
            total_loss = total_loss + weighted
            if collect_evidence:
                diagnostics.append(
                    TermDiagnostic(
                        name=term,
                        value=value.detach(),
                        weighted_value=weighted.detach(),
                        weight=weight,
                        support_count=support,
                        unit=units[term],
                    )
                )
            if collect_evidence and term in evidence_names:
                evidence_channels.append(
                    EvidenceChannel(
                        name=term,
                        values=loss_maps[term].detach(),
                        valid=masks[term].detach(),
                        support_count=support,
                        unit=units[term],
                    )
                )

        evidence = None
        if collect_evidence:
            gaussian_evidence = GaussianEvidence(
                visibility=attribution.visibility.detach(),
                contribution=attribution.contribution.detach(),
                projected_footprint=attribution.projected_footprint.detach(),
                means2d=attribution.means2d,
                hard_shell_eligible=(
                    surface.valid & (surface_distance.detach() <= bands.hard_meters)
                    if self._definition.hard_shell_evidence
                    else torch.ones_like(surface.valid)
                ),
                surface_distance_meters=(
                    surface_distance.detach()
                    if self._definition.hard_shell_evidence
                    else torch.zeros_like(surface_distance)
                ),
                axis_error=(
                    axis_error.detach()
                    if self._definition.hard_shell_evidence
                    else torch.zeros_like(axis_error)
                ),
                normal_thickness_ratio=(
                    thickness_ratio.detach()
                    if self._definition.hard_shell_evidence
                    else torch.zeros_like(thickness_ratio)
                ),
            )
            evidence = DensityEvidence(tuple(evidence_channels), gaussian_evidence)
        return SupervisionResult(
            total_loss=total_loss,
            diagnostics=tuple(diagnostics),
            evidence=evidence,
            phase=phase,
            shell_bands=bands,
            profile_fingerprint=self.fingerprint(asset_extent_meters, total_updates),
        )

    def evaluate_rgb_fast(
        self,
        target: TargetMoments,
        render_color: Tensor,
        update: int,
        total_updates: int,
        asset_extent_meters: float,
    ) -> SupervisionResult:
        phase = self.phase_for_update(update, total_updates)
        foreground = target.coverage > _float(self._definition.coverage_epsilon)
        l1_map = (render_color - target.color).abs().mean(dim=0, keepdim=True)
        dssim_map, dssim_valid = _masked_dssim(
            render_color, target.color, foreground
        )
        l1, _ = _masked_mean(l1_map, foreground, collect_support=False)
        dssim, _ = _masked_mean(
            dssim_map, dssim_valid, collect_support=False
        )
        total_loss = (
            l1 * phase.weight(TERM_RGB_L1)
            + dssim * phase.weight(TERM_RGB_DSSIM)
        )
        return SupervisionResult(
            total_loss=total_loss,
            diagnostics=(),
            evidence=None,
            phase=phase,
            shell_bands=self.shell_bands(asset_extent_meters),
            profile_fingerprint=self.fingerprint(asset_extent_meters, total_updates),
        )


def load_supervision_profile(
    profile_id: str,
    surface_shell_tolerance_multiplier: float = 1.0,
) -> ExactGeometrySupervisionProfile:
    definitions = {
        SUPERVISION_PROFILE: _DRAFT_DEFINITION,
        RGB_ONLY_SUPERVISION_PROFILE: _RGB_ONLY_DEFINITION,
    }
    if profile_id not in definitions:
        raise SupervisionContractError(
            "unknown_profile", f"Unsupported supervision profile: {profile_id}"
        )
    if isinstance(surface_shell_tolerance_multiplier, bool) or not isinstance(
        surface_shell_tolerance_multiplier, (int, float)
    ):
        raise SupervisionContractError(
            "profile_invalid", "surface_shell_tolerance_multiplier must be numeric"
        )
    multiplier = float(surface_shell_tolerance_multiplier)
    if not math.isfinite(multiplier) or multiplier < 0.5 or multiplier > 2.0:
        raise SupervisionContractError(
            "profile_invalid",
            "surface_shell_tolerance_multiplier must be within [0.5, 2.0]",
        )
    return ExactGeometrySupervisionProfile(definitions[profile_id], multiplier)
