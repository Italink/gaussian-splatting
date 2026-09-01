from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from .contract import DENSITY_POLICY, LEGACY_DENSITY_POLICY, SUPERVISION_PROFILE
from .dataset import CandidatePool

DENSITY_POLICY_SCHEMA = "gosmos-density-policy/v1"
MUTATION_PLAN_SCHEMA = "gosmos-mutation-plan/v1"
COMPACT_MUTATION_PLAN_SCHEMA = "gosmos-compact-mutation-plan/v1"
DENSITY_CHECKPOINT_SCHEMA = "gosmos-density-checkpoint/v1"

KEEP = "keep"
CLONE = "clone"
SPLIT = "split"
RESEED = "reseed"
PRUNE = "prune"
MUTATION_KINDS = (KEEP, CLONE, SPLIT, RESEED, PRUNE)

GEOMETRY_BOOTSTRAP = "geometry_bootstrap"
JOINT_ALLOCATION = "joint_allocation"
SURFACE_REFINEMENT = "surface_refinement"

CHANNEL_RGB = "rgb"
CHANNEL_COVERAGE = "coverage"
CHANNEL_DEPTH = "depth"
CHANNEL_NORMAL = "normal"
CHANNEL_SHELL = "shell"
CHANNEL_FREE_SPACE = "free_space"
CHANNEL_PRESSURE = "optimization_pressure"
CHANNELS = (
    CHANNEL_RGB,
    CHANNEL_COVERAGE,
    CHANNEL_DEPTH,
    CHANNEL_NORMAL,
    CHANNEL_SHELL,
    CHANNEL_FREE_SPACE,
    CHANNEL_PRESSURE,
)


class DensityContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DensityPolicyDefinition:
    schema: str
    policy_id: str
    supervision_profile: str
    lifecycle: str
    minimum_views: int
    minimum_strata: int
    demand_persistence_cycles: int
    free_space_persistence_cycles: int
    hard_shell_persistence_cycles: int
    low_utility_persistence_cycles: int
    cooldown_cycles: int
    grace_cycles: int
    mutation_rate_numerator: int
    mutation_rate_denominator: int
    split_footprint_threshold: str
    clone_radius_meters: str
    tangential_scale_spacing_ratio: str
    normal_scale_ratio: str
    normal_scale_ceiling_meters: str
    neutral_opacity: str
    demand_thresholds: tuple[tuple[str, str], ...]


_DRAFT_DEFINITION = DensityPolicyDefinition(
    schema=DENSITY_POLICY_SCHEMA,
    policy_id=DENSITY_POLICY,
    supervision_profile=SUPERVISION_PROFILE,
    lifecycle="draft",
    minimum_views=3,
    minimum_strata=2,
    demand_persistence_cycles=1,
    free_space_persistence_cycles=2,
    hard_shell_persistence_cycles=2,
    low_utility_persistence_cycles=3,
    cooldown_cycles=2,
    grace_cycles=2,
    mutation_rate_numerator=1,
    mutation_rate_denominator=10,
    split_footprint_threshold="12.0",
    clone_radius_meters="0.05",
    tangential_scale_spacing_ratio="0.5",
    normal_scale_ratio="0.2",
    normal_scale_ceiling_meters="0.005",
    neutral_opacity="0.1",
    demand_thresholds=(
        (CHANNEL_COVERAGE, "0.05"),
        (CHANNEL_DEPTH, "0.05"),
        (CHANNEL_NORMAL, "0.05"),
        (CHANNEL_RGB, "0.05"),
    ),
)

_LEGACY_DEFINITION = replace(
    _DRAFT_DEFINITION,
    policy_id=LEGACY_DENSITY_POLICY,
    lifecycle="controlled_baseline",
)

LEGACY_SCREEN_GRADIENT_THRESHOLD = "0.0002"
SOURCE_SCREEN_GRADIENT_THRESHOLD = "0.0008"
LEGACY_SPLIT_SCALE_DIVISOR = "1.6"
ACCELERATED_NEAREST_MAX_DEMANDS = 8192
ACCELERATED_NEAREST_CANDIDATE_COUNT = 16


@dataclass(frozen=True)
class BudgetEnvelope:
    target: int
    peak: int


@dataclass(frozen=True)
class DensityPhase:
    name: str
    allows_net_densification: bool
    allows_budget_neutral_reallocation: bool


@dataclass(frozen=True)
class SignalSample:
    value: float
    support_count: int


@dataclass(frozen=True)
class SurfaceAnchor:
    source_id: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    material_index: int


@dataclass(frozen=True)
class GaussianTrainable:
    position: tuple[float, float, float]
    sh_dc: tuple[float, float, float]
    sh_rest: tuple[float, ...]
    opacity_logit: float
    scale: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]


_COMPACT_INHERITED_TRAINABLE = GaussianTrainable(
    position=(0.0, 0.0, 0.0),
    sh_dc=(0.0, 0.0, 0.0),
    sh_rest=(0.0,) * 45,
    opacity_logit=0.0,
    scale=(1.0, 1.0, 1.0),
    rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
)


@dataclass(frozen=True)
class GaussianMetadata:
    stable_id: str
    lineage: tuple[str, ...]
    anchor: SurfaceAnchor
    priority: float
    born_cycle: int
    cooldown_until_cycle: int
    grace_until_cycle: int


@dataclass(frozen=True)
class GaussianState:
    trainable: GaussianTrainable
    metadata: GaussianMetadata
    source_valid: bool = True


@dataclass(frozen=True)
class GaussianSnapshot:
    cycle: int
    gaussians: tuple[GaussianState, ...]

    def by_id(self) -> dict[str, GaussianState]:
        return {item.metadata.stable_id: item for item in self.gaussians}


@dataclass(frozen=True)
class CandidateSource:
    source_id: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    tangent: tuple[float, float, float] | None
    base_color: tuple[float, float, float]
    material_index: int
    priority: float
    valid: bool
    local_spacing_meters: float


@dataclass(frozen=True)
class GaussianObservation:
    view_id: str
    stratum: str
    stable_id: str
    visible: bool
    contribution: float
    projected_footprint: float
    hard_shell_eligible: bool
    invalid: bool
    redundant: bool
    free_space_cycles: int
    hard_shell_cycles: int
    low_utility_cycles: int
    channels: tuple[tuple[str, SignalSample], ...]

    def channel(self, name: str) -> SignalSample:
        for channel, sample in self.channels:
            if channel == name:
                return sample
        return SignalSample(0.0, 0)


@dataclass(frozen=True)
class SurfaceDemand:
    source: CandidateSource
    persistence_cycles: int
    channels: tuple[tuple[str, SignalSample], ...]

    def channel(self, name: str) -> SignalSample:
        for channel, sample in self.channels:
            if channel == name:
                return sample
        return SignalSample(0.0, 0)


@dataclass(frozen=True)
class DensityEvidenceWindow:
    fingerprint: str
    observations: tuple[GaussianObservation, ...]
    surface_demands: tuple[SurfaceDemand, ...]


@dataclass(frozen=True)
class AggregatedGaussianEvidence:
    stable_id: str
    view_count: int
    strata: tuple[str, ...]
    contribution: float
    projected_footprint: float
    hard_shell_eligible: bool
    invalid: bool
    redundant: bool
    free_space_cycles: int
    hard_shell_cycles: int
    low_utility_cycles: int
    channels: tuple[tuple[str, SignalSample], ...]

    def channel(self, name: str) -> SignalSample:
        for channel, sample in self.channels:
            if channel == name:
                return sample
        return SignalSample(0.0, 0)


@dataclass(frozen=True)
class CompactAggregatedEvidence:
    view_count: int
    strata: tuple[str, ...]
    contribution: np.ndarray
    projected_footprint: np.ndarray
    pressure: np.ndarray


@dataclass(frozen=True)
class PreparedDensityEvidenceWindow:
    fingerprint: str
    aggregated: tuple[AggregatedGaussianEvidence, ...]
    surface_demands: tuple[SurfaceDemand, ...]


@dataclass(frozen=True)
class MutationOperation:
    kind: str
    reason: str
    source_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    tier: int


@dataclass(frozen=True)
class MutationDiagnostics:
    mutation_cap: int
    ordinary_mutations: int
    mandatory_mutations: int
    saturation: bool
    unmet_demand_ids: tuple[str, ...]
    reason_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class MutationPlan:
    schema: str
    policy_id: str
    policy_fingerprint: str
    environment_fingerprint: str
    input_fingerprint: str
    cycle: int
    phase: str
    budget: BudgetEnvelope
    active_before: int
    active_after: int
    peak_during_apply: int
    operations: tuple[MutationOperation, ...]
    final_gaussians: tuple[GaussianState, ...]
    diagnostics: MutationDiagnostics
    plan_sha256: str

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "policy_id": self.policy_id,
            "policy_fingerprint": self.policy_fingerprint,
            "environment_fingerprint": self.environment_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "cycle": self.cycle,
            "phase": self.phase,
            "budget": asdict(self.budget),
            "active_before": self.active_before,
            "active_after": self.active_after,
            "peak_during_apply": self.peak_during_apply,
            "operations": [asdict(item) for item in self.operations],
            "final_gaussians": [asdict(item) for item in self.final_gaussians],
            "diagnostics": asdict(self.diagnostics),
            "plan_sha256": self.plan_sha256,
        }

    def to_bytes(self) -> bytes:
        return (_canonical_json(self.to_document()) + "\n").encode()


@dataclass(frozen=True)
class CompactMutationOutput:
    state: GaussianState
    inherit_appearance_from: str | None
    initialize_base_color_from_source: bool = False
    inherit_geometry_from: str | None = None
    geometry_scale_divisor: float = 1.0
    geometry_tangent_offset_ratio: float = 0.0


@dataclass(frozen=True)
class CompactSurfaceMutation:
    kind: str
    reason: str
    parent_id: str
    outputs: tuple[CompactMutationOutput, ...]


@dataclass(frozen=True)
class CompactMutationPlan:
    schema: str
    policy_id: str
    policy_fingerprint: str
    environment_fingerprint: str
    input_fingerprint: str
    cycle: int
    phase: str
    budget: BudgetEnvelope
    active_before: int
    active_after: int
    peak_during_apply: int
    mutations: tuple[CompactSurfaceMutation, ...]
    diagnostics: MutationDiagnostics
    plan_sha256: str


def _compact_mutation_document(
    mutation: CompactSurfaceMutation,
) -> dict[str, Any]:
    outputs = []
    for output in mutation.outputs:
        trainable = output.state.trainable
        metadata = output.state.metadata
        anchor = metadata.anchor
        document = {
            "metadata": {
                "stable_id": metadata.stable_id,
                "lineage": metadata.lineage,
                "anchor": {
                    "source_id": anchor.source_id,
                    "position": anchor.position,
                    "normal": anchor.normal,
                    "material_index": anchor.material_index,
                },
                "priority": metadata.priority,
                "born_cycle": metadata.born_cycle,
                "cooldown_until_cycle": metadata.cooldown_until_cycle,
                "grace_until_cycle": metadata.grace_until_cycle,
            },
            "inherit_appearance_from": output.inherit_appearance_from,
            "initialize_base_color_from_source": (
                output.initialize_base_color_from_source
            ),
            "inherit_geometry_from": output.inherit_geometry_from,
            "geometry_scale_divisor": output.geometry_scale_divisor,
            "geometry_tangent_offset_ratio": output.geometry_tangent_offset_ratio,
        }
        if output.inherit_appearance_from is None:
            document["appearance"] = {
                "sh_dc": trainable.sh_dc,
                "sh_rest": trainable.sh_rest,
                "opacity_logit": trainable.opacity_logit,
            }
        elif output.initialize_base_color_from_source:
            document["source_base_color_sh_dc"] = trainable.sh_dc
        if output.inherit_geometry_from is None:
            document["geometry"] = {
                "position": trainable.position,
                "scale": trainable.scale,
                "rotation_wxyz": trainable.rotation_wxyz,
            }
        outputs.append(document)
    return {
        "kind": mutation.kind,
        "reason": mutation.reason,
        "parent_id": mutation.parent_id,
        "outputs": outputs,
    }


@dataclass(frozen=True)
class OptimizerMoments:
    exp_avg: np.ndarray
    exp_avg_sq: np.ndarray


@dataclass(frozen=True)
class AtomicTrainingState:
    parameters: Mapping[str, np.ndarray]
    optimizer: Mapping[str, OptimizerMoments]
    metadata: tuple[GaussianMetadata, ...]


@dataclass(frozen=True)
class RestoredDensityCheckpoint:
    snapshot: GaussianSnapshot
    evidence: DensityEvidenceWindow
    budget: BudgetEnvelope
    rng_state: str
    environment_fingerprint: str


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest().upper()


def _stable_id(*values: Any) -> str:
    return _sha256({"schema": "gosmos-stable-gaussian-id/v1", "values": values})[:32]


def _finite_vector(value: tuple[float, ...], length: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise DensityContractError(
            "invalid_input", f"{name} must be a finite {length}-vector"
        )
    return result


def _normalized(value: tuple[float, float, float], name: str) -> np.ndarray:
    result = _finite_vector(value, 3, name)
    length = float(np.linalg.norm(result))
    if length <= 1.0e-12:
        raise DensityContractError("invalid_input", f"{name} must be nonzero")
    return result / length


def _frame(
    normal_value: tuple[float, float, float],
    tangent_value: tuple[float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_z = _normalized(normal_value, "normal")
    tangent = None
    if tangent_value is not None:
        candidate = _finite_vector(tangent_value, 3, "tangent")
        candidate = candidate - float(np.dot(candidate, local_z)) * local_z
        if np.linalg.norm(candidate) > 1.0e-12:
            tangent = candidate / np.linalg.norm(candidate)
    if tangent is None:
        reference = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(local_z)))]
        candidate = reference - float(np.dot(reference, local_z)) * local_z
        tangent = candidate / np.linalg.norm(candidate)
    local_x = tangent
    local_y = np.cross(local_z, local_x)
    local_y /= np.linalg.norm(local_y)
    local_x = np.cross(local_y, local_z)
    return local_x, local_y, local_z


def _quaternion_from_frame(
    local_x: np.ndarray, local_y: np.ndarray, local_z: np.ndarray
) -> tuple[float, float, float, float]:
    matrix = np.stack((local_x, local_y, local_z), axis=1)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        values = (
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        )
    else:
        diagonal = int(np.argmax(np.diag(matrix)))
        if diagonal == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            values = (
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            )
        elif diagonal == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            values = (
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            )
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            values = (
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            )
    quaternion = np.asarray(values, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return tuple(float(value) for value in quaternion)


def _rotate_vector(
    rotation_wxyz: tuple[float, float, float, float],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    quaternion = _finite_vector(rotation_wxyz, 4, "rotation_wxyz")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-12:
        raise DensityContractError("invalid_input", "rotation_wxyz must be nonzero")
    w, x, y, z = quaternion / norm
    matrix = np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    result = matrix @ _finite_vector(vector, 3, "vector")
    return tuple(float(value) for value in result)


def _candidate_trainable(
    source: CandidateSource,
    definition: DensityPolicyDefinition,
    max_sh_degree: int,
    inherited: GaussianTrainable | None = None,
) -> GaussianTrainable:
    local_x, local_y, local_z = _frame(source.normal, source.tangent)
    tangential = max(
        source.local_spacing_meters * float(definition.tangential_scale_spacing_ratio),
        1.0e-6,
    )
    normal = min(
        tangential * float(definition.normal_scale_ratio),
        float(definition.normal_scale_ceiling_meters),
    )
    if inherited is None:
        color = _finite_vector(source.base_color, 3, "base_color")
        if (color < 0.0).any() or (color > 1.0).any():
            raise DensityContractError(
                "invalid_input", "base_color must be within [0, 1]"
            )
        sh_dc = tuple(float((value - 0.5) / 0.28209479177387814) for value in color)
        sh_rest = (0.0,) * (3 * ((max_sh_degree + 1) ** 2 - 1))
        opacity = float(definition.neutral_opacity)
        opacity_logit = math.log(opacity / (1.0 - opacity))
    else:
        sh_dc = inherited.sh_dc
        sh_rest = inherited.sh_rest
        opacity_logit = inherited.opacity_logit
    return GaussianTrainable(
        position=source.position,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        opacity_logit=opacity_logit,
        scale=(tangential, tangential, normal),
        rotation_wxyz=_quaternion_from_frame(local_x, local_y, local_z),
    )


def _validate_budget(budget: BudgetEnvelope) -> None:
    if (
        isinstance(budget.target, bool)
        or isinstance(budget.peak, bool)
        or not isinstance(budget.target, int)
        or not isinstance(budget.peak, int)
        or budget.target < 1
        or budget.peak < budget.target
    ):
        raise DensityContractError("budget_invalid", "Budget Envelope is invalid")


def _validate_fingerprint(value: str, name: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise DensityContractError("invalid_input", f"{name} must be SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise DensityContractError(
            "invalid_input", f"{name} must be SHA-256"
        ) from error


def candidate_sources_from_pool(
    pool: CandidatePool,
    local_spacings: np.ndarray | None = None,
) -> tuple[CandidateSource, ...]:
    count = len(pool.positions)
    if (
        pool.positions.shape != (count, 3)
        or pool.normals.shape != (count, 3)
        or pool.colors.shape != (count, 3)
        or pool.material_indices.shape != (count,)
        or pool.priorities.shape != (count,)
        or count == 0
    ):
        raise DensityContractError("invalid_input", "Candidate pool shapes are invalid")
    if not all(
        np.isfinite(value).all()
        for value in (pool.positions, pool.normals, pool.colors, pool.priorities)
    ):
        raise DensityContractError(
            "invalid_input", "Candidate pool contains non-finite values"
        )
    if local_spacings is not None and (
        local_spacings.shape != (count,)
        or not np.isfinite(local_spacings).all()
        or np.any(local_spacings <= 0.0)
    ):
        raise DensityContractError(
            "invalid_input", "Candidate local spacings are invalid"
        )
    sources = []
    identities = set()
    for index in range(count):
        identity_surface = {
            "position": [
                format(float(value), ".17g") for value in pool.positions[index]
            ],
            "normal": [format(float(value), ".17g") for value in pool.normals[index]],
            "color": [
                format(float(value) / 255.0, ".17g") for value in pool.colors[index]
            ],
            "material": int(pool.material_indices[index]),
        }
        source_id = _sha256(
            {"schema": "gosmos-source-candidate-id/v1", **identity_surface}
        )
        if source_id in identities:
            continue
        identities.add(source_id)
        if local_spacings is None:
            distances = np.linalg.norm(
                pool.positions - pool.positions[index], axis=1
            )
            positive = distances[distances > 1.0e-12]
            spacing = float(positive.min()) if len(positive) else 1.0e-3
        else:
            spacing = float(local_spacings[index])
        sources.append(
            CandidateSource(
                source_id=source_id,
                position=tuple(float(value) for value in pool.positions[index]),
                normal=tuple(float(value) for value in pool.normals[index]),
                tangent=None,
                base_color=tuple(float(value) / 255.0 for value in pool.colors[index]),
                material_index=int(pool.material_indices[index]),
                priority=float(pool.priorities[index]),
                valid=True,
                local_spacing_meters=spacing,
            )
        )
    return tuple(sorted(sources, key=lambda item: item.source_id))


class _AnchorSpatialIndex:
    def __init__(
        self,
        metadata: tuple[GaussianMetadata, ...],
        search_radius: float,
    ):
        self._metadata = metadata
        self._positions = tuple(item.anchor.position for item in metadata)
        self._stable_ids = tuple(item.stable_id for item in metadata)
        self._search_radius = search_radius
        self._search_radius_squared = search_radius * search_radius
        self._cell_size = max(search_radius * 0.25, 1.0e-6)
        self._max_ring = max(1, int(math.ceil(search_radius / self._cell_size)))
        self._ring_offsets = tuple(
            tuple(
                (offset_x, offset_y, offset_z)
                for offset_x in range(-ring, ring + 1)
                for offset_y in range(-ring, ring + 1)
                for offset_z in range(-ring, ring + 1)
                if max(abs(offset_x), abs(offset_y), abs(offset_z)) == ring
            )
            for ring in range(self._max_ring + 1)
        )
        self._buckets: dict[tuple[int, int, int], list[int]] | None = None
        self._unique_positions: tuple[tuple[float, float, float], ...] | None = None
        self._unique_groups: tuple[tuple[int, ...], ...] | None = None

    def _ensure_buckets(self) -> dict[tuple[int, int, int], list[int]]:
        if self._buckets is not None:
            return self._buckets
        self._buckets: dict[tuple[int, int, int], list[int]] = {}
        for index, item in enumerate(self._metadata):
            cell = self._cell(item.anchor.position)
            self._buckets.setdefault(cell, []).append(index)
        return self._buckets

    def _ensure_unique_groups(
        self,
    ) -> tuple[
        tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]
    ]:
        if self._unique_positions is not None and self._unique_groups is not None:
            return self._unique_positions, self._unique_groups
        groups: dict[tuple[float, float, float], list[int]] = {}
        for index, position in enumerate(self._positions):
            groups.setdefault(position, []).append(index)
        self._unique_positions = tuple(groups)
        self._unique_groups = tuple(
            tuple(sorted(indices, key=lambda index: self._stable_ids[index]))
            for indices in groups.values()
        )
        return self._unique_positions, self._unique_groups

    def _cell(
        self, position: tuple[float, float, float]
    ) -> tuple[int, int, int]:
        return tuple(
            int(math.floor(float(value) / self._cell_size)) for value in position
        )

    def nearest(
        self,
        position: tuple[float, float, float],
        excluded_ids: set[str],
    ) -> int | None:
        buckets = self._ensure_buckets()
        base = self._cell(position)
        best_index = None
        best_distance_squared = math.inf
        point_x, point_y, point_z = position
        for ring, offsets in enumerate(self._ring_offsets):
            for offset_x, offset_y, offset_z in offsets:
                cell = (
                    base[0] + offset_x,
                    base[1] + offset_y,
                    base[2] + offset_z,
                )
                for index in buckets.get(cell, ()):
                    stable_id = self._stable_ids[index]
                    if stable_id in excluded_ids:
                        continue
                    candidate_x, candidate_y, candidate_z = self._positions[index]
                    delta_x = point_x - candidate_x
                    delta_y = point_y - candidate_y
                    delta_z = point_z - candidate_z
                    distance_squared = (
                        delta_x * delta_x
                        + delta_y * delta_y
                        + delta_z * delta_z
                    )
                    if distance_squared > self._search_radius_squared:
                        continue
                    if best_index is None or (
                        distance_squared,
                        stable_id,
                    ) < (
                        best_distance_squared,
                        self._stable_ids[best_index],
                    ):
                        best_index = index
                        best_distance_squared = distance_squared
            if best_index is not None:
                minimum_outside_distance = min(
                    min(
                        position[axis]
                        - (base[axis] - ring) * self._cell_size,
                        (base[axis] + ring + 1) * self._cell_size - position[axis],
                    )
                    for axis in range(3)
                )
                if best_distance_squared <= minimum_outside_distance**2:
                    break
        return best_index

    def nearest_vectorized(
        self,
        position: tuple[float, float, float],
        excluded_ids: set[str],
    ) -> int | None:
        unique_positions, unique_groups = self._ensure_unique_groups()
        point = np.asarray(position, dtype=np.float64)
        anchors = np.asarray(unique_positions, dtype=np.float64)
        distance_squared = np.square(anchors - point).sum(axis=1)
        order = np.argsort(distance_squared, kind="stable")
        best = None
        best_distance_squared = math.inf
        for group_index in order:
            distance = float(distance_squared[group_index])
            if distance > self._search_radius_squared or distance > best_distance_squared:
                break
            for metadata_index in unique_groups[int(group_index)]:
                stable_id = self._stable_ids[metadata_index]
                if stable_id in excluded_ids:
                    continue
                candidate = (distance, stable_id, metadata_index)
                if best is None or candidate < best:
                    best = candidate
                break
            if best is not None:
                best_distance_squared = best[0]
        return None if best is None else best[2]

    def nearest_many_accelerated(
        self,
        positions: tuple[tuple[float, float, float], ...],
        torch: Any,
        *,
        device: Any = "cuda",
        query_chunk_size: int = 64,
        candidate_count: int = 256,
    ) -> tuple[tuple[int, ...] | None, ...] | None:
        resolved_device = torch.device(device)
        if (
            resolved_device.type != "cuda"
            or not torch.cuda.is_available()
            or query_chunk_size < 1
            or candidate_count < 1
        ):
            return None
        if not positions:
            return ()
        unique_positions, unique_groups = self._ensure_unique_groups()
        count = min(candidate_count + 1, len(unique_positions))
        anchor_tensor = torch.tensor(
            unique_positions,
            dtype=torch.float32,
            device=resolved_device,
        )
        candidate_batches = []
        distance_batches = []
        with torch.inference_mode():
            for start in range(0, len(positions), query_chunk_size):
                query_tensor = torch.tensor(
                    positions[start : start + query_chunk_size],
                    dtype=torch.float32,
                    device=resolved_device,
                )
                distances = torch.cdist(query_tensor, anchor_tensor)
                candidate_distances, candidate_indices = torch.topk(
                    distances,
                    count,
                    dim=1,
                    largest=False,
                    sorted=True,
                )
                candidate_batches.append(candidate_indices.cpu().numpy())
                distance_batches.append(candidate_distances.cpu().numpy())
        candidate_rows = np.concatenate(candidate_batches, axis=0)
        distance_rows = np.concatenate(distance_batches, axis=0)
        anchors = np.asarray(unique_positions, dtype=np.float64)
        results = []
        for position, indices, approximate_distances in zip(
            positions, candidate_rows, distance_rows
        ):
            if count > candidate_count:
                if (
                    float(approximate_distances[candidate_count])
                    == float(approximate_distances[candidate_count - 1])
                ):
                    results.append(None)
                    continue
            point = np.asarray(position, dtype=np.float64)
            candidates = []
            for group_index in indices[:candidate_count]:
                resolved_group_index = int(group_index)
                distance_squared = float(
                    np.square(point - anchors[resolved_group_index]).sum()
                )
                if distance_squared <= self._search_radius_squared:
                    candidates.extend(
                        (
                            distance_squared,
                            self._stable_ids[metadata_index],
                            metadata_index,
                        )
                        for metadata_index in unique_groups[resolved_group_index]
                    )
            results.append(tuple(item[2] for item in sorted(candidates)))
        return tuple(results)


def _compact_density_input_fingerprint(
    policy_fingerprint: str,
    environment_fingerprint: str,
    metadata: tuple[GaussianMetadata, ...],
    aggregated: CompactAggregatedEvidence,
    demands: tuple[SurfaceDemand, ...],
    phase: DensityPhase,
    budget: BudgetEnvelope,
    cycle: int,
    metadata_row_cache: dict[str, tuple[GaussianMetadata, bytes]] | None = None,
) -> str:
    digest = hashlib.sha256()
    for value in (
        "gosmos-compact-density-input/v2",
        policy_fingerprint,
        environment_fingerprint,
        str(cycle),
        phase.name,
        str(int(phase.allows_net_densification)),
        str(int(phase.allows_budget_neutral_reallocation)),
        str(budget.target),
        str(budget.peak),
    ):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    metadata_bytes = bytearray()
    for item in metadata:
        cached = (
            metadata_row_cache.get(item.stable_id)
            if metadata_row_cache is not None
            else None
        )
        if cached is not None and cached[0] is item:
            row = cached[1]
        else:
            row = b"".join(
                (
                    item.stable_id.encode("utf-8"),
                    b"\0",
                    item.anchor.source_id.encode("utf-8"),
                    b"\0",
                    struct.pack(
                        "<qddddddd",
                        item.anchor.material_index,
                        item.priority,
                        *item.anchor.position,
                        *item.anchor.normal,
                    ),
                )
            )
            if metadata_row_cache is not None:
                metadata_row_cache[item.stable_id] = (item, row)
        metadata_bytes.extend(row)
    digest.update(metadata_bytes)
    digest.update(str(aggregated.view_count).encode("utf-8"))
    digest.update(b"\0")
    for stratum in aggregated.strata:
        digest.update(stratum.encode("utf-8"))
        digest.update(b"\0")
    for values in (
        aggregated.contribution,
        aggregated.projected_footprint,
        aggregated.pressure,
    ):
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
    for demand in sorted(demands, key=lambda item: item.source.source_id):
        source = demand.source
        _update_length_prefixed_text(digest, source.source_id)
        digest.update(struct.pack("<3d3d", *source.position, *source.normal))
        if source.tangent is None:
            digest.update(b"\0")
        else:
            digest.update(b"\1")
            digest.update(struct.pack("<3d", *source.tangent))
        digest.update(
            struct.pack(
                "<3dqd?dq",
                *source.base_color,
                source.material_index,
                source.priority,
                source.valid,
                source.local_spacing_meters,
                demand.persistence_cycles,
            )
        )
        digest.update(struct.pack("<I", len(demand.channels)))
        for channel, sample in demand.channels:
            _update_length_prefixed_text(digest, channel)
            digest.update(struct.pack("<dq", sample.value, sample.support_count))
    return digest.hexdigest().upper()


def _update_length_prefixed_text(digest: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(struct.pack("<I", len(encoded)))
    digest.update(encoded)


def _compact_aggregated_evidence(
    metadata: tuple[GaussianMetadata, ...],
    aggregated: CompactAggregatedEvidence
    | tuple[AggregatedGaussianEvidence, ...],
    *,
    trusted: bool = False,
) -> CompactAggregatedEvidence:
    if isinstance(aggregated, CompactAggregatedEvidence):
        result = aggregated
    else:
        by_id = {item.stable_id: item for item in aggregated}
        if len(by_id) != len(aggregated) or set(by_id) != {
            item.stable_id for item in metadata
        }:
            raise DensityContractError(
                "evidence_invalid",
                "Compact evidence must contain every Gaussian exactly once",
            )
        ordered = tuple(by_id[item.stable_id] for item in metadata)
        view_counts = {item.view_count for item in ordered}
        strata = {item.strata for item in ordered}
        if len(view_counts) != 1 or len(strata) != 1:
            raise DensityContractError(
                "evidence_invalid", "Compact evidence coverage is inconsistent"
            )
        result = CompactAggregatedEvidence(
            view_count=next(iter(view_counts)),
            strata=next(iter(strata)),
            contribution=np.asarray(
                [item.contribution for item in ordered], dtype=np.float64
            ),
            projected_footprint=np.asarray(
                [item.projected_footprint for item in ordered], dtype=np.float64
            ),
            pressure=np.asarray(
                [item.channel(CHANNEL_PRESSURE).value for item in ordered],
                dtype=np.float64,
            ),
        )
    if not trusted:
        count = len(metadata)
        arrays = (result.contribution, result.projected_footprint, result.pressure)
        if (
            result.view_count < 1
            or not result.strata
            or any(value.shape != (count,) for value in arrays)
            or any(not np.isfinite(value).all() for value in arrays)
            or (result.projected_footprint < 0.0).any()
            or (result.pressure < 0.0).any()
        ):
            raise DensityContractError(
                "evidence_invalid", "Vectorized compact evidence is invalid"
            )
    return result


class SourceAwareDensityPolicy:
    def __init__(self, definition: DensityPolicyDefinition):
        self._definition = definition
        self._compact_metadata_row_cache: dict[
            str, tuple[GaussianMetadata, bytes]
        ] = {}
        self._fingerprint = _sha256(
            {
                "definition": asdict(definition),
                "screen_gradient_threshold": SOURCE_SCREEN_GRADIENT_THRESHOLD,
            }
        )

    @property
    def policy_id(self) -> str:
        return self._definition.policy_id

    @property
    def lifecycle(self) -> str:
        return self._definition.lifecycle

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def initialize(
        self,
        candidates: CandidatePool | tuple[CandidateSource, ...],
        budget: BudgetEnvelope,
        *,
        max_sh_degree: int = 3,
    ) -> GaussianSnapshot:
        _validate_budget(budget)
        if (
            isinstance(max_sh_degree, bool)
            or not isinstance(max_sh_degree, int)
            or max_sh_degree < 0
        ):
            raise DensityContractError(
                "invalid_input", "max_sh_degree must be nonnegative"
            )
        sources = (
            candidate_sources_from_pool(candidates)
            if isinstance(candidates, CandidatePool)
            else tuple(candidates)
        )
        valid = [source for source in sources if source.valid]
        if not valid:
            raise DensityContractError(
                "initialization_failed", "No valid source candidates"
            )
        selected = sorted(
            valid,
            key=lambda source: (-source.priority, source.source_id),
        )[: budget.target]
        gaussians = []
        for source in selected:
            stable_id = _stable_id(self.policy_id, "initial", source.source_id)
            anchor = SurfaceAnchor(
                source_id=source.source_id,
                position=source.position,
                normal=source.normal,
                material_index=source.material_index,
            )
            gaussians.append(
                GaussianState(
                    trainable=_candidate_trainable(
                        source, self._definition, max_sh_degree
                    ),
                    metadata=GaussianMetadata(
                        stable_id=stable_id,
                        lineage=(),
                        anchor=anchor,
                        priority=source.priority,
                        born_cycle=0,
                        cooldown_until_cycle=self._definition.cooldown_cycles,
                        grace_until_cycle=self._definition.grace_cycles,
                    ),
                )
            )
        return GaussianSnapshot(
            cycle=0,
            gaussians=tuple(
                sorted(gaussians, key=lambda item: item.metadata.stable_id)
            ),
        )

    def aggregate_evidence(
        self,
        snapshot: GaussianSnapshot,
        window: DensityEvidenceWindow | PreparedDensityEvidenceWindow,
    ) -> tuple[AggregatedGaussianEvidence, ...]:
        if isinstance(window, PreparedDensityEvidenceWindow):
            _validate_prepared_evidence(snapshot, window.aggregated)
            return window.aggregated
        known = snapshot.by_id()
        groups: dict[str, list[GaussianObservation]] = {
            stable_id: [] for stable_id in known
        }
        observed_pairs = set()
        for observation in window.observations:
            if observation.stable_id not in known:
                raise DensityContractError(
                    "evidence_invalid",
                    f"Evidence references unknown Gaussian {observation.stable_id}",
                )
            pair = (observation.stable_id, observation.view_id)
            if pair in observed_pairs:
                raise DensityContractError(
                    "evidence_invalid",
                    "Evidence contains a duplicate Gaussian/view pair",
                )
            observed_pairs.add(pair)
            _validate_observation(observation)
            groups[observation.stable_id].append(observation)
        result = []
        for stable_id in sorted(groups):
            observations = groups[stable_id]
            visible = [item for item in observations if item.visible]
            result.append(
                AggregatedGaussianEvidence(
                    stable_id=stable_id,
                    view_count=len({item.view_id for item in observations}),
                    strata=tuple(sorted({item.stratum for item in observations})),
                    contribution=_mean([item.contribution for item in visible]),
                    projected_footprint=_mean(
                        [item.projected_footprint for item in visible]
                    ),
                    hard_shell_eligible=all(
                        item.hard_shell_eligible for item in observations
                    ),
                    invalid=any(item.invalid for item in observations)
                    or not known[stable_id].source_valid,
                    redundant=all(item.redundant for item in visible)
                    if visible
                    else False,
                    free_space_cycles=max(
                        (item.free_space_cycles for item in observations), default=0
                    ),
                    hard_shell_cycles=max(
                        (item.hard_shell_cycles for item in observations), default=0
                    ),
                    low_utility_cycles=max(
                        (item.low_utility_cycles for item in observations), default=0
                    ),
                    channels=tuple(
                        (
                            channel,
                            _aggregate_signal(
                                [item.channel(channel) for item in observations]
                            ),
                        )
                        for channel in CHANNELS
                    ),
                )
            )
        return tuple(result)

    def plan_compact_growth(
        self,
        metadata: tuple[GaussianMetadata, ...],
        aggregated: CompactAggregatedEvidence
        | tuple[AggregatedGaussianEvidence, ...],
        demands: tuple[SurfaceDemand, ...],
        phase: DensityPhase,
        budget: BudgetEnvelope,
        *,
        cycle: int,
        environment_fingerprint: str = "0" * 64,
        torch: Any | None = None,
        max_sh_degree: int = 3,
        trusted_inputs: bool = False,
    ) -> CompactMutationPlan:
        _validate_budget(budget)
        _validate_fingerprint(environment_fingerprint, "environment_fingerprint")
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
            raise DensityContractError("invalid_input", "Density cycle is invalid")
        if (
            isinstance(max_sh_degree, bool)
            or not isinstance(max_sh_degree, int)
            or max_sh_degree < 0
        ):
            raise DensityContractError(
                "invalid_input", "max_sh_degree must be nonnegative"
            )
        expected_phase_flags = {
            GEOMETRY_BOOTSTRAP: (False, False),
            JOINT_ALLOCATION: (True, True),
            SURFACE_REFINEMENT: (False, True),
        }
        if expected_phase_flags.get(phase.name) != (
            phase.allows_net_densification,
            phase.allows_budget_neutral_reallocation,
        ):
            raise DensityContractError(
                "phase_invalid", "Density phase permissions do not match the profile"
            )
        stable_ids = (
            None if trusted_inputs else [item.stable_id for item in metadata]
        )
        if not metadata or (
            stable_ids is not None and len(stable_ids) != len(set(stable_ids))
        ):
            raise DensityContractError(
                "evidence_invalid",
                "Compact metadata identities are invalid",
            )
        if len(metadata) > budget.target or len(metadata) > budget.peak:
            raise DensityContractError(
                "target_budget_violation",
                "Compact density input exceeds the Budget Envelope",
            )

        compact = _compact_aggregated_evidence(
            metadata, aggregated, trusted=trusted_inputs
        )
        evidence_ready = (
            compact.view_count >= self._definition.minimum_views
            and len(compact.strata) >= self._definition.minimum_strata
        )
        ordinary_cap = max(
            1,
            (
                len(metadata) * self._definition.mutation_rate_numerator
                + self._definition.mutation_rate_denominator
                - 1
            )
            // self._definition.mutation_rate_denominator,
        )
        valid_demands = [item for item in demands if self._demand_valid(item)]
        valid_demands.sort(key=self._demand_sort_key)
        fulfilled_sources = {item.anchor.source_id for item in metadata}
        available_growth = max(0, budget.target - len(metadata))
        search_radius = float(self._definition.clone_radius_meters)
        spatial_index = (
            _AnchorSpatialIndex(metadata, search_radius)
            if valid_demands and available_growth > 0
            else None
        )
        accelerated_candidates = (
            spatial_index.nearest_many_accelerated(
                tuple(demand.source.position for demand in valid_demands),
                torch,
                candidate_count=ACCELERATED_NEAREST_CANDIDATE_COUNT,
            )
            if spatial_index is not None
            and torch is not None
            and len(valid_demands) <= ACCELERATED_NEAREST_MAX_DEMANDS
            else None
        )
        excluded_parent_ids: set[str] = set()
        mutations = []
        unmet = []

        for demand_index, demand in enumerate(valid_demands):
            if demand.source.source_id in fulfilled_sources:
                continue
            if (
                not evidence_ready
                or not phase.allows_net_densification
                or len(mutations) >= ordinary_cap
                or available_growth <= 0
            ):
                unmet.append(demand.source.source_id)
                continue
            candidates = (
                accelerated_candidates[demand_index]
                if accelerated_candidates is not None
                else None
            )
            parent_index = (
                next(
                    (
                        index
                        for index in candidates
                        if metadata[index].stable_id not in excluded_parent_ids
                    ),
                    None,
                )
                if candidates is not None
                else (
                    spatial_index.nearest_vectorized(
                        demand.source.position, excluded_parent_ids
                    )
                    if accelerated_candidates is not None
                    else spatial_index.nearest(
                        demand.source.position, excluded_parent_ids
                    )
                )
            )
            if (
                parent_index is None
                and candidates
                and any(
                    metadata[index].stable_id in excluded_parent_ids
                    for index in candidates
                )
            ):
                parent_index = (
                    spatial_index.nearest_vectorized(
                        demand.source.position, excluded_parent_ids
                    )
                    if accelerated_candidates is not None
                    else spatial_index.nearest(
                        demand.source.position, excluded_parent_ids
                    )
                )
            if parent_index is None:
                unmet.append(demand.source.source_id)
                continue
            parent = metadata[parent_index]
            split = compact.projected_footprint[parent_index] >= float(
                self._definition.split_footprint_threshold
            )
            if split:
                inherited_source = CandidateSource(
                    source_id=parent.anchor.source_id,
                    position=parent.anchor.position,
                    normal=parent.anchor.normal,
                    tangent=None,
                    base_color=demand.source.base_color,
                    material_index=parent.anchor.material_index,
                    priority=parent.priority,
                    valid=True,
                    local_spacing_meters=demand.source.local_spacing_meters,
                )
                output_states = (
                    self._new_gaussian(
                        inherited_source,
                        cycle + 1,
                        SPLIT,
                        (parent.stable_id,),
                        inherited=None,
                        inherited_priority=parent.priority,
                        max_sh_degree=max_sh_degree,
                        ordinal=0,
                    ),
                    self._new_gaussian(
                        demand.source,
                        cycle + 1,
                        SPLIT,
                        (parent.stable_id,),
                        inherited=None,
                        inherited_priority=parent.priority,
                        max_sh_degree=max_sh_degree,
                        ordinal=1,
                    ),
                )
                kind = SPLIT
                reason = "projected_footprint:surface_demand"
                excluded_parent_ids.add(parent.stable_id)
            else:
                output_states = (
                    self._new_gaussian(
                        demand.source,
                        cycle + 1,
                        CLONE,
                        (parent.stable_id,),
                        inherited=None,
                        inherited_priority=parent.priority,
                        max_sh_degree=max_sh_degree,
                    ),
                )
                kind = CLONE
                reason = "nearby_surface_demand"
            mutations.append(
                CompactSurfaceMutation(
                    kind=kind,
                    reason=reason,
                    parent_id=parent.stable_id,
                    outputs=tuple(
                        CompactMutationOutput(
                            state=state,
                            inherit_appearance_from=parent.stable_id,
                            initialize_base_color_from_source=True,
                        )
                        for state in output_states
                    ),
                )
            )
            available_growth -= 1
            fulfilled_sources.add(demand.source.source_id)

        if evidence_ready and phase.allows_net_densification and available_growth > 0:
            gradient_indices = np.flatnonzero(
                compact.pressure >= float(SOURCE_SCREEN_GRADIENT_THRESHOLD)
            ).tolist()
            gradient_indices.sort(
                key=lambda index: (
                    -float(compact.pressure[index]),
                    -float(compact.projected_footprint[index]),
                    metadata[index].stable_id,
                )
            )
            refined_sources: set[str] = set()
            for parent_index in gradient_indices:
                if len(mutations) >= ordinary_cap or available_growth <= 0:
                    break
                parent = metadata[parent_index]
                if (
                    parent.stable_id in excluded_parent_ids
                    or parent.anchor.source_id in refined_sources
                ):
                    continue
                source = CandidateSource(
                    source_id=parent.anchor.source_id,
                    position=parent.anchor.position,
                    normal=parent.anchor.normal,
                    tangent=None,
                    base_color=(0.0, 0.0, 0.0),
                    material_index=parent.anchor.material_index,
                    priority=parent.priority,
                    valid=True,
                    local_spacing_meters=1.0e-6,
                )
                split = compact.projected_footprint[parent_index] >= float(
                    self._definition.split_footprint_threshold
                )
                kind = SPLIT if split else CLONE
                output_count = 2 if split else 1
                states = tuple(
                    self._new_compact_inherited_gaussian(
                        source,
                        cycle + 1,
                        kind,
                        (parent.stable_id,),
                        parent.priority,
                        max_sh_degree=max_sh_degree,
                        ordinal=ordinal,
                    )
                    for ordinal in range(output_count)
                )
                if split:
                    offsets = (-0.5, 0.5)
                    reason = "screen_gradient:surface_anchored_split"
                    excluded_parent_ids.add(parent.stable_id)
                else:
                    offsets = (0.0,)
                    reason = "screen_gradient:surface_anchored_clone"
                mutations.append(
                    CompactSurfaceMutation(
                        kind=kind,
                        reason=reason,
                        parent_id=parent.stable_id,
                        outputs=tuple(
                            CompactMutationOutput(
                                state=state,
                                inherit_appearance_from=parent.stable_id,
                                inherit_geometry_from=parent.stable_id,
                                geometry_scale_divisor=(
                                    float(LEGACY_SPLIT_SCALE_DIVISOR)
                                    if split
                                    else 1.0
                                ),
                                geometry_tangent_offset_ratio=offset,
                            )
                            for state, offset in zip(states, offsets)
                        ),
                    )
                )
                available_growth -= 1
                refined_sources.add(parent.anchor.source_id)

        active_after = len(metadata) + len(mutations)
        peak = max(len(metadata), active_after)
        if active_after > budget.target or peak > budget.peak:
            raise DensityContractError(
                "target_budget_violation",
                "Compact density plan exceeds the Budget Envelope",
            )
        reason_counts: dict[str, int] = {}
        for mutation in mutations:
            reason_counts[mutation.reason] = reason_counts.get(mutation.reason, 0) + 1
        diagnostics = MutationDiagnostics(
            mutation_cap=ordinary_cap,
            ordinary_mutations=len(mutations),
            mandatory_mutations=0,
            saturation=bool(unmet),
            unmet_demand_ids=tuple(sorted(set(unmet))),
            reason_counts=tuple(sorted(reason_counts.items())),
        )
        input_fingerprint = _compact_density_input_fingerprint(
            self.fingerprint,
            environment_fingerprint,
            metadata,
            compact,
            demands,
            phase,
            budget,
            cycle,
            self._compact_metadata_row_cache,
        )
        surface = {
            "schema": COMPACT_MUTATION_PLAN_SCHEMA,
            "policy_id": self.policy_id,
            "policy_fingerprint": self.fingerprint,
            "environment_fingerprint": environment_fingerprint,
            "input_fingerprint": input_fingerprint,
            "cycle": cycle,
            "phase": phase.name,
            "budget": asdict(budget),
            "active_before": len(metadata),
            "active_after": active_after,
            "peak_during_apply": peak,
            "mutations": [_compact_mutation_document(item) for item in mutations],
            "diagnostics": asdict(diagnostics),
        }
        return CompactMutationPlan(
            schema=COMPACT_MUTATION_PLAN_SCHEMA,
            policy_id=self.policy_id,
            policy_fingerprint=self.fingerprint,
            environment_fingerprint=environment_fingerprint,
            input_fingerprint=input_fingerprint,
            cycle=cycle,
            phase=phase.name,
            budget=budget,
            active_before=len(metadata),
            active_after=active_after,
            peak_during_apply=peak,
            mutations=tuple(mutations),
            diagnostics=diagnostics,
            plan_sha256=_sha256(surface),
        )

    def plan(
        self,
        snapshot: GaussianSnapshot,
        window: DensityEvidenceWindow | PreparedDensityEvidenceWindow,
        phase: DensityPhase,
        budget: BudgetEnvelope,
        environment_fingerprint: str = "0" * 64,
        *,
        trusted_inputs: bool = False,
    ) -> MutationPlan:
        _validate_budget(budget)
        if not trusted_inputs:
            _validate_snapshot(snapshot)
        _validate_fingerprint(environment_fingerprint, "environment_fingerprint")
        if len(snapshot.gaussians) > budget.peak:
            raise DensityContractError(
                "peak_budget_violation", "Snapshot already exceeds peak budget"
            )
        if phase.name not in {
            GEOMETRY_BOOTSTRAP,
            JOINT_ALLOCATION,
            SURFACE_REFINEMENT,
        }:
            raise DensityContractError("phase_invalid", "Unknown Density phase")
        expected_phase_flags = {
            GEOMETRY_BOOTSTRAP: (False, False),
            JOINT_ALLOCATION: (True, True),
            SURFACE_REFINEMENT: (False, True),
        }
        if expected_phase_flags[phase.name] != (
            phase.allows_net_densification,
            phase.allows_budget_neutral_reallocation,
        ):
            raise DensityContractError(
                "phase_invalid", "Density phase permissions do not match the profile"
            )
        if isinstance(window, PreparedDensityEvidenceWindow):
            if not trusted_inputs:
                _validate_prepared_evidence(snapshot, window.aggregated)
            _validate_fingerprint(window.fingerprint, "evidence_fingerprint")
        elif window.fingerprint != self._evidence_fingerprint(snapshot, window):
            raise DensityContractError(
                "evidence_fingerprint_mismatch", "Density Evidence fingerprint mismatch"
            )
        aggregated = {
            item.stable_id: item for item in self.aggregate_evidence(snapshot, window)
        }
        snapshot_by_id = snapshot.by_id()
        snapshot_sha256 = _sha256(
            [asdict(item) for item in snapshot.gaussians]
        )
        input_fingerprint = _sha256(
            {
                "schema": "gosmos-density-input/v1",
                "policy_fingerprint": self.fingerprint,
                "environment_fingerprint": environment_fingerprint,
                "snapshot_sha256": snapshot_sha256,
                "evidence_fingerprint": window.fingerprint,
                "phase": asdict(phase),
                "budget": asdict(budget),
            }
        )
        evidence_ready = all(
            item.view_count >= self._definition.minimum_views
            and len(item.strata) >= self._definition.minimum_strata
            for item in aggregated.values()
        )
        ordinary_cap = max(
            1,
            (
                len(snapshot.gaussians) * self._definition.mutation_rate_numerator
                + self._definition.mutation_rate_denominator
                - 1
            )
            // self._definition.mutation_rate_denominator,
        )
        mutable = dict(snapshot_by_id)
        operations = []
        ordinary_mutations = 0
        mandatory_mutations = 0
        donors = []
        for stable_id in sorted(aggregated):
            state = snapshot_by_id[stable_id]
            evidence = aggregated[stable_id]
            donor = _donor_reason(state, evidence, snapshot.cycle, self._definition)
            if donor is None:
                continue
            reason, tier, mandatory = donor
            if mandatory or evidence_ready:
                donors.append(
                    (tier, state.metadata.priority, stable_id, reason, mandatory)
                )
        donors.sort(key=lambda item: (item[0], item[1], item[2]))

        demands = [
            demand for demand in window.surface_demands if self._demand_valid(demand)
        ]
        demands.sort(key=self._demand_sort_key)
        unmet = []
        consumed_donors = set()

        if phase.allows_budget_neutral_reallocation and evidence_ready:
            for demand in demands:
                donor = next(
                    (
                        item
                        for item in donors
                        if item[2] not in consumed_donors
                        and (item[4] or ordinary_mutations < ordinary_cap)
                    ),
                    None,
                )
                if donor is None:
                    continue
                _, _, donor_id, donor_reason, mandatory = donor
                source_state = mutable.pop(donor_id)
                output = self._new_gaussian(
                    demand.source,
                    snapshot.cycle + 1,
                    RESEED,
                    (donor_id,),
                    inherited=None,
                    inherited_priority=None,
                    max_sh_degree=_infer_sh_degree(source_state.trainable.sh_rest),
                )
                mutable[output.metadata.stable_id] = output
                consumed_donors.add(donor_id)
                operations.append(
                    MutationOperation(
                        kind=RESEED,
                        reason=f"{donor_reason}:surface_demand",
                        source_ids=(source_state.metadata.stable_id,),
                        output_ids=(output.metadata.stable_id,),
                        tier=donor[0],
                    )
                )
                if mandatory:
                    mandatory_mutations += 1
                else:
                    ordinary_mutations += 1

        for tier, _, donor_id, reason, mandatory in donors:
            if donor_id in consumed_donors:
                continue
            if not mandatory and (
                not evidence_ready or ordinary_mutations >= ordinary_cap
            ):
                continue
            mutable.pop(donor_id, None)
            operations.append(
                MutationOperation(
                    kind=PRUNE,
                    reason=reason,
                    source_ids=(donor_id,),
                    output_ids=(),
                    tier=tier,
                )
            )
            if mandatory:
                mandatory_mutations += 1
            else:
                ordinary_mutations += 1

        fulfilled_sources = {
            state.metadata.anchor.source_id for state in mutable.values()
        }
        for demand in demands:
            if demand.source.source_id in fulfilled_sources:
                continue
            if not evidence_ready or ordinary_mutations >= ordinary_cap:
                unmet.append(demand.source.source_id)
                continue
            if not phase.allows_net_densification or len(mutable) >= budget.target:
                unmet.append(demand.source.source_id)
                continue
            parent = _nearest_parent(demand.source, mutable)
            if parent is None:
                unmet.append(demand.source.source_id)
                continue
            parent_evidence = aggregated.get(parent.metadata.stable_id)
            distance = _distance(
                parent.metadata.anchor.position, demand.source.position
            )
            if (
                parent_evidence is not None
                and parent_evidence.projected_footprint
                >= float(self._definition.split_footprint_threshold)
                and distance <= float(self._definition.clone_radius_meters)
            ):
                children = self._split_children(
                    parent, demand.source, snapshot.cycle + 1
                )
                mutable.pop(parent.metadata.stable_id)
                for child in children:
                    mutable[child.metadata.stable_id] = child
                operations.append(
                    MutationOperation(
                        kind=SPLIT,
                        reason="projected_footprint:surface_demand",
                        source_ids=(parent.metadata.stable_id,),
                        output_ids=tuple(
                            child.metadata.stable_id for child in children
                        ),
                        tier=3,
                    )
                )
            elif distance <= float(self._definition.clone_radius_meters):
                sibling = self._new_gaussian(
                    demand.source,
                    snapshot.cycle + 1,
                    CLONE,
                    (parent.metadata.stable_id,),
                    inherited=parent.trainable,
                    inherited_priority=parent.metadata.priority,
                )
                mutable[sibling.metadata.stable_id] = sibling
                operations.append(
                    MutationOperation(
                        kind=CLONE,
                        reason="nearby_surface_demand",
                        source_ids=(parent.metadata.stable_id,),
                        output_ids=(sibling.metadata.stable_id,),
                        tier=3,
                    )
                )
            else:
                unmet.append(demand.source.source_id)
                continue
            ordinary_mutations += 1
            fulfilled_sources.add(demand.source.source_id)

        final_gaussians = tuple(
            sorted(mutable.values(), key=lambda item: item.metadata.stable_id)
        )
        operations.sort(
            key=lambda operation: (
                operation.tier,
                MUTATION_KINDS.index(operation.kind),
                operation.source_ids,
                operation.output_ids,
            )
        )
        if len(final_gaussians) > budget.target:
            raise DensityContractError(
                "target_budget_violation", "Mutation Plan exceeds target budget"
            )
        peak = max(len(snapshot.gaussians), len(final_gaussians))
        if peak > budget.peak:
            raise DensityContractError(
                "peak_budget_violation", "Mutation Plan exceeds peak budget"
            )
        reason_counts: dict[str, int] = {}
        for operation in operations:
            reason_counts[operation.reason] = reason_counts.get(operation.reason, 0) + 1
        diagnostics = MutationDiagnostics(
            mutation_cap=ordinary_cap,
            ordinary_mutations=ordinary_mutations,
            mandatory_mutations=mandatory_mutations,
            saturation=bool(unmet),
            unmet_demand_ids=tuple(sorted(set(unmet))),
            reason_counts=tuple(sorted(reason_counts.items())),
        )
        surface = {
            "schema": MUTATION_PLAN_SCHEMA,
            "policy_id": self.policy_id,
            "policy_fingerprint": self.fingerprint,
            "environment_fingerprint": environment_fingerprint,
            "input_fingerprint": input_fingerprint,
            "cycle": snapshot.cycle,
            "phase": phase.name,
            "budget": asdict(budget),
            "active_before": len(snapshot.gaussians),
            "active_after": len(final_gaussians),
            "peak_during_apply": peak,
            "operations": [asdict(item) for item in operations],
            "final_gaussians_sha256": (
                snapshot_sha256
                if final_gaussians == snapshot.gaussians
                else _sha256([asdict(item) for item in final_gaussians])
            ),
            "diagnostics": asdict(diagnostics),
        }
        return MutationPlan(
            schema=MUTATION_PLAN_SCHEMA,
            policy_id=self.policy_id,
            policy_fingerprint=self.fingerprint,
            environment_fingerprint=environment_fingerprint,
            input_fingerprint=input_fingerprint,
            cycle=snapshot.cycle,
            phase=phase.name,
            budget=budget,
            active_before=len(snapshot.gaussians),
            active_after=len(final_gaussians),
            peak_during_apply=peak,
            operations=tuple(operations),
            final_gaussians=final_gaussians,
            diagnostics=diagnostics,
            plan_sha256=_sha256(surface),
        )

    def evidence_window(
        self,
        snapshot: GaussianSnapshot,
        observations: tuple[GaussianObservation, ...],
        demands: tuple[SurfaceDemand, ...],
    ) -> DensityEvidenceWindow:
        provisional = DensityEvidenceWindow("", observations, demands)
        return DensityEvidenceWindow(
            fingerprint=self._evidence_fingerprint(snapshot, provisional),
            observations=observations,
            surface_demands=demands,
        )

    def prepared_evidence_window(
        self,
        snapshot: GaussianSnapshot,
        aggregated: tuple[AggregatedGaussianEvidence, ...],
        demands: tuple[SurfaceDemand, ...],
    ) -> PreparedDensityEvidenceWindow:
        ordered = tuple(sorted(aggregated, key=lambda item: item.stable_id))
        _validate_prepared_evidence(snapshot, ordered)
        fingerprint = _sha256(
            {
                "schema": "gosmos-prepared-density-evidence-window/v1",
                "cycle": snapshot.cycle,
                "stable_ids": sorted(snapshot.by_id()),
                "aggregated": [asdict(item) for item in ordered],
                "surface_demands": [
                    asdict(item)
                    for item in sorted(
                        demands, key=lambda item: item.source.source_id
                    )
                ],
            }
        )
        return PreparedDensityEvidenceWindow(fingerprint, ordered, demands)

    def _evidence_fingerprint(
        self, snapshot: GaussianSnapshot, window: DensityEvidenceWindow
    ) -> str:
        return _sha256(
            {
                "schema": "gosmos-density-evidence-window/v1",
                "cycle": snapshot.cycle,
                "stable_ids": sorted(snapshot.by_id()),
                "observations": [
                    asdict(item)
                    for item in sorted(
                        window.observations,
                        key=lambda item: (item.stable_id, item.view_id),
                    )
                ],
                "surface_demands": [
                    asdict(item)
                    for item in sorted(
                        window.surface_demands,
                        key=lambda item: item.source.source_id,
                    )
                ],
            }
        )

    def _demand_valid(self, demand: SurfaceDemand) -> bool:
        _validate_demand(demand)
        if not demand.source.valid:
            return False
        if demand.persistence_cycles < self._definition.demand_persistence_cycles:
            return False
        thresholds = dict(self._definition.demand_thresholds)
        return any(
            demand.channel(channel).support_count > 0
            and demand.channel(channel).value >= float(threshold)
            for channel, threshold in thresholds.items()
        )

    def _demand_sort_key(self, demand: SurfaceDemand) -> tuple[Any, ...]:
        values = tuple(
            -demand.channel(channel).value
            if demand.channel(channel).support_count > 0
            else math.inf
            for channel in (
                CHANNEL_COVERAGE,
                CHANNEL_DEPTH,
                CHANNEL_NORMAL,
                CHANNEL_RGB,
            )
        )
        return (*values, -demand.source.priority, demand.source.source_id)

    def _new_gaussian(
        self,
        source: CandidateSource,
        cycle: int,
        kind: str,
        lineage: tuple[str, ...],
        inherited: GaussianTrainable | None,
        inherited_priority: float | None,
        max_sh_degree: int | None = None,
        ordinal: int = 0,
    ) -> GaussianState:
        _validate_source(source)
        stable_id = _stable_id(
            self.policy_id,
            cycle,
            kind,
            lineage,
            source.source_id,
            ordinal,
        )
        priority = source.priority if inherited_priority is None else inherited_priority
        return GaussianState(
            trainable=_candidate_trainable(
                source,
                self._definition,
                (
                    _infer_sh_degree(inherited.sh_rest)
                    if inherited is not None
                    else max_sh_degree
                    if max_sh_degree is not None
                    else 3
                ),
                inherited=inherited,
            ),
            metadata=GaussianMetadata(
                stable_id=stable_id,
                lineage=lineage,
                anchor=SurfaceAnchor(
                    source_id=source.source_id,
                    position=source.position,
                    normal=source.normal,
                    material_index=source.material_index,
                ),
                priority=priority,
                born_cycle=cycle,
                cooldown_until_cycle=cycle + self._definition.cooldown_cycles,
                grace_until_cycle=cycle + self._definition.grace_cycles,
            ),
        )

    def _new_compact_inherited_gaussian(
        self,
        source: CandidateSource,
        cycle: int,
        kind: str,
        lineage: tuple[str, ...],
        priority: float,
        *,
        max_sh_degree: int,
        ordinal: int,
    ) -> GaussianState:
        stable_id = _stable_id(
            self.policy_id,
            cycle,
            kind,
            lineage,
            source.source_id,
            ordinal,
        )
        return GaussianState(
            trainable=replace(
                _COMPACT_INHERITED_TRAINABLE,
                sh_rest=(0.0,) * (3 * ((max_sh_degree + 1) ** 2 - 1)),
            ),
            metadata=GaussianMetadata(
                stable_id=stable_id,
                lineage=lineage,
                anchor=SurfaceAnchor(
                    source_id=source.source_id,
                    position=source.position,
                    normal=source.normal,
                    material_index=source.material_index,
                ),
                priority=priority,
                born_cycle=cycle,
                cooldown_until_cycle=cycle + self._definition.cooldown_cycles,
                grace_until_cycle=cycle + self._definition.grace_cycles,
            ),
        )

    def _split_children(
        self,
        parent: GaussianState,
        demand_source: CandidateSource,
        cycle: int,
    ) -> tuple[GaussianState, GaussianState]:
        anchor = parent.metadata.anchor
        inherited_source = CandidateSource(
            source_id=anchor.source_id,
            position=anchor.position,
            normal=anchor.normal,
            tangent=None,
            base_color=demand_source.base_color,
            material_index=anchor.material_index,
            priority=parent.metadata.priority,
            valid=True,
            local_spacing_meters=demand_source.local_spacing_meters,
        )
        lineage = (parent.metadata.stable_id,)
        return (
            self._new_gaussian(
                inherited_source,
                cycle,
                SPLIT,
                lineage,
                parent.trainable,
                parent.metadata.priority,
                ordinal=0,
            ),
            self._new_gaussian(
                demand_source,
                cycle,
                SPLIT,
                lineage,
                parent.trainable,
                parent.metadata.priority,
                ordinal=1,
            ),
        )


class ControlledLegacyDensityPolicy(SourceAwareDensityPolicy):
    def __init__(self, definition: DensityPolicyDefinition):
        super().__init__(definition)
        self._fingerprint = _sha256(
            {
                "schema": "gosmos-controlled-legacy-density/v1",
                "definition": asdict(definition),
                "screen_gradient_threshold": LEGACY_SCREEN_GRADIENT_THRESHOLD,
                "split_scale_divisor": LEGACY_SPLIT_SCALE_DIVISOR,
                "budget_arbitration": "deterministic_low_pressure_donor",
            }
        )

    def plan(
        self,
        snapshot: GaussianSnapshot,
        window: DensityEvidenceWindow | PreparedDensityEvidenceWindow,
        phase: DensityPhase,
        budget: BudgetEnvelope,
        environment_fingerprint: str = "0" * 64,
        *,
        trusted_inputs: bool = False,
    ) -> MutationPlan:
        _validate_budget(budget)
        if not trusted_inputs:
            _validate_snapshot(snapshot)
        _validate_fingerprint(environment_fingerprint, "environment_fingerprint")
        expected_phase_flags = {
            GEOMETRY_BOOTSTRAP: (False, False),
            JOINT_ALLOCATION: (True, True),
            SURFACE_REFINEMENT: (False, True),
        }
        expected = expected_phase_flags.get(phase.name)
        if expected is None or expected != (
            phase.allows_net_densification,
            phase.allows_budget_neutral_reallocation,
        ):
            raise DensityContractError(
                "phase_invalid", "Density phase permissions do not match the profile"
            )
        if isinstance(window, PreparedDensityEvidenceWindow):
            if not trusted_inputs:
                _validate_prepared_evidence(snapshot, window.aggregated)
            _validate_fingerprint(window.fingerprint, "evidence_fingerprint")
        elif window.fingerprint != self._evidence_fingerprint(snapshot, window):
            raise DensityContractError(
                "evidence_fingerprint_mismatch", "Density Evidence fingerprint mismatch"
            )
        if len(snapshot.gaussians) > budget.peak:
            raise DensityContractError(
                "peak_budget_violation", "Snapshot already exceeds peak budget"
            )

        aggregated = {
            item.stable_id: item for item in self.aggregate_evidence(snapshot, window)
        }
        snapshot_sha256 = _sha256(
            [asdict(item) for item in snapshot.gaussians]
        )
        input_fingerprint = _sha256(
            {
                "schema": "gosmos-density-input/v1",
                "policy_fingerprint": self.fingerprint,
                "environment_fingerprint": environment_fingerprint,
                "snapshot_sha256": snapshot_sha256,
                "evidence_fingerprint": window.fingerprint,
                "phase": asdict(phase),
                "budget": asdict(budget),
            }
        )
        threshold = float(LEGACY_SCREEN_GRADIENT_THRESHOLD)
        eligible = [
            evidence
            for evidence in aggregated.values()
            if evidence.view_count > 0
            and evidence.channel(CHANNEL_PRESSURE).support_count > 0
            and evidence.channel(CHANNEL_PRESSURE).value >= threshold
        ]
        eligible.sort(
            key=lambda item: (
                -item.channel(CHANNEL_PRESSURE).value,
                -item.projected_footprint,
                item.stable_id,
            )
        )
        ordinary_cap = max(
            1,
            (
                len(snapshot.gaussians) * self._definition.mutation_rate_numerator
                + self._definition.mutation_rate_denominator
                - 1
            )
            // self._definition.mutation_rate_denominator,
        )
        mutable = snapshot.by_id()
        input_ids = set(mutable)
        operations: list[MutationOperation] = []
        mutated_parents: set[str] = set()
        proposal_count = 0
        can_mutate = phase.allows_budget_neutral_reallocation
        protected = {item.stable_id for item in eligible[:ordinary_cap]}
        donor_candidates = (
            sorted(
                (
                    item
                    for stable_id, item in mutable.items()
                    if stable_id in input_ids and stable_id not in protected
                ),
                key=lambda item: self._legacy_donor_key(
                    item, aggregated.get(item.metadata.stable_id)
                ),
            )
            if can_mutate
            else []
        )
        donor_cursor = 0

        for evidence in eligible[:ordinary_cap] if can_mutate else ():
            parent_id = evidence.stable_id
            parent = mutable.get(parent_id)
            if parent is None:
                continue
            split = evidence.projected_footprint >= float(
                self._definition.split_footprint_threshold
            )
            required_growth = 1
            donor_id = None
            if len(mutable) + required_growth > budget.target:
                if donor_cursor >= len(donor_candidates):
                    continue
                donor = donor_candidates[donor_cursor]
                donor_cursor += 1
                donor_id = donor.metadata.stable_id
                mutable.pop(donor_id)
                operations.append(
                    MutationOperation(
                        kind=PRUNE,
                        reason="legacy_budget_donor",
                        source_ids=(donor_id,),
                        output_ids=(),
                        tier=4,
                    )
                )

            children = self._legacy_children(
                parent, snapshot.cycle + 1, split=split
            )
            if split:
                mutable.pop(parent_id)
                kind = SPLIT
                reason = "legacy_screen_gradient_split"
            else:
                kind = CLONE
                reason = "legacy_screen_gradient_clone"
            for child in children:
                mutable[child.metadata.stable_id] = child
            operations.append(
                MutationOperation(
                    kind=kind,
                    reason=reason,
                    source_ids=(parent_id,),
                    output_ids=tuple(child.metadata.stable_id for child in children),
                    tier=3,
                )
            )
            mutated_parents.add(parent_id)
            proposal_count += 1

        final_gaussians = tuple(
            sorted(mutable.values(), key=lambda item: item.metadata.stable_id)
        )
        operations.sort(
            key=lambda operation: (
                operation.tier,
                MUTATION_KINDS.index(operation.kind),
                operation.source_ids,
                operation.output_ids,
            )
        )
        if len(final_gaussians) > budget.target:
            raise DensityContractError(
                "target_budget_violation", "Mutation Plan exceeds target budget"
            )
        peak = max(len(snapshot.gaussians), len(final_gaussians))
        if peak > budget.peak:
            raise DensityContractError(
                "peak_budget_violation", "Mutation Plan exceeds peak budget"
            )
        reason_counts: dict[str, int] = {}
        for operation in operations:
            reason_counts[operation.reason] = reason_counts.get(operation.reason, 0) + 1
        unmet = (
            tuple(
                item.stable_id
                for item in eligible[:ordinary_cap]
                if item.stable_id not in mutated_parents
            )
            if can_mutate
            else ()
        )
        diagnostics = MutationDiagnostics(
            mutation_cap=ordinary_cap,
            ordinary_mutations=proposal_count,
            mandatory_mutations=0,
            saturation=bool(unmet),
            unmet_demand_ids=unmet,
            reason_counts=tuple(sorted(reason_counts.items())),
        )
        surface = {
            "schema": MUTATION_PLAN_SCHEMA,
            "policy_id": self.policy_id,
            "policy_fingerprint": self.fingerprint,
            "environment_fingerprint": environment_fingerprint,
            "input_fingerprint": input_fingerprint,
            "cycle": snapshot.cycle,
            "phase": phase.name,
            "budget": asdict(budget),
            "active_before": len(snapshot.gaussians),
            "active_after": len(final_gaussians),
            "peak_during_apply": peak,
            "operations": [asdict(item) for item in operations],
            "final_gaussians_sha256": (
                snapshot_sha256
                if final_gaussians == snapshot.gaussians
                else _sha256([asdict(item) for item in final_gaussians])
            ),
            "diagnostics": asdict(diagnostics),
        }
        return MutationPlan(
            schema=MUTATION_PLAN_SCHEMA,
            policy_id=self.policy_id,
            policy_fingerprint=self.fingerprint,
            environment_fingerprint=environment_fingerprint,
            input_fingerprint=input_fingerprint,
            cycle=snapshot.cycle,
            phase=phase.name,
            budget=budget,
            active_before=len(snapshot.gaussians),
            active_after=len(final_gaussians),
            peak_during_apply=peak,
            operations=tuple(operations),
            final_gaussians=final_gaussians,
            diagnostics=diagnostics,
            plan_sha256=_sha256(surface),
        )

    @staticmethod
    def _legacy_donor_key(
        state: GaussianState, evidence: AggregatedGaussianEvidence | None
    ) -> tuple[float, float, float, str]:
        pressure = (
            evidence.channel(CHANNEL_PRESSURE).value
            if evidence is not None
            and evidence.channel(CHANNEL_PRESSURE).support_count > 0
            else -1.0
        )
        contribution = evidence.contribution if evidence is not None else 0.0
        return (
            pressure,
            contribution,
            state.trainable.opacity_logit,
            state.metadata.stable_id,
        )

    def _legacy_children(
        self, parent: GaussianState, cycle: int, *, split: bool
    ) -> tuple[GaussianState, ...]:
        if not split:
            return (self._legacy_child(parent, cycle, 0),)
        scale = tuple(
            value / float(LEGACY_SPLIT_SCALE_DIVISOR)
            for value in parent.trainable.scale
        )
        axis = max(range(3), key=lambda index: (parent.trainable.scale[index], -index))
        offset = [0.0, 0.0, 0.0]
        offset[axis] = parent.trainable.scale[axis] * 0.5
        return (
            self._legacy_child(parent, cycle, 0, scale=scale, local_offset=tuple(offset)),
            self._legacy_child(
                parent,
                cycle,
                1,
                scale=scale,
                local_offset=tuple(-value for value in offset),
            ),
        )

    def _legacy_child(
        self,
        parent: GaussianState,
        cycle: int,
        ordinal: int,
        *,
        scale: tuple[float, float, float] | None = None,
        local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> GaussianState:
        offset = _rotate_vector(parent.trainable.rotation_wxyz, local_offset)
        position = tuple(
            value + delta for value, delta in zip(parent.trainable.position, offset)
        )
        stable_id = _stable_id(
            self.policy_id,
            cycle,
            "legacy_gradient",
            parent.metadata.stable_id,
            ordinal,
        )
        return replace(
            parent,
            trainable=replace(
                parent.trainable,
                position=position,
                scale=scale if scale is not None else parent.trainable.scale,
            ),
            metadata=replace(
                parent.metadata,
                stable_id=stable_id,
                lineage=(parent.metadata.stable_id,),
                born_cycle=cycle,
                cooldown_until_cycle=cycle,
                grace_until_cycle=cycle,
            ),
        )


def load_density_policy(policy_id: str) -> SourceAwareDensityPolicy:
    if policy_id == DENSITY_POLICY:
        return SourceAwareDensityPolicy(_DRAFT_DEFINITION)
    if policy_id == LEGACY_DENSITY_POLICY:
        return ControlledLegacyDensityPolicy(_LEGACY_DEFINITION)
    raise DensityContractError(
        "unknown_policy", f"Unsupported Density Policy: {policy_id}"
    )


def phase_from_supervision(phase: Any) -> DensityPhase:
    try:
        return DensityPhase(
            name=phase.name,
            allows_net_densification=phase.allows_net_densification,
            allows_budget_neutral_reallocation=(
                phase.allows_budget_neutral_reallocation
            ),
        )
    except AttributeError as error:
        raise DensityContractError(
            "phase_invalid", "Supervision phase is invalid"
        ) from error


def refresh_surface_anchors(
    snapshot: GaussianSnapshot,
    anchors: Mapping[str, SurfaceAnchor],
) -> GaussianSnapshot:
    _validate_snapshot(snapshot)
    unknown = set(anchors) - set(snapshot.by_id())
    if unknown:
        raise DensityContractError(
            "anchor_invalid", f"Unknown Gaussian anchors: {', '.join(sorted(unknown))}"
        )
    refreshed = []
    for state in snapshot.gaussians:
        anchor = anchors.get(state.metadata.stable_id)
        if anchor is not None:
            _validate_source(
                CandidateSource(
                    source_id=anchor.source_id,
                    position=anchor.position,
                    normal=anchor.normal,
                    tangent=None,
                    base_color=(0.5, 0.5, 0.5),
                    material_index=anchor.material_index,
                    priority=state.metadata.priority,
                    valid=True,
                    local_spacing_meters=max(state.trainable.scale[0] * 2.0, 1.0e-6),
                )
            )
            state = replace(
                state,
                metadata=replace(state.metadata, anchor=anchor),
            )
        refreshed.append(state)
    return GaussianSnapshot(snapshot.cycle, tuple(refreshed))


def _validate_source(source: CandidateSource) -> None:
    if not source.source_id:
        raise DensityContractError("invalid_input", "Source ID is required")
    _finite_vector(source.position, 3, "source.position")
    _normalized(source.normal, "source.normal")
    if source.tangent is not None:
        _finite_vector(source.tangent, 3, "source.tangent")
    color = _finite_vector(source.base_color, 3, "source.base_color")
    if (color < 0.0).any() or (color > 1.0).any():
        raise DensityContractError(
            "invalid_input", "Source color must be within [0, 1]"
        )
    if (
        isinstance(source.material_index, bool)
        or not isinstance(source.material_index, int)
        or source.material_index < 0
        or not math.isfinite(source.priority)
        or source.priority < 0.0
        or not math.isfinite(source.local_spacing_meters)
        or source.local_spacing_meters <= 0.0
    ):
        raise DensityContractError("invalid_input", "Source metadata is invalid")


def _validate_trainable(trainable: GaussianTrainable) -> None:
    _finite_vector(trainable.position, 3, "position")
    _finite_vector(trainable.sh_dc, 3, "sh_dc")
    rest = np.asarray(trainable.sh_rest, dtype=np.float64)
    if rest.ndim != 1 or not np.isfinite(rest).all():
        raise DensityContractError("invalid_snapshot", "SH rest is invalid")
    _finite_vector(trainable.rotation_wxyz, 4, "rotation")
    scales = _finite_vector(trainable.scale, 3, "scale")
    if (scales <= 0.0).any() or not math.isfinite(trainable.opacity_logit):
        raise DensityContractError(
            "invalid_snapshot", "Gaussian scale/opacity is invalid"
        )


def _validate_snapshot(snapshot: GaussianSnapshot) -> None:
    if (
        isinstance(snapshot.cycle, bool)
        or not isinstance(snapshot.cycle, int)
        or snapshot.cycle < 0
    ):
        raise DensityContractError("invalid_snapshot", "Snapshot cycle is invalid")
    stable_ids = []
    for state in snapshot.gaussians:
        _validate_trainable(state.trainable)
        _validate_source(
            CandidateSource(
                source_id=state.metadata.anchor.source_id,
                position=state.metadata.anchor.position,
                normal=state.metadata.anchor.normal,
                tangent=None,
                base_color=(0.5, 0.5, 0.5),
                material_index=state.metadata.anchor.material_index,
                priority=state.metadata.priority,
                valid=state.source_valid,
                local_spacing_meters=max(state.trainable.scale[0] * 2.0, 1.0e-6),
            )
        )
        stable_ids.append(state.metadata.stable_id)
        if not state.metadata.stable_id or not math.isfinite(state.metadata.priority):
            raise DensityContractError(
                "invalid_snapshot", "Gaussian metadata is invalid"
            )
    if len(stable_ids) != len(set(stable_ids)):
        raise DensityContractError(
            "invalid_snapshot", "Stable Gaussian IDs are not unique"
        )


def _validate_observation(observation: GaussianObservation) -> None:
    if (
        not observation.view_id
        or not observation.stratum
        or not math.isfinite(observation.contribution)
        or observation.contribution < 0.0
        or not math.isfinite(observation.projected_footprint)
        or observation.projected_footprint < 0.0
    ):
        raise DensityContractError(
            "evidence_invalid", "Gaussian observation is invalid"
        )
    channel_names = [name for name, _ in observation.channels]
    if len(channel_names) != len(set(channel_names)) or set(channel_names) - set(
        CHANNELS
    ):
        raise DensityContractError("evidence_invalid", "Evidence channels are invalid")
    for _, sample in observation.channels:
        if (
            not math.isfinite(sample.value)
            or sample.value < 0.0
            or isinstance(sample.support_count, bool)
            or not isinstance(sample.support_count, int)
            or sample.support_count < 0
        ):
            raise DensityContractError("evidence_invalid", "Evidence sample is invalid")


def _validate_prepared_evidence(
    snapshot: GaussianSnapshot,
    aggregated: tuple[AggregatedGaussianEvidence, ...],
) -> None:
    expected = set(snapshot.by_id())
    stable_ids = [item.stable_id for item in aggregated]
    if len(stable_ids) != len(set(stable_ids)) or set(stable_ids) != expected:
        raise DensityContractError(
            "evidence_invalid",
            "Prepared evidence must contain every Gaussian exactly once",
        )
    for item in aggregated:
        if (
            isinstance(item.view_count, bool)
            or not isinstance(item.view_count, int)
            or item.view_count < 0
            or len(item.strata) != len(set(item.strata))
            or any(not value for value in item.strata)
            or not math.isfinite(item.contribution)
            or item.contribution < 0.0
            or not math.isfinite(item.projected_footprint)
            or item.projected_footprint < 0.0
            or not all(
                isinstance(value, bool)
                for value in (
                    item.hard_shell_eligible,
                    item.invalid,
                    item.redundant,
                )
            )
        ):
            raise DensityContractError(
                "evidence_invalid", "Prepared Gaussian evidence is invalid"
            )
        for value in (
            item.free_space_cycles,
            item.hard_shell_cycles,
            item.low_utility_cycles,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DensityContractError(
                    "evidence_invalid", "Prepared evidence cycles are invalid"
                )
        channel_names = [name for name, _ in item.channels]
        if len(channel_names) != len(set(channel_names)) or set(
            channel_names
        ) != set(CHANNELS):
            raise DensityContractError(
                "evidence_invalid", "Prepared evidence channels are invalid"
            )
        for _, sample in item.channels:
            if (
                not math.isfinite(sample.value)
                or sample.value < 0.0
                or isinstance(sample.support_count, bool)
                or not isinstance(sample.support_count, int)
                or sample.support_count < 0
            ):
                raise DensityContractError(
                    "evidence_invalid", "Prepared evidence sample is invalid"
                )


def _validate_demand(demand: SurfaceDemand) -> None:
    _validate_source(demand.source)
    if (
        isinstance(demand.persistence_cycles, bool)
        or not isinstance(demand.persistence_cycles, int)
        or demand.persistence_cycles < 0
    ):
        raise DensityContractError("evidence_invalid", "Demand persistence is invalid")
    channel_names = [name for name, _ in demand.channels]
    if len(channel_names) != len(set(channel_names)) or set(channel_names) - set(
        CHANNELS
    ):
        raise DensityContractError("evidence_invalid", "Demand channels are invalid")
    for _, sample in demand.channels:
        if (
            not math.isfinite(sample.value)
            or sample.value < 0.0
            or isinstance(sample.support_count, bool)
            or not isinstance(sample.support_count, int)
            or sample.support_count < 0
        ):
            raise DensityContractError("evidence_invalid", "Demand sample is invalid")


def _aggregate_signal(samples: list[SignalSample]) -> SignalSample:
    support = sum(sample.support_count for sample in samples)
    if support == 0:
        return SignalSample(0.0, 0)
    value = (
        math.fsum(sample.value * sample.support_count for sample in samples) / support
    )
    return SignalSample(value, support)


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def _donor_reason(
    state: GaussianState,
    evidence: AggregatedGaussianEvidence,
    cycle: int,
    definition: DensityPolicyDefinition,
) -> tuple[str, int, bool] | None:
    if evidence.invalid or not state.source_valid:
        return "invalid_source", 0, True
    in_grace = cycle < state.metadata.grace_until_cycle
    in_cooldown = cycle < state.metadata.cooldown_until_cycle
    if (
        not in_grace
        and not evidence.hard_shell_eligible
        and evidence.hard_shell_cycles >= definition.hard_shell_persistence_cycles
    ):
        return "persistent_hard_shell", 1, True
    if in_grace or in_cooldown:
        return None
    free_sample = evidence.channel(CHANNEL_FREE_SPACE)
    if (
        free_sample.support_count > 0
        and free_sample.value > 0.0
        and evidence.free_space_cycles >= definition.free_space_persistence_cycles
    ):
        return "persistent_free_space", 2, False
    if (
        evidence.redundant
        and evidence.low_utility_cycles >= definition.low_utility_persistence_cycles
    ):
        return "redundant_low_utility", 4, False
    return None


def _nearest_parent(
    source: CandidateSource, gaussians: Mapping[str, GaussianState]
) -> GaussianState | None:
    if not gaussians:
        return None
    return min(
        gaussians.values(),
        key=lambda state: (
            _distance(state.metadata.anchor.position, source.position),
            state.metadata.stable_id,
        ),
    )


def _distance(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    return float(np.linalg.norm(np.asarray(first) - np.asarray(second)))


def _infer_sh_degree(rest: tuple[float, ...]) -> int:
    coefficients = len(rest) // 3 + 1
    degree = round(math.sqrt(coefficients) - 1)
    if 3 * ((degree + 1) ** 2 - 1) != len(rest):
        raise DensityContractError(
            "invalid_snapshot", "SH coefficient count is invalid"
        )
    return degree


def atomic_state_from_snapshot(snapshot: GaussianSnapshot) -> AtomicTrainingState:
    _validate_snapshot(snapshot)
    ordered = tuple(
        sorted(snapshot.gaussians, key=lambda item: item.metadata.stable_id)
    )
    parameters = _parameter_rows(ordered)
    optimizer = {
        name: OptimizerMoments(np.zeros_like(value), np.zeros_like(value))
        for name, value in parameters.items()
    }
    return AtomicTrainingState(
        parameters=parameters,
        optimizer=optimizer,
        metadata=tuple(item.metadata for item in ordered),
    )


def apply_mutation_plan(
    state: AtomicTrainingState,
    plan: MutationPlan,
    *,
    before_commit: Callable[[AtomicTrainingState], None] | None = None,
) -> AtomicTrainingState:
    _validate_atomic_state(state)
    final = validate_mutation_plan(
        plan, tuple(metadata.stable_id for metadata in state.metadata)
    )
    old_index = {
        metadata.stable_id: index for index, metadata in enumerate(state.metadata)
    }
    new_parameters = _parameter_rows(final)
    new_optimizer = {}
    for name, values in new_parameters.items():
        exp_avg = np.zeros_like(values)
        exp_avg_sq = np.zeros_like(values)
        previous = state.optimizer[name]
        for new_index, gaussian in enumerate(final):
            old = old_index.get(gaussian.metadata.stable_id)
            if old is not None:
                exp_avg[new_index] = previous.exp_avg[old]
                exp_avg_sq[new_index] = previous.exp_avg_sq[old]
        new_optimizer[name] = OptimizerMoments(exp_avg, exp_avg_sq)
    candidate = AtomicTrainingState(
        parameters=new_parameters,
        optimizer=new_optimizer,
        metadata=tuple(item.metadata for item in final),
    )
    _validate_atomic_state(candidate)
    if before_commit is not None:
        before_commit(candidate)
    return candidate


def validate_mutation_plan(
    plan: MutationPlan, current_ids: tuple[str, ...]
) -> tuple[GaussianState, ...]:
    if plan.schema != MUTATION_PLAN_SCHEMA:
        raise DensityContractError("plan_invalid", "Mutation Plan schema is invalid")
    _validate_fingerprint(plan.policy_fingerprint, "policy_fingerprint")
    _validate_fingerprint(plan.environment_fingerprint, "environment_fingerprint")
    document = plan.to_document()
    provided_hash = document.pop("plan_sha256")
    final_gaussians = document.pop("final_gaussians")
    document["final_gaussians_sha256"] = _sha256(final_gaussians)
    if provided_hash != _sha256(document):
        raise DensityContractError("plan_tampered", "Mutation Plan hash mismatch")
    old_ids = set(current_ids)
    if len(old_ids) != len(current_ids):
        raise DensityContractError(
            "atomic_state_invalid", "Current Gaussian IDs are not unique"
        )
    if (
        plan.active_before != len(old_ids)
        or plan.peak_during_apply > plan.budget.peak
    ):
        raise DensityContractError(
            "plan_invalid", "Mutation Plan does not match the current state"
        )
    final = tuple(
        sorted(plan.final_gaussians, key=lambda item: item.metadata.stable_id)
    )
    if len(final) != plan.active_after or len(final) > plan.budget.target:
        raise DensityContractError(
            "plan_invalid", "Mutation Plan final count is invalid"
        )
    final_ids = {item.metadata.stable_id for item in final}
    output_ids = []
    for operation in plan.operations:
        if operation.kind not in MUTATION_KINDS or not set(
            operation.source_ids
        ) <= old_ids:
            raise DensityContractError(
                "plan_invalid", "Mutation operation references invalid source state"
            )
        if not set(operation.output_ids) <= final_ids:
            raise DensityContractError(
                "plan_invalid", "Mutation operation references invalid output state"
            )
        output_ids.extend(operation.output_ids)
    if len(output_ids) != len(set(output_ids)):
        raise DensityContractError(
            "plan_invalid", "Mutation operation outputs are not unique"
        )
    return final


def _parameter_rows(gaussians: tuple[GaussianState, ...]) -> dict[str, np.ndarray]:
    rest_count = len(gaussians[0].trainable.sh_rest) if gaussians else 0
    if any(len(item.trainable.sh_rest) != rest_count for item in gaussians):
        raise DensityContractError("invalid_snapshot", "SH shapes do not match")
    return {
        "xyz": np.asarray(
            [item.trainable.position for item in gaussians], dtype=np.float64
        ).reshape(-1, 3),
        "f_dc": np.asarray(
            [item.trainable.sh_dc for item in gaussians], dtype=np.float64
        ).reshape(-1, 3),
        "f_rest": np.asarray(
            [item.trainable.sh_rest for item in gaussians], dtype=np.float64
        ).reshape(-1, rest_count),
        "opacity": np.asarray(
            [[item.trainable.opacity_logit] for item in gaussians], dtype=np.float64
        ).reshape(-1, 1),
        "scaling": np.log(
            np.asarray(
                [item.trainable.scale for item in gaussians], dtype=np.float64
            ).reshape(-1, 3)
        ),
        "rotation": np.asarray(
            [item.trainable.rotation_wxyz for item in gaussians], dtype=np.float64
        ).reshape(-1, 4),
    }


def _validate_atomic_state(state: AtomicTrainingState) -> None:
    expected = {"xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"}
    if set(state.parameters) != expected or set(state.optimizer) != expected:
        raise DensityContractError(
            "atomic_state_invalid", "Training tensor groups are invalid"
        )
    count = len(state.metadata)
    for name, value in state.parameters.items():
        if value.ndim != 2 or value.shape[0] != count or not np.isfinite(value).all():
            raise DensityContractError(
                "atomic_state_invalid", f"Parameter group {name} is invalid"
            )
        moments = state.optimizer[name]
        if (
            moments.exp_avg.shape != value.shape
            or moments.exp_avg_sq.shape != value.shape
            or not np.isfinite(moments.exp_avg).all()
            or not np.isfinite(moments.exp_avg_sq).all()
        ):
            raise DensityContractError(
                "atomic_state_invalid", f"Optimizer group {name} is invalid"
            )


def checkpoint_document(
    snapshot: GaussianSnapshot,
    window: DensityEvidenceWindow,
    budget: BudgetEnvelope,
    policy: SourceAwareDensityPolicy,
    rng_state: str,
    environment_fingerprint: str = "0" * 64,
) -> dict[str, Any]:
    _validate_snapshot(snapshot)
    _validate_budget(budget)
    if not rng_state:
        raise DensityContractError("checkpoint_invalid", "RNG state is required")
    _validate_fingerprint(environment_fingerprint, "environment_fingerprint")
    surface = {
        "schema": DENSITY_CHECKPOINT_SCHEMA,
        "policy_id": policy.policy_id,
        "policy_fingerprint": policy.fingerprint,
        "environment_fingerprint": environment_fingerprint,
        "cycle": snapshot.cycle,
        "snapshot": [asdict(item) for item in snapshot.gaussians],
        "evidence": {
            "fingerprint": window.fingerprint,
            "observations": [asdict(item) for item in window.observations],
            "surface_demands": [asdict(item) for item in window.surface_demands],
        },
        "budget": asdict(budget),
        "rng_state": rng_state,
    }
    return {**surface, "checkpoint_sha256": _sha256(surface)}


def checkpoint_bytes(
    snapshot: GaussianSnapshot,
    window: DensityEvidenceWindow,
    budget: BudgetEnvelope,
    policy: SourceAwareDensityPolicy,
    rng_state: str,
    environment_fingerprint: str = "0" * 64,
) -> bytes:
    return (
        _canonical_json(
            checkpoint_document(
                snapshot,
                window,
                budget,
                policy,
                rng_state,
                environment_fingerprint,
            )
        )
        + "\n"
    ).encode()


def verify_checkpoint(
    content: bytes, policy: SourceAwareDensityPolicy
) -> Mapping[str, Any]:
    try:
        document = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DensityContractError(
            "checkpoint_invalid", "Checkpoint is not JSON"
        ) from error
    if not isinstance(document, Mapping):
        raise DensityContractError("checkpoint_invalid", "Checkpoint must be an object")
    provided = document.get("checkpoint_sha256")
    surface = dict(document)
    surface.pop("checkpoint_sha256", None)
    if (
        document.get("schema") != DENSITY_CHECKPOINT_SCHEMA
        or document.get("policy_id") != policy.policy_id
        or document.get("policy_fingerprint") != policy.fingerprint
        or provided != _sha256(surface)
    ):
        raise DensityContractError(
            "checkpoint_invalid", "Checkpoint fingerprint mismatch"
        )
    return document


def restore_checkpoint(
    content: bytes, policy: SourceAwareDensityPolicy
) -> RestoredDensityCheckpoint:
    document = verify_checkpoint(content, policy)
    try:
        gaussians = tuple(_state_from_document(item) for item in document["snapshot"])
        snapshot = GaussianSnapshot(cycle=document["cycle"], gaussians=gaussians)
        observations = tuple(
            _observation_from_document(item)
            for item in document["evidence"]["observations"]
        )
        demands = tuple(
            _demand_from_document(item)
            for item in document["evidence"]["surface_demands"]
        )
        evidence = DensityEvidenceWindow(
            fingerprint=document["evidence"]["fingerprint"],
            observations=observations,
            surface_demands=demands,
        )
        budget = BudgetEnvelope(**document["budget"])
        rng_state = document["rng_state"]
        environment_fingerprint = document["environment_fingerprint"]
    except (KeyError, TypeError, ValueError) as error:
        raise DensityContractError(
            "checkpoint_invalid", "Checkpoint state is malformed"
        ) from error
    _validate_snapshot(snapshot)
    _validate_budget(budget)
    if not isinstance(rng_state, str) or not rng_state:
        raise DensityContractError(
            "checkpoint_invalid", "Checkpoint RNG state is invalid"
        )
    _validate_fingerprint(environment_fingerprint, "environment_fingerprint")
    if evidence.fingerprint != policy._evidence_fingerprint(snapshot, evidence):
        raise DensityContractError(
            "checkpoint_invalid", "Checkpoint evidence fingerprint mismatch"
        )
    return RestoredDensityCheckpoint(
        snapshot,
        evidence,
        budget,
        rng_state,
        environment_fingerprint,
    )


def _state_from_document(value: Mapping[str, Any]) -> GaussianState:
    trainable_value = value["trainable"]
    metadata_value = value["metadata"]
    anchor_value = metadata_value["anchor"]
    return GaussianState(
        trainable=GaussianTrainable(
            position=tuple(trainable_value["position"]),
            sh_dc=tuple(trainable_value["sh_dc"]),
            sh_rest=tuple(trainable_value["sh_rest"]),
            opacity_logit=trainable_value["opacity_logit"],
            scale=tuple(trainable_value["scale"]),
            rotation_wxyz=tuple(trainable_value["rotation_wxyz"]),
        ),
        metadata=GaussianMetadata(
            stable_id=metadata_value["stable_id"],
            lineage=tuple(metadata_value["lineage"]),
            anchor=SurfaceAnchor(
                source_id=anchor_value["source_id"],
                position=tuple(anchor_value["position"]),
                normal=tuple(anchor_value["normal"]),
                material_index=anchor_value["material_index"],
            ),
            priority=metadata_value["priority"],
            born_cycle=metadata_value["born_cycle"],
            cooldown_until_cycle=metadata_value["cooldown_until_cycle"],
            grace_until_cycle=metadata_value["grace_until_cycle"],
        ),
        source_valid=value["source_valid"],
    )


def _channels_from_document(value: list[Any]) -> tuple[tuple[str, SignalSample], ...]:
    return tuple(
        (name, SignalSample(sample["value"], sample["support_count"]))
        for name, sample in value
    )


def _observation_from_document(value: Mapping[str, Any]) -> GaussianObservation:
    return GaussianObservation(
        view_id=value["view_id"],
        stratum=value["stratum"],
        stable_id=value["stable_id"],
        visible=value["visible"],
        contribution=value["contribution"],
        projected_footprint=value["projected_footprint"],
        hard_shell_eligible=value["hard_shell_eligible"],
        invalid=value["invalid"],
        redundant=value["redundant"],
        free_space_cycles=value["free_space_cycles"],
        hard_shell_cycles=value["hard_shell_cycles"],
        low_utility_cycles=value["low_utility_cycles"],
        channels=_channels_from_document(value["channels"]),
    )


def _demand_from_document(value: Mapping[str, Any]) -> SurfaceDemand:
    source = value["source"]
    return SurfaceDemand(
        source=CandidateSource(
            source_id=source["source_id"],
            position=tuple(source["position"]),
            normal=tuple(source["normal"]),
            tangent=tuple(source["tangent"]) if source["tangent"] is not None else None,
            base_color=tuple(source["base_color"]),
            material_index=source["material_index"],
            priority=source["priority"],
            valid=source["valid"],
            local_spacing_meters=source["local_spacing_meters"],
        ),
        persistence_cycles=value["persistence_cycles"],
        channels=_channels_from_document(value["channels"]),
    )
