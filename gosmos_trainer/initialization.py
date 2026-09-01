from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from .contract import (
    INITIALIZATION_STRATEGIES,
    OUTPUT_PROFILE,
    SEED_SET_REFERENCE_SCHEMA,
    SEED_SET_SCHEMA,
    sha256_json,
)
from .dataset import CANDIDATE_SCHEMA, CandidatePool, GosmosDataset, load_candidate_pool
from .density import (
    GaussianMetadata,
    GaussianSnapshot,
    GaussianState,
    GaussianTrainable,
    SurfaceAnchor,
)

_MANIFEST_FIELDS = {
    "schema",
    "seed_set_sha256",
    "dataset_sha256",
    "strategy",
    "target_count",
    "payload",
    "provenance",
}
_PAYLOAD_FIELDS = {"profile", "path", "sha256"}
_PROVENANCE_FIELDS = {"builder", "source_sha256", "parameters"}
_STRATEGY_PAYLOADS = {
    "QEMMeshSeed": CANDIDATE_SCHEMA,
    "RandomSurface": CANDIDATE_SCHEMA,
    "ExactNanoGS": OUTPUT_PROFILE,
    "ScaleTopK": OUTPUT_PROFILE,
    "ProgressiveScaleTopKLOD": OUTPUT_PROFILE,
}


class SeedSetError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LoadedSeedSet:
    path: Path
    fingerprint: str
    strategy: str
    target_count: int
    payload_profile: str
    payload_path: Path
    provenance: Mapping[str, Any]
    candidates: CandidatePool | None = None
    snapshot: GaussianSnapshot | None = None

    def compatibility(self) -> dict[str, Any]:
        return {
            "schema": SEED_SET_SCHEMA,
            "seed_set_sha256": self.fingerprint,
            "strategy": self.strategy,
            "target_count": self.target_count,
            "payload_profile": self.payload_profile,
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise SeedSetError("seed_set_missing", f"Unable to read {path}: {error}") from error
    return digest.hexdigest().upper()


def _load_json(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, value in pairs:
            if name in result:
                raise SeedSetError(
                    "seed_set_invalid", f"SeedSet manifest repeats field {name}"
                )
            result[name] = value
        return result

    try:
        document = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=reject_duplicates,
        )
    except SeedSetError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SeedSetError(
            "seed_set_invalid", f"Unable to load SeedSet manifest: {error}"
        ) from error
    if not isinstance(document, dict):
        raise SeedSetError("seed_set_invalid", "SeedSet manifest must be an object")
    return document


def _exact_fields(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unknown:
            details.append(f"unknown {', '.join(unknown)}")
        raise SeedSetError(
            "seed_set_invalid", f"{context} fields are invalid: {'; '.join(details)}"
        )


def _string(value: Mapping[str, Any], name: str, context: str) -> str:
    result = value.get(name)
    if not isinstance(result, str) or not result:
        raise SeedSetError(
            "seed_set_invalid", f"{context}.{name} must be a non-empty string"
        )
    return result


def _sha256(value: Any, context: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise SeedSetError("seed_set_invalid", f"{context} must be SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise SeedSetError("seed_set_invalid", f"{context} must be SHA-256") from error
    return value.upper()


def _positive_integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SeedSetError(
            "seed_set_invalid", f"{context} must be a positive integer"
        )
    return value


def _payload_path(manifest_path: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise SeedSetError(
            "seed_set_invalid", "SeedSet payload path must be a safe relative path"
        )
    root = manifest_path.parent.resolve()
    result = root.joinpath(*relative.parts).resolve()
    try:
        result.relative_to(root)
    except ValueError as error:
        raise SeedSetError(
            "seed_set_invalid", "SeedSet payload escapes its artifact directory"
        ) from error
    return result


def _source_id(dataset: GosmosDataset, query: Any) -> str:
    return sha256_json(
        {
            "schema": "gosmos-surface-anchor-id/v1",
            "dataset_sha256": dataset.dataset_sha256,
            "triangle_index": int(query.triangle_index),
            "barycentric": [format(float(value), ".17g") for value in query.barycentric],
        }
    )


def _standard_snapshot(
    path: Path,
    dataset: GosmosDataset,
    seed_set_sha256: str,
    expected_count: int,
) -> GaussianSnapshot:
    try:
        from plyfile import PlyData

        ply = PlyData.read(path)
    except Exception as error:
        raise SeedSetError(
            "seed_set_payload_invalid", f"Unable to read Gaussian SeedSet PLY: {error}"
        ) from error
    if not ply.elements or ply.elements[0].name != "vertex":
        raise SeedSetError(
            "seed_set_payload_invalid", "Gaussian SeedSet PLY has no vertex element"
        )
    vertex = ply.elements[0]
    if int(vertex.count) != expected_count:
        raise SeedSetError(
            "seed_set_count_mismatch",
            f"SeedSet expected {expected_count} Gaussians but PLY has {vertex.count}",
        )
    names = tuple(item.name for item in vertex.properties)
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
    missing = sorted(required - set(names))
    try:
        rest_names = sorted(
            (name for name in names if name.startswith("f_rest_")),
            key=lambda name: int(name.rsplit("_", 1)[1]),
        )
    except ValueError as error:
        raise SeedSetError(
            "seed_set_payload_invalid", "Gaussian SeedSet SH fields are invalid"
        ) from error
    if missing or rest_names != [f"f_rest_{index}" for index in range(45)]:
        raise SeedSetError(
            "seed_set_payload_invalid",
            "Gaussian SeedSet PLY must contain the standard degree-3 Graphdeco attributes",
        )

    def column(name: str) -> np.ndarray:
        result = np.asarray(vertex.data[name], dtype=np.float64)
        if result.shape != (expected_count,) or not np.isfinite(result).all():
            raise SeedSetError(
                "seed_set_payload_invalid", f"Gaussian SeedSet attribute {name} is invalid"
            )
        return result

    positions = np.stack([column("x"), column("y"), column("z")], axis=1)
    sh_dc = np.stack(
        [column("f_dc_0"), column("f_dc_1"), column("f_dc_2")], axis=1
    )
    sh_rest = np.stack([column(name) for name in rest_names], axis=1)
    opacity = column("opacity")
    raw_scale = np.stack(
        [column("scale_0"), column("scale_1"), column("scale_2")], axis=1
    )
    scales = np.exp(raw_scale)
    rotations = np.stack(
        [column("rot_0"), column("rot_1"), column("rot_2"), column("rot_3")],
        axis=1,
    )
    if (
        not np.isfinite(scales).all()
        or (scales <= 0.0).any()
        or (np.linalg.norm(rotations, axis=1) <= 1.0e-12).any()
    ):
        raise SeedSetError(
            "seed_set_payload_invalid", "Gaussian SeedSet scale or rotation is invalid"
        )

    gaussians = []
    for index in range(expected_count):
        query = dataset.surface_query.nearest(positions[index])
        source_id = _source_id(dataset, query)
        gaussians.append(
            GaussianState(
                trainable=GaussianTrainable(
                    position=tuple(float(value) for value in positions[index]),
                    sh_dc=tuple(float(value) for value in sh_dc[index]),
                    sh_rest=tuple(float(value) for value in sh_rest[index]),
                    opacity_logit=float(opacity[index]),
                    scale=tuple(float(value) for value in scales[index]),
                    rotation_wxyz=tuple(float(value) for value in rotations[index]),
                ),
                metadata=GaussianMetadata(
                    stable_id=sha256_json(
                        {
                            "schema": "gosmos-seed-gaussian-id/v1",
                            "seed_set_sha256": seed_set_sha256,
                            "index": index,
                        }
                    ),
                    lineage=(),
                    anchor=SurfaceAnchor(
                        source_id=source_id,
                        position=tuple(float(value) for value in query.closest_point),
                        normal=tuple(float(value) for value in query.reference_normal),
                        material_index=int(query.material_index),
                    ),
                    priority=1.0,
                    born_cycle=0,
                    cooldown_until_cycle=0,
                    grace_until_cycle=0,
                ),
            )
        )
    return GaussianSnapshot(cycle=0, gaussians=tuple(gaussians))


def attach_candidates_to_surface(
    pool: CandidatePool, dataset: GosmosDataset
) -> CandidatePool:
    normals = np.empty_like(pool.normals)
    material_indices = np.empty_like(pool.material_indices)
    for index, position in enumerate(pool.positions):
        query = dataset.surface_query.nearest(position)
        normals[index] = query.reference_normal
        material_indices[index] = query.material_index
    normals.setflags(write=False)
    material_indices.setflags(write=False)
    return CandidatePool(
        positions=pool.positions,
        normals=normals,
        colors=pool.colors,
        material_indices=material_indices,
        priorities=pool.priorities,
    )


def attach_snapshot_to_surface(
    snapshot: GaussianSnapshot, dataset: GosmosDataset
) -> GaussianSnapshot:
    gaussians = []
    for state in snapshot.gaussians:
        query = dataset.surface_query.nearest(np.asarray(state.trainable.position))
        anchor = SurfaceAnchor(
            source_id=_source_id(dataset, query),
            position=tuple(float(value) for value in query.closest_point),
            normal=tuple(float(value) for value in query.reference_normal),
            material_index=int(query.material_index),
        )
        gaussians.append(
            replace(state, metadata=replace(state.metadata, anchor=anchor))
        )
    return GaussianSnapshot(cycle=snapshot.cycle, gaussians=tuple(gaussians))


def load_seed_set(
    extensions: Mapping[str, Any],
    dataset: GosmosDataset,
    target_count: int,
) -> LoadedSeedSet | None:
    reference = extensions.get("initialization")
    if reference is None:
        return None
    if (
        not isinstance(reference, Mapping)
        or reference.get("schema") != SEED_SET_REFERENCE_SCHEMA
    ):
        raise SeedSetError(
            "seed_set_reference_invalid", "Trainer initialization reference is invalid"
        )
    manifest_path = Path(str(reference.get("path", ""))).resolve()
    expected_manifest_sha256 = _sha256(
        reference.get("sha256"), "extensions.initialization.sha256"
    )
    actual_manifest_sha256 = _sha256_file(manifest_path)
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise SeedSetError(
            "seed_set_hash_mismatch",
            f"SeedSet manifest SHA-256 expected {expected_manifest_sha256}",
        )
    document = _load_json(manifest_path)
    _exact_fields(document, _MANIFEST_FIELDS, "SeedSet manifest")
    if document.get("schema") != SEED_SET_SCHEMA:
        raise SeedSetError("seed_set_unsupported_version", "Unsupported SeedSet schema")
    expected_seed_hash = _sha256(document.get("seed_set_sha256"), "seed_set_sha256")
    hash_surface = dict(document)
    hash_surface.pop("seed_set_sha256")
    actual_seed_hash = sha256_json(hash_surface)
    if actual_seed_hash != expected_seed_hash:
        raise SeedSetError(
            "seed_set_hash_mismatch", f"seed_set_sha256 expected {actual_seed_hash}"
        )
    if (
        _sha256(document.get("dataset_sha256"), "dataset_sha256")
        != dataset.dataset_sha256
    ):
        raise SeedSetError(
            "seed_set_dataset_mismatch", "SeedSet was not built for this Dataset"
        )
    strategy = _string(document, "strategy", "SeedSet manifest")
    if strategy not in INITIALIZATION_STRATEGIES:
        raise SeedSetError(
            "seed_set_invalid", f"Unknown initialization strategy {strategy}"
        )
    count = _positive_integer(document.get("target_count"), "target_count")
    if count != target_count:
        raise SeedSetError(
            "seed_set_count_mismatch",
            f"SeedSet target {count} does not match Trainer budget {target_count}",
        )
    payload = document.get("payload")
    provenance = document.get("provenance")
    if not isinstance(payload, Mapping) or not isinstance(provenance, Mapping):
        raise SeedSetError(
            "seed_set_invalid", "SeedSet payload and provenance must be objects"
        )
    _exact_fields(payload, _PAYLOAD_FIELDS, "SeedSet payload")
    _exact_fields(provenance, _PROVENANCE_FIELDS, "SeedSet provenance")
    _string(provenance, "builder", "SeedSet provenance")
    _sha256(provenance.get("source_sha256"), "provenance.source_sha256")
    if not isinstance(provenance.get("parameters"), Mapping):
        raise SeedSetError(
            "seed_set_invalid", "SeedSet provenance.parameters must be an object"
        )
    payload_profile = _string(payload, "profile", "SeedSet payload")
    if payload_profile != _STRATEGY_PAYLOADS[strategy]:
        raise SeedSetError(
            "seed_set_invalid", "SeedSet strategy and payload profile do not match"
        )
    payload_path = _payload_path(
        manifest_path, _string(payload, "path", "SeedSet payload")
    )
    expected_payload_sha256 = _sha256(payload.get("sha256"), "payload.sha256")
    if _sha256_file(payload_path) != expected_payload_sha256:
        raise SeedSetError(
            "seed_set_hash_mismatch", "SeedSet payload SHA-256 does not match manifest"
        )

    if payload_profile == CANDIDATE_SCHEMA:
        candidates = load_candidate_pool(payload_path, len(dataset.materials))
        if len(candidates.positions) != count:
            raise SeedSetError(
                "seed_set_count_mismatch",
                f"SeedSet expected {count} candidates but PLY has {len(candidates.positions)}",
            )
        snapshot = None
    else:
        candidates = None
        snapshot = _standard_snapshot(payload_path, dataset, expected_seed_hash, count)
    return LoadedSeedSet(
        path=manifest_path,
        fingerprint=expected_seed_hash,
        strategy=strategy,
        target_count=count,
        payload_profile=payload_profile,
        payload_path=payload_path,
        provenance=provenance,
        candidates=candidates,
        snapshot=snapshot,
    )
