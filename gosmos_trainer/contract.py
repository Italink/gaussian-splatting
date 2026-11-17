import hashlib
import json
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import PurePath
from typing import Any

REQUEST_SCHEMA = "gosmos-trainer-request/v2"
CAPABILITIES_SCHEMA = "gosmos-trainer-capabilities/v2"
EVENT_SCHEMA = "gosmos-trainer-event/v1"
FINGERPRINT_SCHEMA = "gosmos-trainer-fingerprint/v1"
CHECKPOINT_SCHEMA = "gosmos-trainer-checkpoint/v2"
OUTPUT_PROFILE = "gosmos-standard-3dgs-ply/v1"
BASECOLOR_SH_DEGREE = 0
DATASET_SCHEMA = "gosmos-model-to-gs/v2"
SCENE_DATASET_SCHEMA = "gosmos-scene-capture/v2"
SCENE_SUPERVISION_PROFILE = "gosmos-capture-supervision/v2"
SCENE_DENSITY_POLICY = "gosmos-capture-density/v2"
CAPTURE_DISPLAY_ADAPTER = "gosmos-offline-viewer-adapter/v1"
ALL_TRAIN_VIEW_SPLIT_POLICY = "all_train"
BENCHMARK_HOLDOUT_VIEW_SPLIT_POLICY = "benchmark_holdout"
VIEW_SPLIT_POLICIES = frozenset(
    {ALL_TRAIN_VIEW_SPLIT_POLICY, BENCHMARK_HOLDOUT_VIEW_SPLIT_POLICY}
)
SEED_SET_REFERENCE_SCHEMA = "gosmos-seed-set-reference/v1"
SEED_SET_SCHEMA = "gosmos-seed-set/v1"
INITIALIZATION_STRATEGIES = (
    "QEMMeshSeed",
    "ExactNanoGS",
    "ScaleTopK",
    "ProgressiveScaleTopKLOD",
    "RandomSurface",
)
RASTERIZER_CONTRACT = "gosmos-raster-moments/v1"
SUPERVISION_PROFILE = "gosmos-exact-geometry/draft-1"
RGB_ONLY_SUPERVISION_PROFILE = "gosmos-rgb-only-controlled/draft-1"
SUPERVISION_PROFILES = (SUPERVISION_PROFILE, RGB_ONLY_SUPERVISION_PROFILE, SCENE_SUPERVISION_PROFILE)
DENSITY_POLICY = "gosmos-source-aware-density/draft-1"
DENSITY_POLICIES = (DENSITY_POLICY, SCENE_DENSITY_POLICY)
SUPPORTED_TRAINING_VARIANTS = (
    (SUPERVISION_PROFILE, DENSITY_POLICY),
    (RGB_ONLY_SUPERVISION_PROFILE, DENSITY_POLICY),
    (SCENE_SUPERVISION_PROFILE, SCENE_DENSITY_POLICY),
)

_TOP_LEVEL_FIELDS = {
    "schema",
    "request_sha256",
    "job_id",
    "trainer_fingerprint",
    "dataset",
    "output",
    "training",
    "resume",
    "extensions",
}


class ContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest().upper()


def request_sha256(document: Mapping[str, Any]) -> str:
    content = dict(document)
    content.pop("request_sha256", None)
    return sha256_json(content)


def _require_mapping(parent: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = parent.get(name)
    if not isinstance(value, Mapping):
        raise ContractError("missing_field", f"{name} must be an object")
    return value


def _require_string(parent: Mapping[str, Any], name: str) -> str:
    value = parent.get(name)
    if not isinstance(value, str) or not value:
        raise ContractError("missing_field", f"{name} must be a non-empty string")
    return value


def _require_integer(parent: Mapping[str, Any], name: str, minimum: int) -> int:
    value = parent.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError("invalid_field", f"{name} must be an integer >= {minimum}")
    return value


def _require_sha256(parent: Mapping[str, Any], name: str) -> str:
    value = _require_string(parent, name)
    if len(value) != 64:
        raise ContractError("invalid_field", f"{name} must be SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise ContractError("invalid_field", f"{name} must be SHA-256") from error
    return value


def _require_exact_fields(
    parent: Mapping[str, Any], expected: set[str], context: str
) -> None:
    missing = sorted(expected - set(parent))
    if missing:
        raise ContractError(
            "missing_field", f"{context} is missing fields: {', '.join(missing)}"
        )
    unknown = sorted(set(parent) - expected)
    if unknown:
        raise ContractError(
            "unknown_field", f"{context} contains unknown fields: {', '.join(unknown)}"
        )


def _validate_shell_multiplier(value: Any) -> None:
    if not isinstance(value, str):
        raise ContractError(
            "invalid_field",
            "surface_shell_tolerance_multiplier must be a decimal string",
        )
    try:
        multiplier = Decimal(value)
    except InvalidOperation as error:
        raise ContractError(
            "invalid_field", "surface_shell_tolerance_multiplier is not decimal"
        ) from error
    if multiplier < Decimal("0.5") or multiplier > Decimal("2.0"):
        raise ContractError(
            "invalid_field",
            "surface_shell_tolerance_multiplier must be between 0.5 and 2.0",
        )


def _is_nonempty_path(value: str) -> bool:
    path = PurePath(value)
    return bool(path.parts)


def _require_supported(
    capabilities: Mapping[str, Any], category: str, value: str
) -> None:
    contracts = _require_mapping(capabilities, "contracts")
    supported = contracts.get(category)
    if not isinstance(supported, list) or value not in supported:
        raise ContractError(
            "unsupported_capability", f"{category} does not support {value}"
        )


def _validate_initialization_extension(extensions: Mapping[str, Any]) -> str | None:
    initialization = extensions.get("initialization")
    if initialization is None:
        return None
    if not isinstance(initialization, Mapping):
        raise ContractError(
            "invalid_field", "extensions.initialization must be an object"
        )
    _require_exact_fields(
        initialization,
        {"schema", "path", "sha256"},
        "extensions.initialization",
    )
    schema = _require_string(initialization, "schema")
    if schema != SEED_SET_REFERENCE_SCHEMA:
        raise ContractError(
            "unsupported_version", "Unsupported initialization reference schema"
        )
    if not _is_nonempty_path(_require_string(initialization, "path")):
        raise ContractError(
            "invalid_field", "extensions.initialization.path must not be empty"
        )
    digest = _require_string(initialization, "sha256")
    if len(digest) != 64:
        raise ContractError(
            "invalid_field", "extensions.initialization.sha256 must be SHA-256"
        )
    try:
        bytes.fromhex(digest)
    except ValueError as error:
        raise ContractError(
            "invalid_field", "extensions.initialization.sha256 must be SHA-256"
        ) from error
    return schema


def _validate_view_split_policy_extension(extensions: Mapping[str, Any]) -> None:
    policy = extensions.get("view_split_policy", ALL_TRAIN_VIEW_SPLIT_POLICY)
    if not isinstance(policy, str) or policy not in VIEW_SPLIT_POLICIES:
        raise ContractError(
            "invalid_field",
            "extensions.view_split_policy must be all_train or benchmark_holdout",
        )


def validate_request(
    document: Mapping[str, Any],
    capabilities: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(document, Mapping):
        raise ContractError("invalid_document", "Trainer request must be an object")
    _require_exact_fields(document, _TOP_LEVEL_FIELDS, "request")
    if document.get("schema") != REQUEST_SCHEMA:
        raise ContractError(
            "unsupported_version",
            f"Unsupported request schema: {document.get('schema')}",
        )

    expected_hash = _require_string(document, "request_sha256")
    actual_hash = request_sha256(document)
    if expected_hash.upper() != actual_hash:
        raise ContractError("hash_mismatch", f"request_sha256 expected {actual_hash}")

    _require_string(document, "job_id")

    fingerprint = _require_mapping(document, "trainer_fingerprint")
    _require_exact_fields(
        fingerprint,
        {
            "schema",
            "source_id",
            "content_sha256",
            "capability_sha256",
            "license_sha256",
        },
        "trainer_fingerprint",
    )
    if fingerprint.get("schema") != FINGERPRINT_SCHEMA:
        raise ContractError(
            "unsupported_version", "Unsupported Trainer fingerprint schema"
        )
    _require_string(fingerprint, "source_id")
    _require_sha256(fingerprint, "content_sha256")
    _require_sha256(fingerprint, "capability_sha256")
    _require_sha256(fingerprint, "license_sha256")
    dataset = _require_mapping(document, "dataset")
    dataset_fields = {"schema", "path"}
    if dataset.get("schema") == SCENE_DATASET_SCHEMA:
        dataset_fields.add("capture_plan_identity")
        _require_string(dataset, "capture_plan_identity")
    _require_exact_fields(dataset, dataset_fields, "dataset")
    dataset_schema = _require_string(dataset, "schema")
    if not _is_nonempty_path(_require_string(dataset, "path")):
        raise ContractError("invalid_field", "dataset.path must not be empty")

    output = _require_mapping(document, "output")
    _require_exact_fields(output, {"path", "profile"}, "output")
    if not _is_nonempty_path(_require_string(output, "path")):
        raise ContractError("invalid_field", "output.path must not be empty")
    output_profile = _require_string(output, "profile")

    training = _require_mapping(document, "training")
    _require_exact_fields(
        training,
        {
            "supervision_profile",
            "density_policy",
            "seed",
            "fixed_updates",
            "surface_shell_tolerance_multiplier",
            "budget",
        },
        "training",
    )
    supervision_profile = _require_string(training, "supervision_profile")
    density_policy = _require_string(training, "density_policy")
    if (supervision_profile, density_policy) not in SUPPORTED_TRAINING_VARIANTS:
        raise ContractError(
            "unsupported_variant",
            "supervision_profile and density_policy do not form a supported variant",
        )
    expected_dataset = SCENE_DATASET_SCHEMA if supervision_profile == SCENE_SUPERVISION_PROFILE else DATASET_SCHEMA
    if dataset_schema != expected_dataset:
        raise ContractError("unsupported_variant", "Dataset schema and supervision profile do not match")
    _require_integer(training, "seed", 0)
    _require_integer(training, "fixed_updates", 1)
    _validate_shell_multiplier(training.get("surface_shell_tolerance_multiplier"))

    budget = _require_mapping(training, "budget")
    _require_exact_fields(budget, {"target", "peak"}, "training.budget")
    target = _require_integer(budget, "target", 1)
    peak = _require_integer(budget, "peak", target)
    if peak < target:
        raise ContractError("invalid_field", "training.budget.peak must be >= target")
    if dataset_schema == SCENE_DATASET_SCHEMA and peak > 5000000:
        raise ContractError('invalid_field', 'Capture Training has a hard transient Gaussian limit of 5,000,000')

    resume = _require_mapping(document, "resume")
    _require_exact_fields(resume, {"checkpoint", "compatibility"}, "resume")
    checkpoint = resume.get("checkpoint")
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint):
        raise ContractError(
            "invalid_field", "resume.checkpoint must be null or a non-empty path"
        )
    checkpoint_schema = _require_string(resume, "compatibility")

    extensions = document.get("extensions", {})
    if not isinstance(extensions, Mapping):
        raise ContractError("invalid_field", "extensions must be an object")
    unknown_extensions = sorted(
        set(extensions) - {"initialization", "view_split_policy", "capture_color_adapter"}
    )
    if unknown_extensions:
        raise ContractError(
            "unknown_field",
            f"extensions contains unknown fields: {', '.join(unknown_extensions)}",
        )
    initialization_schema = _validate_initialization_extension(extensions)
    _validate_view_split_policy_extension(extensions)
    color_adapter = extensions.get('capture_color_adapter')
    if 'capture_color_adapter' in extensions and (dataset_schema != SCENE_DATASET_SCHEMA
            or color_adapter != CAPTURE_DISPLAY_ADAPTER):
        raise ContractError('unsupported_variant', 'Capture color adapter must be the fixed scene-only display adapter')

    if capabilities is not None:
        if capabilities.get("schema") != CAPABILITIES_SCHEMA:
            raise ContractError(
                "unsupported_version", "Unsupported capabilities schema"
            )
        _require_supported(capabilities, "requests", REQUEST_SCHEMA)
        _require_supported(capabilities, "datasets", dataset_schema)
        _require_supported(capabilities, "supervision_profiles", supervision_profile)
        _require_supported(capabilities, "density_policies", density_policy)
        _require_supported(capabilities, "output_profiles", output_profile)
        _require_supported(capabilities, "checkpoints", checkpoint_schema)
        if color_adapter is not None and color_adapter not in capabilities.get('features', []):
            raise ContractError('unsupported_capability', 'Trainer does not support the requested Capture color adapter')
        if initialization_schema is not None:
            _require_supported(
                capabilities, "initializations", initialization_schema
            )
        source = _require_mapping(capabilities, "source")
        license_metadata = _require_mapping(capabilities, "license")
        if fingerprint["source_id"] != source.get("id"):
            raise ContractError(
                "fingerprint_mismatch", "Trainer source identity changed after preflight"
            )
        if fingerprint["content_sha256"] != source.get("content_sha256"):
            raise ContractError(
                "fingerprint_mismatch", "Trainer content changed after preflight"
            )
        if fingerprint["capability_sha256"] != capabilities.get("capability_sha256"):
            raise ContractError(
                "fingerprint_mismatch", "Trainer capabilities changed after preflight"
            )
        if fingerprint["license_sha256"] != license_metadata.get("sha256"):
            raise ContractError(
                "fingerprint_mismatch", "Trainer license changed after preflight"
            )
