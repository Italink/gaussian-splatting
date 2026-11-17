import json
import math
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from .contract import EVENT_SCHEMA


EVENT_TYPES = {
    "lifecycle",
    "progress",
    "metric",
    "density",
    "resource",
    "warning",
    "failure",
    "terminal",
}


class EventProtocolError(RuntimeError):
    pass


def _has_exact_fields(payload: dict[str, Any], fields: set[str]) -> bool:
    return set(payload) == fields


def _is_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_integer(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_number(value: Any, minimum: float = 0.0) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum
    )


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
    )


def _validate_lifecycle(payload: dict[str, Any]) -> bool:
    state = payload.get("state")
    if not _is_string(state):
        return False
    shapes = {
        "validating": {"state"},
        "dataset_validated": {
            "state",
            "dataset_sha256",
            "views",
            "training_views",
            "view_split_policy",
            "surface_triangles",
            "candidates",
        },
        "seed_set_validated": {
            "state",
            "strategy",
            "seed_set_sha256",
            "payload_profile",
            "gaussians",
        },
        "seed_set_loaded": {
            "state",
            "strategy",
            "seed_set_sha256",
            "payload_profile",
            "gaussians",
        },
        "targets_cached": {
            "state",
            "strategy",
            "decoded_bytes",
            "resident_bytes",
            "views",
        },
        "texture_detail_candidates_initialized": {
            "state",
            "strategy",
            "candidates",
            "sampled_train_views",
        },
        "appearance_initialized": {
            "state",
            "strategy",
            "observed_candidates",
            "fallback_candidates",
            "train_views",
        },
        "resumed": {"state", "completed"},
        "training": {
            "state",
            "completed",
            "total",
            "gaussians",
            "profile_fingerprint",
            "density_fingerprint",
        },
        "sh_degree_advanced": {"state", "completed", "active_sh_degree"},
        "artifacts_validated": {
            "state",
            "ply",
            "checkpoint",
            "result",
            "gaussians",
        },
    }
    fields = shapes.get(state)
    if fields is None or not _has_exact_fields(payload, fields):
        return False
    if state == "validating":
        return True
    if state == "dataset_validated":
        return (
            _is_sha256(payload["dataset_sha256"])
            and _is_integer(payload["views"], 1)
            and _is_integer(payload["training_views"], 1)
            and _is_string(payload["view_split_policy"])
            and _is_integer(payload["surface_triangles"], 0)
            and _is_integer(payload["candidates"], 1)
        )
    if state in {"seed_set_validated", "seed_set_loaded"}:
        return (
            _is_string(payload["strategy"])
            and _is_sha256(payload["seed_set_sha256"])
            and _is_string(payload["payload_profile"])
            and _is_integer(payload["gaussians"], 1)
        )
    if state == "targets_cached":
        return (
            _is_string(payload["strategy"])
            and _is_integer(payload["decoded_bytes"], 1)
            and _is_integer(payload["resident_bytes"], 1)
            and _is_integer(payload["views"], 1)
        )
    if state == "texture_detail_candidates_initialized":
        return (
            _is_string(payload["strategy"])
            and _is_integer(payload["candidates"])
            and _is_integer(payload["sampled_train_views"])
        )
    if state == "appearance_initialized":
        return (
            _is_string(payload["strategy"])
            and _is_integer(payload["observed_candidates"])
            and _is_integer(payload["fallback_candidates"])
            and _is_integer(payload["train_views"], 1)
        )
    if state == "resumed":
        return _is_integer(payload["completed"])
    if state == "training":
        return (
            _is_integer(payload["completed"])
            and _is_integer(payload["total"], 1)
            and _is_integer(payload["gaussians"], 1)
            and _is_sha256(payload["profile_fingerprint"])
            and _is_sha256(payload["density_fingerprint"])
        )
    if state == "sh_degree_advanced":
        return _is_integer(payload["completed"], 1) and _is_integer(
            payload["active_sh_degree"]
        )
    return (
        _is_string(payload["ply"])
        and _is_string(payload["checkpoint"])
        and _is_string(payload["result"])
        and _is_integer(payload["gaussians"], 1)
    )


def _validate_payload(event_type: str, payload: dict[str, Any]) -> bool:
    if event_type == "lifecycle":
        return _validate_lifecycle(payload)
    if event_type == "progress":
        return (
            _has_exact_fields(payload, {"completed", "total"})
            and _is_integer(payload["completed"])
            and _is_integer(payload["total"], 1)
            and payload["completed"] <= payload["total"]
        )
    if event_type == "metric":
        fields = {
            "update", "loss", "appearance_reference_penalty", "appearance_gamut_penalty",
            "phase", "gaussians", "active_sh_degree",
        }
        if "losses" in payload or "peak_gaussians" in payload:
            fields |= {"losses", "peak_gaussians"}
            losses = payload.get("losses")
            if (not isinstance(losses, dict) or not losses
                or not all(_is_string(name) and _is_number(value, -math.inf) for name, value in losses.items())
                or not _is_integer(payload.get("peak_gaussians"), 1)
                or not _is_integer(payload.get("gaussians"), 1)
                or payload["peak_gaussians"] < payload["gaussians"]):
                return False
        if 'camera_index' in payload:
            fields |= {'camera_index', 'loss_ema', 'ema_old_weight'}
            if not (_is_integer(payload.get('camera_index')) and _is_number(payload.get('loss_ema'))
                    and _is_number(payload.get('ema_old_weight')) and payload['ema_old_weight'] <= 1):
                return False
        return (
            _has_exact_fields(payload, fields)
            and _is_integer(payload["update"], 1)
            and _is_number(payload["loss"])
            and _is_number(payload["appearance_reference_penalty"])
            and _is_number(payload["appearance_gamut_penalty"])
            and _is_string(payload["phase"])
            and _is_integer(payload["gaussians"], 1)
            and _is_integer(payload["active_sh_degree"])
        )
    if event_type == "density":
        reason_counts = payload.get("reason_counts")
        return (
            _has_exact_fields(
                payload,
                {
                    "cycle",
                    "phase",
                    "active_before",
                    "active_after",
                    "peak",
                    "plan_sha256",
                    "ordinary_mutations",
                    "mandatory_mutations",
                    "saturation",
                    "reason_counts",
                    "snapshot_seconds",
                    "aggregate_seconds",
                    "window_seconds",
                    "plan_seconds",
                    "apply_seconds",
                },
            )
            and _is_integer(payload["cycle"])
            and _is_string(payload["phase"])
            and _is_integer(payload["active_before"], 1)
            and _is_integer(payload["active_after"], 1)
            and _is_integer(payload["peak"], 1)
            and _is_sha256(payload["plan_sha256"])
            and _is_integer(payload["ordinary_mutations"])
            and _is_integer(payload["mandatory_mutations"])
            and isinstance(payload["saturation"], bool)
            and isinstance(reason_counts, dict)
            and all(
                _is_string(reason) and _is_integer(count)
                for reason, count in reason_counts.items()
            )
            and all(
                _is_number(payload[field])
                for field in (
                    "snapshot_seconds",
                    "aggregate_seconds",
                    "window_seconds",
                    "plan_seconds",
                    "apply_seconds",
                )
            )
        )
    if event_type == "resource":
        nullable_gpu_fields = (
            "process_gpu_memory_used_bytes",
            "peak_process_gpu_memory_used_bytes",
        )
        integer_fields = (
            "update",
            "gaussians",
            "peak_gaussians",
            "gpu_memory_used_bytes",
            "gpu_memory_total_bytes",
            "device_memory_baseline_bytes",
            "sampled_peak_device_memory_used_bytes",
            "sampled_peak_device_memory_delta_bytes",
            "gpu_memory_allocated_bytes",
            "peak_gpu_memory_allocated_bytes",
            "gpu_memory_reserved_bytes",
            "peak_gpu_memory_reserved_bytes",
            "process_ram_bytes",
            "peak_process_ram_bytes",
        )
        return (
            _has_exact_fields(
                payload,
                {
                    *integer_fields,
                    *nullable_gpu_fields,
                    "training_wall_seconds",
                    "gpu_memory_scope",
                    "process_gpu_memory_source",
                    "pytorch_memory_scope",
                },
            )
            and all(_is_integer(payload[field]) for field in integer_fields)
            and payload["update"] > 0
            and payload["gaussians"] > 0
            and payload["peak_gaussians"] > 0
            and payload["gpu_memory_total_bytes"] > 0
            and _is_number(payload["training_wall_seconds"])
            and all(
                payload[field] is None or _is_integer(payload[field])
                for field in nullable_gpu_fields
            )
            and payload["gpu_memory_scope"] == "device_global_snapshot"
            and _is_string(payload["process_gpu_memory_source"])
            and payload["pytorch_memory_scope"] == "process_allocator"
        )
    if event_type == "warning":
        return (
            _has_exact_fields(payload, {"code", "message"})
            and _is_string(payload["code"])
            and _is_string(payload["message"])
        )
    if event_type == "failure":
        return (
            _has_exact_fields(payload, {"code", "message", "retryable"})
            and _is_string(payload["code"])
            and _is_string(payload["message"])
            and isinstance(payload["retryable"], bool)
        )
    status = payload.get("status")
    exit_code = payload.get("exit_code")
    if status == "succeeded":
        return (
            _has_exact_fields(payload, {"status", "exit_code", "ply", "result"})
            and exit_code == 0
            and _is_string(payload["ply"])
            and _is_string(payload["result"])
        )
    return (
        status in {"failed", "cancelled"}
        and _has_exact_fields(payload, {"status", "exit_code"})
        and _is_integer(exit_code, 1)
    )


class EventWriter:
    def __init__(self, stream: TextIO | None = None):
        self._stream = stream or sys.stdout
        self._sequence = 0
        self._terminal_written = False

    @property
    def terminal_written(self) -> bool:
        return self._terminal_written

    def emit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise EventProtocolError(f"Unsupported event type: {event_type}")
        if not isinstance(payload, dict) or not _validate_payload(event_type, payload):
            raise EventProtocolError(
                f"Event payload does not match the exact current {event_type} shape"
            )
        if self._terminal_written:
            raise EventProtocolError("No event may follow terminal")
        if event_type == "terminal":
            status = payload.get("status")
            if status not in {"succeeded", "failed", "cancelled"}:
                raise EventProtocolError("Terminal status is invalid")
            if isinstance(payload.get("exit_code"), bool) or not isinstance(payload.get("exit_code"), int):
                raise EventProtocolError("Terminal exit_code must be an integer")
            self._terminal_written = True

        self._sequence += 1
        event = {
            "schema": EVENT_SCHEMA,
            "sequence": self._sequence,
            "type": event_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }
        self._stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._stream.flush()
        return event
