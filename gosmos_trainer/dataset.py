from __future__ import annotations

import binascii
import hashlib
import json
import math
import os
import struct
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from .contract import (
    ALL_TRAIN_VIEW_SPLIT_POLICY,
    BENCHMARK_HOLDOUT_VIEW_SPLIT_POLICY,
    DATASET_SCHEMA,
    SCENE_DATASET_SCHEMA,
    VIEW_SPLIT_POLICIES,
    ContractError,
)
from .surface import SurfaceMesh, SurfaceQuery

COLOR_ENCODING = "png-rgba16-linear-scaled-premultiplied-q-coverage"
COVERAGE_ENCODING = "png-g16-linear-coverage"
GEOMETRY_ENCODING = "png-rgba16-linear-biased-snorm-normal-inverse-z"
CAMERA_SCHEMA = "gosmos-exact-cameras/v1"
TRANSFORM_SCHEMA = "gosmos-coordinate-transform/v1"
MATERIAL_SCHEMA = "gosmos-material-semantics/v1"
SURFACE_SCHEMA = "gosmos-continuous-surface/v1"
CANDIDATE_SCHEMA = "gosmos-initial-candidates/v1"

_MANIFEST_FIELDS = {
    "schema",
    "status",
    "width",
    "height",
    "aa_sample_grid",
    "samples_per_pixel",
    "color_encoding",
    "coverage_encoding",
    "geometry_encoding",
    "geometry_depth_semantics",
    "geometry_normal_semantics",
    "source_sha256",
    "camera_sha256",
    "material_sha256",
    "views",
    "files",
    "dataset_sha256",
}
_CORE_ARTIFACTS = {
    "cameras.json",
    "transform.json",
    "materials.json",
    "surface.ply",
    "initial_points.ply",
}


@dataclass(frozen=True)
class CoordinateTransform:
    linear_matrix: np.ndarray

    def unreal_centimeters_to_training_meters(self, value: np.ndarray) -> np.ndarray:
        points = np.asarray(value, dtype=np.float64)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Coordinate input must end in a finite 3-vector")
        return points @ self.linear_matrix.T

    def training_meters_to_unreal_centimeters(self, value: np.ndarray) -> np.ndarray:
        points = np.asarray(value, dtype=np.float64)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Coordinate input must end in a finite 3-vector")
        return points @ np.linalg.inv(self.linear_matrix).T


@dataclass(frozen=True)
class Camera:
    index: int
    center_training_meters: np.ndarray
    rotation_rows: np.ndarray
    translation: np.ndarray
    quaternion_wxyz: np.ndarray
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def camera_point(self, point_training_meters: np.ndarray) -> np.ndarray:
        point = np.asarray(point_training_meters, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Camera point must be a finite 3-vector")
        return self.rotation_rows @ point + self.translation

    def project(self, point_training_meters: np.ndarray) -> tuple[float, float, float]:
        camera_point = self.camera_point(point_training_meters)
        depth = float(camera_point[2])
        if depth <= 0.0:
            raise ValueError("Point is not in front of the camera")
        x = self.fx * float(camera_point[0]) / depth + self.cx
        y = self.fy * float(camera_point[1]) / depth + self.cy
        return x, y, depth

    def ray(self, pixel_x: int, pixel_y: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= pixel_x < self.width or not 0 <= pixel_y < self.height:
            raise ValueError("Pixel is outside the camera")
        camera_direction = np.array(
            [
                (pixel_x + 0.5 - self.cx) / self.fx,
                (pixel_y + 0.5 - self.cy) / self.fy,
                1.0,
            ],
            dtype=np.float64,
        )
        direction = self.rotation_rows.T @ camera_direction
        direction /= np.linalg.norm(direction)
        return self.center_training_meters.copy(), direction


@dataclass(frozen=True)
class MaterialRecord:
    index: int
    slot: str
    asset: str
    classification: str
    mask_clip_value: float
    fingerprint: str


@dataclass(frozen=True)
class CandidatePool:
    positions: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    material_indices: np.ndarray
    priorities: np.ndarray


@dataclass(frozen=True)
class ViewRecord:
    camera_index: int
    color_path: str
    coverage_path: str
    geometry_path: str
    inverse_depth_scale: float
    split: str
    color_decode_scale: float = 1.0
    allow_missing_geometry: bool = False


@dataclass(frozen=True)
class ViewTargets:
    record: ViewRecord
    camera: Camera
    premultiplied_color: np.ndarray
    coverage: np.ndarray
    premultiplied_inverse_depth: np.ndarray
    premultiplied_normal: np.ndarray


@dataclass(frozen=True)
class PackedViewTargets:
    record: ViewRecord
    camera: Camera
    color: np.ndarray
    coverage: np.ndarray
    geometry: np.ndarray


@dataclass(frozen=True)
class GosmosDataset:
    root: Path
    dataset_sha256: str
    width: int
    height: int
    aa_sample_grid: int
    samples_per_pixel: int
    transform: CoordinateTransform
    cameras: tuple[Camera, ...]
    materials: tuple[MaterialRecord, ...]
    views: tuple[ViewRecord, ...]
    surface: SurfaceMesh | None
    surface_query: SurfaceQuery | None
    candidates: CandidatePool
    _packed_view_cache: dict[int, PackedViewTargets] | None = field(
        default=None, repr=False, compare=False
    )
    schema: str = DATASET_SCHEMA
    capture_plan_identity: str = ""

    def load_view(self, camera_index: int) -> ViewTargets:
        if not 0 <= camera_index < len(self.views):
            raise IndexError("Camera index is outside the Dataset")
        record = self.views[camera_index]
        if record.camera_index != camera_index:
            raise RuntimeError("Dataset view ordering invariant failed")
        return _decode_view(
            self.root, record, self.cameras[camera_index], self.cameras[camera_index].width, self.cameras[camera_index].height
        )

    def load_packed_view(self, camera_index: int) -> PackedViewTargets:
        if not 0 <= camera_index < len(self.views):
            raise IndexError("Camera index is outside the Dataset")
        record = self.views[camera_index]
        if record.camera_index != camera_index:
            raise RuntimeError("Dataset view ordering invariant failed")
        if self._packed_view_cache is not None:
            cached = self._packed_view_cache.pop(camera_index, None)
            if cached is not None:
                return cached
        return _decode_packed_view(
            self.root,
            record,
            self.cameras[camera_index],
            self.cameras[camera_index].width,
            self.cameras[camera_index].height,
            validate=False,
        )

    def views_for_split(self, split: str) -> tuple[ViewRecord, ...]:
        if split not in {"train", "calibration", "acceptance"}:
            raise ValueError("Unknown Dataset split")
        return tuple(view for view in self.views if view.split == split)


def _fail(code: str, message: str) -> None:
    raise ContractError(code, message)


def _load_json(path: Path, context: str) -> dict[str, Any]:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, value in pairs:
            if name in result:
                _fail("dataset_invalid", f"{context} contains duplicate field {name}")
            result[name] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        _fail("dataset_invalid", f"Unable to read {context}: {error}")
    if not isinstance(value, dict):
        _fail("dataset_invalid", f"{context} must be an object")
    return value


def _exact_fields(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unknown:
            details.append(f"unknown {', '.join(unknown)}")
        _fail("dataset_invalid", f"{context} fields are invalid: {'; '.join(details)}")


def _string(value: Mapping[str, Any], name: str, context: str) -> str:
    result = value.get(name)
    if not isinstance(result, str) or not result:
        _fail("dataset_invalid", f"{context}.{name} must be a non-empty string")
    return result


def _integer(value: Mapping[str, Any], name: str, minimum: int, context: str) -> int:
    result = value.get(name)
    if isinstance(result, bool) or not isinstance(result, int) or result < minimum:
        _fail("dataset_invalid", f"{context}.{name} must be an integer >= {minimum}")
    return result


def _number(
    value: Mapping[str, Any], name: str, context: str, positive: bool = False
) -> float:
    result = value.get(name)
    if (
        isinstance(result, bool)
        or not isinstance(result, (int, float))
        or not math.isfinite(result)
    ):
        _fail("dataset_invalid", f"{context}.{name} must be finite")
    number = float(result)
    if positive and number <= 0.0:
        _fail("dataset_invalid", f"{context}.{name} must be positive")
    return number


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        _fail("dataset_missing", f"Unable to read Dataset artifact {path}: {error}")
    return digest.hexdigest().upper()


def _sha256_string(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def _validate_sha256(value: str, context: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789ABCDEFabcdef" for character in value
    ):
        _fail("dataset_invalid", f"{context} must be SHA-256")
    return value.upper()


def _safe_relative_path(value: str, context: str) -> str:
    if "\\" in value or ":" in value:
        _fail("dataset_invalid", f"{context} must use a portable relative path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        _fail("dataset_invalid", f"{context} is not a safe relative path")
    return path.as_posix()


def _resolve_artifact(root: Path, relative_path: str) -> Path:
    candidate = (root / PurePosixPath(relative_path)).resolve()
    try:
        common = os.path.commonpath((str(root), str(candidate)))
    except ValueError:
        _fail("dataset_invalid", f"Dataset artifact escapes the root: {relative_path}")
    if Path(common) != root:
        _fail("dataset_invalid", f"Dataset artifact escapes the root: {relative_path}")
    return candidate


def _paeth(left: int, above: int, upper_left: int) -> int:
    estimate = left + above - upper_left
    left_distance = abs(estimate - left)
    above_distance = abs(estimate - above)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= above_distance and left_distance <= upper_left_distance:
        return left
    if above_distance <= upper_left_distance:
        return above
    return upper_left


def _decode_png16(
    path: Path, expected_channels: int, expected_width: int, expected_height: int
) -> np.ndarray:
    try:
        payload = path.read_bytes()
    except OSError as error:
        _fail("dataset_missing", f"Unable to read Dataset PNG {path}: {error}")
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        _fail("dataset_png_invalid", f"PNG signature is invalid: {path}")
    position = 8
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    compressed = bytearray()
    ended = False
    while position < len(payload):
        if position + 12 > len(payload):
            _fail("dataset_png_invalid", f"PNG chunk is truncated: {path}")
        length = struct.unpack_from(">I", payload, position)[0]
        chunk_type = payload[position + 4 : position + 8]
        data_start = position + 8
        data_end = data_start + length
        if data_end + 4 > len(payload):
            _fail("dataset_png_invalid", f"PNG chunk payload is truncated: {path}")
        chunk_data = payload[data_start:data_end]
        expected_crc = struct.unpack_from(">I", payload, data_end)[0]
        actual_crc = binascii.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            _fail("dataset_png_invalid", f"PNG CRC mismatch: {path}")
        position = data_end + 4
        if chunk_type == b"IHDR":
            if ihdr is not None or length != 13:
                _fail("dataset_png_invalid", f"PNG IHDR is invalid: {path}")
            ihdr = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"IDAT":
            compressed.extend(chunk_data)
        elif chunk_type == b"IEND":
            if length != 0:
                _fail("dataset_png_invalid", f"PNG IEND is invalid: {path}")
            ended = True
            break
        elif chunk_type in {b"sRGB", b"iCCP"}:
            _fail(
                "dataset_png_invalid",
                f"PNG color transform metadata is forbidden: {path}",
            )
        elif chunk_type == b"gAMA":
            if length != 4 or struct.unpack(">I", chunk_data)[0] != 100000:
                _fail("dataset_png_invalid", f"PNG gamma is not linear: {path}")
        elif chunk_type[0] & 0x20 == 0:
            _fail(
                "dataset_png_invalid",
                f"Unsupported critical PNG chunk {chunk_type!r}: {path}",
            )
    if ihdr is None or not ended or position != len(payload):
        _fail("dataset_png_invalid", f"PNG structure is incomplete: {path}")
    width, height, bit_depth, color_type, compression, filtering, interlace = ihdr
    channels_by_type = {0: 1, 6: 4}
    channels = channels_by_type.get(color_type)
    if (
        width != expected_width
        or height != expected_height
        or bit_depth != 16
        or channels != expected_channels
        or compression != 0
        or filtering != 0
        or interlace != 0
    ):
        _fail(
            "dataset_png_invalid",
            f"PNG raw format does not match the Dataset contract: {path}",
        )
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        image = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        expected_shape = (
            (expected_height, expected_width)
            if expected_channels == 1
            else (expected_height, expected_width, expected_channels)
        )
        if image is None or image.dtype != np.uint16 or image.shape != expected_shape:
            _fail(
                "dataset_png_invalid", f"OpenCV failed to retain raw PNG16 data: {path}"
            )
        if expected_channels == 1:
            image = image[..., None]
        else:
            image = image[..., [2, 1, 0, 3]]
        image.setflags(write=False)
        return image
    bytes_per_pixel = expected_channels * 2
    stride = width * bytes_per_pixel
    try:
        filtered_rows = zlib.decompress(bytes(compressed))
    except zlib.error as error:
        _fail("dataset_png_invalid", f"PNG DEFLATE stream is invalid: {path}: {error}")
    if len(filtered_rows) != height * (stride + 1):
        _fail("dataset_png_invalid", f"PNG scanline size is invalid: {path}")
    decoded = bytearray(height * stride)
    for row_index in range(height):
        source_start = row_index * (stride + 1)
        filter_type = filtered_rows[source_start]
        if filter_type > 4:
            _fail("dataset_png_invalid", f"PNG filter type is invalid: {path}")
        row = filtered_rows[source_start + 1 : source_start + 1 + stride]
        destination_start = row_index * stride
        previous_start = destination_start - stride
        for byte_index, encoded in enumerate(row):
            left = (
                decoded[destination_start + byte_index - bytes_per_pixel]
                if byte_index >= bytes_per_pixel
                else 0
            )
            above = decoded[previous_start + byte_index] if row_index > 0 else 0
            upper_left = (
                decoded[previous_start + byte_index - bytes_per_pixel]
                if row_index > 0 and byte_index >= bytes_per_pixel
                else 0
            )
            predictor = 0
            if filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                predictor = _paeth(left, above, upper_left)
            decoded[destination_start + byte_index] = (encoded + predictor) & 0xFF
    values = (
        np.frombuffer(decoded, dtype=">u2")
        .astype(np.uint16)
        .reshape(height, width, expected_channels)
    )
    values.setflags(write=False)
    return values


def _vector(value: Any, size: int, context: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != size:
        _fail("dataset_invalid", f"{context} must contain {size} numbers")
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        _fail("dataset_invalid", f"{context} must be finite")
    result.setflags(write=False)
    return result


def _load_transform(root: Path) -> CoordinateTransform:
    value = _load_json(root / "transform.json", "coordinate transform")
    _exact_fields(
        value,
        {"schema", "source", "target", "forward", "inverse", "linear_matrix"},
        "transform",
    )
    if value.get("schema") != TRANSFORM_SCHEMA:
        _fail("dataset_unsupported_version", "Unsupported coordinate transform schema")
    expected_strings = {
        "source": "asset-local UE centimeters, left-handed Z-up",
        "target": "training meters, right-handed Y-down Z-forward",
        "forward": "(X,Y,Z) -> (X,-Z,-Y)*0.01",
        "inverse": "(X,Y,Z) -> (X,-Z,-Y)*100",
    }
    for name, expected in expected_strings.items():
        if value.get(name) != expected:
            _fail(
                "dataset_coordinate_invalid", f"Coordinate transform {name} is invalid"
            )
    matrix = _vector(value.get("linear_matrix"), 9, "transform.linear_matrix").reshape(
        3, 3
    )
    expected_matrix = np.array(
        [[0.01, 0.0, 0.0], [0.0, 0.0, -0.01], [0.0, -0.01, 0.0]],
        dtype=np.float64,
    )
    if not np.array_equal(matrix, expected_matrix) or not math.isclose(
        np.linalg.det(matrix), -1.0e-6, abs_tol=1.0e-18
    ):
        _fail("dataset_coordinate_invalid", "Coordinate transform matrix is invalid")
    matrix.setflags(write=False)
    return CoordinateTransform(matrix)


def _load_cameras(root: Path, width: int, height: int, plan_identity: str = "") -> tuple[Camera, ...]:
    value = _load_json(root / "cameras.json", "exact cameras")
    expected_fields = {
        "schema",
        "model",
        "width",
        "height",
        "fx",
        "fy",
        "cx",
        "cy",
        "pixel_center",
        "image_origin",
        "cameras",
    }
    per_view = bool(plan_identity)
    if per_view:
        expected_fields -= {"width", "height", "fx", "fy", "cx", "cy"}
        expected_fields.add("capture_plan_identity")
        if value.get("capture_plan_identity") != plan_identity:
            _fail("dataset_coordinate_invalid", "Camera Plan identity does not match the manifest")
    _exact_fields(value, expected_fields, "cameras")
    if value.get("schema") != ("gosmos-capture-cameras/v2" if per_view else CAMERA_SCHEMA) or value.get("model") != "PINHOLE":
        _fail("dataset_unsupported_version", "Unsupported exact camera contract")
    if not per_view and (
        _integer(value, "width", 1, "cameras") != width
        or _integer(value, "height", 1, "cameras") != height
    ):
        _fail(
            "dataset_coordinate_invalid", "Camera dimensions do not match the manifest"
        )
    if (
        value.get("pixel_center") != "integer-plus-0.5"
        or value.get("image_origin") != "top-left"
    ):
        _fail("dataset_coordinate_invalid", "Camera pixel convention is invalid")
    if not per_view:
        fx = _number(value, "fx", "cameras", positive=True)
        fy = _number(value, "fy", "cameras", positive=True)
        cx = _number(value, "cx", "cameras")
        cy = _number(value, "cy", "cameras")
    camera_values = value.get("cameras")
    if not isinstance(camera_values, list) or not camera_values:
        _fail("dataset_invalid", "cameras.cameras must be a non-empty array")
    cameras: list[Camera] = []
    camera_fields = {
        "index",
        "center_training_m",
        "right_row",
        "down_row",
        "forward_row",
        "translation",
        "quaternion_wxyz",
    }
    if per_view:
        camera_fields |= {"width", "height", "fx", "fy", "cx", "cy"}
    for expected_index, camera_value in enumerate(camera_values):
        if not isinstance(camera_value, dict):
            _fail("dataset_invalid", "Camera record must be an object")
        _exact_fields(camera_value, camera_fields, f"camera[{expected_index}]")
        if per_view:
            width = _integer(camera_value, "width", 1, "camera")
            height = _integer(camera_value, "height", 1, "camera")
            fx = _number(camera_value, "fx", "camera", positive=True)
            fy = _number(camera_value, "fy", "camera", positive=True)
            cx = _number(camera_value, "cx", "camera")
            cy = _number(camera_value, "cy", "camera")
            if max(width, height) > 2048 or not math.isclose(fx, fy, rel_tol=1e-10) or cx != width * 0.5 or cy != height * 0.5:
                _fail("dataset_coordinate_invalid", "Capture cameras require centered square-pixel PINHOLE models within 2048")
        if (
            _integer(camera_value, "index", 0, f"camera[{expected_index}]")
            != expected_index
        ):
            _fail(
                "dataset_coordinate_invalid",
                "Camera indices must be contiguous and ordered",
            )
        center = _vector(
            camera_value.get("center_training_m"), 3, f"camera[{expected_index}].center"
        )
        rows = np.stack(
            (
                _vector(
                    camera_value.get("right_row"),
                    3,
                    f"camera[{expected_index}].right_row",
                ),
                _vector(
                    camera_value.get("down_row"),
                    3,
                    f"camera[{expected_index}].down_row",
                ),
                _vector(
                    camera_value.get("forward_row"),
                    3,
                    f"camera[{expected_index}].forward_row",
                ),
            )
        )
        translation = _vector(
            camera_value.get("translation"), 3, f"camera[{expected_index}].translation"
        )
        quaternion = _vector(
            camera_value.get("quaternion_wxyz"),
            4,
            f"camera[{expected_index}].quaternion",
        )
        if not np.allclose(rows @ rows.T, np.eye(3), atol=1.0e-8, rtol=0.0):
            _fail(
                "dataset_coordinate_invalid",
                f"Camera {expected_index} rotation is not orthonormal",
            )
        if not math.isclose(float(np.linalg.det(rows)), 1.0, abs_tol=1.0e-8):
            _fail(
                "dataset_coordinate_invalid",
                f"Camera {expected_index} rotation determinant is not +1",
            )
        if not np.allclose(-rows.T @ translation, center, atol=1.0e-8, rtol=0.0):
            _fail(
                "dataset_coordinate_invalid",
                f"Camera {expected_index} center round-trip failed",
            )
        if not math.isclose(float(np.linalg.norm(quaternion)), 1.0, abs_tol=1.0e-8):
            _fail(
                "dataset_coordinate_invalid",
                f"Camera {expected_index} quaternion is not normalized",
            )
        rows.setflags(write=False)
        cameras.append(
            Camera(
                expected_index,
                center,
                rows,
                translation,
                quaternion,
                width,
                height,
                fx,
                fy,
                cx,
                cy,
            )
        )
    return tuple(cameras)


def _load_materials(root: Path, allow_captured: bool = False) -> tuple[MaterialRecord, ...]:
    value = _load_json(root / "materials.json", "material semantics")
    _exact_fields(value, {"schema", "materials"}, "materials")
    if value.get("schema") != MATERIAL_SCHEMA:
        _fail("dataset_unsupported_version", "Unsupported material semantics schema")
    records = value.get("materials")
    if not isinstance(records, list) or not records:
        _fail("dataset_invalid", "materials.materials must be a non-empty array")
    materials: list[MaterialRecord] = []
    fields = {
        "index",
        "slot",
        "asset",
        "classification",
        "mask_clip_value",
        "fingerprint",
    }
    for expected_index, record in enumerate(records):
        if not isinstance(record, dict):
            _fail("dataset_invalid", "Material record must be an object")
        _exact_fields(record, fields, f"material[{expected_index}]")
        index = _integer(record, "index", 0, f"material[{expected_index}]")
        if index != expected_index:
            _fail("dataset_invalid", "Material indices must be contiguous and ordered")
        classification = _string(
            record, "classification", f"material[{expected_index}]"
        )
        if classification not in {"opaque", "masked", "translucent-approximation"} and not (allow_captured and classification == "captured"):
            _fail(
                "dataset_material_unsupported",
                f"Unsupported material classification: {classification}",
            )
        clip = _number(record, "mask_clip_value", f"material[{expected_index}]")
        if not 0.0 <= clip <= 1.0 or (
            classification != "masked" and clip != 0.0
        ):
            _fail(
                "dataset_invalid",
                f"Material {expected_index} mask clip value is invalid",
            )
        materials.append(
            MaterialRecord(
                index=index,
                slot=_string(record, "slot", f"material[{expected_index}]"),
                asset=_string(record, "asset", f"material[{expected_index}]"),
                classification=classification,
                mask_clip_value=clip,
                fingerprint=_validate_sha256(
                    _string(record, "fingerprint", f"material[{expected_index}]"),
                    f"material[{expected_index}].fingerprint",
                ),
            )
        )
    return tuple(materials)


def _read_ply_lines(path: Path, schema: str) -> tuple[list[str], int]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        _fail("dataset_invalid", f"Unable to read {path.name}: {error}")
    if (
        len(lines) < 4
        or lines[0] != "ply"
        or lines[1] != "format ascii 1.0"
        or lines[2] != f"comment schema {schema}"
    ):
        _fail("dataset_unsupported_version", f"{path.name} PLY schema is invalid")
    try:
        end_header = lines.index("end_header")
    except ValueError:
        _fail("dataset_invalid", f"{path.name} has no end_header")
    return lines, end_header


def _parse_float(token: str, context: str) -> float:
    try:
        value = float(token)
    except ValueError:
        _fail("dataset_invalid", f"{context} is not numeric")
    if not math.isfinite(value):
        _fail("dataset_invalid", f"{context} is not finite")
    return value


def _parse_int(token: str, context: str) -> int:
    try:
        value = int(token)
    except ValueError:
        _fail("dataset_invalid", f"{context} is not an integer")
    return value


def _load_surface(root: Path, material_count: int) -> SurfaceMesh:
    path = root / "surface.ply"
    lines, end_header = _read_ply_lines(path, SURFACE_SCHEMA)
    expected_vertex_properties = [
        "property double x",
        "property double y",
        "property double z",
        "property double nx",
        "property double ny",
        "property double nz",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property uchar alpha",
    ]
    if not lines[3].startswith("element vertex "):
        _fail("dataset_invalid", "surface.ply vertex element is missing")
    vertex_count = _parse_int(lines[3].split()[-1], "surface vertex count")
    face_header = 4 + len(expected_vertex_properties)
    if lines[4:face_header] != expected_vertex_properties or not lines[
        face_header
    ].startswith("element face "):
        _fail("dataset_invalid", "surface.ply vertex properties are invalid")
    face_count = _parse_int(lines[face_header].split()[-1], "surface face count")
    if lines[face_header + 1 : end_header] != [
        "property list uchar int vertex_indices",
        "property int material_index",
    ]:
        _fail("dataset_invalid", "surface.ply face properties are invalid")
    if (
        vertex_count <= 0
        or face_count <= 0
        or len(lines) != end_header + 1 + vertex_count + face_count
    ):
        _fail("dataset_invalid", "surface.ply element counts are invalid")
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    normals = np.empty((vertex_count, 3), dtype=np.float64)
    colors = np.empty((vertex_count, 4), dtype=np.uint8)
    data_start = end_header + 1
    for index in range(vertex_count):
        fields = lines[data_start + index].split()
        if len(fields) != 10:
            _fail("dataset_invalid", f"surface vertex {index} has invalid fields")
        vertices[index] = [
            _parse_float(token, f"surface vertex {index}") for token in fields[:3]
        ]
        normals[index] = [
            _parse_float(token, f"surface normal {index}") for token in fields[3:6]
        ]
        color_values = [
            _parse_int(token, f"surface color {index}") for token in fields[6:10]
        ]
        if any(value < 0 or value > 255 for value in color_values):
            _fail("dataset_invalid", f"surface color {index} is out of range")
        colors[index] = np.asarray(color_values, dtype=np.float32) / 255.0
    triangles = np.empty((face_count, 3), dtype=np.int64)
    material_indices = np.empty(face_count, dtype=np.int64)
    for index in range(face_count):
        fields = lines[data_start + vertex_count + index].split()
        if len(fields) != 5 or fields[0] != "3":
            _fail("dataset_invalid", f"surface face {index} is not a triangle")
        triangles[index] = [
            _parse_int(token, f"surface face {index}") for token in fields[1:4]
        ]
        material_indices[index] = _parse_int(fields[4], f"surface material {index}")
    if (material_indices < 0).any() or (material_indices >= material_count).any():
        _fail("dataset_invalid", "surface.ply references an unknown material")
    if (
        not np.isfinite(vertices).all()
        or not np.isfinite(normals).all()
        or (np.linalg.norm(normals, axis=1) <= 1.0e-15).any()
    ):
        _fail("dataset_invalid", "surface.ply contains invalid geometry")
    for value in (vertices, normals, colors, triangles, material_indices):
        value.setflags(write=False)
    return SurfaceMesh(vertices, normals, colors, triangles, material_indices)


def load_candidate_pool(path: Path, material_count: int) -> CandidatePool:
    path = path.resolve()
    lines, end_header = _read_ply_lines(path, CANDIDATE_SCHEMA)
    expected_properties = [
        "property double x",
        "property double y",
        "property double z",
        "property double nx",
        "property double ny",
        "property double nz",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property int material_index",
        "property double priority",
    ]
    if (
        not lines[3].startswith("element vertex ")
        or lines[4:end_header] != expected_properties
    ):
        _fail("dataset_invalid", "initial_points.ply properties are invalid")
    count = _parse_int(lines[3].split()[-1], "candidate count")
    if count <= 0 or len(lines) != end_header + 1 + count:
        _fail("dataset_invalid", "initial_points.ply element count is invalid")
    positions = np.empty((count, 3), dtype=np.float64)
    normals = np.empty((count, 3), dtype=np.float64)
    colors = np.empty((count, 3), dtype=np.float32)
    material_indices = np.empty(count, dtype=np.int64)
    priorities = np.empty(count, dtype=np.float64)
    for index in range(count):
        fields = lines[end_header + 1 + index].split()
        if len(fields) != 11:
            _fail("dataset_invalid", f"candidate {index} has invalid fields")
        positions[index] = [
            _parse_float(token, f"candidate position {index}") for token in fields[:3]
        ]
        normals[index] = [
            _parse_float(token, f"candidate normal {index}") for token in fields[3:6]
        ]
        color_values = [
            _parse_int(token, f"candidate color {index}") for token in fields[6:9]
        ]
        if any(value < 0 or value > 255 for value in color_values):
            _fail("dataset_invalid", f"candidate color {index} is out of range")
        colors[index] = np.asarray(color_values, dtype=np.float32) / 255.0
        material_indices[index] = _parse_int(fields[9], f"candidate material {index}")
        priorities[index] = _parse_float(fields[10], f"candidate priority {index}")
    if (
        not np.isfinite(positions).all()
        or not np.isfinite(normals).all()
        or (np.linalg.norm(normals, axis=1) <= 1.0e-15).any()
        or (material_indices < 0).any()
        or (material_indices >= material_count).any()
        or (priorities < 0.0).any()
    ):
        _fail("dataset_invalid", "initial_points.ply contains invalid candidates")
    for value in (positions, normals, colors, material_indices, priorities):
        value.setflags(write=False)
    return CandidatePool(positions, normals, colors, material_indices, priorities)


def _load_candidates(root: Path, material_count: int) -> CandidatePool:
    return load_candidate_pool(root / "initial_points.ply", material_count)


def derive_view_split(
    index: int,
    count: int,
    *,
    policy: str = ALL_TRAIN_VIEW_SPLIT_POLICY,
) -> str:
    if count <= 0 or index < 0 or index >= count:
        raise ValueError("View split index/count are invalid")
    if not isinstance(policy, str) or policy not in VIEW_SPLIT_POLICIES:
        raise ValueError("View split policy is invalid")
    if policy == ALL_TRAIN_VIEW_SPLIT_POLICY or count < 8:
        return "train"
    remainder = index % 8
    if remainder == 0:
        return "acceptance"
    if remainder == 4:
        return "calibration"
    return "train"


def _decode_packed_view(
    root: Path,
    record: ViewRecord,
    camera: Camera,
    width: int,
    height: int,
    *,
    validate: bool,
) -> PackedViewTargets:
    color_raw = _decode_png16(
        _resolve_artifact(root, record.color_path), 4, width, height
    )
    coverage_raw = _decode_png16(
        _resolve_artifact(root, record.coverage_path), 1, width, height
    )[..., 0]
    geometry_raw = _decode_png16(
        _resolve_artifact(root, record.geometry_path), 4, width, height
    )
    if validate and not np.array_equal(color_raw[..., 3], coverage_raw):
        _fail(
            "dataset_invalid",
            f"View {record.camera_index} color alpha and Coverage differ",
        )
    free_space = coverage_raw == 0
    foreground = ~free_space
    if validate and (
        (color_raw[..., :3][free_space] != 0).any()
        or (geometry_raw[..., 3][free_space] != 0).any()
    ):
        _fail(
            "dataset_invalid",
            f"View {record.camera_index} violates exact C=0 free-space semantics",
        )
    if validate and (
        color_raw[..., :3].astype(np.uint32)
        > coverage_raw[..., None].astype(np.uint32) + 4
    ).any():
        _fail(
            "dataset_invalid",
            f"View {record.camera_index} color is not premultiplied by Coverage",
        )
    if validate and not record.allow_missing_geometry and (geometry_raw[..., 3][foreground] == 0).any():
        _fail(
            "dataset_coordinate_invalid",
            f"View {record.camera_index} foreground has non-positive inverse-Z",
        )
    if validate:
        unit = 1.0 / 65535.0
        coverage = coverage_raw.astype(np.float32) * unit
        premultiplied_normal = (
            geometry_raw[..., :3].astype(np.float32) * (2.0 * unit) - 1.0
        )
        premultiplied_normal[free_space] = 0.0
        if (
            np.linalg.norm(premultiplied_normal, axis=2)
            > coverage + 4.0 * unit
        ).any():
            _fail(
                "dataset_invalid",
                f"View {record.camera_index} normal moment exceeds Coverage",
            )
    color = color_raw[..., :3]
    for value in (color, coverage_raw, geometry_raw):
        value.setflags(write=False)
    return PackedViewTargets(
        record,
        camera,
        color,
        coverage_raw,
        geometry_raw,
    )


def _decode_view(
    root: Path, record: ViewRecord, camera: Camera, width: int, height: int
) -> ViewTargets:
    packed = _decode_packed_view(
        root, record, camera, width, height, validate=True
    )
    unit = 1.0 / 65535.0
    coverage = packed.coverage.astype(np.float32) * unit
    premultiplied_color = packed.color.astype(np.float32) * (unit * record.color_decode_scale)
    premultiplied_normal = (
        packed.geometry[..., :3].astype(np.float32) * (2.0 * unit) - 1.0
    )
    premultiplied_inverse_depth = (
        packed.geometry[..., 3].astype(np.float32)
        * unit
        * record.inverse_depth_scale
    )
    premultiplied_normal[packed.coverage == 0] = 0.0
    for value in (
        coverage,
        premultiplied_color,
        premultiplied_normal,
        premultiplied_inverse_depth,
    ):
        value.setflags(write=False)
    return ViewTargets(
        record,
        camera,
        premultiplied_color,
        coverage,
        premultiplied_inverse_depth,
        premultiplied_normal,
    )


def _dataset_hash_surface(
    manifest: Mapping[str, Any],
    views: tuple[ViewRecord, ...],
    file_hashes: Mapping[str, str],
) -> str:
    surface = (
        f"{manifest['schema']}\n"
        f"source:{manifest['source_sha256']}\n"
        f"camera:{manifest['camera_sha256']}\n"
        f"material:{manifest['material_sha256']}\n"
        f"size:{manifest.get('width', 0)}x{manifest.get('height', 0)}\n"
        f"aa:{manifest['aa_sample_grid']}\n"
        f"color:{COLOR_ENCODING}\n"
        f"coverage:{COVERAGE_ENCODING}\n"
        f"geometry:{GEOMETRY_ENCODING}"
    )
    for view in views:
        surface += (
            f"\nview:{view.camera_index}:{view.color_path}:{view.coverage_path}:"
            f"{view.geometry_path}:{format(view.inverse_depth_scale, '.17g')}:"
            f"{format(view.color_decode_scale, '.17g')}"
        )
    for relative_path in sorted(file_hashes):
        surface += f"\n{relative_path}:{file_hashes[relative_path]}"
    return surface


def load_dataset(
    path: Path | str,
    expected_schema: str = DATASET_SCHEMA,
    *,
    view_split_policy: str = ALL_TRAIN_VIEW_SPLIT_POLICY,
    cache_packed_splits: frozenset[str] = frozenset(),
) -> GosmosDataset:
    root = Path(path).expanduser().resolve()
    if (
        not isinstance(view_split_policy, str)
        or view_split_policy not in VIEW_SPLIT_POLICIES
    ):
        _fail("dataset_invalid", f"Unknown view split policy: {view_split_policy}")
    if not root.is_dir():
        _fail("dataset_missing", f"Dataset directory does not exist: {root}")
    if not (root / "manifest.json").is_file():
        _fail(
            "dataset_missing",
            f"Dataset commit manifest does not exist: {root / 'manifest.json'}",
        )
    manifest = _load_json(root / "manifest.json", "Dataset manifest")
    scene_capture = expected_schema == SCENE_DATASET_SCHEMA
    fields = (_MANIFEST_FIELDS - {"width", "height"}) | {"capture_plan_identity", "capture_pixel_count"} if scene_capture else _MANIFEST_FIELDS
    if manifest.get("schema") != expected_schema or expected_schema not in {DATASET_SCHEMA, SCENE_DATASET_SCHEMA}:
        _fail(
            "dataset_unsupported_version",
            f"Unsupported Dataset schema: {manifest.get('schema')}",
        )
    _exact_fields(manifest, fields, "manifest")
    if manifest.get("status") != "complete":
        _fail("dataset_incomplete", "Dataset manifest is not a complete commit marker")
    width = 0 if scene_capture else _integer(manifest, "width", 1, "manifest")
    height = 0 if scene_capture else _integer(manifest, "height", 1, "manifest")
    plan_identity = _string(manifest, "capture_plan_identity", "manifest") if scene_capture else ""
    aa_sample_grid = _integer(manifest, "aa_sample_grid", 1, "manifest")
    samples_per_pixel = _integer(manifest, "samples_per_pixel", 1, "manifest")
    if samples_per_pixel != aa_sample_grid * aa_sample_grid:
        _fail("dataset_invalid", "Dataset AA metadata is inconsistent")
    expected_encodings = {
        "color_encoding": COLOR_ENCODING,
        "coverage_encoding": COVERAGE_ENCODING,
        "geometry_encoding": GEOMETRY_ENCODING,
        "geometry_depth_semantics": "A = E[h/z] / inverse_depth_scale, z is positive camera-space meters",
        "geometry_normal_semantics": "RGB = biased-SNORM E[h*n_camera_facing]",
    }
    for name, expected in expected_encodings.items():
        if manifest.get(name) != expected:
            _fail("dataset_unsupported_version", f"Unsupported Dataset {name}")
    source_hash = _validate_sha256(
        _string(manifest, "source_sha256", "manifest"), "manifest.source_sha256"
    )
    camera_hash = _validate_sha256(
        _string(manifest, "camera_sha256", "manifest"), "manifest.camera_sha256"
    )
    material_hash = _validate_sha256(
        _string(manifest, "material_sha256", "manifest"), "manifest.material_sha256"
    )
    dataset_hash = _validate_sha256(
        _string(manifest, "dataset_sha256", "manifest"), "manifest.dataset_sha256"
    )
    manifest["source_sha256"] = source_hash
    manifest["camera_sha256"] = camera_hash
    manifest["material_sha256"] = material_hash

    file_records = manifest.get("files")
    if not isinstance(file_records, list) or not file_records:
        _fail("dataset_invalid", "manifest.files must be a non-empty array")
    file_hashes: dict[str, str] = {}
    for index, record in enumerate(file_records):
        if not isinstance(record, dict):
            _fail("dataset_invalid", f"manifest.files[{index}] must be an object")
        _exact_fields(record, {"path", "sha256", "bytes"}, f"manifest.files[{index}]")
        relative_path = _safe_relative_path(
            _string(record, "path", f"manifest.files[{index}]"),
            f"manifest.files[{index}].path",
        )
        if relative_path in file_hashes or relative_path == "manifest.json":
            _fail(
                "dataset_invalid",
                f"Duplicate or reserved Dataset artifact: {relative_path}",
            )
        expected_hash = _validate_sha256(
            _string(record, "sha256", f"manifest.files[{index}]"),
            f"manifest.files[{index}].sha256",
        )
        expected_size = _integer(record, "bytes", 1, f"manifest.files[{index}]")
        artifact = _resolve_artifact(root, relative_path)
        try:
            actual_size = artifact.stat().st_size
        except OSError as error:
            _fail(
                "dataset_missing",
                f"Dataset artifact is missing: {relative_path}: {error}",
            )
        if actual_size != expected_size or _sha256(artifact) != expected_hash:
            _fail(
                "dataset_hash_mismatch",
                f"Dataset artifact hash/size mismatch: {relative_path}",
            )
        file_hashes[relative_path] = expected_hash

    view_values = manifest.get("views")
    if not isinstance(view_values, list) or not view_values:
        _fail("dataset_invalid", "manifest.views must be a non-empty array")
    views: list[ViewRecord] = []
    view_paths: set[str] = set()
    for expected_index, value in enumerate(view_values):
        if not isinstance(value, dict):
            _fail(
                "dataset_invalid", f"manifest.views[{expected_index}] must be an object"
            )
        _exact_fields(
            value,
            {"camera_index", "color", "coverage", "geometry", "inverse_depth_scale", "color_decode_scale"},
            f"manifest.views[{expected_index}]",
        )
        camera_index = _integer(
            value, "camera_index", 0, f"manifest.views[{expected_index}]"
        )
        if camera_index != expected_index:
            _fail(
                "dataset_coordinate_invalid",
                "View camera indices must be contiguous and ordered",
            )
        paths = tuple(
            _safe_relative_path(
                _string(value, name, f"manifest.views[{expected_index}]"),
                f"manifest.views[{expected_index}].{name}",
            )
            for name in ("color", "coverage", "geometry")
        )
        if (
            any(item in view_paths or item in _CORE_ARTIFACTS for item in paths)
            or len(set(paths)) != 3
        ):
            _fail(
                "dataset_invalid",
                "Dataset views contain duplicate or reserved artifact paths",
            )
        view_paths.update(paths)
        color_decode_scale = _number(value, "color_decode_scale", f"manifest.views[{expected_index}]")
        if color_decode_scale < 1.0 or color_decode_scale > np.finfo(np.float32).max:
            _fail("dataset_invalid", "HDR color decode scale exceeds float32 range")
        inverse_depth_scale = _number(
            value,
            "inverse_depth_scale",
            f"manifest.views[{expected_index}]",
            positive=True,
        )
        views.append(
            ViewRecord(
                camera_index,
                paths[0],
                paths[1],
                paths[2],
                inverse_depth_scale,
                derive_view_split(
                    camera_index,
                    len(view_values),
                    policy=view_split_policy,
                ),
                color_decode_scale=color_decode_scale,
                allow_missing_geometry=expected_schema == SCENE_DATASET_SCHEMA,
            )
        )
    view_tuple = tuple(views)
    core_artifacts = _CORE_ARTIFACTS - {"surface.ply"} if expected_schema == SCENE_DATASET_SCHEMA else _CORE_ARTIFACTS
    expected_artifacts = core_artifacts | view_paths
    if set(file_hashes) != expected_artifacts:
        _fail(
            "dataset_invalid",
            "Dataset file manifest does not exactly match contract artifacts",
        )
    if (
        file_hashes["cameras.json"] != camera_hash
        or file_hashes["materials.json"] != material_hash
    ):
        _fail(
            "dataset_hash_mismatch",
            "Camera/material hashes do not match their artifacts",
        )
    if (
        _sha256_string(_dataset_hash_surface(manifest, view_tuple, file_hashes))
        != dataset_hash
    ):
        _fail("dataset_hash_mismatch", "Dataset metadata hash mismatch")

    transform = _load_transform(root)
    cameras = _load_cameras(root, width, height, plan_identity)
    if scene_capture and _integer(manifest, "capture_pixel_count", 1, "manifest") != sum(camera.width * camera.height for camera in cameras):
        _fail("dataset_invalid", "Capture Pixel Count does not match per-view dimensions")
    if len(cameras) != len(view_tuple):
        _fail("dataset_coordinate_invalid", "Camera and view counts differ")
    materials = _load_materials(root, allow_captured=expected_schema == SCENE_DATASET_SCHEMA)
    surface = _load_surface(root, len(materials)) if expected_schema == DATASET_SCHEMA else None
    candidates = _load_candidates(root, len(materials))
    try:
        surface_query = SurfaceQuery(surface) if surface is not None else None
    except ValueError as error:
        _fail("dataset_invalid", f"surface.ply is invalid: {error}")
    unknown_cache_splits = cache_packed_splits - {
        "train",
        "calibration",
        "acceptance",
    }
    if unknown_cache_splits:
        _fail(
            "dataset_invalid",
            f"Unknown packed cache splits: {', '.join(sorted(unknown_cache_splits))}",
        )
    packed_cache: dict[int, PackedViewTargets] = {}

    def validate_view(camera_index: int) -> PackedViewTargets:
        return _decode_packed_view(
            root,
            view_tuple[camera_index],
            cameras[camera_index],
            cameras[camera_index].width,
            cameras[camera_index].height,
            validate=True,
        )

    worker_count = min(4, len(view_tuple))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for camera_index, packed in enumerate(
            executor.map(validate_view, range(len(view_tuple)))
        ):
            if view_tuple[camera_index].split in cache_packed_splits:
                packed_cache[camera_index] = packed

    dataset = GosmosDataset(
        root,
        dataset_hash,
        width,
        height,
        aa_sample_grid,
        samples_per_pixel,
        transform,
        cameras,
        materials,
        view_tuple,
        surface,
        surface_query,
        candidates,
        packed_cache or None,
        expected_schema,
        plan_identity,
    )
    return dataset
