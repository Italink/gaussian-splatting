from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import OpenEXR
from PIL import Image
from plyfile import PlyData
import torch

_RASTER_ROOT = Path(__file__).resolve().parents[2] / "submodules" / "diff-gaussian-rasterization"
if str(_RASTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_RASTER_ROOT))

from diff_gaussian_rasterization import GaussianRasterizationSettings

from ..contract import ASSET_DATASET_SCHEMA, ContractError
from ..urban_v3.color import SH_C0, extended_srgb_oetf_np
from ..urban_v3.dataset import build_projection_matrix

VALID_COLOR_DOMAINS = ("LDR", "HDR")
VALID_SH_DEGREES = (0, 3)
VALID_ALPHA_MODES = ("straight", "premultiplied")


@dataclass(frozen=True)
class AssetNormalization:
    """Isotropic bounding-sphere normalization from asset training meters to unit-sphere space."""

    aabb_min_cm: np.ndarray        # (3,) float64 UE cm
    aabb_max_cm: np.ndarray        # (3,) float64 UE cm
    aabb_min_m: np.ndarray         # (3,) float64 training meters
    aabb_max_m: np.ndarray         # (3,) float64 training meters
    center_m: np.ndarray           # (3,) float64 training meters
    radius_m: float                # positive scalar meters (bounding sphere radius)
    norm_aabb_min: np.ndarray      # (3,) float32 normalized space
    norm_aabb_max: np.ndarray      # (3,) float32 normalized space

    @classmethod
    def from_asset_bounds_cm(
        cls,
        min_cm: np.ndarray | list[float],
        max_cm: np.ndarray | list[float],
    ) -> "AssetNormalization":
        bmin_cm = np.asarray(min_cm, dtype=np.float64)
        bmax_cm = np.asarray(max_cm, dtype=np.float64)
        if bmin_cm.shape != (3,) or bmax_cm.shape != (3,):
            raise ContractError("invalid_bounds", "asset_bounds_cm min/max must be length-3 vectors")
        if not (np.all(np.isfinite(bmin_cm)) and np.all(np.isfinite(bmax_cm))):
            raise ContractError("invalid_bounds", "asset_bounds_cm contains non-finite values")
        if np.any(bmax_cm <= bmin_cm):
            raise ContractError(
                "invalid_bounds",
                f"Degenerate asset_bounds_cm: min={bmin_cm.tolist()}, max={bmax_cm.tolist()}",
            )

        # Exact FGosmosCoordinateSystem::UnrealToTrainingPosition: (X, -Z, -Y) * 0.01
        aabb_min_m = np.array([bmin_cm[0], -bmax_cm[2], -bmax_cm[1]], dtype=np.float64) * 0.01
        aabb_max_m = np.array([bmax_cm[0], -bmin_cm[2], -bmin_cm[1]], dtype=np.float64) * 0.01
        center_m = 0.5 * (aabb_min_m + aabb_max_m)
        half_extents_m = 0.5 * (aabb_max_m - aabb_min_m)
        radius_m = max(float(np.linalg.norm(half_extents_m)), 1e-4)

        norm_aabb_min = ((aabb_min_m - center_m) / radius_m).astype(np.float32)
        norm_aabb_max = ((aabb_max_m - center_m) / radius_m).astype(np.float32)

        return cls(
            aabb_min_cm=bmin_cm,
            aabb_max_cm=bmax_cm,
            aabb_min_m=aabb_min_m,
            aabb_max_m=aabb_max_m,
            center_m=center_m,
            radius_m=radius_m,
            norm_aabb_min=norm_aabb_min,
            norm_aabb_max=norm_aabb_max,
        )

    def normalize_positions(self, positions_m: np.ndarray) -> np.ndarray:
        arr = np.asarray(positions_m, dtype=np.float64)
        return ((arr - self.center_m[None, :]) / self.radius_m).astype(np.float32)

    def restore_positions(self, positions_norm: np.ndarray) -> np.ndarray:
        arr = np.asarray(positions_norm, dtype=np.float64)
        return (arr * self.radius_m + self.center_m[None, :]).astype(np.float32)

    def normalize_scales(self, scales_m: np.ndarray) -> np.ndarray:
        return (np.asarray(scales_m, dtype=np.float64) / self.radius_m).astype(np.float32)

    def restore_log_scales(self, log_scales_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(log_scales_norm, dtype=np.float64) + math.log(self.radius_m)).astype(np.float32)

    def normalize_w2c(self, w2c_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalize OpenCV W2C extrinsics (4x4) and return (w2c_norm, cam_pos_norm)."""
        w2c = np.asarray(w2c_m, dtype=np.float64)
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        cam_pos_m = -(R.T @ t)
        cam_pos_norm = (cam_pos_m - self.center_m) / self.radius_m
        t_norm = -(R @ cam_pos_norm)
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = R.astype(np.float32)
        out[:3, 3] = t_norm.astype(np.float32)
        return out, cam_pos_norm.astype(np.float32)


@dataclass(frozen=True)
class AssetInitialPoints:
    """Normalized initial point cloud loaded from optional initial_points.ply."""

    positions_norm: np.ndarray     # (N, 3) float32 normalized coordinates
    normals: np.ndarray            # (N, 3) float32 unit normals (zero if unavailable)
    encoded_srgb: np.ndarray       # (N, 3) float32 Display-sRGB color
    scales_norm: np.ndarray | None # (N,) float32 normalized scales or None if absent


@dataclass(frozen=True)
class AssetViewMeta:
    view_id: str
    split: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    fov_x_rad: float
    fov_y_rad: float
    world_to_camera_m: np.ndarray          # (4, 4) float32 training meters
    world_to_camera_norm: np.ndarray       # (4, 4) float32 normalized
    camera_position_norm: np.ndarray       # (3,) float32 normalized
    image_path: Path
    mask_path: Path | None
    depth_path: Path | None
    alpha_mode: str                        # "straight" or "premultiplied"


@dataclass
class AssetViewSample:
    meta: AssetViewMeta
    gt_premul_color: torch.Tensor          # (3, H, W) float32 (Display-sRGB for LDR, linear HDR for HDR)
    gt_alpha: torch.Tensor                 # (1, H, W) float32 continuous coverage alpha in [0, 1]
    depth_norm: torch.Tensor               # (1, H, W) float32 normalized depth (0.0 = no depth)
    w2c_t: torch.Tensor                    # (4, 4) float32 transposed for CUDA
    full_proj_t: torch.Tensor              # (4, 4) float32 transposed for CUDA
    campos: torch.Tensor                   # (3,) float32 normalized camera position
    tanfovx: float
    tanfovy: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    fg_bbox: tuple[int, int, int, int]     # (y0, y1, x0, x1) padded foreground bbox for exact SSIM
    fg_frac: float
    has_depth: bool
    view_index: int = -1


def make_asset_raster_settings(
    sample: AssetViewSample,
    bg_color: torch.Tensor,
    sh_degree: int = 0,
    antialiasing: bool = True,
    scale_modifier: float = 1.0,
) -> GaussianRasterizationSettings:
    return GaussianRasterizationSettings(
        image_height=sample.height,
        image_width=sample.width,
        tanfovx=sample.tanfovx,
        tanfovy=sample.tanfovy,
        bg=bg_color,
        scale_modifier=scale_modifier,
        viewmatrix=sample.w2c_t,
        projmatrix=sample.full_proj_t,
        sh_degree=int(sh_degree),
        campos=sample.campos,
        prefiltered=False,
        debug=False,
        antialiasing=antialiasing,
        transmittance_early_out=True,
    )


def encode_depth_png_16bit(depth_m: np.ndarray, near_m: float, far_m: float) -> np.ndarray:
    """Encode metric depth (0 = no depth, >0 linearly mapped [near_m, far_m] -> 1..65535)."""
    if not (math.isfinite(near_m) and math.isfinite(far_m) and 0.0 < near_m < far_m):
        raise ValueError(f"Invalid depth_range_m: near_m={near_m}, far_m={far_m}")
    d = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    t = np.clip((d - near_m) / (far_m - near_m), 0.0, 1.0)
    q = np.rint(1.0 + t * 65534.0).astype(np.uint16)
    return np.where(valid, q, np.uint16(0))


def decode_depth_png_16bit(path: Path, near_m: float, far_m: float, expected_hw: tuple[int, int]) -> np.ndarray:
    """Decode 16-bit grayscale depth PNG: 0 = no depth (0.0 m); 1..65535 -> [near_m, far_m] meters."""
    if not path.is_file():
        raise ContractError("missing_depth_file", f"Missing depth file: {path}")
    with Image.open(path) as im:
        raw = np.array(im, dtype=np.int32, copy=True)
    if raw.ndim != 2 or raw.shape != expected_hw:
        raise ContractError(
            "invalid_depth_shape",
            f"Depth PNG {path} shape {raw.shape} does not match expected {expected_hw}",
        )
    if int(raw.min()) < 0 or int(raw.max()) > 65535:
        raise ContractError("invalid_depth_range", f"Depth PNG {path} has values outside 0..65535")
    valid = raw > 0
    if not np.any(valid):
        return np.zeros(expected_hw, dtype=np.float32)
    t = (raw.astype(np.float64) - 1.0) / 65534.0
    depth_m = np.where(valid, near_m + t * (far_m - near_m), 0.0)
    return np.ascontiguousarray(depth_m.astype(np.float32))


def _load_exr_rgba(path: Path, expected_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Load HDR float16/float32 RGBA EXR via OpenEXR. Returns (rgb_hw3_f32, alpha_hw_f32)."""
    if not path.is_file():
        raise ContractError("missing_image_file", f"Missing EXR image file: {path}")
    with OpenEXR.File(str(path)) as infile:
        channels = infile.channels()
        if "RGBA" in channels:
            rgba = np.asarray(channels["RGBA"].pixels, dtype=np.float32)
            if rgba.ndim != 3 or rgba.shape[2] < 4:
                raise ContractError("invalid_exr_channels", f"EXR {path} RGBA channel shape invalid: {rgba.shape}")
            rgb = rgba[..., :3]
            alpha = rgba[..., 3]
        elif {"R", "G", "B", "A"}.issubset(channels.keys()):
            rgb = np.stack(
                [
                    np.asarray(channels["R"].pixels, dtype=np.float32),
                    np.asarray(channels["G"].pixels, dtype=np.float32),
                    np.asarray(channels["B"].pixels, dtype=np.float32),
                ],
                axis=-1,
            )
            alpha = np.asarray(channels["A"].pixels, dtype=np.float32)
        elif "RGB" in channels and "A" in channels:
            rgb = np.asarray(channels["RGB"].pixels, dtype=np.float32)[..., :3]
            alpha = np.asarray(channels["A"].pixels, dtype=np.float32)
        else:
            raise ContractError(
                "invalid_exr_channels",
                f"EXR {path} must contain RGBA channels, found: {sorted(channels.keys())}",
            )

    if rgb.shape[:2] != expected_hw or alpha.shape != expected_hw:
        raise ContractError(
            "invalid_image_shape",
            f"EXR {path} shape {rgb.shape[:2]} does not match expected {expected_hw}",
        )
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=65000.0, neginf=0.0)
    alpha = np.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0)
    return np.maximum(rgb, 0.0).astype(np.float32), np.clip(alpha, 0.0, 1.0).astype(np.float32)


def load_asset_image_and_alpha(
    image_path: Path,
    mask_path: Path | None,
    color_domain: str,
    alpha_mode: str,
    expected_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Load LDR PNG / LDR JPEG+Mask / HDR EXR and return (premul_color_chw_f32, alpha_hw_f32)."""
    if not image_path.is_file():
        raise ContractError("missing_image_file", f"Missing image file: {image_path}")

    suffix = image_path.suffix.lower()
    if suffix == ".exr":
        if color_domain != "HDR":
            raise ContractError(
                "color_domain_mismatch",
                f"EXR image {image_path} requires color_domain='HDR', got '{color_domain}'",
            )
        rgb, alpha = _load_exr_rgba(image_path, expected_hw)
        if mask_path is not None and mask_path.is_file():
            with Image.open(mask_path) as m_im:
                alpha = np.array(m_im.convert("L"), dtype=np.float32, copy=True) / 255.0
            if alpha.shape != expected_hw:
                raise ContractError("invalid_mask_shape", f"Mask {mask_path} shape mismatch")
    elif suffix in (".jpg", ".jpeg"):
        if color_domain != "LDR":
            raise ContractError(
                "color_domain_mismatch",
                f"JPEG image {image_path} requires color_domain='LDR', got '{color_domain}'",
            )
        if mask_path is None or not mask_path.is_file():
            raise ContractError(
                "missing_mask_file",
                f"JPEG view {image_path} requires an accompanying 8-bit coverage mask PNG",
            )
        with Image.open(image_path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.float32, copy=True) / 255.0
        with Image.open(mask_path) as m_im:
            alpha = np.array(m_im.convert("L"), dtype=np.float32, copy=True) / 255.0
        if rgb.shape[:2] != expected_hw:
            raise ContractError("invalid_image_shape", f"JPEG {image_path} shape {rgb.shape[:2]} != {expected_hw}")
        if alpha.shape != expected_hw:
            raise ContractError("invalid_mask_shape", f"Mask {mask_path} shape {alpha.shape} != {expected_hw}")
    elif suffix == ".png":
        if color_domain != "LDR":
            raise ContractError(
                "color_domain_mismatch",
                f"PNG image {image_path} requires color_domain='LDR', got '{color_domain}'",
            )
        with Image.open(image_path) as im:
            has_alpha = "A" in im.getbands()
            if has_alpha:
                rgba = np.array(im.convert("RGBA"), dtype=np.float32, copy=True) / 255.0
                rgb = rgba[..., :3]
                alpha = rgba[..., 3]
            elif mask_path is not None and mask_path.is_file():
                rgb = np.array(im.convert("RGB"), dtype=np.float32, copy=True) / 255.0
                with Image.open(mask_path) as m_im:
                    alpha = np.array(m_im.convert("L"), dtype=np.float32, copy=True) / 255.0
            else:
                raise ContractError(
                    "missing_alpha_channel",
                    f"PNG image {image_path} has no alpha channel and no mask_file was provided",
                )
        if rgb.shape[:2] != expected_hw or alpha.shape != expected_hw:
            raise ContractError("invalid_image_shape", f"PNG {image_path} shape mismatch vs {expected_hw}")
    else:
        raise ContractError("unsupported_image_format", f"Unsupported image extension '{suffix}' for {image_path}")

    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    if alpha_mode == "straight":
        premul_rgb = rgb * alpha[..., None]
    else:
        premul_rgb = rgb
    premul_chw = np.ascontiguousarray(premul_rgb.transpose(2, 0, 1).astype(np.float32))
    return premul_chw, np.ascontiguousarray(alpha)


def _compute_alpha_bbox(alpha_hw: np.ndarray, pad: int = 10) -> tuple[tuple[int, int, int, int], float]:
    h, w = alpha_hw.shape
    fg = alpha_hw > 0.002
    cnt = int(np.count_nonzero(fg))
    if cnt == 0:
        return (0, h, 0, w), 0.0
    ys = np.any(fg, axis=1)
    xs = np.any(fg, axis=0)
    y_idx = np.nonzero(ys)[0]
    x_idx = np.nonzero(xs)[0]
    y0 = max(0, int(y_idx[0]) - pad)
    y1 = min(h, int(y_idx[-1]) + 1 + pad)
    x0 = max(0, int(x_idx[0]) - pad)
    x1 = min(w, int(x_idx[-1]) + 1 + pad)
    return (y0, y1, x0, x1), float(cnt) / float(max(h * w, 1))


def _scale_bbox(bbox: tuple[int, int, int, int], h: int, w: int, div: int, pad: int = 10) -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = bbox
    if y1 <= y0 or x1 <= x0:
        return (0, 0, 0, 0)
    hs, ws = h // div, w // div
    return (
        max(0, (y0 // div) - pad),
        min(hs, (y1 + div - 1) // div + pad),
        max(0, (x0 // div) - pad),
        min(ws, (x1 + div - 1) // div + pad),
    )


def load_optional_initial_points_ply(
    path: Path | None,
    normalization: AssetNormalization,
) -> AssetInitialPoints | None:
    """Load optional initial_points.ply; return None cleanly when absent or 0 vertices."""
    if path is None or not path.is_file():
        return None
    if path.stat().st_size == 0:
        return None
    with path.open("rb") as fp:
        ply = PlyData.read(fp, mmap=False)
    if "vertex" not in ply:
        return None
    v = ply["vertex"].data
    n = len(v)
    if n == 0:
        return None
    names = set(v.dtype.names or ())
    for req in ("x", "y", "z"):
        if req not in names:
            raise ContractError("invalid_initial_points", f"initial_points.ply missing property '{req}'")

    positions_m = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float64)
    finite = np.all(np.isfinite(positions_m), axis=-1)
    if not np.any(finite):
        return None
    positions_m = positions_m[finite]
    n_valid = int(positions_m.shape[0])

    if {"nx", "ny", "nz"}.issubset(names):
        normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=-1).astype(np.float32)[finite]
        normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        normals = np.zeros((n_valid, 3), dtype=np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)[finite]
        encoded_srgb = np.maximum(SH_C0 * f_dc + 0.5, 0.0).astype(np.float32)
    elif {"r", "g", "b"}.issubset(names):
        lin_rgb = np.stack([v["r"], v["g"], v["b"]], axis=-1).astype(np.float32)[finite]
        encoded_srgb = extended_srgb_oetf_np(np.clip(np.nan_to_num(lin_rgb, nan=0.0), 0.0, 64.0))
    elif {"red", "green", "blue"}.issubset(names):
        raw_rgb = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32)[finite]
        encoded_srgb = np.clip(raw_rgb / 255.0, 0.0, 1.0).astype(np.float32)
    else:
        encoded_srgb = np.full((n_valid, 3), 0.5, dtype=np.float32)

    if "scale" in names:
        scales_m = np.asarray(v["scale"], dtype=np.float32)[finite]
        scales_m = np.where(np.isfinite(scales_m) & (scales_m > 0.0), scales_m, 0.0)
        scales_norm = normalization.normalize_scales(scales_m) if np.all(scales_m > 0.0) else None
    else:
        scales_norm = None

    return AssetInitialPoints(
        positions_norm=normalization.normalize_positions(positions_m),
        normals=normals,
        encoded_srgb=encoded_srgb,
        scales_norm=scales_norm,
    )


def _resolve_relative_path(root: Path, rel: str) -> Path:
    candidate = (root / rel).resolve()
    root_resolved = root.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as err:
        raise ContractError("path_escape", f"Dataset path escapes root: {rel}") from err
    return candidate


class AssetDataset:
    """Strict loader and validator for compact gosmos-asset-capture/v1 datasets."""

    def __init__(self, root: Path):
        self.root = Path(root)
        dataset_json_path = self.root / "dataset.json"
        if not dataset_json_path.is_file():
            raise ContractError("missing_dataset_json", f"Missing dataset.json in {self.root}")

        try:
            self.metadata: dict[str, Any] = json.loads(dataset_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            raise ContractError("invalid_dataset_json", f"Failed to parse dataset.json: {err}") from err

        if not isinstance(self.metadata, dict):
            raise ContractError("invalid_dataset_json", "dataset.json root must be a JSON object")

        schema = self.metadata.get("schema")
        if schema != ASSET_DATASET_SCHEMA:
            raise ContractError(
                "invalid_schema",
                f"Unsupported asset dataset schema '{schema}'; expected '{ASSET_DATASET_SCHEMA}'",
            )

        self.source_asset_path = str(self.metadata.get("source_asset_path", "")).strip()
        if not self.source_asset_path:
            raise ContractError("missing_source_asset_path", "dataset.json missing non-empty source_asset_path")

        self.color_domain = str(self.metadata.get("color_domain", ""))
        if self.color_domain not in VALID_COLOR_DOMAINS:
            raise ContractError(
                "invalid_color_domain",
                f"color_domain must be one of {VALID_COLOR_DOMAINS}, got '{self.color_domain}'",
            )

        self.effects: dict[str, bool] = {}
        raw_effects = self.metadata.get("effects")
        if raw_effects is not None:
            if not isinstance(raw_effects, dict):
                raise ContractError("invalid_effects", "dataset.json 'effects' must be an object")
            for k, v in raw_effects.items():
                if not isinstance(v, bool):
                    raise ContractError("invalid_effects", f"Effect flag '{k}' must be a boolean")
                self.effects[str(k)] = v

        raw_sh = self.metadata.get("effective_sh_degree")
        if isinstance(raw_sh, bool) or not isinstance(raw_sh, int) or raw_sh not in VALID_SH_DEGREES:
            raise ContractError(
                "invalid_sh_degree",
                f"effective_sh_degree must be 0 or 3, got {raw_sh!r}",
            )
        self.effective_sh_degree: int = raw_sh
        if "specular" in self.effects or "reflections" in self.effects:
            expected_sh = 3 if (self.effects.get("specular", False) or self.effects.get("reflections", False)) else 0
            if self.effective_sh_degree != expected_sh:
                raise ContractError(
                    "inconsistent_sh_degree",
                    f"effective_sh_degree={self.effective_sh_degree} contradicts effects "
                    f"(specular={self.effects.get('specular', False)}, reflections={self.effects.get('reflections', False)})",
                )

        bounds_node = self.metadata.get("asset_bounds_cm")
        if not isinstance(bounds_node, dict) or "min" not in bounds_node or "max" not in bounds_node:
            raise ContractError("invalid_bounds", "dataset.json missing asset_bounds_cm.min/max")
        self.normalization = AssetNormalization.from_asset_bounds_cm(
            bounds_node["min"], bounds_node["max"]
        )

        depth_node = self.metadata.get("depth_range_m")
        if not isinstance(depth_node, dict) or "near_m" not in depth_node or "far_m" not in depth_node:
            raise ContractError("invalid_depth_range", "dataset.json missing depth_range_m.near_m/far_m")
        self.depth_near_m = float(depth_node["near_m"])
        self.depth_far_m = float(depth_node["far_m"])
        if not (
            math.isfinite(self.depth_near_m)
            and math.isfinite(self.depth_far_m)
            and 0.0 < self.depth_near_m < self.depth_far_m
        ):
            raise ContractError(
                "invalid_depth_range",
                f"Invalid depth_range_m: near_m={self.depth_near_m}, far_m={self.depth_far_m}",
            )

        global_alpha_mode = self.metadata.get("alpha_mode")
        if global_alpha_mode is not None and global_alpha_mode not in VALID_ALPHA_MODES:
            raise ContractError(
                "invalid_alpha_mode",
                f"alpha_mode must be one of {VALID_ALPHA_MODES}, got '{global_alpha_mode}'",
            )

        cameras = self.metadata.get("cameras")
        if not isinstance(cameras, list) or not cameras:
            raise ContractError("missing_cameras", "dataset.json must contain a non-empty 'cameras' list")

        self.views: list[AssetViewMeta] = []
        for idx, entry in enumerate(cameras):
            if not isinstance(entry, dict):
                raise ContractError("invalid_camera", f"Camera entry {idx} must be an object")
            view_id = str(entry.get("id", f"{idx:04d}"))
            width = int(entry["width"])
            height = int(entry["height"])
            if width <= 0 or height <= 0:
                raise ContractError("invalid_camera", f"Camera {view_id} has invalid resolution {width}x{height}")
            fx = float(entry["fx"])
            fy = float(entry["fy"])
            cx = float(entry["cx"])
            cy = float(entry["cy"])
            if not all(math.isfinite(x) for x in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
                raise ContractError("invalid_camera", f"Camera {view_id} has invalid intrinsics")
            fov_x_rad = float(entry["fov_x_rad"]) if "fov_x_rad" in entry else 2.0 * math.atan(width / (2.0 * fx))
            fov_y_rad = float(entry["fov_y_rad"]) if "fov_y_rad" in entry else 2.0 * math.atan(height / (2.0 * fy))

            w2c_m = np.asarray(entry["world_to_camera"], dtype=np.float32)
            if w2c_m.shape != (4, 4) or not np.all(np.isfinite(w2c_m)):
                raise ContractError("invalid_camera", f"Camera {view_id} world_to_camera must be a finite 4x4 matrix")
            w2c_norm, cam_pos_norm = self.normalization.normalize_w2c(w2c_m)

            image_rel = entry.get("image_file")
            if not isinstance(image_rel, str) or not image_rel:
                raise ContractError("invalid_camera", f"Camera {view_id} missing image_file")
            image_path = _resolve_relative_path(self.root, image_rel)
            if not image_path.is_file():
                raise ContractError("missing_image_file", f"Camera {view_id} image missing: {image_path}")

            mask_rel = entry.get("mask_file")
            mask_path = _resolve_relative_path(self.root, mask_rel) if mask_rel else None
            if mask_path is not None and not mask_path.is_file():
                raise ContractError("missing_mask_file", f"Camera {view_id} mask missing: {mask_path}")

            depth_rel = entry.get("depth_file")
            depth_path = _resolve_relative_path(self.root, depth_rel) if depth_rel else None
            if depth_path is not None and not depth_path.is_file():
                raise ContractError("missing_depth_file", f"Camera {view_id} depth missing: {depth_path}")

            suffix = image_path.suffix.lower()
            if global_alpha_mode is not None:
                alpha_mode = str(global_alpha_mode)
            elif suffix == ".png":
                alpha_mode = "straight"
            else:
                alpha_mode = "premultiplied"

            self.views.append(
                AssetViewMeta(
                    view_id=view_id,
                    split=str(entry.get("split", "train")),
                    width=width,
                    height=height,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    fov_x_rad=fov_x_rad,
                    fov_y_rad=fov_y_rad,
                    world_to_camera_m=w2c_m,
                    world_to_camera_norm=w2c_norm,
                    camera_position_norm=cam_pos_norm,
                    image_path=image_path,
                    mask_path=mask_path,
                    depth_path=depth_path,
                    alpha_mode=alpha_mode,
                )
            )

        init_rel = self.metadata.get("initial_points_file", "initial_points.ply")
        self.initial_points_path: Path | None = (
            _resolve_relative_path(self.root, str(init_rel)) if init_rel else None
        )

        self.train_views = [v for v in self.views if v.split == "train"] or list(self.views)
        self.val_views = [v for v in self.views if v.split in ("val", "holdout")]

        # Scale-invariant normalized projection clipping planes
        cam_dists = [float(np.linalg.norm(v.camera_position_norm)) for v in self.views]
        self.znear_norm = max(1e-3, min(0.02, 0.5 * (self.depth_near_m / self.normalization.radius_m)))
        self.zfar_norm = max(100.0, max(cam_dists) * 4.0, (self.depth_far_m / self.normalization.radius_m) * 2.0)

    def load_initial_points(self) -> AssetInitialPoints | None:
        return load_optional_initial_points_ply(self.initial_points_path, self.normalization)


@torch.no_grad()
def _downsample_asset_2x2_gpu(
    color_chw: torch.Tensor,
    alpha_1hw: torch.Tensor,
    depth_1hw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-side 2x2 box downsampling for premultiplied color, continuous alpha, and conservative depth."""
    _, h, w = color_chw.shape
    h2, w2 = h // 2, w // 2
    c_half = color_chw[:, : h2 * 2, : w2 * 2].view(3, h2, 2, w2, 2).mean(dim=(2, 4)).contiguous()
    a_half = alpha_1hw[:, : h2 * 2, : w2 * 2].view(1, h2, 2, w2, 2).mean(dim=(2, 4)).contiguous()

    d = depth_1hw[0, : h2 * 2, : w2 * 2].view(h2, 2, w2, 2).permute(0, 2, 1, 3).reshape(h2, w2, 4)
    d_min = d.amin(dim=-1)
    d_max = d.amax(dim=-1)
    d_med = (d.sum(dim=-1) - d_min - d_max) * 0.5
    smooth = (d_min > 0.0) & ((d_max - d_min) < 0.04 * torch.clamp(d_med, min=1e-3))
    d_half = torch.where(smooth, d_med, torch.zeros_like(d_med)).unsqueeze(0).contiguous()
    return c_half, a_half, d_half


@dataclass
class _CachedAssetEntry:
    meta: AssetViewMeta
    color_full_fp16: torch.Tensor      # pinned CPU (3, H, W) fp16 (premul sRGB or premul linear HDR)
    alpha_full_fp16: torch.Tensor      # pinned CPU (1, H, W) fp16
    depth_full_fp32: torch.Tensor      # pinned CPU (1, H, W) fp32 normalized depth (0 = no depth)
    fg_bbox_full: tuple[int, int, int, int]
    fg_bbox_half: tuple[int, int, int, int]
    fg_frac: float
    has_depth: bool
    w2c_t_gpu: torch.Tensor
    full_proj_t_gpu: torch.Tensor
    campos_gpu: torch.Tensor
    tanfovx: float
    tanfovy: float


class CachedAssetViewStore:
    """Host-RAM pinned view cache with GPU-side on-the-fly downsampling (zero disk pyramids)."""

    def __init__(
        self,
        dataset: AssetDataset,
        views: list[AssetViewMeta],
        device: torch.device,
        seed: int = 42,
        num_workers: int = 8,
    ):
        if not views:
            raise ContractError("missing_cameras", "CachedAssetViewStore requires at least one view")
        self.dataset = dataset
        self.device = device
        self.views = list(views)
        self._rng = np.random.default_rng(seed)
        self._use_cuda = device.type == "cuda"
        n_views = len(self.views)

        res_groups: dict[tuple[int, int], list[int]] = {}
        for idx, v in enumerate(self.views):
            res_groups.setdefault((v.height, v.width), []).append(idx)

        self._bucket_pools: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        bucket_np: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        slot_of_view: list[tuple[tuple[int, int], int]] = [((0, 0), 0)] * n_views
        for res, idxs in res_groups.items():
            bh, bw = res
            cnt = len(idxs)
            cp = torch.empty((cnt, 3, bh, bw), dtype=torch.float16, pin_memory=self._use_cuda)
            ap = torch.empty((cnt, 1, bh, bw), dtype=torch.float16, pin_memory=self._use_cuda)
            dp = torch.empty((cnt, 1, bh, bw), dtype=torch.float32, pin_memory=self._use_cuda)
            self._bucket_pools[res] = (cp, ap, dp)
            bucket_np[res] = (cp.numpy(), ap.numpy(), dp.numpy())
            for slot, v_idx in enumerate(idxs):
                slot_of_view[v_idx] = (res, slot)

        inv_radius = 1.0 / dataset.normalization.radius_m

        def _load_one(idx_meta: tuple[int, AssetViewMeta]) -> _CachedAssetEntry:
            idx, meta = idx_meta
            expected_hw = (meta.height, meta.width)
            premul_chw, alpha_hw = load_asset_image_and_alpha(
                image_path=meta.image_path,
                mask_path=meta.mask_path,
                color_domain=dataset.color_domain,
                alpha_mode=meta.alpha_mode,
                expected_hw=expected_hw,
            )
            if meta.depth_path is not None:
                depth_m = decode_depth_png_16bit(
                    meta.depth_path,
                    near_m=dataset.depth_near_m,
                    far_m=dataset.depth_far_m,
                    expected_hw=expected_hw,
                )
                depth_norm = (depth_m * inv_radius).astype(np.float32)
            else:
                depth_norm = np.zeros(expected_hw, dtype=np.float32)

            has_depth = bool(np.any(depth_norm > 0.0))
            bbox_full, fg_frac = _compute_alpha_bbox(alpha_hw, pad=10)
            bbox_half = _scale_bbox(bbox_full, meta.height, meta.width, div=2, pad=10)

            res, slot = slot_of_view[idx]
            cp_np, ap_np, dp_np = bucket_np[res]
            cp_t, ap_t, dp_t = self._bucket_pools[res]
            cp_np[slot] = np.clip(premul_chw, 0.0, 65000.0).astype(np.float16)
            ap_np[slot, 0] = alpha_hw.astype(np.float16)
            dp_np[slot, 0] = depth_norm

            tan_x = math.tan(meta.fov_x_rad * 0.5)
            tan_y = math.tan(meta.fov_y_rad * 0.5)
            P = build_projection_matrix(tan_x, tan_y, znear=dataset.znear_norm, zfar=dataset.zfar_norm)
            w2c = meta.world_to_camera_norm

            return _CachedAssetEntry(
                meta=meta,
                color_full_fp16=cp_t[slot],
                alpha_full_fp16=ap_t[slot],
                depth_full_fp32=dp_t[slot],
                fg_bbox_full=bbox_full,
                fg_bbox_half=bbox_half,
                fg_frac=fg_frac,
                has_depth=has_depth,
                w2c_t_gpu=torch.from_numpy(np.ascontiguousarray(w2c.T)).to(device=device, dtype=torch.float32),
                full_proj_t_gpu=torch.from_numpy(np.ascontiguousarray((P @ w2c).T)).to(device=device, dtype=torch.float32),
                campos_gpu=torch.from_numpy(np.ascontiguousarray(meta.camera_position_norm)).to(device=device, dtype=torch.float32),
                tanfovx=tan_x,
                tanfovy=tan_y,
            )

        with ThreadPoolExecutor(max_workers=min(num_workers, n_views)) as pool:
            self.entries: list[_CachedAssetEntry] = list(pool.map(_load_one, enumerate(self.views)))

        self.any_view_has_depth = any(e.has_depth for e in self.entries)
        self.view_error_ema = np.ones((len(self.entries),), dtype=np.float64)
        self._uniform_order: list[int] = []
        self._uniform_pos = 0
        self._error_draws_left = 0
        self._epochs_completed = 0
        self._refill_uniform()

    def estimate_mean_foreground_srgb(self) -> np.ndarray:
        """Compute mean unpremultiplied Display-sRGB color across foreground pixels for AABB init."""
        acc_c = np.zeros((3,), dtype=np.float64)
        acc_a = 0.0
        for e in self.entries[: min(16, len(self.entries))]:
            c = e.color_full_fp16.numpy().astype(np.float64)
            a = e.alpha_full_fp16.numpy()[0].astype(np.float64)
            fg = a > 0.05
            if not np.any(fg):
                continue
            c_fg = c[:, fg] / np.maximum(a[fg], 1e-4)[None, :]
            if self.dataset.color_domain == "HDR":
                c_fg = extended_srgb_oetf_np(np.maximum(c_fg, 0.0)).astype(np.float64)
            acc_c += c_fg.sum(axis=1)
            acc_a += float(fg.sum())
        if acc_a <= 0.0:
            return np.array([0.5, 0.5, 0.5], dtype=np.float32)
        return np.clip(acc_c / acc_a, 0.05, 1.5).astype(np.float32)

    def _refill_uniform(self) -> None:
        self._uniform_order = [int(i) for i in self._rng.permutation(len(self.entries))]
        self._uniform_pos = 0

    def update_view_errors_batch(self, normalized_errors: np.ndarray, visited_mask: np.ndarray) -> None:
        valid = visited_mask & np.isfinite(normalized_errors)
        if np.any(valid):
            self.view_error_ema[valid] = (
                0.7 * self.view_error_ema[valid]
                + 0.3 * np.maximum(normalized_errors[valid], 1e-4)
            )

    def get_view(self, index: int, scale_level: int = 0) -> AssetViewSample:
        e = self.entries[index]
        nb = self._use_cuda
        color = e.color_full_fp16.to(self.device, non_blocking=nb).to(torch.float32)
        alpha = e.alpha_full_fp16.to(self.device, non_blocking=nb).to(torch.float32)
        depth = e.depth_full_fp32.to(self.device, non_blocking=nb)

        if scale_level >= 1 and e.meta.width >= 32 and e.meta.height >= 32:
            color, alpha, depth = _downsample_asset_2x2_gpu(color, alpha, depth)
            w, h = e.meta.width // 2, e.meta.height // 2
            fx, fy, cx, cy = e.meta.fx * 0.5, e.meta.fy * 0.5, e.meta.cx * 0.5, e.meta.cy * 0.5
            bbox = e.fg_bbox_half
        else:
            w, h = e.meta.width, e.meta.height
            fx, fy, cx, cy = e.meta.fx, e.meta.fy, e.meta.cx, e.meta.cy
            bbox = e.fg_bbox_full

        return AssetViewSample(
            meta=e.meta,
            gt_premul_color=color,
            gt_alpha=alpha,
            depth_norm=depth,
            w2c_t=e.w2c_t_gpu,
            full_proj_t=e.full_proj_t_gpu,
            campos=e.campos_gpu,
            tanfovx=e.tanfovx,
            tanfovy=e.tanfovy,
            width=w,
            height=h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            fg_bbox=bbox,
            fg_frac=e.fg_frac,
            has_depth=e.has_depth,
            view_index=index,
        )

    def next_view(self, scale_level: int = 0, enable_error_weighting: bool = True) -> tuple[AssetViewSample, bool]:
        """Return (sample, completed_full_uniform_sweep)."""
        completed_sweep = False
        if self._error_draws_left > 0 and enable_error_weighting:
            self._error_draws_left -= 1
            mean_err = max(float(np.mean(self.view_error_ema)), 1e-6)
            weights = np.clip(self.view_error_ema ** 0.85, 0.25 * (mean_err ** 0.85), 5.0 * (mean_err ** 0.85))
            probs = weights / weights.sum()
            idx = int(self._rng.choice(len(self.entries), p=probs))
            return self.get_view(idx, scale_level=scale_level), False

        idx = self._uniform_order[self._uniform_pos]
        self._uniform_pos += 1
        if self._uniform_pos >= len(self._uniform_order):
            self._epochs_completed += 1
            completed_sweep = True
            self._refill_uniform()
            if enable_error_weighting and self._epochs_completed >= 2:
                self._error_draws_left = max(1, len(self.entries) // 4)
        return self.get_view(idx, scale_level=scale_level), completed_sweep
