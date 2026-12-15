from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from plyfile import PlyData
import torch

_RASTER_ROOT = Path(__file__).resolve().parents[2] / "submodules" / "diff-gaussian-rasterization"
if str(_RASTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_RASTER_ROOT))

from diff_gaussian_rasterization import GaussianRasterizationSettings
from .color import extended_srgb_oetf_np

URBAN_CAPTURE_SCHEMA = "gosmos-urban-capture/v3"
URBAN_CAMERAS_SCHEMA = "gosmos-urban-cameras/v3"

MASK_FRONT_OCCLUDED_IGNORE = 0
MASK_FREE_SPACE_THROUGH_TILE = 1
MASK_INSIDE_TILE_TARGET = 2


@dataclass(frozen=True)
class InitialPointCloud:
    positions: np.ndarray  # (N, 3) float32 training meters
    normals: np.ndarray    # (N, 3) float32 unit normals in training space
    linear_rgb: np.ndarray # (N, 3) float32 linear RGB * global_exposure_gain
    scales: np.ndarray     # (N,) float32 tangential radius meters


@dataclass(frozen=True)
class UrbanViewMeta:
    view_id: str
    split: str
    tier: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    fov_x_rad: float
    fov_y_rad: float
    world_to_camera: np.ndarray
    camera_position_training_m: np.ndarray
    rgb_path: Path
    depth_path: Path
    mask_path: Path
    normal_path: Path | None
    vt_warmup_frames: int
    vt_pending_after_warmup: int


@dataclass
class UrbanViewSample:
    meta: UrbanViewMeta
    rgb_linear: torch.Tensor | None      # (3, H, W) float32 (only needed for eval/legacy callers)
    gt_srgb: torch.Tensor                # (3, H, W) float32 on device
    depth_m: torch.Tensor                # (1, H, W) float32 on device
    gt_log_depth: torch.Tensor           # (1, H, W) float32 on device
    mask_u8: torch.Tensor                # (1, H, W) uint8 on device
    normal: torch.Tensor | None          # (3, H, W) float32 loaded lazily when needed
    w2c_t: torch.Tensor                  # (4, 4) float32 transposed for CUDA
    full_proj_t: torch.Tensor            # (4, 4) float32 transposed for CUDA
    campos: torch.Tensor                 # (3,) float32 on device
    tanfovx: float
    tanfovy: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    target_bbox: tuple[int, int, int, int]  # (y0, y1, x0, x1) padded 6px for exact bbox SSIM
    target_frac: float
    view_index: int = -1


def build_projection_matrix(
    tan_half_x: float,
    tan_half_y: float,
    znear: float = 0.05,
    zfar: float = 1000.0,
) -> np.ndarray:
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 1.0 / tan_half_x
    P[1, 1] = 1.0 / tan_half_y
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P


def make_raster_settings(
    sample: UrbanViewSample,
    bg_color: torch.Tensor,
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
        sh_degree=0,
        campos=sample.campos,
        prefiltered=False,
        debug=False,
        antialiasing=antialiasing,
        transmittance_early_out=True,
    )


def _compute_padded_bbox(mask_hw: np.ndarray, pad: int = 10) -> tuple[tuple[int, int, int, int], float]:
    h, w = mask_hw.shape
    tgt = mask_hw == MASK_INSIDE_TILE_TARGET
    cnt = int(np.count_nonzero(tgt))
    if cnt == 0:
        return (0, 0, 0, 0), 0.0
    ys = np.any(tgt, axis=1)
    xs = np.any(tgt, axis=0)
    y_idx = np.nonzero(ys)[0]
    x_idx = np.nonzero(xs)[0]
    y0 = max(0, int(y_idx[0]) - pad)
    y1 = min(h, int(y_idx[-1]) + 1 + pad)
    x0 = max(0, int(x_idx[0]) - pad)
    x1 = min(w, int(x_idx[-1]) + 1 + pad)
    return (y0, y1, x0, x1), float(cnt) / float(max(h * w, 1))


def _downsample_2x2_conservative(
    srgb_chw: np.ndarray,
    depth_hw: np.ndarray,
    mask_hw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x2 downsampling with strict conservative mask pooling & depth-jump gating."""
    _, h, w = srgb_chw.shape
    h2, w2 = h // 2, w // 2
    s = srgb_chw[:, : h2 * 2, : w2 * 2].reshape(3, h2, 2, w2, 2)
    srgb_half = s.mean(axis=(2, 4)).astype(np.float16)

    m = mask_hw[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    all_target = np.all(m == MASK_INSIDE_TILE_TARGET, axis=(1, 3))
    all_free = np.all(m == MASK_FREE_SPACE_THROUGH_TILE, axis=(1, 3))
    mask_half = np.zeros((h2, w2), dtype=np.uint8)
    mask_half[all_free] = MASK_FREE_SPACE_THROUGH_TILE
    mask_half[all_target] = MASK_INSIDE_TILE_TARGET

    d = depth_hw[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    d_flat = d.transpose(0, 2, 1, 3).reshape(h2, w2, 4)
    d_min = d_flat.min(axis=-1)
    d_max = d_flat.max(axis=-1)
    d_med = ((d_flat.sum(axis=-1) - d_min - d_max) * 0.5).astype(np.float32)
    smooth = (d_min > 0.05) & ((d_max - d_min) < 0.04 * np.maximum(d_med, 0.1))
    depth_half = np.where(all_target & smooth, d_med, 0.0).astype(np.float32)
    return np.ascontiguousarray(srgb_half), np.ascontiguousarray(depth_half), np.ascontiguousarray(mask_half)


def _read_aabb(node: dict[str, Any], name: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(node, dict) or "min" not in node or "max" not in node:
        raise ValueError(f"Invalid AABB object for {name}")
    bmin = np.asarray(node["min"], dtype=np.float32)
    bmax = np.asarray(node["max"], dtype=np.float32)
    if bmin.shape != (3,) or bmax.shape != (3,) or np.any(bmax <= bmin):
        raise ValueError(f"Degenerate AABB for {name}: min={bmin}, max={bmax}")
    return bmin, bmax


def load_initial_points_ply(path: Path) -> InitialPointCloud:
    if not path.is_file():
        raise FileNotFoundError(f"Missing initial_points.ply: {path}")
    with path.open("rb") as fp:
        ply = PlyData.read(fp, mmap=False)
    if "vertex" not in ply:
        raise ValueError(f"initial_points.ply missing vertex element: {path}")
    v = ply["vertex"].data
    names = set(v.dtype.names or ())
    for req in ("x", "y", "z"):
        if req not in names:
            raise ValueError(f"initial_points.ply missing property '{req}'")
    n = len(v)
    positions = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if {"nx", "ny", "nz"}.issubset(names):
        normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=-1).astype(np.float32)
    else:
        normals = np.zeros((n, 3), dtype=np.float32)
    if {"r", "g", "b"}.issubset(names):
        linear_rgb = np.stack([v["r"], v["g"], v["b"]], axis=-1).astype(np.float32)
    elif {"red", "green", "blue"}.issubset(names):
        linear_rgb = (
            np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32) / 255.0
        )
    else:
        raise ValueError("initial_points.ply must contain float r,g,b linear color channels")
    if "scale" in names:
        scales = np.asarray(v["scale"], dtype=np.float32)
    else:
        scales = np.full((n,), 0.025, dtype=np.float32)
    return InitialPointCloud(
        positions=positions,
        normals=normals,
        linear_rgb=np.clip(linear_rgb, 0.0, 64.0),
        scales=np.clip(scales, 0.002, 0.50),
    )


class UrbanTileDataset:
    """Strict loader for gosmos-urban-capture/v3 datasets (no v1/v2 fallback)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        cameras_path = self.root / "cameras.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.root}")
        if not cameras_path.is_file():
            raise FileNotFoundError(f"Missing cameras.json in {self.root}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != URBAN_CAPTURE_SCHEMA:
            raise ValueError(
                f"Unsupported dataset schema '{self.manifest.get('schema')}'; "
                f"expected '{URBAN_CAPTURE_SCHEMA}'"
            )

        self.tile_id: str = str(self.manifest["tile_id"])
        self.global_exposure_gain: float = float(self.manifest["global_exposure_gain"])
        if not math.isfinite(self.global_exposure_gain) or self.global_exposure_gain <= 0.0:
            raise ValueError(f"Invalid global_exposure_gain: {self.global_exposure_gain}")

        self.tile_origin_world_cm = np.asarray(
            self.manifest["tile_origin_world_cm"], dtype=np.float64
        )
        self.tile_min_m, self.tile_max_m = _read_aabb(
            self.manifest["tile_bounds_training_m"], "tile_bounds_training_m"
        )
        self.halo_min_m, self.halo_max_m = _read_aabb(
            self.manifest["halo_bounds_training_m"], "halo_bounds_training_m"
        )

        cameras_doc = json.loads(cameras_path.read_text(encoding="utf-8"))
        if cameras_doc.get("schema") != URBAN_CAMERAS_SCHEMA:
            raise ValueError(
                f"Unsupported cameras schema '{cameras_doc.get('schema')}'; "
                f"expected '{URBAN_CAMERAS_SCHEMA}'"
            )

        self.views: list[UrbanViewMeta] = []
        for entry in cameras_doc["views"]:
            w2c = np.asarray(entry["world_to_camera"], dtype=np.float32)
            if w2c.shape != (4, 4):
                raise ValueError(f"View {entry.get('id')} world_to_camera must be 4x4")
            cam_pos = np.asarray(entry["camera_position_training_m"], dtype=np.float32)
            if cam_pos.shape != (3,):
                raise ValueError(f"View {entry.get('id')} camera_position_training_m must be len 3")
            meta = UrbanViewMeta(
                view_id=str(entry["id"]),
                split=str(entry.get("split", "train")),
                tier=str(entry.get("tier", "unknown")),
                width=int(entry["width"]),
                height=int(entry["height"]),
                fx=float(entry["fx"]),
                fy=float(entry["fy"]),
                cx=float(entry["cx"]),
                cy=float(entry["cy"]),
                fov_x_rad=float(entry["fov_x_rad"]),
                fov_y_rad=float(entry["fov_y_rad"]),
                world_to_camera=w2c,
                camera_position_training_m=cam_pos,
                rgb_path=self.root / entry["rgb_file"],
                depth_path=self.root / entry["depth_file"],
                mask_path=self.root / entry["mask_file"],
                normal_path=(self.root / entry["normal_file"]) if entry.get("normal_file") else None,
                vt_warmup_frames=int(entry.get("vt_warmup_frames", 0)),
                vt_pending_after_warmup=int(entry.get("vt_pending_after_warmup", 0)),
            )
            self.views.append(meta)

        if not self.views:
            raise ValueError(f"Dataset {self.root} contains zero views")

        self.initial_points_path = self.root / str(
            self.manifest.get("initial_points_file", "initial_points.ply")
        )
        self.train_views = [v for v in self.views if v.split == "train"]
        self.val_views = [v for v in self.views if v.split in ("val", "holdout")]

    def load_initial_points(self) -> InitialPointCloud:
        return load_initial_points_ply(self.initial_points_path)

    @staticmethod
    def load_normal_to_device(meta: UrbanViewMeta, device: torch.device) -> torch.Tensor | None:
        if meta.normal_path is None or not meta.normal_path.is_file():
            return None
        normal_np = np.load(meta.normal_path)
        if normal_np.dtype != np.float16 or normal_np.shape != (meta.height, meta.width, 3):
            raise ValueError(
                f"View {meta.view_id} normal must be float16 ({meta.height},{meta.width},3)"
            )
        t = torch.from_numpy(np.ascontiguousarray(normal_np.transpose(2, 0, 1)))
        return t.to(device=device, dtype=torch.float32)

    @classmethod
    def load_view_to_device(
        cls,
        meta: UrbanViewMeta,
        device: torch.device,
        include_normal: bool = False,
    ) -> UrbanViewSample:
        rgb_np = np.load(meta.rgb_path)
        if rgb_np.dtype != np.float16 or rgb_np.shape != (meta.height, meta.width, 3):
            raise ValueError(f"View {meta.view_id} rgb shape/dtype invalid")
        depth_np = np.load(meta.depth_path)
        if depth_np.dtype != np.float32 or depth_np.shape != (meta.height, meta.width):
            raise ValueError(f"View {meta.view_id} depth shape/dtype invalid")
        with Image.open(meta.mask_path) as mask_img:
            mask_np = np.array(mask_img, dtype=np.uint8, copy=True)
        if mask_np.shape != (meta.height, meta.width):
            raise ValueError(f"View {meta.view_id} mask shape invalid")

        rgb_chw = np.ascontiguousarray(rgb_np.transpose(2, 0, 1))
        srgb_chw = extended_srgb_oetf_np(np.maximum(rgb_chw.astype(np.float32), 0.0))
        log_depth = np.log(np.maximum(depth_np, 1e-3) + 0.1).astype(np.float32)
        bbox, frac = _compute_padded_bbox(mask_np, pad=10)

        tan_x = math.tan(meta.fov_x_rad * 0.5)
        tan_y = math.tan(meta.fov_y_rad * 0.5)
        P = build_projection_matrix(tan_x, tan_y)
        w2c = meta.world_to_camera
        w2c_t = torch.from_numpy(np.ascontiguousarray(w2c.T)).to(device=device, dtype=torch.float32)
        full_proj_t = torch.from_numpy(np.ascontiguousarray((P @ w2c).T)).to(device=device, dtype=torch.float32)
        campos = torch.from_numpy(np.ascontiguousarray(meta.camera_position_training_m)).to(device=device, dtype=torch.float32)

        normal_t = cls.load_normal_to_device(meta, device) if include_normal else None

        return UrbanViewSample(
            meta=meta,
            rgb_linear=torch.from_numpy(rgb_chw).to(device=device, dtype=torch.float32),
            gt_srgb=torch.from_numpy(np.ascontiguousarray(srgb_chw)).to(device=device, dtype=torch.float32),
            depth_m=torch.from_numpy(np.ascontiguousarray(depth_np[None, :, :])).to(device=device, dtype=torch.float32),
            gt_log_depth=torch.from_numpy(np.ascontiguousarray(log_depth[None, :, :])).to(device=device, dtype=torch.float32),
            mask_u8=torch.from_numpy(np.ascontiguousarray(mask_np[None, :, :])).to(device=device, dtype=torch.uint8),
            normal=normal_t,
            w2c_t=w2c_t,
            full_proj_t=full_proj_t,
            campos=campos,
            tanfovx=tan_x,
            tanfovy=tan_y,
            width=meta.width,
            height=meta.height,
            fx=meta.fx,
            fy=meta.fy,
            cx=meta.cx,
            cy=meta.cy,
            target_bbox=bbox,
            target_frac=frac,
        )


@torch.no_grad()
def _downsample_2x2_gpu(
    srgb_chw: torch.Tensor,
    depth_1hw: torch.Tensor,
    mask_1hw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2x2 conservative GPU downsampling (zero CPU RAM overhead, <0.05 ms on GPU)."""
    _, h, w = srgb_chw.shape
    h2, w2 = h // 2, w // 2
    s_half = srgb_chw[:, : h2 * 2, : w2 * 2].view(3, h2, 2, w2, 2).mean(dim=(2, 4)).contiguous()

    m = mask_1hw[0, : h2 * 2, : w2 * 2].view(h2, 2, w2, 2)
    all_t = (m == MASK_INSIDE_TILE_TARGET).all(dim=1).all(dim=2)
    all_f = (m == MASK_FREE_SPACE_THROUGH_TILE).all(dim=1).all(dim=2)
    mask_half = torch.zeros((1, h2, w2), dtype=torch.uint8, device=mask_1hw.device)
    mask_half[0][all_f] = MASK_FREE_SPACE_THROUGH_TILE
    mask_half[0][all_t] = MASK_INSIDE_TILE_TARGET

    d = depth_1hw[0, : h2 * 2, : w2 * 2].view(h2, 2, w2, 2).permute(0, 2, 1, 3).reshape(h2, w2, 4)
    d_min = d.amin(dim=-1)
    d_max = d.amax(dim=-1)
    d_med = (d.sum(dim=-1) - d_min - d_max) * 0.5
    smooth = (d_min > 0.05) & ((d_max - d_min) < 0.04 * torch.clamp(d_med, min=0.1))
    depth_half = torch.where(all_t & smooth, d_med, torch.zeros_like(d_med)).unsqueeze(0).contiguous()
    return s_half, depth_half, mask_half


def _scale_bbox_conservative(bbox: tuple[int, int, int, int], h: int, w: int, div: int, pad: int = 10) -> tuple[int, int, int, int]:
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


@dataclass
class _CachedViewEntry:
    meta: UrbanViewMeta
    srgb_full_fp16: torch.Tensor      # pinned CPU (3, H, W) fp16
    depth_full_fp16: torch.Tensor     # pinned CPU (1, H, W) fp16
    mask_full_u8: torch.Tensor        # pinned CPU (1, H, W) uint8
    bbox_full: tuple[int, int, int, int]
    frac_full: float
    bbox_half: tuple[int, int, int, int]
    bbox_quarter: tuple[int, int, int, int]

    w2c_t_gpu: torch.Tensor
    full_proj_t_gpu: torch.Tensor
    campos_gpu: torch.Tensor
    tanfovx: float
    tanfovy: float


class CachedTileViewStore:
    """Zero-disk-IO host-RAM pinned view cache with fast bulk pinning and on-GPU 3-level pyramid."""

    def __init__(
        self,
        views: list[UrbanViewMeta],
        device: torch.device,
        seed: int = 42,
        num_workers: int = 12,
    ):
        if not views:
            raise ValueError("CachedTileViewStore requires at least one view")
        self.device = device
        self.views = list(views)
        self._rng = np.random.default_rng(seed)
        self._use_cuda = device.type == "cuda"
        n_views = len(self.views)

        # Allocate one contiguous pinned host pool per (H, W) resolution bucket (e.g. 4 buckets -> 12
        # cudaHostAlloc calls instead of 3*N individual WDDM pins when views use adaptive per-camera resolution).
        res_groups: dict[tuple[int, int], list[int]] = {}
        for idx, v in enumerate(self.views):
            res_groups.setdefault((v.height, v.width), []).append(idx)

        self._bucket_pools: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        bucket_np: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        slot_of_view: list[tuple[tuple[int, int], int]] = [((0, 0), 0)] * n_views
        for res, idxs in res_groups.items():
            bh, bw = res
            cnt = len(idxs)
            sp = torch.empty((cnt, 3, bh, bw), dtype=torch.float16, pin_memory=self._use_cuda)
            dp = torch.empty((cnt, 1, bh, bw), dtype=torch.float16, pin_memory=self._use_cuda)
            mp = torch.empty((cnt, 1, bh, bw), dtype=torch.uint8, pin_memory=self._use_cuda)
            self._bucket_pools[res] = (sp, dp, mp)
            bucket_np[res] = (sp.numpy(), dp.numpy(), mp.numpy())
            for slot, v_idx in enumerate(idxs):
                slot_of_view[v_idx] = (res, slot)

        def _load_one(idx_meta: tuple[int, UrbanViewMeta]) -> _CachedViewEntry:
            idx, meta = idx_meta
            rgb_np = np.load(meta.rgb_path)
            depth_np = np.load(meta.depth_path)
            with Image.open(meta.mask_path) as im:
                mask_np = np.array(im, dtype=np.uint8, copy=True)

            rgb_chw = rgb_np.transpose(2, 0, 1).astype(np.float32)
            srgb_f32 = extended_srgb_oetf_np(np.maximum(rgb_chw, 0.0))
            bbox_full, frac_full = _compute_padded_bbox(mask_np, pad=10)
            bbox_half = _scale_bbox_conservative(bbox_full, meta.height, meta.width, div=2, pad=10)
            bbox_quarter = _scale_bbox_conservative(bbox_full, meta.height, meta.width, div=4, pad=10)

            res, slot = slot_of_view[idx]
            sp_np, dp_np, mp_np = bucket_np[res]
            sp_t, dp_t, mp_t = self._bucket_pools[res]
            sp_np[slot] = srgb_f32.astype(np.float16)
            dp_np[slot, 0] = np.clip(depth_np, 0.0, 65000.0).astype(np.float16)
            mp_np[slot, 0] = mask_np
            t_srgb_f = sp_t[slot]
            t_depth_f = dp_t[slot]
            t_mask_f = mp_t[slot]

            tan_x = math.tan(meta.fov_x_rad * 0.5)
            tan_y = math.tan(meta.fov_y_rad * 0.5)
            P = build_projection_matrix(tan_x, tan_y)
            w2c = meta.world_to_camera

            return _CachedViewEntry(
                meta=meta,
                srgb_full_fp16=t_srgb_f,
                depth_full_fp16=t_depth_f,
                mask_full_u8=t_mask_f,
                bbox_full=bbox_full,
                frac_full=frac_full,
                bbox_half=bbox_half,
                bbox_quarter=bbox_quarter,
                w2c_t_gpu=torch.from_numpy(np.ascontiguousarray(w2c.T)).to(device=device, dtype=torch.float32),
                full_proj_t_gpu=torch.from_numpy(np.ascontiguousarray((P @ w2c).T)).to(device=device, dtype=torch.float32),
                campos_gpu=torch.from_numpy(np.ascontiguousarray(meta.camera_position_training_m)).to(device=device, dtype=torch.float32),
                tanfovx=tan_x,
                tanfovy=tan_y,
            )

        with ThreadPoolExecutor(max_workers=min(num_workers, n_views)) as pool:
            self.entries: list[_CachedViewEntry] = list(pool.map(_load_one, enumerate(self.views)))

        self.view_error_ema = np.ones((len(self.entries),), dtype=np.float64)
        self.view_hole_ema = np.zeros((len(self.entries),), dtype=np.float64)
        self._uniform_order: list[int] = []
        self._uniform_pos = 0
        self._error_draws_left = 0
        self._epochs_completed = 0
        self._refill_uniform()

    def _refill_uniform(self) -> None:
        self._uniform_order = [int(i) for i in self._rng.permutation(len(self.entries))]
        self._uniform_pos = 0

    def update_view_errors_batch(
        self,
        normalized_errors: np.ndarray,
        visited_mask: np.ndarray,
        hole_fracs: np.ndarray | None = None,
    ) -> None:
        valid = visited_mask & np.isfinite(normalized_errors)
        if np.any(valid):
            self.view_error_ema[valid] = (
                0.7 * self.view_error_ema[valid]
                + 0.3 * np.maximum(normalized_errors[valid], 1e-4)
            )
        if hole_fracs is not None:
            hvalid = visited_mask & np.isfinite(hole_fracs)
            if np.any(hvalid):
                self.view_hole_ema[hvalid] = (
                    0.5 * self.view_hole_ema[hvalid]
                    + 0.5 * np.maximum(hole_fracs[hvalid], 0.0)
                )

    def get_view(self, index: int, scale_level: int = 0) -> UrbanViewSample:
        e = self.entries[index]
        nb = self._use_cuda
        srgb = e.srgb_full_fp16.to(self.device, non_blocking=nb).to(torch.float32)
        depth = e.depth_full_fp16.to(self.device, non_blocking=nb).to(torch.float32)
        mask = e.mask_full_u8.to(self.device, non_blocking=nb)
        if scale_level == 2:
            srgb, depth, mask = _downsample_2x2_gpu(srgb, depth, mask)
            srgb, depth, mask = _downsample_2x2_gpu(srgb, depth, mask)
            w, h = (e.meta.width // 2) // 2, (e.meta.height // 2) // 2
            fx, fy, cx, cy = e.meta.fx * 0.25, e.meta.fy * 0.25, e.meta.cx * 0.25, e.meta.cy * 0.25
            bbox, frac = e.bbox_quarter, e.frac_full
        elif scale_level == 1:
            srgb, depth, mask = _downsample_2x2_gpu(srgb, depth, mask)
            w, h = e.meta.width // 2, e.meta.height // 2
            fx, fy, cx, cy = e.meta.fx * 0.5, e.meta.fy * 0.5, e.meta.cx * 0.5, e.meta.cy * 0.5
            bbox, frac = e.bbox_half, e.frac_full
        else:
            w, h = e.meta.width, e.meta.height
            fx, fy, cx, cy = e.meta.fx, e.meta.fy, e.meta.cx, e.meta.cy
            bbox, frac = e.bbox_full, e.frac_full

        return UrbanViewSample(
            meta=e.meta,
            rgb_linear=None,
            gt_srgb=srgb,
            depth_m=depth,
            gt_log_depth=depth,
            mask_u8=mask,
            normal=None,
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
            target_bbox=bbox,
            target_frac=frac,
            view_index=index,
        )

    def next_view(self, scale_level: int = 0, enable_error_weighting: bool = True) -> tuple[UrbanViewSample, bool]:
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
