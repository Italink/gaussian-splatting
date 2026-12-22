from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData, PlyElement
import torch

_RASTER_ROOT = Path(__file__).resolve().parents[2] / "submodules" / "diff-gaussian-rasterization"
if str(_RASTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_RASTER_ROOT))

from diff_gaussian_rasterization import (
    GaussianRasterizer,
    RASTERIZER_CONTRACT,
    rasterizer_contract,
    sparse_gaussian_adam_fused_step,
)

from .color import SH_C0, extended_srgb_eotf, extended_srgb_oetf
from .dataset import InitialPointCloud, UrbanViewSample, make_raster_settings


@dataclass(frozen=True)
class TrainingHyperparams:
    total_steps: int = 12000
    lr_xyz_mult_init: float = 0.14
    lr_xyz_mult_final: float = 0.002
    lr_color_init: float = 0.022
    lr_color_final: float = 0.001
    lr_scale_init: float = 0.016
    lr_scale_final: float = 0.0008
    lr_rot_init: float = 0.004
    lr_rot_final: float = 0.0002
    lr_opacity_init: float = 0.060
    lr_opacity_final: float = 0.004
    xyz_scale_clamp_min: float = 0.002
    xyz_scale_clamp_max: float = 0.15
    min_scale_m: float = 0.0015
    max_scale_m: float = 1.50
    init_opacity: float = 0.72
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-15
    antialiasing: bool = True
    enable_init_merge: bool = True
    seam_collar_m: float = 2.5
    max_encoded_srgb: float = 2.4
    blend_space: str = "display_srgb"
    pac_jitter_prob: float = 0.12


def wsd_lr(
    step: int,
    stage1_steps: int,
    polish_start_step: int,
    total_steps: int,
    lr_init: float,
    lr_final: float,
) -> float:
    """Warmup-Stable-Decay LR schedule: fast Stage 1, gentle Stage 2, rapid cosine Stage 3 polish."""
    if total_steps <= 1:
        return lr_final
    if step < stage1_steps:
        return lr_init
    if step < polish_start_step:
        span = max(polish_start_step - stage1_steps, 1)
        u = min(max((step - stage1_steps) / float(span), 0.0), 1.0)
        # Gentle decay from lr_init down to 0.45 * lr_init across Stage 2
        lr_mid = max(lr_final * 2.0, lr_init * 0.45)
        return lr_init + (lr_mid - lr_init) * u
    # Rapid cosine tail across Stage 3 polish
    lr_mid = max(lr_final * 2.0, lr_init * 0.45)
    span = max(total_steps - polish_start_step, 1)
    u = min(max((step - polish_start_step) / float(span), 0.0), 1.0)
    return lr_final + 0.5 * (lr_mid - lr_final) * (1.0 + math.cos(math.pi * u))


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(x, min=1e-5, max=1.0 - 1e-5)
    return torch.log(clamped / (1.0 - clamped))


def rotation_matrices_to_quaternions(R: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

    trace = m00 + m11 + m22
    q = torch.zeros((R.shape[0], 4), dtype=R.dtype, device=R.device)

    c0 = trace > 0.0
    s0 = torch.sqrt(torch.clamp(trace[c0] + 1.0, min=1e-12)) * 2.0
    q[c0, 0] = 0.25 * s0
    q[c0, 1] = (m21[c0] - m12[c0]) / s0
    q[c0, 2] = (m02[c0] - m20[c0]) / s0
    q[c0, 3] = (m10[c0] - m01[c0]) / s0

    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    s1 = torch.sqrt(torch.clamp(1.0 + m00[c1] - m11[c1] - m22[c1], min=1e-12)) * 2.0
    q[c1, 0] = (m21[c1] - m12[c1]) / s1
    q[c1, 1] = 0.25 * s1
    q[c1, 2] = (m01[c1] + m10[c1]) / s1
    q[c1, 3] = (m02[c1] + m20[c1]) / s1

    c2 = (~c0) & (~c1) & (m11 >= m22)
    s2 = torch.sqrt(torch.clamp(1.0 + m11[c2] - m00[c2] - m22[c2], min=1e-12)) * 2.0
    q[c2, 0] = (m02[c2] - m20[c2]) / s2
    q[c2, 1] = (m01[c2] + m10[c2]) / s2
    q[c2, 2] = 0.25 * s2
    q[c2, 3] = (m12[c2] + m21[c2]) / s2

    c3 = (~c0) & (~c1) & (~c2)
    s3 = torch.sqrt(torch.clamp(1.0 + m22[c3] - m00[c3] - m11[c3], min=1e-12)) * 2.0
    q[c3, 0] = (m10[c3] - m01[c3]) / s3
    q[c3, 1] = (m02[c3] + m20[c3]) / s3
    q[c3, 2] = (m12[c3] + m21[c3]) / s3
    q[c3, 3] = 0.25 * s3

    return torch.nn.functional.normalize(q, dim=-1)


def quaternions_to_rotation_matrices(q: torch.Tensor) -> torch.Tensor:
    qn = torch.nn.functional.normalize(q, dim=-1)
    r, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    R = torch.empty((qn.shape[0], 3, 3), dtype=qn.dtype, device=qn.device)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - r * z)
    R[:, 0, 2] = 2.0 * (x * z + r * y)
    R[:, 1, 0] = 2.0 * (x * y + r * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - r * x)
    R[:, 2, 0] = 2.0 * (x * z - r * y)
    R[:, 2, 1] = 2.0 * (y * z + r * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def normals_to_surfel_frames(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_norm = torch.linalg.norm(normals, dim=-1, keepdim=True)
    valid = (n_norm.squeeze(-1) > 1e-4) & torch.isfinite(normals).all(dim=-1)
    n = torch.where(
        valid[:, None],
        normals / n_norm.clamp_min(1e-6),
        torch.tensor([0.0, 0.0, 1.0], dtype=normals.dtype, device=normals.device)[None, :],
    )
    use_x = n[:, 2].abs() > 0.9
    ref = torch.where(
        use_x[:, None],
        torch.tensor([1.0, 0.0, 0.0], dtype=normals.dtype, device=normals.device)[None, :],
        torch.tensor([0.0, 0.0, 1.0], dtype=normals.dtype, device=normals.device)[None, :],
    )
    u = torch.nn.functional.normalize(torch.linalg.cross(ref, n, dim=-1), dim=-1)
    v = torch.linalg.cross(n, u, dim=-1)
    R = torch.stack([u, v, n], dim=-1)
    quats = rotation_matrices_to_quaternions(R)
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=normals.dtype, device=normals.device)[None, :]
    quats = torch.where(valid[:, None], quats, ident)
    return quats, valid


@torch.no_grad()
def estimate_local_surface_spacing(xyz: torch.Tensor) -> torch.Tensor:
    """O(N) multi-scale GPU voxel-density estimate of true 2D neighbor spacing d_local (meters)."""
    n = int(xyz.shape[0])
    if n < 64:
        return torch.full((n,), 0.04, dtype=torch.float32, device=xyz.device)
    device = xyz.device
    origin = xyz.amin(dim=0) - 1.0
    stride_y = 65536
    stride_x = stride_y * 65536

    best_spacing = torch.full((n,), 0.04, dtype=torch.float32, device=device)
    filled = torch.zeros((n,), dtype=torch.bool, device=device)
    for cell in (0.16, 0.32, 0.64):
        vox = torch.floor((xyz - origin[None, :]) / cell).long()
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]
        _, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        pt_cnt = counts[inv].to(torch.float32)
        spacing = cell * 1.07 / torch.sqrt(pt_cnt.clamp_min(1.0))
        use = (~filled) & (pt_cnt >= 4.0)
        best_spacing = torch.where(use, spacing, best_spacing)
        filled = filled | use

    if not bool(filled.all().item()):
        vox = torch.floor((xyz - origin[None, :]) / 0.64).long()
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]
        _, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        pt_cnt = counts[inv].to(torch.float32)
        fallback_s = 0.64 * 1.07 / torch.sqrt(pt_cnt.clamp_min(1.0))
        best_spacing = torch.where(~filled, fallback_s, best_spacing)

    return torch.clamp(best_spacing, min=0.008, max=0.40)


@torch.no_grad()
def hierarchical_planar_color_merge(
    xyz: torch.Tensor,
    normals: torch.Tensor,
    encoded_srgb: torch.Tensor,
    scales_3d: torch.Tensor,
    quats: torch.Tensor,
    tile_min_m: np.ndarray | None,
    tile_max_m: np.ndarray | None,
    seam_collar_m: float = 2.5,
    min_scale_m: float = 0.0005,
    max_scale_m: float = 1.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """4-level lossless GPU octree merge on strictly planar, uniform-color patches with tangent-plane PCA scales."""
    orig_n = int(xyz.shape[0])
    if orig_n < 2000:
        return xyz, normals, encoded_srgb, scales_3d, quats, {"before": orig_n, "after": orig_n}

    device = xyz.device
    origin = xyz.amin(dim=0) - 1.0
    if tile_min_m is not None and tile_max_m is not None:
        cmin = torch.as_tensor(tile_min_m, dtype=torch.float32, device=device) - seam_collar_m
        cmax = torch.as_tensor(tile_max_m, dtype=torch.float32, device=device) + seam_collar_m
    else:
        cmin = cmax = None

    # Keep track of merge weight (surface area proxy) per point across levels
    weights = torch.ones((orig_n,), dtype=torch.float32, device=device)

    # 6-level multi-frequency octree compaction (0.12 m -> 1.92 m core + 2.56 m outer halo)
    # so flat roads, water, roofs, and walls start as watertight low-frequency basis Gaussians.
    levels = [
        (0.12, 0.025, 0.960, 0.030, False),
        (0.24, 0.025, 0.960, 0.050, False),
        (0.48, 0.024, 0.965, 0.080, False),
        (0.96, 0.022, 0.970, 0.120, False),
        (1.92, 0.020, 0.975, 0.160, False),
        (2.56, 0.060, 0.900, 0.300, True),
    ]

    for voxel_size, tau_c, tau_n, tau_plane, outer_halo_only in levels:
        n = int(xyz.shape[0])
        if n < 64:
            break
        if outer_halo_only and (cmin is None or cmax is None):
            continue
        vox = torch.floor((xyz - origin[None, :]) / voxel_size).long()
        stride_y = 65536
        stride_x = stride_y * 65536
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]

        uniq_keys, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        m = int(uniq_keys.shape[0])
        multi = counts >= 2
        if not bool(multi.any().item()):
            continue

        # Aggregate weighted position, color, and normal per voxel
        w_sum = torch.zeros((m,), dtype=torch.float32, device=device)
        w_sum.scatter_add_(0, inv, weights)
        inv_w = 1.0 / w_sum.clamp_min(1e-6)

        pos_sum = torch.zeros((m, 3), dtype=torch.float32, device=device)
        pos_sum.scatter_add_(0, inv[:, None].expand(-1, 3), xyz * weights[:, None])
        mean_pos = pos_sum * inv_w[:, None]

        col_sum = torch.zeros((m, 3), dtype=torch.float32, device=device)
        col_sum.scatter_add_(0, inv[:, None].expand(-1, 3), encoded_srgb * weights[:, None])
        mean_col = col_sum * inv_w[:, None]

        nrm_sum = torch.zeros((m, 3), dtype=torch.float32, device=device)
        nrm_sum.scatter_add_(0, inv[:, None].expand(-1, 3), normals * weights[:, None])
        mean_nrm_raw = nrm_sum * inv_w[:, None]
        nrm_coh = torch.linalg.norm(mean_nrm_raw, dim=-1)
        mean_nrm = mean_nrm_raw / nrm_coh.clamp_min(1e-6)[:, None]

        # Color RMSE & plane deviation per voxel
        col_diff_sq = ((encoded_srgb - mean_col[inv]) ** 2).mean(dim=-1)
        col_var = torch.zeros((m,), dtype=torch.float32, device=device)
        col_var.scatter_add_(0, inv, col_diff_sq * weights)
        col_rmse = torch.sqrt((col_var * inv_w).clamp_min(0.0))

        rel_p = xyz - mean_pos[inv]
        plane_dev = (rel_p * mean_nrm[inv]).sum(dim=-1).abs()
        max_plane_dev = torch.zeros((m,), dtype=torch.float32, device=device)
        max_plane_dev.scatter_reduce_(0, inv, plane_dev, reduce="amax", include_self=True)

        # Aggressively compact outer halo (> 2.5 m outside core tile) so budget stays in core tile,
        # and avoid merging >= 0.96 m slabs within 2.5 m of the tile outer boundary (prevents free-space overhang).
        if cmin is not None and cmax is not None:
            in_core_collar = (
                (mean_pos[:, 0] >= cmin[0]) & (mean_pos[:, 0] <= cmax[0])
                & (mean_pos[:, 1] >= cmin[1]) & (mean_pos[:, 1] <= cmax[1])
                & (mean_pos[:, 2] >= cmin[2]) & (mean_pos[:, 2] <= cmax[2])
            )
            if outer_halo_only:
                merge_vox = (~in_core_collar) & multi & (col_rmse < tau_c) & (nrm_coh > tau_n) & (max_plane_dev < tau_plane)
            else:
                eff_tau_c = torch.where(in_core_collar, tau_c, tau_c * 2.5)
                eff_tau_n = torch.where(in_core_collar, tau_n, tau_n - 0.03)
                eff_tau_p = torch.where(in_core_collar, tau_plane, tau_plane * 2.2)
                merge_vox = multi & (col_rmse < eff_tau_c) & (nrm_coh > eff_tau_n) & (max_plane_dev < eff_tau_p)
                if voxel_size >= 0.96:
                    # Exclude narrow boundary rim near core tile XZ edges from >= 0.96m merging
                    tmin_t = cmin + seam_collar_m
                    tmax_t = cmax - seam_collar_m
                    near_edge = (
                        ((mean_pos[:, 0] - tmin_t[0]).abs() < 2.2)
                        | ((mean_pos[:, 0] - tmax_t[0]).abs() < 2.2)
                        | ((mean_pos[:, 2] - tmin_t[2]).abs() < 2.2)
                        | ((mean_pos[:, 2] - tmax_t[2]).abs() < 2.2)
                    )
                    merge_vox = merge_vox & (~(in_core_collar & near_edge))
        else:
            merge_vox = multi & (col_rmse < tau_c) & (nrm_coh > tau_n) & (max_plane_dev < tau_plane)
        if not bool(merge_vox.any().item()):
            continue

        # Keep unmerged points intact
        pt_keep = ~merge_vox[inv]
        merge_ids = torch.nonzero(merge_vox, as_tuple=False).squeeze(-1)
        n_merged = int(merge_ids.shape[0])

        # Compute anisotropic tangent-plane PCA scales for merged voxels
        m_nrm = mean_nrm[merge_ids]
        use_x = m_nrm[:, 2].abs() > 0.9
        ref = torch.where(
            use_x[:, None],
            torch.tensor([1.0, 0.0, 0.0], device=device)[None, :],
            torch.tensor([0.0, 0.0, 1.0], device=device)[None, :],
        )
        u0 = torch.nn.functional.normalize(torch.linalg.cross(ref, m_nrm, dim=-1), dim=-1)
        v0 = torch.linalg.cross(m_nrm, u0, dim=-1)

        # Map merged points to compact [0..n_merged-1] indices
        vox_to_compact = torch.full((m,), -1, dtype=torch.long, device=device)
        vox_to_compact[merge_ids] = torch.arange(n_merged, device=device)
        pt_m = ~pt_keep
        c_idx = vox_to_compact[inv[pt_m]]
        rel_m = rel_p[pt_m]
        w_m = weights[pt_m]
        pu = (rel_m * u0[c_idx]).sum(dim=-1)
        pv = (rel_m * v0[c_idx]).sum(dim=-1)

        # 2x2 tangent covariance using Law of Total Variance: Cov(centroids) + Mean(child tangent variance)
        # Prevents polka-dot gaps when recursively merging multi-level flat slabs (water, roofs, roads).
        s_tan = torch.sort(scales_3d[pt_m], dim=-1).values[:, 1:]
        child_tan_var = 0.5 * (s_tan[:, 0] * s_tan[:, 0] + s_tan[:, 1] * s_tan[:, 1])

        cxx = torch.zeros((n_merged,), dtype=torch.float32, device=device)
        cyy = torch.zeros((n_merged,), dtype=torch.float32, device=device)
        cxy = torch.zeros((n_merged,), dtype=torch.float32, device=device)
        cvar = torch.zeros((n_merged,), dtype=torch.float32, device=device)
        cxx.scatter_add_(0, c_idx, pu * pu * w_m)
        cyy.scatter_add_(0, c_idx, pv * pv * w_m)
        cxy.scatter_add_(0, c_idx, pu * pv * w_m)
        cvar.scatter_add_(0, c_idx, child_tan_var * w_m)
        inv_wm = inv_w[merge_ids]
        mean_cvar = cvar * inv_wm
        cxx = cxx * inv_wm + mean_cvar
        cyy = cyy * inv_wm + mean_cvar
        cxy *= inv_wm

        # Closed-form 2x2 symmetric eigendecomposition
        tr = 0.5 * (cxx + cyy)
        diff = 0.5 * (cxx - cyy)
        rad = torch.sqrt(torch.clamp(diff * diff + cxy * cxy, min=0.0))
        lam1 = (tr + rad).clamp_min(1e-6)
        lam2 = (tr - rad).clamp_min(1e-6)
        angle = 0.5 * torch.atan2(2.0 * cxy, cxx - cyy)
        ca, sa = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
        eig_u = ca * u0 + sa * v0
        eig_v = -sa * u0 + ca * v0
        R_m = torch.stack([eig_u, eig_v, m_nrm], dim=-1)
        q_m = rotation_matrices_to_quaternions(R_m)

        # Base scale = max original scale in voxel so we never shrink below input point footprint
        base_s = torch.zeros((m,), dtype=torch.float32, device=device)
        base_s.scatter_reduce_(0, inv, scales_3d.amax(dim=-1), reduce="amax", include_self=True)
        b_m = base_s[merge_ids]
        # Watertight 3D basis ellipsoid scale (1.68 * std guarantees seamless corner overlap with zero holes)
        s_cap = min(max_scale_m, 0.78 * voxel_size)
        su = torch.clamp(torch.sqrt(lam1) * 1.68, min=b_m, max=torch.full_like(b_m, s_cap))
        sv = torch.clamp(torch.sqrt(lam2) * 1.68, min=b_m, max=torch.full_like(b_m, s_cap))
        sn = torch.clamp(0.18 * torch.minimum(su, sv), min=max(min_scale_m, 0.003), max=0.25)
        sc_m = torch.stack([su, sv, sn], dim=-1)

        xyz = torch.cat([xyz[pt_keep], mean_pos[merge_ids]], dim=0)
        normals = torch.cat([normals[pt_keep], m_nrm], dim=0)
        encoded_srgb = torch.cat([encoded_srgb[pt_keep], mean_col[merge_ids]], dim=0)
        scales_3d = torch.cat([scales_3d[pt_keep], sc_m], dim=0)
        quats = torch.cat([quats[pt_keep], q_m], dim=0)
        weights = torch.cat([weights[pt_keep], w_sum[merge_ids]], dim=0)

    return xyz, normals, encoded_srgb, scales_3d, quats, {"before": orig_n, "after": int(xyz.shape[0])}


class UrbanGaussianModel:
    """Linear-space SH0 3DGS model with Fused SparseGaussianAdam and lossless init compaction."""

    PARAM_NAMES = ("xyz", "encoded_srgb", "log_scales", "rotations", "opacity_logits")

    def __init__(
        self,
        hparams: TrainingHyperparams | None = None,
        device: torch.device | str = "cuda",
    ):
        contract = rasterizer_contract()
        if contract != RASTERIZER_CONTRACT:
            raise RuntimeError(
                f"Expected rasterizer contract '{RASTERIZER_CONTRACT}', got '{contract}'"
            )
        self.hparams = hparams or TrainingHyperparams()
        self.device = torch.device(device)
        self.bg_color = torch.zeros(3, dtype=torch.float32, device=self.device)

        self.params: dict[str, torch.Tensor] = {}
        self.exp_avg: dict[str, torch.Tensor] = {}
        self.exp_avg_sq: dict[str, torch.Tensor] = {}
        self.step_count: dict[str, torch.Tensor] = {}
        self.init_merge_stats: dict[str, int] = {}

    @property
    def num_gaussians(self) -> int:
        if "xyz" not in self.params:
            return 0
        return int(self.params["xyz"].shape[0])

    def _init_optimizer_states(self) -> None:
        n = self.num_gaussians
        self.exp_avg = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.exp_avg_sq = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.step_count = {
            k: torch.zeros((n,), dtype=torch.int32, device=self.device)
            for k in self.params
        }

    def init_from_point_cloud(
        self,
        cloud: InitialPointCloud,
        tile_min_m: np.ndarray | None = None,
        tile_max_m: np.ndarray | None = None,
    ) -> dict[str, int]:
        xyz = torch.from_numpy(np.ascontiguousarray(cloud.positions)).to(
            device=self.device, dtype=torch.float32
        )
        normals = torch.from_numpy(np.ascontiguousarray(cloud.normals)).to(
            device=self.device, dtype=torch.float32
        )
        lin_rgb = torch.from_numpy(np.ascontiguousarray(cloud.linear_rgb)).to(
            device=self.device, dtype=torch.float32
        )
        scales_1d = torch.from_numpy(np.ascontiguousarray(cloud.scales)).to(
            device=self.device, dtype=torch.float32
        )
        # Ensure watertight Step-0 coverage even on high-surface-area tiles with decimated init points
        if xyz.shape[0] >= 2000:
            local_spacing = estimate_local_surface_spacing(xyz)
            scales_1d = torch.maximum(scales_1d, local_spacing * 0.78)
        scales_1d = torch.clamp(
            scales_1d, min=self.hparams.min_scale_m, max=self.hparams.max_scale_m
        )

        quats, has_normal = normals_to_surfel_frames(normals)
        normal_scale = torch.where(has_normal, torch.clamp(scales_1d * 0.18, min=max(self.hparams.min_scale_m, 0.003), max=0.18), scales_1d)
        scales_3d = torch.stack([scales_1d, scales_1d, normal_scale], dim=-1)
        scales_3d = torch.clamp(
            scales_3d, min=self.hparams.min_scale_m, max=self.hparams.max_scale_m
        )
        encoded = extended_srgb_oetf(torch.clamp(lin_rgb, min=0.0))

        if self.hparams.enable_init_merge and xyz.shape[0] >= 2000:
            xyz, normals, encoded, scales_3d, quats, merge_stats = hierarchical_planar_color_merge(
                xyz=xyz,
                normals=normals,
                encoded_srgb=encoded,
                scales_3d=scales_3d,
                quats=quats,
                tile_min_m=tile_min_m,
                tile_max_m=tile_max_m,
                seam_collar_m=self.hparams.seam_collar_m,
                min_scale_m=self.hparams.min_scale_m,
                max_scale_m=self.hparams.max_scale_m,
            )
            self.init_merge_stats = merge_stats
        else:
            self.init_merge_stats = {"before": int(xyz.shape[0]), "after": int(xyz.shape[0])}

        op_init = torch.full(
            (xyz.shape[0], 1),
            self.hparams.init_opacity,
            dtype=torch.float32,
            device=self.device,
        )

        self.params = {
            "xyz": xyz.contiguous().detach().requires_grad_(True),
            "encoded_srgb": encoded.contiguous().detach().requires_grad_(True),
            "log_scales": torch.log(scales_3d.clamp(min=self.hparams.min_scale_m, max=self.hparams.max_scale_m))
            .contiguous()
            .detach()
            .requires_grad_(True),
            "rotations": quats.contiguous().detach().requires_grad_(True),
            "opacity_logits": inverse_sigmoid(op_init).contiguous().detach().requires_grad_(True),
        }
        self._init_optimizer_states()
        return self.init_merge_stats

    def get_display_srgb(self) -> torch.Tensor:
        return torch.clamp(self.params["encoded_srgb"], min=0.0, max=float(self.hparams.max_encoded_srgb))

    def get_linear_rgb(self) -> torch.Tensor:
        return extended_srgb_eotf(self.get_display_srgb())

    def get_scales(self) -> torch.Tensor:
        return torch.exp(self.params["log_scales"])

    def get_rotations(self) -> torch.Tensor:
        return torch.nn.functional.normalize(self.params["rotations"], dim=-1)

    def get_opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.params["opacity_logits"])

    def zero_grad(self) -> None:
        for p in self.params.values():
            p.grad = None

    def render(
        self,
        sample: UrbanViewSample,
        bg_color: torch.Tensor | None = None,
        scale_modifier: float = 1.0,
        antialiasing: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        bg = self.bg_color if bg_color is None else bg_color
        use_aa = self.hparams.antialiasing if antialiasing is None else bool(antialiasing)
        settings = make_raster_settings(
            sample=sample,
            bg_color=bg,
            antialiasing=use_aa,
            scale_modifier=scale_modifier,
        )
        rasterizer = GaussianRasterizer(settings)

        xyz = self.params["xyz"]
        n = xyz.shape[0]
        grad_on = torch.is_grad_enabled()
        means2d = torch.zeros((n, 3), dtype=torch.float32, device=self.device, requires_grad=grad_on)
        means2d_abs = torch.zeros((n, 2), dtype=torch.float32, device=self.device, requires_grad=grad_on)
        if grad_on:
            means2d.retain_grad()
            means2d_abs.retain_grad()

        use_display_srgb = self.hparams.blend_space == "display_srgb"
        colors_precomp = self.get_display_srgb() if use_display_srgb else self.get_linear_rgb()
        opacities = self.get_opacities()
        scales = self.get_scales()
        rotations = self.get_rotations()

        (
            out_color,
            out_alpha,
            out_depth,
            radii,
            contrib_pixels,
            contrib_weight,
            max_contrib_weight,
        ) = rasterizer(
            means3D=xyz,
            means2D=means2d,
            means2D_abs=means2d_abs,
            opacities=opacities,
            colors_precomp=colors_precomp,
            scales=scales,
            rotations=rotations,
        )
        if use_display_srgb:
            # Exact ADR-0067 CompositeAccumColorPS semantics:
            # accumulate foreground in Display-sRGB, unpremultiply by SafeAlpha, apply EOTF,
            # and re-multiply by SafeAlpha for physical linear background compositing.
            safe_alpha = out_alpha.clamp(0.0, 1.0)
            fg_disp = torch.where(
                safe_alpha > 1e-4,
                out_color / safe_alpha.clamp_min(1e-4),
                torch.zeros_like(out_color),
            ).clamp_min(0.0)
            out_linear = extended_srgb_eotf(fg_disp) * safe_alpha
            out_srgb = out_color
        else:
            out_linear = out_color
            out_srgb = None
        return {
            "color_linear": out_linear,
            "color_srgb": out_srgb,
            "alpha": out_alpha,
            "depth_premul": out_depth,
            "radii": radii,
            "contrib_pixels": contrib_pixels,
            "contrib_weight": contrib_weight,
            "max_contrib_weight": max_contrib_weight,
            "means2d": means2d,
            "means2d_abs": means2d_abs,
            "scales": scales,
            "opacities": opacities,
        }

    def step_sparse_adam(
        self,
        step: int,
        contrib_pixels: torch.Tensor,
        stage1_steps: int = 2000,
        polish_start_step: int = 9000,
        total_steps: int | None = None,
    ) -> dict[str, float]:
        hp = self.hparams
        t_max = hp.total_steps if total_steps is None else total_steps
        lr_xyz_mult = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_xyz_mult_init, hp.lr_xyz_mult_final)
        lr_color = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_color_init, hp.lr_color_final)
        lr_scale = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_scale_init, hp.lr_scale_final)
        lr_rot = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_rot_init, hp.lr_rot_final)
        lr_op = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_opacity_init, hp.lr_opacity_final)

        with torch.no_grad():
            sparse_gaussian_adam_fused_step(
                contrib_pixels=contrib_pixels,
                xyz=self.params["xyz"], g_xyz=self.params["xyz"].grad, m_xyz=self.exp_avg["xyz"], v_xyz=self.exp_avg_sq["xyz"], t_xyz=self.step_count["xyz"],
                col=self.params["encoded_srgb"], g_col=self.params["encoded_srgb"].grad, m_col=self.exp_avg["encoded_srgb"], v_col=self.exp_avg_sq["encoded_srgb"], t_col=self.step_count["encoded_srgb"],
                lsc=self.params["log_scales"], g_lsc=self.params["log_scales"].grad, m_lsc=self.exp_avg["log_scales"], v_lsc=self.exp_avg_sq["log_scales"], t_lsc=self.step_count["log_scales"],
                rot=self.params["rotations"], g_rot=self.params["rotations"].grad, m_rot=self.exp_avg["rotations"], v_rot=self.exp_avg_sq["rotations"], t_rot=self.step_count["rotations"],
                opa=self.params["opacity_logits"], g_opa=self.params["opacity_logits"].grad, m_opa=self.exp_avg["opacity_logits"], v_opa=self.exp_avg_sq["opacity_logits"], t_opa=self.step_count["opacity_logits"],
                lr_xyz_mult=lr_xyz_mult,
                lr_col=lr_color,
                lr_lsc=lr_scale,
                lr_rot=lr_rot,
                lr_opa=lr_op,
                xyz_clamp_min=hp.xyz_scale_clamp_min,
                xyz_clamp_max=hp.xyz_scale_clamp_max,
                log_min_scale=math.log(hp.min_scale_m),
                log_max_scale=math.log(hp.max_scale_m),
                beta1=hp.beta1,
                beta2=hp.beta2,
                eps=hp.adam_eps,
            )
            self.params["encoded_srgb"].clamp_(0.0, float(hp.max_encoded_srgb))

        return {
            "lr_xyz_mult": lr_xyz_mult,
            "lr_color": lr_color,
            "lr_scale": lr_scale,
            "lr_rot": lr_rot,
            "lr_opacity": lr_op,
        }

    def prune_and_append(
        self,
        keep_mask: torch.Tensor,
        new_params: dict[str, torch.Tensor] | None = None,
    ) -> tuple[int, int]:
        with torch.no_grad():
            old_n = self.num_gaussians
            kept_n = int(keep_mask.sum().item())
            added_n = 0 if not new_params else int(new_params["xyz"].shape[0])

            for name in self.PARAM_NAMES:
                kept_p = self.params[name][keep_mask]
                kept_m = self.exp_avg[name][keep_mask]
                kept_v = self.exp_avg_sq[name][keep_mask]
                kept_t = self.step_count[name][keep_mask]

                if added_n > 0:
                    add_p = new_params[name].to(device=self.device, dtype=torch.float32)
                    add_m = torch.zeros_like(add_p)
                    add_v = torch.zeros_like(add_p)
                    add_t = torch.zeros((added_n,), dtype=torch.int32, device=self.device)
                    merged_p = torch.cat([kept_p, add_p], dim=0)
                    merged_m = torch.cat([kept_m, add_m], dim=0)
                    merged_v = torch.cat([kept_v, add_v], dim=0)
                    merged_t = torch.cat([kept_t, add_t], dim=0)
                else:
                    merged_p = kept_p
                    merged_m = kept_m
                    merged_v = kept_v
                    merged_t = kept_t

                self.params[name] = merged_p.contiguous().detach().requires_grad_(True)
                self.exp_avg[name] = merged_m.contiguous()
                self.exp_avg_sq[name] = merged_v.contiguous()
                self.step_count[name] = merged_t.contiguous()

            return old_n - kept_n, added_n

    def attenuate_opacity_by_indices(self, indices: torch.Tensor, factor: float = 0.25) -> None:
        if indices.numel() == 0:
            return
        with torch.no_grad():
            ops = torch.sigmoid(self.params["opacity_logits"][indices])
            new_ops = torch.clamp(ops * factor, min=1e-4, max=1.0 - 1e-4)
            self.params["opacity_logits"][indices] = inverse_sigmoid(new_ops)

    def export_canonical_ply(
        self,
        path: Path,
        clip_aabb_half_open: tuple[np.ndarray, np.ndarray] | None = None,
        min_opacity: float = 0.01,
    ) -> dict[str, Any]:
        """Export standard DC-only 3DGS PLY aligned bit-for-bit with UE 5.8 ADR-0020."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            xyz = self.params["xyz"].detach().cpu().numpy().astype(np.float32)
            encoded = self.params["encoded_srgb"].detach().clamp(0.0, float(self.hparams.max_encoded_srgb)).cpu().numpy().astype(np.float32)
            log_scales = self.params["log_scales"].detach().cpu().numpy().astype(np.float32)
            rotations = self.get_rotations().detach().cpu().numpy().astype(np.float32)
            op_logits = self.params["opacity_logits"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            opacities = 1.0 / (1.0 + np.exp(-op_logits.astype(np.float64)))

        mask = opacities >= float(min_opacity)
        if clip_aabb_half_open is not None:
            bmin = np.asarray(clip_aabb_half_open[0], dtype=np.float32)
            bmax = np.asarray(clip_aabb_half_open[1], dtype=np.float32)
            in_box = (
                (xyz[:, 0] >= bmin[0]) & (xyz[:, 0] < bmax[0])
                & (xyz[:, 1] >= bmin[1]) & (xyz[:, 1] < bmax[1])
                & (xyz[:, 2] >= bmin[2]) & (xyz[:, 2] < bmax[2])
            )
            mask = mask & in_box

        xyz = xyz[mask]
        encoded = encoded[mask]
        log_scales = log_scales[mask]
        rotations = rotations[mask]
        op_logits = op_logits[mask]

        f_dc = ((encoded.astype(np.float64) - 0.5) / SH_C0).astype(np.float32)

        n = int(xyz.shape[0])
        dtype_list = [
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
            ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
            ("opacity", "f4"),
            ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
            ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
        ]
        verts = np.empty(n, dtype=dtype_list)
        if n > 0:
            verts["x"] = xyz[:, 0]
            verts["y"] = xyz[:, 1]
            verts["z"] = xyz[:, 2]
            verts["nx"] = 0.0
            verts["ny"] = 0.0
            verts["nz"] = 0.0
            verts["f_dc_0"] = f_dc[:, 0]
            verts["f_dc_1"] = f_dc[:, 1]
            verts["f_dc_2"] = f_dc[:, 2]
            verts["opacity"] = op_logits
            verts["scale_0"] = log_scales[:, 0]
            verts["scale_1"] = log_scales[:, 1]
            verts["scale_2"] = log_scales[:, 2]
            verts["rot_0"] = rotations[:, 0]
            verts["rot_1"] = rotations[:, 1]
            verts["rot_2"] = rotations[:, 2]
            verts["rot_3"] = rotations[:, 3]

        with path.open("wb") as fp:
            PlyData([PlyElement.describe(verts, "vertex")], text=False).write(fp)
        return {
            "path": str(path),
            "exported_count": n,
            "source_count": int(self.num_gaussians),
            "clipped_or_pruned": int(self.num_gaussians - n),
        }
