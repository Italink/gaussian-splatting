from __future__ import annotations

import math
import os
import sys
import tempfile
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
    sparse_gaussian_adam_step,
)

from ..urban_v3.color import SH_C0, extended_srgb_eotf
from ..urban_v3.model import (
    inverse_sigmoid,
    normals_to_surfel_frames,
    rotation_matrices_to_quaternions,
    wsd_lr,
)
from .dataset import (
    AssetInitialPoints,
    AssetNormalization,
    AssetViewSample,
    make_asset_raster_settings,
)

SH3_REST_BASES = 15
SH3_REST_FLOATS = 45


@dataclass(frozen=True)
class AssetTrainingHyperparams:
    """Scale-invariant hyperparameters defined in unit bounding-sphere normalized space."""

    total_steps: int = 6000
    lr_xyz_mult_init: float = 0.12
    lr_xyz_mult_final: float = 0.002
    lr_color_init: float = 0.020
    lr_color_final: float = 0.001
    lr_sh_rest_ratio: float = 0.05
    lr_scale_init: float = 0.015
    lr_scale_final: float = 0.0008
    lr_rot_init: float = 0.004
    lr_rot_final: float = 0.0002
    lr_opacity_init: float = 0.055
    lr_opacity_final: float = 0.004
    xyz_scale_clamp_min: float = 0.001
    xyz_scale_clamp_max: float = 0.08
    min_scale_norm: float = 0.0005
    max_scale_norm: float = 0.50
    init_opacity_surface: float = 0.72
    init_opacity_volume: float = 0.25
    min_init_points: int = 512
    aabb_uniform_points: int = 4096
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-15
    antialiasing: bool = True
    enable_init_merge: bool = True
    max_encoded_srgb_ldr: float = 2.4
    max_encoded_srgb_hdr: float = 6.0
    pac_jitter_prob: float = 0.10


@torch.no_grad()
def estimate_local_surface_spacing_norm(xyz_norm: torch.Tensor) -> torch.Tensor:
    """O(N) multi-scale GPU voxel-density estimate of 2D surface spacing in unit-sphere space."""
    n = int(xyz_norm.shape[0])
    if n < 64:
        return torch.full((n,), 0.04, dtype=torch.float32, device=xyz_norm.device)
    device = xyz_norm.device
    origin = xyz_norm.amin(dim=0) - 0.1
    stride_y = 65536
    stride_x = stride_y * 65536

    best_spacing = torch.full((n,), 0.04, dtype=torch.float32, device=device)
    filled = torch.zeros((n,), dtype=torch.bool, device=device)
    for cell in (0.04, 0.08, 0.16):
        vox = torch.floor((xyz_norm - origin[None, :]) / cell).long()
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]
        _, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        pt_cnt = counts[inv].to(torch.float32)
        spacing = cell * 1.07 / torch.sqrt(pt_cnt.clamp_min(1.0))
        use = (~filled) & (pt_cnt >= 4.0)
        best_spacing = torch.where(use, spacing, best_spacing)
        filled = filled | use

    if not bool(filled.all().item()):
        vox = torch.floor((xyz_norm - origin[None, :]) / 0.16).long()
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]
        _, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        pt_cnt = counts[inv].to(torch.float32)
        fallback_s = 0.16 * 1.07 / torch.sqrt(pt_cnt.clamp_min(1.0))
        best_spacing = torch.where(~filled, fallback_s, best_spacing)

    return torch.clamp(best_spacing, min=0.002, max=0.20)


@torch.no_grad()
def hierarchical_planar_color_merge_norm(
    xyz: torch.Tensor,
    normals: torch.Tensor,
    encoded_srgb: torch.Tensor,
    scales_3d: torch.Tensor,
    quats: torch.Tensor,
    min_scale_norm: float = 0.0005,
    max_scale_norm: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Scale-invariant 4-level GPU octree planar color merge in unit bounding-sphere coordinates."""
    orig_n = int(xyz.shape[0])
    if orig_n < 4000:
        return xyz, normals, encoded_srgb, scales_3d, quats, {"before": orig_n, "after": orig_n}

    device = xyz.device
    origin = xyz.amin(dim=0) - 0.1
    weights = torch.ones((orig_n,), dtype=torch.float32, device=device)

    levels = [
        (0.02, 0.022, 0.965, 0.004),
        (0.04, 0.022, 0.965, 0.008),
        (0.08, 0.020, 0.970, 0.014),
        (0.16, 0.018, 0.975, 0.024),
    ]

    for voxel_size, tau_c, tau_n, tau_plane in levels:
        n = int(xyz.shape[0])
        if n < 64:
            break
        vox = torch.floor((xyz - origin[None, :]) / voxel_size).long()
        stride_y = 65536
        stride_x = stride_y * 65536
        keys = vox[:, 0] * stride_x + vox[:, 1] * stride_y + vox[:, 2]

        uniq_keys, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        m = int(uniq_keys.shape[0])
        multi = counts >= 2
        if not bool(multi.any().item()):
            continue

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

        col_diff_sq = ((encoded_srgb - mean_col[inv]) ** 2).mean(dim=-1)
        col_var = torch.zeros((m,), dtype=torch.float32, device=device)
        col_var.scatter_add_(0, inv, col_diff_sq * weights)
        col_rmse = torch.sqrt((col_var * inv_w).clamp_min(0.0))

        rel_p = xyz - mean_pos[inv]
        plane_dev = (rel_p * mean_nrm[inv]).sum(dim=-1).abs()
        max_plane_dev = torch.zeros((m,), dtype=torch.float32, device=device)
        max_plane_dev.scatter_reduce_(0, inv, plane_dev, reduce="amax", include_self=True)

        merge_vox = multi & (col_rmse < tau_c) & (nrm_coh > tau_n) & (max_plane_dev < tau_plane)
        if not bool(merge_vox.any().item()):
            continue

        pt_keep = ~merge_vox[inv]
        merge_ids = torch.nonzero(merge_vox, as_tuple=False).squeeze(-1)
        n_merged = int(merge_ids.shape[0])

        m_nrm = mean_nrm[merge_ids]
        use_x = m_nrm[:, 2].abs() > 0.9
        ref = torch.where(
            use_x[:, None],
            torch.tensor([1.0, 0.0, 0.0], device=device)[None, :],
            torch.tensor([0.0, 0.0, 1.0], device=device)[None, :],
        )
        u0 = torch.nn.functional.normalize(torch.linalg.cross(ref, m_nrm, dim=-1), dim=-1)
        v0 = torch.linalg.cross(m_nrm, u0, dim=-1)

        vox_to_compact = torch.full((m,), -1, dtype=torch.long, device=device)
        vox_to_compact[merge_ids] = torch.arange(n_merged, device=device)
        pt_m = ~pt_keep
        c_idx = vox_to_compact[inv[pt_m]]
        rel_m = rel_p[pt_m]
        w_m = weights[pt_m]
        pu = (rel_m * u0[c_idx]).sum(dim=-1)
        pv = (rel_m * v0[c_idx]).sum(dim=-1)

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

        tr = 0.5 * (cxx + cyy)
        diff = 0.5 * (cxx - cyy)
        rad = torch.sqrt(torch.clamp(diff * diff + cxy * cxy, min=0.0))
        lam1 = (tr + rad).clamp_min(1e-8)
        lam2 = (tr - rad).clamp_min(1e-8)
        angle = 0.5 * torch.atan2(2.0 * cxy, cxx - cyy)
        ca, sa = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
        eig_u = ca * u0 + sa * v0
        eig_v = -sa * u0 + ca * v0
        R_m = torch.stack([eig_u, eig_v, m_nrm], dim=-1)
        q_m = rotation_matrices_to_quaternions(R_m)

        base_s = torch.zeros((m,), dtype=torch.float32, device=device)
        base_s.scatter_reduce_(0, inv, scales_3d.amax(dim=-1), reduce="amax", include_self=True)
        b_m = base_s[merge_ids]
        s_cap = min(max_scale_norm, 0.78 * voxel_size)
        su = torch.clamp(torch.sqrt(lam1) * 1.68, min=b_m, max=torch.full_like(b_m, s_cap))
        sv = torch.clamp(torch.sqrt(lam2) * 1.68, min=b_m, max=torch.full_like(b_m, s_cap))
        sn = torch.clamp(0.18 * torch.minimum(su, sv), min=max(min_scale_norm, 0.001), max=0.10)
        sc_m = torch.stack([su, sv, sn], dim=-1)

        xyz = torch.cat([xyz[pt_keep], mean_pos[merge_ids]], dim=0)
        normals = torch.cat([normals[pt_keep], m_nrm], dim=0)
        encoded_srgb = torch.cat([encoded_srgb[pt_keep], mean_col[merge_ids]], dim=0)
        scales_3d = torch.cat([scales_3d[pt_keep], sc_m], dim=0)
        quats = torch.cat([quats[pt_keep], q_m], dim=0)
        weights = torch.cat([weights[pt_keep], w_sum[merge_ids]], dim=0)

    return xyz, normals, encoded_srgb, scales_3d, quats, {"before": orig_n, "after": int(xyz.shape[0])}


class AssetGaussianModel:
    """Scale-normalized 3DGS model supporting native SH0 (zero SH VRAM) and SH3 (15x3 progressive)."""

    BASE_PARAM_NAMES = ("xyz", "encoded_srgb", "log_scales", "rotations", "opacity_logits")

    def __init__(
        self,
        sh_degree: int = 0,
        color_domain: str = "LDR",
        hparams: AssetTrainingHyperparams | None = None,
        device: torch.device | str = "cuda",
    ):
        contract = rasterizer_contract()
        if contract != RASTERIZER_CONTRACT:
            raise RuntimeError(
                f"Expected rasterizer contract '{RASTERIZER_CONTRACT}', got '{contract}'"
            )
        if sh_degree not in (0, 3):
            raise ValueError(f"AssetGaussianModel sh_degree must be 0 or 3, got {sh_degree}")
        self.sh_degree = int(sh_degree)
        self.active_sh_degree = 0
        self.color_domain = str(color_domain)
        self.hparams = hparams or AssetTrainingHyperparams()
        self.device = torch.device(device)
        self.bg_color = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.max_encoded_srgb = (
            self.hparams.max_encoded_srgb_hdr
            if self.color_domain == "HDR"
            else self.hparams.max_encoded_srgb_ldr
        )

        self.params: dict[str, torch.Tensor] = {}
        self.exp_avg: dict[str, torch.Tensor] = {}
        self.exp_avg_sq: dict[str, torch.Tensor] = {}
        self.step_count: dict[str, torch.Tensor] = {}
        self.init_source: str = ""
        self.init_merge_stats: dict[str, int] = {}

    @property
    def param_names(self) -> tuple[str, ...]:
        if self.sh_degree == 3:
            return (*self.BASE_PARAM_NAMES, "features_rest")
        return self.BASE_PARAM_NAMES

    @property
    def num_gaussians(self) -> int:
        if "xyz" not in self.params:
            return 0
        return int(self.params["xyz"].shape[0])

    def advance_sh_degree(self) -> int:
        if self.active_sh_degree < self.sh_degree:
            self.active_sh_degree += 1
        return self.active_sh_degree

    def _init_optimizer_states(self) -> None:
        n = self.num_gaussians
        self.exp_avg = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.exp_avg_sq = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.step_count = {
            k: torch.zeros((n,), dtype=torch.int32, device=self.device)
            for k in self.params
        }

    def init_from_point_cloud_or_aabb(
        self,
        cloud: AssetInitialPoints | None,
        normalization: AssetNormalization,
        seed: int = 42,
        mean_fg_srgb: np.ndarray | None = None,
    ) -> dict[str, Any]:
        hp = self.hparams
        existing_n = 0 if cloud is None else int(cloud.positions_norm.shape[0])

        if existing_n < hp.min_init_points:
            rng = np.random.default_rng(seed)
            n_uniform = max(hp.aabb_uniform_points - existing_n, 256)
            bmin = normalization.norm_aabb_min.astype(np.float64)
            bmax = normalization.norm_aabb_max.astype(np.float64)
            extents = np.maximum(bmax - bmin, 1e-3)
            uni_pos = rng.uniform(bmin, bmax, size=(n_uniform, 3)).astype(np.float32)

            vol = float(np.prod(extents))
            uni_spacing = max(float((vol / float(n_uniform)) ** (1.0 / 3.0)), hp.min_scale_norm)
            uni_scale_val = min(max(uni_spacing * 0.75, hp.min_scale_norm), hp.max_scale_norm * 0.5)
            uni_scales = np.full((n_uniform, 3), uni_scale_val, dtype=np.float32)
            uni_quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_uniform, 1))
            base_col = (
                np.asarray(mean_fg_srgb, dtype=np.float32)
                if mean_fg_srgb is not None
                else np.array([0.5, 0.5, 0.5], dtype=np.float32)
            )
            uni_col = np.tile(base_col[None, :], (n_uniform, 1)).astype(np.float32)
            uni_op = np.full((n_uniform, 1), hp.init_opacity_volume, dtype=np.float32)

            if existing_n > 0 and cloud is not None:
                ex_xyz = torch.from_numpy(np.ascontiguousarray(cloud.positions_norm)).to(self.device)
                ex_nrm = torch.from_numpy(np.ascontiguousarray(cloud.normals)).to(self.device)
                ex_q, ex_has_n = normals_to_surfel_frames(ex_nrm)
                if cloud.scales_norm is not None:
                    ex_s1 = torch.from_numpy(np.ascontiguousarray(cloud.scales_norm)).to(self.device)
                else:
                    ex_s1 = estimate_local_surface_spacing_norm(ex_xyz) * 0.78
                ex_s1 = torch.clamp(ex_s1, min=hp.min_scale_norm, max=hp.max_scale_norm)
                ex_sn = torch.where(ex_has_n, torch.clamp(ex_s1 * 0.25, min=hp.min_scale_norm), ex_s1)
                ex_s3 = torch.stack([ex_s1, ex_s1, ex_sn], dim=-1)

                xyz = torch.cat([ex_xyz, torch.from_numpy(uni_pos).to(self.device)], dim=0)
                encoded = torch.cat(
                    [
                        torch.from_numpy(np.ascontiguousarray(cloud.encoded_srgb)).to(self.device),
                        torch.from_numpy(uni_col).to(self.device),
                    ],
                    dim=0,
                )
                scales_3d = torch.cat([ex_s3, torch.from_numpy(uni_scales).to(self.device)], dim=0)
                quats = torch.cat([ex_q, torch.from_numpy(uni_quats).to(self.device)], dim=0)
                op_init = torch.cat(
                    [
                        torch.full((existing_n, 1), hp.init_opacity_surface, dtype=torch.float32, device=self.device),
                        torch.from_numpy(uni_op).to(self.device),
                    ],
                    dim=0,
                )
                self.init_source = "aabb_supplemented"
            else:
                xyz = torch.from_numpy(uni_pos).to(self.device)
                encoded = torch.from_numpy(uni_col).to(self.device)
                scales_3d = torch.from_numpy(uni_scales).to(self.device)
                quats = torch.from_numpy(uni_quats).to(self.device)
                op_init = torch.from_numpy(uni_op).to(self.device)
                self.init_source = "aabb_uniform"

            self.init_merge_stats = {"before": int(xyz.shape[0]), "after": int(xyz.shape[0])}
        else:
            assert cloud is not None
            xyz = torch.from_numpy(np.ascontiguousarray(cloud.positions_norm)).to(
                device=self.device, dtype=torch.float32
            )
            normals = torch.from_numpy(np.ascontiguousarray(cloud.normals)).to(
                device=self.device, dtype=torch.float32
            )
            encoded = torch.from_numpy(np.ascontiguousarray(cloud.encoded_srgb)).to(
                device=self.device, dtype=torch.float32
            )
            local_spacing = estimate_local_surface_spacing_norm(xyz)
            if cloud.scales_norm is not None:
                scales_1d = torch.from_numpy(np.ascontiguousarray(cloud.scales_norm)).to(
                    device=self.device, dtype=torch.float32
                )
                scales_1d = torch.maximum(scales_1d, local_spacing * 0.72)
            else:
                scales_1d = local_spacing * 0.78
            scales_1d = torch.clamp(scales_1d, min=hp.min_scale_norm, max=hp.max_scale_norm)

            quats, has_normal = normals_to_surfel_frames(normals)
            normal_scale = torch.where(
                has_normal,
                torch.clamp(scales_1d * 0.20, min=hp.min_scale_norm, max=0.10),
                scales_1d,
            )
            scales_3d = torch.stack([scales_1d, scales_1d, normal_scale], dim=-1)
            scales_3d = torch.clamp(scales_3d, min=hp.min_scale_norm, max=hp.max_scale_norm)

            if hp.enable_init_merge and xyz.shape[0] >= 4000:
                xyz, normals, encoded, scales_3d, quats, merge_stats = hierarchical_planar_color_merge_norm(
                    xyz=xyz,
                    normals=normals,
                    encoded_srgb=encoded,
                    scales_3d=scales_3d,
                    quats=quats,
                    min_scale_norm=hp.min_scale_norm,
                    max_scale_norm=hp.max_scale_norm,
                )
                self.init_merge_stats = merge_stats
            else:
                self.init_merge_stats = {"before": int(xyz.shape[0]), "after": int(xyz.shape[0])}

            op_init = torch.full(
                (xyz.shape[0], 1),
                hp.init_opacity_surface,
                dtype=torch.float32,
                device=self.device,
            )
            self.init_source = "initial_points_ply"

        encoded = encoded.clamp(0.0, float(self.max_encoded_srgb))
        self.params = {
            "xyz": xyz.contiguous().detach().requires_grad_(True),
            "encoded_srgb": encoded.contiguous().detach().requires_grad_(True),
            "log_scales": torch.log(scales_3d.clamp(min=hp.min_scale_norm, max=hp.max_scale_norm))
            .contiguous()
            .detach()
            .requires_grad_(True),
            "rotations": torch.nn.functional.normalize(quats, dim=-1).contiguous().detach().requires_grad_(True),
            "opacity_logits": inverse_sigmoid(op_init).contiguous().detach().requires_grad_(True),
        }
        if self.sh_degree == 3:
            self.params["features_rest"] = torch.zeros(
                (xyz.shape[0], SH3_REST_BASES, 3),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
        self.active_sh_degree = 0
        self._init_optimizer_states()
        return {
            "init_source": self.init_source,
            "init_count": int(xyz.shape[0]),
            "merge": self.init_merge_stats,
        }

    def get_display_srgb(self) -> torch.Tensor:
        return torch.clamp(self.params["encoded_srgb"], min=0.0, max=float(self.max_encoded_srgb))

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
        sample: AssetViewSample,
        bg_color: torch.Tensor | None = None,
        scale_modifier: float = 1.0,
        antialiasing: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        bg = self.bg_color if bg_color is None else bg_color
        use_aa = self.hparams.antialiasing if antialiasing is None else bool(antialiasing)
        use_sh = self.sh_degree == 3
        settings = make_asset_raster_settings(
            sample=sample,
            bg_color=bg,
            sh_degree=self.active_sh_degree if use_sh else 0,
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

        opacities = self.get_opacities()
        scales = self.get_scales()
        rotations = self.get_rotations()

        if use_sh:
            f_dc = ((self.get_display_srgb() - 0.5) / SH_C0).unsqueeze(1)
            shs = torch.cat([f_dc, self.params["features_rest"]], dim=1)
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
                shs=shs,
                scales=scales,
                rotations=rotations,
            )
        else:
            colors_precomp = self.get_display_srgb()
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

        # ADR-0067 Display-sRGB accumulation -> linear HDR conversion for HDR color domain
        safe_alpha = out_alpha.clamp(0.0, 1.0)
        if self.color_domain == "HDR":
            fg_disp = torch.where(
                safe_alpha > 1e-4,
                out_color / safe_alpha.clamp_min(1e-4),
                torch.zeros_like(out_color),
            ).clamp_min(0.0)
            out_linear = extended_srgb_eotf(fg_disp) * safe_alpha
        else:
            out_linear = out_color

        return {
            "color_srgb": out_color,
            "color_linear": out_linear,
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
        stage1_steps: int = 400,
        polish_start_step: int = 4500,
        total_steps: int | None = None,
    ) -> dict[str, float]:
        hp = self.hparams
        t_max = hp.total_steps if total_steps is None else total_steps
        lr_xyz_mult = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_xyz_mult_init, hp.lr_xyz_mult_final)
        lr_color = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_color_init, hp.lr_color_final)
        lr_scale = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_scale_init, hp.lr_scale_final)
        lr_rot = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_rot_init, hp.lr_rot_final)
        lr_op = wsd_lr(step, stage1_steps, polish_start_step, t_max, hp.lr_opacity_init, hp.lr_opacity_final)
        lr_sh_rest = lr_color * hp.lr_sh_rest_ratio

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
                log_min_scale=math.log(hp.min_scale_norm),
                log_max_scale=math.log(hp.max_scale_norm),
                beta1=hp.beta1,
                beta2=hp.beta2,
                eps=hp.adam_eps,
            )
            self.params["encoded_srgb"].clamp_(0.0, float(self.max_encoded_srgb))

            if (
                self.sh_degree == 3
                and self.active_sh_degree > 0
                and "features_rest" in self.params
                and self.params["features_rest"].grad is not None
            ):
                n = self.num_gaussians
                sparse_gaussian_adam_step(
                    param=self.params["features_rest"].view(n, SH3_REST_FLOATS),
                    grad=self.params["features_rest"].grad.view(n, SH3_REST_FLOATS),
                    exp_avg=self.exp_avg["features_rest"].view(n, SH3_REST_FLOATS),
                    exp_avg_sq=self.exp_avg_sq["features_rest"].view(n, SH3_REST_FLOATS),
                    step_count=self.step_count["features_rest"],
                    contrib_pixels=contrib_pixels,
                    per_point_lr=None,
                    scalar_lr=lr_sh_rest,
                    beta1=hp.beta1,
                    beta2=hp.beta2,
                    eps=hp.adam_eps,
                )

        return {
            "lr_xyz_mult": lr_xyz_mult,
            "lr_color": lr_color,
            "lr_sh_rest": lr_sh_rest,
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

            for name in self.param_names:
                kept_p = self.params[name][keep_mask]
                kept_m = self.exp_avg[name][keep_mask]
                kept_v = self.exp_avg_sq[name][keep_mask]
                kept_t = self.step_count[name][keep_mask]

                if added_n > 0 and new_params is not None:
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

    def export_canonical_ply(
        self,
        path: Path,
        normalization: AssetNormalization,
        min_opacity: float = 0.005,
    ) -> dict[str, Any]:
        """Export standard binary 3DGS PLY restored to original asset training meters (SH0 or SH3)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            xyz_norm = self.params["xyz"].detach().cpu().numpy().astype(np.float32)
            encoded = (
                self.params["encoded_srgb"]
                .detach()
                .clamp(0.0, float(self.max_encoded_srgb))
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            log_scales_norm = self.params["log_scales"].detach().cpu().numpy().astype(np.float32)
            rotations = self.get_rotations().detach().cpu().numpy().astype(np.float32)
            op_logits = self.params["opacity_logits"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            opacities = 1.0 / (1.0 + np.exp(-op_logits.astype(np.float64)))
            sh_rest = (
                self.params["features_rest"].detach().cpu().numpy().astype(np.float32)
                if self.sh_degree == 3 and "features_rest" in self.params
                else None
            )

        finite = (
            np.all(np.isfinite(xyz_norm), axis=-1)
            & np.all(np.isfinite(encoded), axis=-1)
            & np.all(np.isfinite(log_scales_norm), axis=-1)
            & np.all(np.isfinite(rotations), axis=-1)
            & np.isfinite(op_logits)
        )
        if sh_rest is not None:
            finite = finite & np.all(np.isfinite(sh_rest.reshape(sh_rest.shape[0], -1)), axis=-1)

        mask = finite & (opacities >= float(min_opacity))
        if not np.any(mask) and np.any(finite):
            valid_idx = np.nonzero(finite)[0]
            best = valid_idx[int(np.argmax(opacities[valid_idx]))]
            mask[best] = True

        xyz_m = normalization.restore_positions(xyz_norm[mask])
        log_scales_m = normalization.restore_log_scales(log_scales_norm[mask])
        encoded = encoded[mask]
        rotations = rotations[mask]
        op_logits = op_logits[mask]
        f_dc = ((encoded.astype(np.float64) - 0.5) / SH_C0).astype(np.float32)

        n = int(xyz_m.shape[0])
        dtype_list: list[tuple[str, str]] = [
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
            ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ]
        if sh_rest is not None:
            for rest_idx in range(SH3_REST_FLOATS):
                dtype_list.append((f"f_rest_{rest_idx}", "f4"))
        dtype_list.extend(
            [
                ("opacity", "f4"),
                ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
                ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
            ]
        )

        verts = np.empty(n, dtype=dtype_list)
        if n > 0:
            verts["x"] = xyz_m[:, 0]
            verts["y"] = xyz_m[:, 1]
            verts["z"] = xyz_m[:, 2]
            verts["nx"] = 0.0
            verts["ny"] = 0.0
            verts["nz"] = 0.0
            verts["f_dc_0"] = f_dc[:, 0]
            verts["f_dc_1"] = f_dc[:, 1]
            verts["f_dc_2"] = f_dc[:, 2]
            if sh_rest is not None:
                # Standard 3DGS / FGosmosPlyReader channel-major layout:
                # f_rest_{channel * 15 + basis} = features_rest[:, basis, channel]
                sh_sel = sh_rest[mask]
                for channel in range(3):
                    for basis in range(SH3_REST_BASES):
                        verts[f"f_rest_{channel * SH3_REST_BASES + basis}"] = sh_sel[:, basis, channel]
            verts["opacity"] = op_logits
            verts["scale_0"] = log_scales_m[:, 0]
            verts["scale_1"] = log_scales_m[:, 1]
            verts["scale_2"] = log_scales_m[:, 2]
            verts["rot_0"] = rotations[:, 0]
            verts["rot_1"] = rotations[:, 1]
            verts["rot_2"] = rotations[:, 2]
            verts["rot_3"] = rotations[:, 3]

        fd, tmp_name = tempfile.mkstemp(prefix=".trained_", suffix=".ply", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fp:
                PlyData([PlyElement.describe(verts, "vertex")], text=False).write(fp)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return {
            "path": str(path),
            "exported_count": n,
            "source_count": int(self.num_gaussians),
            "pruned_on_export": int(self.num_gaussians - n),
            "sh_degree": self.sh_degree,
            "f_rest_properties": SH3_REST_FLOATS if sh_rest is not None else 0,
        }
