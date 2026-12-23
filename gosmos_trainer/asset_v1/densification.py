from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_RASTER_ROOT = Path(__file__).resolve().parents[2] / "submodules" / "diff-gaussian-rasterization"
if str(_RASTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_RASTER_ROOT))

from diff_gaussian_rasterization import accumulate_densify_stats

from ..urban_v3.color import extended_srgb_oetf
from ..urban_v3.model import (
    inverse_sigmoid,
    normals_to_surfel_frames,
    quaternions_to_rotation_matrices,
)
from .dataset import AssetNormalization, AssetViewSample, CachedAssetViewStore
from .model import AssetGaussianModel, SH3_REST_BASES


@dataclass(frozen=True)
class AssetDensificationConfig:
    """Scale-invariant densification config in unit bounding-sphere normalized space."""

    densify_from_step: int = 100
    densify_until_step: int = 4500
    grad_threshold: float = 0.00022
    min_split_scale_norm: float = 0.0015
    split_gsd_multiplier: float = 0.65
    aniso_split_ratio: float = 1.40
    split_tangent_shrink: float = 0.55
    split_normal_shrink: float = 0.75
    split_offset_sigma: float = 0.45
    prune_min_opacity: float = 0.005
    polish_prune_min_opacity: float = 0.008
    prune_max_weight_thresh: float = 0.005
    polish_max_weight_thresh: float = 0.010
    prune_max_scale_norm: float = 0.65
    bounds_margin_norm: float = 0.50
    max_invisible_epochs: int = 3
    max_gaussians: int = 800_000
    max_split_per_cycle: int = 40_000
    max_clone_per_cycle: int = 15_000
    residual_seed_views_per_pass: int = 12
    residual_seed_max_points_per_pass: int = 12_000
    residual_seed_error_threshold: float = 0.060


class AssetDensifier:
    """Scale-invariant CUDA AbsGrad densifier supporting SH0/SH3 and translucent/zero-depth assets."""

    def __init__(
        self,
        num_gaussians: int,
        normalization: AssetNormalization,
        device: torch.device,
        config: AssetDensificationConfig | None = None,
    ):
        self.cfg = config or AssetDensificationConfig()
        self.device = device
        self.bound_min = (
            torch.as_tensor(normalization.norm_aabb_min, dtype=torch.float32, device=device)
            - self.cfg.bounds_margin_norm
        )
        self.bound_max = (
            torch.as_tensor(normalization.norm_aabb_max, dtype=torch.float32, device=device)
            + self.cfg.bounds_margin_norm
        )
        self._reset_buffers(num_gaussians, reset_persistent=True)

    def _reset_buffers(self, n: int, reset_persistent: bool = False) -> None:
        self.absgrad_weighted_sum = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.contrib_pixels_sum = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.contrib_weight_sum = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.epoch_max_weight = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.min_obs_gsd = torch.full((n,), 1e6, dtype=torch.float32, device=self.device)
        if reset_persistent:
            self.invisible_epochs = torch.zeros((n,), dtype=torch.int32, device=self.device)
            self.age_epochs = torch.zeros((n,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def accumulate_step(
        self,
        model: AssetGaussianModel,
        sample: AssetViewSample,
        render_out: dict[str, torch.Tensor],
    ) -> None:
        means2d_abs = render_out["means2d_abs"]
        if means2d_abs.grad is None:
            return
        cam = sample.meta.camera_position_norm
        focal = 0.5 * (sample.fx + sample.fy)
        accumulate_densify_stats(
            xyz=model.params["xyz"].detach(),
            means2d_abs_grad=means2d_abs.grad,
            contrib_pixels=render_out["contrib_pixels"],
            contrib_weight=render_out["contrib_weight"],
            max_contrib_weight=render_out["max_contrib_weight"],
            cam_pos=(float(cam[0]), float(cam[1]), float(cam[2])),
            focal_px=float(focal),
            absgrad_weighted_sum=self.absgrad_weighted_sum,
            contrib_pixels_sum=self.contrib_pixels_sum,
            contrib_weight_sum=self.contrib_weight_sum,
            epoch_max_weight=self.epoch_max_weight,
            min_obs_gsd=self.min_obs_gsd,
        )

    @torch.no_grad()
    def densify_and_prune(
        self,
        model: AssetGaussianModel,
        step: int,
        allow_growth: bool = True,
        coarse_stage: bool = False,
        final_compaction: bool = False,
        reserve_headroom: int = 0,
    ) -> dict[str, int]:
        cfg = self.cfg
        n = model.num_gaussians
        if n == 0:
            return {"split_1x2": 0, "split_2x2": 0, "cloned": 0, "pruned": 0, "total": 0}

        seen_this_cycle = self.contrib_pixels_sum > 0.5
        self.invisible_epochs = torch.where(
            seen_this_cycle,
            torch.zeros_like(self.invisible_epochs),
            self.invisible_epochs + 1,
        )
        self.age_epochs = self.age_epochs + 1

        scores = torch.where(
            seen_this_cycle,
            self.absgrad_weighted_sum / self.contrib_pixels_sum.clamp_min(1.0),
            torch.zeros_like(self.absgrad_weighted_sum),
        )

        xyz = model.params["xyz"].detach()
        scales = model.get_scales().detach()
        opacities = model.get_opacities().detach().squeeze(-1)
        s_max = scales.max(dim=-1).values

        in_bounds = (
            (xyz[:, 0] >= self.bound_min[0]) & (xyz[:, 0] <= self.bound_max[0])
            & (xyz[:, 1] >= self.bound_min[1]) & (xyz[:, 1] <= self.bound_max[1])
            & (xyz[:, 2] >= self.bound_min[2]) & (xyz[:, 2] <= self.bound_max[2])
        )

        op_thresh = cfg.polish_prune_min_opacity if final_compaction else cfg.prune_min_opacity
        w_thresh = cfg.polish_max_weight_thresh if final_compaction else cfg.prune_max_weight_thresh

        low_contrib = (self.age_epochs >= 2) & (self.epoch_max_weight < w_thresh)
        dead_mask = (
            (opacities < op_thresh)
            | low_contrib
            | (s_max > cfg.prune_max_scale_norm)
            | (~in_bounds)
            | (self.invisible_epochs >= cfg.max_invisible_epochs)
        )
        keep_mask = ~dead_mask

        can_grow = allow_growth and (cfg.densify_from_step <= step <= cfg.densify_until_step)
        kept_cnt = int(keep_mask.sum().item())
        if can_grow and kept_cnt > int(cfg.max_gaussians * 0.92):
            recycle_cand = keep_mask & (self.age_epochs >= 2) & (self.epoch_max_weight < 0.025)
            recycle_idx = torch.nonzero(recycle_cand, as_tuple=False).squeeze(-1)
            max_recycle = min(int(cfg.max_gaussians * 0.02), int(recycle_idx.numel()))
            if max_recycle > 0:
                if recycle_idx.numel() > max_recycle:
                    lowest = torch.topk(
                        self.epoch_max_weight[recycle_idx], k=max_recycle, largest=False, sorted=False
                    ).indices
                    recycle_idx = recycle_idx[lowest]
                keep_mask[recycle_idx] = False
                kept_cnt = int(keep_mask.sum().item())

        if not bool(keep_mask.any().item()):
            keep_mask[torch.argmax(opacities)] = True
            kept_cnt = 1

        split_2x2_idx = torch.empty((0,), dtype=torch.long, device=self.device)
        split_1x2_idx = torch.empty((0,), dtype=torch.long, device=self.device)
        clone_idx = torch.empty((0,), dtype=torch.long, device=self.device)

        headroom = max(0, cfg.max_gaussians - kept_cnt - max(0, reserve_headroom))

        if can_grow and headroom > 0:
            gsd_mult = 2.0 if coarse_stage else cfg.split_gsd_multiplier
            split_thresh = torch.clamp(self.min_obs_gsd * gsd_mult, min=cfg.min_split_scale_norm, max=0.20)

            high_grad = keep_mask & (scores > cfg.grad_threshold)
            want_split = high_grad & (s_max > split_thresh)
            want_clone = high_grad & (s_max <= split_thresh) & (~coarse_stage)

            coarseness_boost = torch.clamp(s_max / (2.0 * self.min_obs_gsd.clamp_min(0.001)), min=0.5, max=6.0)
            priority = scores * coarseness_boost

            sorted_s, _ = torch.sort(scales, dim=-1)
            aniso_ratio = sorted_s[:, 2] / sorted_s[:, 1].clamp_min(1e-6)

            max_split_parents = min(cfg.max_split_per_cycle, headroom)
            if max_split_parents > 0 and bool(want_split.any().item()):
                cand = torch.nonzero(want_split, as_tuple=False).squeeze(-1)
                if cand.numel() > max_split_parents:
                    top = torch.topk(priority[cand], k=max_split_parents, sorted=False).indices
                    cand = cand[top]
                is_large_iso = (aniso_ratio[cand] <= cfg.aniso_split_ratio) & (s_max[cand] > 0.04)
                iso_cand = cand[is_large_iso]
                other_cand = cand[~is_large_iso]
                extra_hr = max(0, headroom - int(cand.numel()))
                n_2x2 = min(int(iso_cand.numel()), cfg.max_split_per_cycle // 2, extra_hr // 2)
                if n_2x2 > 0:
                    if iso_cand.numel() > n_2x2:
                        top_iso = torch.topk(priority[iso_cand], k=n_2x2, sorted=False).indices
                        mask_2x2 = torch.zeros((iso_cand.numel(),), dtype=torch.bool, device=self.device)
                        mask_2x2[top_iso] = True
                        split_2x2_idx = iso_cand[mask_2x2]
                        split_1x2_idx = torch.cat([other_cand, iso_cand[~mask_2x2]], dim=0)
                    else:
                        split_2x2_idx = iso_cand
                        split_1x2_idx = other_cand
                else:
                    split_1x2_idx = cand
                headroom -= int(split_1x2_idx.numel()) + 3 * int(split_2x2_idx.numel())

            max_clones = min(cfg.max_clone_per_cycle, max(0, headroom))
            if max_clones > 0 and bool(want_clone.any().item()):
                cand = torch.nonzero(want_clone, as_tuple=False).squeeze(-1)
                if cand.numel() > max_clones:
                    top = torch.topk(priority[cand], k=max_clones, sorted=False).indices
                    cand = cand[top]
                clone_idx = cand

        if split_1x2_idx.numel() > 0:
            keep_mask[split_1x2_idx] = False
        if split_2x2_idx.numel() > 0:
            keep_mask[split_2x2_idx] = False

        new_chunks: list[dict[str, torch.Tensor]] = []
        if split_1x2_idx.numel() > 0:
            new_chunks.append(self._build_1x2_major_children(model, split_1x2_idx))
        if split_2x2_idx.numel() > 0:
            new_chunks.append(self._build_2x2_tangent_children(model, split_2x2_idx))
        if clone_idx.numel() > 0:
            new_chunks.append(self._build_clones_transmittance_preserving(model, clone_idx))

        merged_new: dict[str, torch.Tensor] | None = None
        if new_chunks:
            merged_new = {
                k: torch.cat([c[k] for c in new_chunks], dim=0)
                for k in model.param_names
            }

        pruned_total, added_total = model.prune_and_append(keep_mask, merged_new)

        kept_inv = self.invisible_epochs[keep_mask]
        kept_age = self.age_epochs[keep_mask]
        if added_total > 0:
            z_add = torch.zeros((added_total,), dtype=torch.int32, device=self.device)
            self.invisible_epochs = torch.cat([kept_inv, z_add], dim=0)
            self.age_epochs = torch.cat([kept_age, z_add.clone()], dim=0)
        else:
            self.invisible_epochs = kept_inv
            self.age_epochs = kept_age

        self._reset_buffers(model.num_gaussians, reset_persistent=False)

        split_parents = int(split_1x2_idx.numel() + split_2x2_idx.numel())
        return {
            "split_parents": split_parents,
            "split_1x2": int(split_1x2_idx.numel()),
            "split_2x2": int(split_2x2_idx.numel()),
            "cloned": int(clone_idx.numel()),
            "pruned": int(pruned_total - split_parents),
            "added": int(added_total),
            "total": int(model.num_gaussians),
        }

    @torch.no_grad()
    def _build_1x2_major_children(
        self,
        model: AssetGaussianModel,
        parent_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        hp = model.hparams
        p_xyz = model.params["xyz"].detach()[parent_idx]
        p_col = model.params["encoded_srgb"].detach()[parent_idx]
        p_scales = torch.exp(model.params["log_scales"].detach()[parent_idx])
        p_rot = model.get_rotations().detach()[parent_idx]
        p_op = model.get_opacities().detach()[parent_idx]

        R = quaternions_to_rotation_matrices(p_rot)
        ax_v = torch.argmax(p_scales, dim=-1)
        m = parent_idx.shape[0]
        row = torch.arange(m, device=self.device)
        vec_v = R[row, :, ax_v]
        sv = p_scales[row, ax_v]

        child_scales = p_scales.clone()
        child_scales[row, ax_v] = torch.clamp(sv * cfg.split_tangent_shrink, min=hp.min_scale_norm)
        child_log_s = torch.log(child_scales)

        child_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.05, max=0.92)
        child_op_logits = inverse_sigmoid(child_op)

        offset = (cfg.split_offset_sigma * sv)[:, None] * vec_v
        out: dict[str, torch.Tensor] = {
            "xyz": torch.cat([p_xyz + offset, p_xyz - offset], dim=0),
            "encoded_srgb": p_col.repeat(2, 1),
            "log_scales": child_log_s.repeat(2, 1),
            "rotations": p_rot.repeat(2, 1),
            "opacity_logits": child_op_logits.repeat(2, 1),
        }
        if model.sh_degree == 3:
            out["features_rest"] = model.params["features_rest"].detach()[parent_idx].repeat(2, 1, 1)
        return out

    @torch.no_grad()
    def _build_2x2_tangent_children(
        self,
        model: AssetGaussianModel,
        parent_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        hp = model.hparams
        p_xyz = model.params["xyz"].detach()[parent_idx]
        p_col = model.params["encoded_srgb"].detach()[parent_idx]
        p_scales = torch.exp(model.params["log_scales"].detach()[parent_idx])
        p_rot = model.get_rotations().detach()[parent_idx]
        p_op = model.get_opacities().detach()[parent_idx]

        R = quaternions_to_rotation_matrices(p_rot)
        order = torch.argsort(p_scales, dim=-1)
        ax_n, ax_u, ax_v = order[:, 0], order[:, 1], order[:, 2]
        m = parent_idx.shape[0]
        row = torch.arange(m, device=self.device)

        vec_u = R[row, :, ax_u]
        vec_v = R[row, :, ax_v]
        su = p_scales[row, ax_u]
        sv = p_scales[row, ax_v]

        child_scales = p_scales.clone()
        child_scales[row, ax_u] = torch.clamp(su * cfg.split_tangent_shrink, min=hp.min_scale_norm)
        child_scales[row, ax_v] = torch.clamp(sv * cfg.split_tangent_shrink, min=hp.min_scale_norm)
        child_scales[row, ax_n] = torch.clamp(
            p_scales[row, ax_n] * cfg.split_normal_shrink, min=hp.min_scale_norm
        )
        child_log_s = torch.log(child_scales)

        child_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.05, max=0.92)
        child_op_logits = inverse_sigmoid(child_op)

        offsets = [
            (+cfg.split_offset_sigma, +cfg.split_offset_sigma),
            (+cfg.split_offset_sigma, -cfg.split_offset_sigma),
            (-cfg.split_offset_sigma, +cfg.split_offset_sigma),
            (-cfg.split_offset_sigma, -cfg.split_offset_sigma),
        ]
        xyz_list = [
            p_xyz + (du * su)[:, None] * vec_u + (dv * sv)[:, None] * vec_v
            for du, dv in offsets
        ]
        out: dict[str, torch.Tensor] = {
            "xyz": torch.cat(xyz_list, dim=0),
            "encoded_srgb": p_col.repeat(4, 1),
            "log_scales": child_log_s.repeat(4, 1),
            "rotations": p_rot.repeat(4, 1),
            "opacity_logits": child_op_logits.repeat(4, 1),
        }
        if model.sh_degree == 3:
            out["features_rest"] = model.params["features_rest"].detach()[parent_idx].repeat(4, 1, 1)
        return out

    @torch.no_grad()
    def _build_clones_transmittance_preserving(
        self,
        model: AssetGaussianModel,
        idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        p_op = model.get_opacities().detach()[idx]
        half_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.05, max=0.90)
        half_logits = inverse_sigmoid(half_op)
        model.params["opacity_logits"][idx] = half_logits
        out: dict[str, torch.Tensor] = {
            "xyz": model.params["xyz"].detach()[idx].clone(),
            "encoded_srgb": model.params["encoded_srgb"].detach()[idx].clone(),
            "log_scales": model.params["log_scales"].detach()[idx].clone(),
            "rotations": model.get_rotations().detach()[idx].clone(),
            "opacity_logits": half_logits.clone(),
        }
        if model.sh_degree == 3:
            out["features_rest"] = model.params["features_rest"].detach()[idx].clone()
        return out

    @torch.no_grad()
    def depth_residual_seeding(
        self,
        model: AssetGaussianModel,
        store: CachedAssetViewStore,
        rng: np.random.Generator,
    ) -> dict[str, int]:
        """Depth-guided residual seeding strictly on valid depth > 0 pixels (clean no-op on zero-depth assets)."""
        cfg = self.cfg
        if not store.any_view_has_depth:
            return {"seeded": 0}
        headroom = max(0, cfg.max_gaussians - model.num_gaussians)
        if headroom <= 0 or len(store.entries) < 2:
            return {"seeded": 0}

        depth_views = [i for i, e in enumerate(store.entries) if e.has_depth]
        if len(depth_views) < 2:
            return {"seeded": 0}

        k_views = min(cfg.residual_seed_views_per_pass, len(depth_views))
        ranked = sorted(depth_views, key=lambda i: -float(store.view_error_ema[i]))
        chosen = ranked[: max(2, k_views // 2)]
        rest = [i for i in depth_views if i not in set(chosen)]
        if rest and len(chosen) < k_views:
            extra = rng.choice(rest, size=min(k_views - len(chosen), len(rest)), replace=False)
            chosen.extend(int(i) for i in extra)

        samples = [store.get_view(i, scale_level=0) for i in chosen]
        budget = min(cfg.residual_seed_max_points_per_pass, headroom)
        per_view_cap = max(64, budget // max(len(samples), 1))

        seed_xyz_list: list[torch.Tensor] = []
        seed_col_list: list[torch.Tensor] = []
        seed_nrm_list: list[torch.Tensor] = []
        seed_gsd_list: list[torch.Tensor] = []

        for v_i, sample in enumerate(samples):
            render_out = model.render(sample)
            pred_alpha = render_out["alpha"].squeeze(0)
            gt_alpha = sample.gt_alpha.squeeze(0)
            depth = sample.depth_norm.squeeze(0)

            if model.color_domain == "HDR":
                pred_srgb = extended_srgb_oetf(torch.clamp(render_out["color_linear"], min=0.0))
                gt_srgb = extended_srgb_oetf(torch.clamp(sample.gt_premul_color, min=0.0))
            else:
                pred_srgb = render_out["color_srgb"]
                gt_srgb = sample.gt_premul_color

            err_map = (pred_srgb - gt_srgb).abs().mean(dim=0)
            alpha_gap = torch.relu(gt_alpha - pred_alpha)

            dz_x = torch.zeros_like(depth)
            dz_y = torch.zeros_like(depth)
            dz_x[:, 1:-1] = torch.maximum(
                (depth[:, 1:-1] - depth[:, :-2]).abs(),
                (depth[:, 1:-1] - depth[:, 2:]).abs(),
            )
            dz_y[1:-1, :] = torch.maximum(
                (depth[1:-1, :] - depth[:-2, :]).abs(),
                (depth[1:-1, :] - depth[2:, :]).abs(),
            )
            smooth_depth = torch.maximum(dz_x, dz_y) < (0.04 * depth.clamp_min(1e-3))

            seed_score = err_map + 2.0 * alpha_gap
            valid = (
                (gt_alpha > 0.65)
                & (depth > 0.0)
                & smooth_depth
                & ((err_map > cfg.residual_seed_error_threshold) | (alpha_gap > 0.15))
            )
            ys, xs = torch.nonzero(valid, as_tuple=True)
            if ys.numel() == 0:
                continue

            if ys.numel() > per_view_cap * 3:
                top = torch.topk(seed_score[ys, xs], k=per_view_cap * 3, sorted=False).indices
                ys, xs = ys[top], xs[top]

            z = depth[ys, xs]
            cam_x = (xs.to(torch.float32) + 0.5 - sample.cx) * z / sample.fx
            cam_y = (ys.to(torch.float32) + 0.5 - sample.cy) * z / sample.fy
            p_cam = torch.stack([cam_x, cam_y, z], dim=-1)

            w2c = torch.as_tensor(sample.meta.world_to_camera_norm, dtype=torch.float32, device=self.device)
            p_world = (p_cam - w2c[:3, 3][None, :]) @ w2c[:3, :3]

            in_b = (
                (p_world[:, 0] >= self.bound_min[0]) & (p_world[:, 0] <= self.bound_max[0])
                & (p_world[:, 1] >= self.bound_min[1]) & (p_world[:, 1] <= self.bound_max[1])
                & (p_world[:, 2] >= self.bound_min[2]) & (p_world[:, 2] <= self.bound_max[2])
            )
            if not bool(in_b.any().item()):
                continue

            verified = torch.zeros((p_world.shape[0],), dtype=torch.bool, device=self.device)
            for v_j, other in enumerate(samples):
                if v_j == v_i:
                    continue
                ow2c = torch.as_tensor(other.meta.world_to_camera_norm, dtype=torch.float32, device=self.device)
                op_cam = p_world @ ow2c[:3, :3].T + ow2c[:3, 3][None, :]
                oz = op_cam[:, 2]
                in_front = oz > 1e-3
                if not bool(in_front.any().item()):
                    continue
                ou = torch.floor(op_cam[:, 0] * other.fx / oz.clamp_min(1e-4) + other.cx).long()
                ov = torch.floor(op_cam[:, 1] * other.fy / oz.clamp_min(1e-4) + other.cy).long()
                in_img = in_front & (ou >= 0) & (ou < other.width) & (ov >= 0) & (ov < other.height)
                if not bool(in_img.any().item()):
                    continue
                other_d = other.depth_norm[0, ov[in_img], ou[in_img]]
                tol = torch.clamp(oz[in_img] * 0.04, min=0.01, max=0.25)
                match = (other_d > 0.0) & ((other_d - oz[in_img]).abs() <= tol)
                idx_in = torch.nonzero(in_img, as_tuple=False).squeeze(-1)
                verified[idx_in[match]] = True

            keep_v = verified & in_b
            if not bool(keep_v.any().item()):
                continue

            ys_k, xs_k = ys[keep_v], xs[keep_v]
            p_k = p_world[keep_v]
            z_k = z[keep_v]
            if p_k.shape[0] > per_view_cap:
                top = torch.topk(seed_score[ys_k, xs_k], k=per_view_cap, sorted=False).indices
                ys_k, xs_k, p_k, z_k = ys_k[top], xs_k[top], p_k[top], z_k[top]

            # Finite-difference camera-space surface normal from depth (no disk normal/ required)
            h_d, w_d = depth.shape
            ys_c = ys_k.clamp(1, h_d - 2)
            xs_c = xs_k.clamp(1, w_d - 2)
            dz_dx = 0.5 * (depth[ys_c, xs_c + 1] - depth[ys_c, xs_c - 1])
            dz_dy = 0.5 * (depth[ys_c + 1, xs_c] - depth[ys_c - 1, xs_c])
            vx = torch.stack([z_k / sample.fx, torch.zeros_like(z_k), dz_dx], dim=-1)
            vy = torch.stack([torch.zeros_like(z_k), z_k / sample.fy, dz_dy], dim=-1)
            n_cam = torch.nn.functional.normalize(torch.linalg.cross(vy, vx, dim=-1), dim=-1)
            n_cam = torch.where((n_cam[:, 2] > 0.0)[:, None], -n_cam, n_cam)
            nrm_k = torch.nn.functional.normalize(n_cam @ w2c[:3, :3], dim=-1)

            a_k = gt_alpha[ys_k, xs_k].clamp_min(0.1)[:, None]
            col_k = (gt_srgb[:, ys_k, xs_k].T / a_k).clamp(0.0, float(model.max_encoded_srgb))
            focal = 0.5 * (sample.fx + sample.fy)
            gsd_k = (z_k / max(focal, 1.0)).clamp(min=model.hparams.min_scale_norm, max=0.15)

            seed_xyz_list.append(p_k)
            seed_col_list.append(col_k)
            seed_nrm_list.append(nrm_k)
            seed_gsd_list.append(gsd_k)

        if not seed_xyz_list:
            return {"seeded": 0}

        seed_xyz = torch.cat(seed_xyz_list, dim=0)
        seed_col = torch.cat(seed_col_list, dim=0)
        seed_nrm = torch.cat(seed_nrm_list, dim=0)
        seed_gsd = torch.cat(seed_gsd_list, dim=0)

        if seed_xyz.shape[0] > budget:
            perm = torch.randperm(seed_xyz.shape[0], device=self.device)[:budget]
            seed_xyz = seed_xyz[perm]
            seed_col = seed_col[perm]
            seed_nrm = seed_nrm[perm]
            seed_gsd = seed_gsd[perm]

        quats, has_nrm = normals_to_surfel_frames(seed_nrm)
        hp = model.hparams
        s_t = torch.clamp(seed_gsd * 1.20, min=hp.min_scale_norm, max=hp.max_scale_norm)
        s_n = torch.where(has_nrm, torch.clamp(seed_gsd * 0.35, min=hp.min_scale_norm), s_t)
        scales_3d = torch.stack([s_t, s_t, s_n], dim=-1)
        init_op = torch.full((seed_xyz.shape[0], 1), 0.70, dtype=torch.float32, device=self.device)

        new_params: dict[str, torch.Tensor] = {
            "xyz": seed_xyz,
            "encoded_srgb": seed_col,
            "log_scales": torch.log(scales_3d),
            "rotations": quats,
            "opacity_logits": inverse_sigmoid(init_op),
        }
        if model.sh_degree == 3:
            new_params["features_rest"] = torch.zeros(
                (seed_xyz.shape[0], SH3_REST_BASES, 3),
                dtype=torch.float32,
                device=self.device,
            )

        keep_all = torch.ones((model.num_gaussians,), dtype=torch.bool, device=self.device)
        _, added = model.prune_and_append(keep_all, new_params)
        if added > 0:
            z_add = torch.zeros((added,), dtype=torch.int32, device=self.device)
            self.invisible_epochs = torch.cat([self.invisible_epochs, z_add], dim=0)
            self.age_epochs = torch.cat([self.age_epochs, z_add.clone()], dim=0)
            self._reset_buffers(model.num_gaussians, reset_persistent=False)

        return {"seeded": int(added)}
