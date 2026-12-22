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

from .color import extended_srgb_oetf
from .dataset import (
    CachedTileViewStore,
    MASK_INSIDE_TILE_TARGET,
    UrbanTileDataset,
    UrbanViewSample,
)
from .model import (
    UrbanGaussianModel,
    inverse_sigmoid,
    normals_to_surfel_frames,
    quaternions_to_rotation_matrices,
)


@dataclass(frozen=True)
class DensificationConfig:
    densify_from_step: int = 800
    densify_until_step: int = 11000
    grad_threshold: float = 0.00022
    min_split_scale_m: float = 0.003
    outer_halo_min_split_scale_m: float = 0.050
    outer_halo_grad_mult: float = 3.0
    seam_collar_m: float = 2.5
    split_gsd_multiplier: float = 0.55
    aniso_split_ratio: float = 1.35
    split_tangent_shrink: float = 0.55
    split_normal_shrink: float = 0.75
    split_offset_sigma: float = 0.45
    prune_min_opacity: float = 0.025
    polish_prune_min_opacity: float = 0.045
    prune_max_weight_thresh: float = 0.025
    polish_max_weight_thresh: float = 0.040
    prune_max_scale_m: float = 1.60
    max_invisible_epochs: int = 2
    max_gaussians_per_tile: int = 2_400_000
    max_split_per_cycle: int = 110_000
    max_clone_per_cycle: int = 30_000
    residual_seed_views_per_pass: int = 32
    residual_seed_max_points_per_pass: int = 50_000
    residual_seed_error_threshold: float = 0.050
    residual_seed_alpha_hole_threshold: float = 0.85
    residual_parent_attenuate: float = 0.30


class UrbanDensifier:
    """Zero-sync CUDA Pixel-GS AbsGrad + RadSplat max-weight pruning + halo-tiered 1x2/2x2 split."""

    def __init__(
        self,
        num_gaussians: int,
        tile_min_m: np.ndarray,
        tile_max_m: np.ndarray,
        halo_min_m: np.ndarray,
        halo_max_m: np.ndarray,
        device: torch.device,
        config: DensificationConfig | None = None,
    ):
        self.cfg = config or DensificationConfig()
        self.device = device
        self.tile_min = torch.as_tensor(tile_min_m, dtype=torch.float32, device=device)
        self.tile_max = torch.as_tensor(tile_max_m, dtype=torch.float32, device=device)
        self.collar_min = self.tile_min - self.cfg.seam_collar_m
        self.collar_max = self.tile_max + self.cfg.seam_collar_m
        self.halo_min = torch.as_tensor(halo_min_m, dtype=torch.float32, device=device)
        self.halo_max = torch.as_tensor(halo_max_m, dtype=torch.float32, device=device)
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
        model: UrbanGaussianModel,
        sample: UrbanViewSample,
        render_out: dict[str, torch.Tensor],
    ) -> None:
        means2d_abs = render_out["means2d_abs"]
        if means2d_abs.grad is None:
            return
        cam = sample.meta.camera_position_training_m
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
        model: UrbanGaussianModel,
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
        # Prevent low-altitude flat water/ground slabs from drifting below the vertical tile floor (Y = tile_max[1])
        if float((self.tile_max[1] - self.tile_min[1]).item()) > 2.0:
            xyz[:, 1].clamp_(min=float(self.halo_min[1].item()) + 0.02, max=float(self.tile_max[1].item()) - 0.02)
        scales = model.get_scales().detach()
        opacities = model.get_opacities().detach().squeeze(-1)
        s_max = scales.max(dim=-1).values

        in_halo = (
            (xyz[:, 0] >= self.halo_min[0]) & (xyz[:, 0] <= self.halo_max[0])
            & (xyz[:, 1] >= self.halo_min[1]) & (xyz[:, 1] <= self.halo_max[1])
            & (xyz[:, 2] >= self.halo_min[2]) & (xyz[:, 2] <= self.halo_max[2])
        )
        in_core_collar = (
            (xyz[:, 0] >= self.collar_min[0]) & (xyz[:, 0] <= self.collar_max[0])
            & (xyz[:, 1] >= self.collar_min[1]) & (xyz[:, 1] <= self.collar_max[1])
            & (xyz[:, 2] >= self.collar_min[2]) & (xyz[:, 2] <= self.collar_max[2])
        )

        op_thresh = cfg.polish_prune_min_opacity if final_compaction else cfg.prune_min_opacity
        w_thresh = cfg.polish_max_weight_thresh if final_compaction else cfg.prune_max_weight_thresh

        # RadSplat view-invariant max-weight pruning (with 1-epoch grace for newborn children).
        # Scale the macro-scale prune ceiling with observed GSD so distant upper-hemisphere-only
        # patches (GSD ~0.20-0.30 m) are never guillotined while bridging gaps.
        low_contrib = (self.age_epochs >= 2) & (self.epoch_max_weight < w_thresh)
        max_allowed_scale = torch.where(
            self.min_obs_gsd < 1e5,
            torch.clamp(self.min_obs_gsd * 24.0, min=cfg.prune_max_scale_m, max=3.50),
            torch.full_like(s_max, cfg.prune_max_scale_m),
        )
        dead_mask = (
            (opacities < op_thresh)
            | low_contrib
            | (s_max > max_allowed_scale)
            | (~in_halo)
            | (self.invisible_epochs >= cfg.max_invisible_epochs)
        )
        keep_mask = ~dead_mask

        # Surgical budget-recycling soft compaction: recycle ONLY redundant small splats
        # (s_max < 0.08m, max_weight < 0.045, capped at 2.0%) so macro/mid structural wall slabs
        # on lower-view corners are never accidentally punched out!
        can_grow = allow_growth and (cfg.densify_from_step <= step <= cfg.densify_until_step)
        kept_cnt = int(keep_mask.sum().item())
        if can_grow and kept_cnt > int(cfg.max_gaussians_per_tile * 0.90):
            recycle_cand = keep_mask & (self.age_epochs >= 2) & (s_max < 0.08) & (self.epoch_max_weight < 0.045)
            recycle_idx = torch.nonzero(recycle_cand, as_tuple=False).squeeze(-1)
            max_recycle = min(int(cfg.max_gaussians_per_tile * 0.020), int(recycle_idx.numel()))
            if max_recycle > 0:
                if recycle_idx.numel() > max_recycle:
                    lowest = torch.topk(self.epoch_max_weight[recycle_idx], k=max_recycle, largest=False, sorted=False).indices
                    recycle_idx = recycle_idx[lowest]
                keep_mask[recycle_idx] = False
                kept_cnt = int(keep_mask.sum().item())

        if not bool(keep_mask.any().item()):
            # Safety guard: never wipe 100% of Gaussians
            keep_mask[torch.argmax(opacities)] = True
            kept_cnt = 1

        split_2x2_idx = torch.empty((0,), dtype=torch.long, device=self.device)
        split_1x2_idx = torch.empty((0,), dtype=torch.long, device=self.device)
        clone_idx = torch.empty((0,), dtype=torch.long, device=self.device)

        headroom = max(0, cfg.max_gaussians_per_tile - kept_cnt - max(0, reserve_headroom))

        if can_grow and headroom > 0:
            # Concentrate 100% of split/clone budget inside core tile + 2.5m seam collar (zero outer-halo bloat!)
            gsd_mult = 2.0 if coarse_stage else cfg.split_gsd_multiplier
            split_thresh = torch.clamp(self.min_obs_gsd * gsd_mult, min=cfg.min_split_scale_m, max=0.50)

            high_grad = keep_mask & in_core_collar & (scores > cfg.grad_threshold)
            want_split = high_grad & (s_max > split_thresh)
            want_clone = high_grad & (s_max <= split_thresh) & (~coarse_stage)

            # Prioritize coarse blurry patches (high score * scale/GSD excess) in ONE unified queue
            # so large isotropic blurry slabs are NEVER starved by already-fine anisotropic splats!
            coarseness_boost = torch.clamp(s_max / (2.0 * self.min_obs_gsd.clamp_min(0.002)), min=0.5, max=6.0)
            priority = scores * coarseness_boost

            sorted_s, _ = torch.sort(scales, dim=-1)
            aniso_ratio = sorted_s[:, 2] / sorted_s[:, 1].clamp_min(1e-5)

            max_split_parents = min(cfg.max_split_per_cycle, headroom)
            if max_split_parents > 0 and bool(want_split.any().item()):
                cand = torch.nonzero(want_split, as_tuple=False).squeeze(-1)
                if cand.numel() > max_split_parents:
                    top = torch.topk(priority[cand], k=max_split_parents, sorted=False).indices
                    cand = cand[top]
                # Use 2x2 (+3 net) for large isotropic slabs only up to available extra headroom;
                # every remaining top-priority isotropic or elongated parent gets 1x2 major-axis split (+1 net)!
                is_large_iso = (aniso_ratio[cand] <= cfg.aniso_split_ratio) & (s_max[cand] > 0.08)
                iso_cand = cand[is_large_iso]
                other_cand = cand[~is_large_iso]
                # Each 2x2 uses +2 extra headroom over 1x2; only upgrade when headroom comfortably exceeds cand.numel()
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
                for k in UrbanGaussianModel.PARAM_NAMES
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
        model: UrbanGaussianModel,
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
        child_scales[row, ax_v] = torch.clamp(sv * cfg.split_tangent_shrink, min=hp.min_scale_m)
        child_log_s = torch.log(child_scales)

        # Transmittance-preserving split opacity: 1 - sqrt(1 - p_op)
        child_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.15, max=0.92)
        child_op_logits = inverse_sigmoid(child_op)

        offset = (cfg.split_offset_sigma * sv)[:, None] * vec_v
        return {
            "xyz": torch.cat([p_xyz + offset, p_xyz - offset], dim=0),
            "encoded_srgb": p_col.repeat(2, 1),
            "log_scales": child_log_s.repeat(2, 1),
            "rotations": p_rot.repeat(2, 1),
            "opacity_logits": child_op_logits.repeat(2, 1),
        }

    @torch.no_grad()
    def _build_2x2_tangent_children(
        self,
        model: UrbanGaussianModel,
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
        child_scales[row, ax_u] = torch.clamp(su * cfg.split_tangent_shrink, min=hp.min_scale_m)
        child_scales[row, ax_v] = torch.clamp(sv * cfg.split_tangent_shrink, min=hp.min_scale_m)
        child_scales[row, ax_n] = torch.clamp(
            p_scales[row, ax_n] * cfg.split_normal_shrink, min=hp.min_scale_m
        )
        child_log_s = torch.log(child_scales)

        child_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.15, max=0.92)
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
        return {
            "xyz": torch.cat(xyz_list, dim=0),
            "encoded_srgb": p_col.repeat(4, 1),
            "log_scales": child_log_s.repeat(4, 1),
            "rotations": p_rot.repeat(4, 1),
            "opacity_logits": child_op_logits.repeat(4, 1),
        }

    @torch.no_grad()
    def _build_clones_transmittance_preserving(
        self,
        model: UrbanGaussianModel,
        idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        p_op = model.get_opacities().detach()[idx]
        half_op = torch.clamp(1.0 - torch.sqrt((1.0 - p_op).clamp_min(1e-4)), min=0.10, max=0.90)
        half_logits = inverse_sigmoid(half_op)
        # Preserve local transmittance across original + clone
        model.params["opacity_logits"][idx] = half_logits
        return {
            "xyz": model.params["xyz"].detach()[idx].clone(),
            "encoded_srgb": model.params["encoded_srgb"].detach()[idx].clone(),
            "log_scales": model.params["log_scales"].detach()[idx].clone(),
            "rotations": model.get_rotations().detach()[idx].clone(),
            "opacity_logits": half_logits.clone(),
        }

    @torch.no_grad()
    def replace_in_place_residual_seeding(
        self,
        model: UrbanGaussianModel,
        store: CachedTileViewStore,
        rng: np.random.Generator,
        alpha_hole_only: bool = False,
    ) -> dict[str, int]:
        """Epoch-aligned residual & alpha-hole seeding across near and far upper-hemisphere views."""
        cfg = self.cfg
        headroom = max(0, cfg.max_gaussians_per_tile - model.num_gaussians)
        if headroom <= 0 or len(store.entries) < 2:
            return {"seeded": 0, "attenuated_parents": 0}

        # Pick 3 stratified groups: worst foreground alpha-hole views, worst RGB error views, and
        # spread upper-hemisphere / random views so far dome holes always have overlapping peers
        # to cross-verify depth against.
        n_entries = len(store.entries)
        k_views = min(cfg.residual_seed_views_per_pass, n_entries)
        chosen_set: list[int] = []
        seen_idx: set[int] = set()

        def _add_idx(idx_val: int) -> None:
            if idx_val not in seen_idx and len(chosen_set) < k_views:
                seen_idx.add(idx_val)
                chosen_set.append(idx_val)

        hole_k = max(2, k_views // 3)
        for i in np.argsort(-store.view_hole_ema):
            if len(chosen_set) >= hole_k or store.view_hole_ema[int(i)] <= 1e-6:
                break
            _add_idx(int(i))

        err_k = len(chosen_set) + max(2, k_views // 3)
        for i in np.argsort(-store.view_error_ema):
            if len(chosen_set) >= err_k:
                break
            _add_idx(int(i))

        # Guarantee azimuth-spread tier3_oblique peers whenever dome views exist so far-range
        # alpha-hole seeds can always cross-verify multi-view depth cleanly.
        t3_indices = [idx for idx, e in enumerate(store.entries) if e.meta.tier == "tier3_oblique"]
        if t3_indices and len(chosen_set) < k_views:
            t3_want = min(8, len(t3_indices), k_views - len(chosen_set))
            if t3_want > 0:
                stride_t3 = max(1, len(t3_indices) // t3_want)
                offset_t3 = int(rng.integers(0, len(t3_indices)))
                for j in range(t3_want):
                    _add_idx(t3_indices[(offset_t3 + j * stride_t3) % len(t3_indices)])

        rest = [i for i in range(n_entries) if i not in seen_idx]
        if rest and len(chosen_set) < k_views:
            for i in rng.choice(rest, size=min(k_views - len(chosen_set), len(rest)), replace=False):
                _add_idx(int(i))

        samples = [store.get_view(i, scale_level=0) for i in chosen_set]
        budget = min(cfg.residual_seed_max_points_per_pass, headroom)
        per_view_cap = max(128, budget // max(len(samples), 1))

        seed_xyz_list: list[torch.Tensor] = []
        seed_col_list: list[torch.Tensor] = []
        seed_nrm_list: list[torch.Tensor] = []
        seed_gsd_list: list[torch.Tensor] = []
        seed_is_hole_list: list[torch.Tensor] = []

        for v_i, sample in enumerate(samples):
            render_out = model.render(sample)
            pred_srgb = extended_srgb_oetf(torch.clamp(render_out["color_linear"], min=0.0))
            err_map = (pred_srgb - sample.gt_srgb).abs().mean(dim=0)
            alpha = render_out["alpha"].squeeze(0)

            depth = sample.depth_m.squeeze(0)
            mask = sample.mask_u8.squeeze(0)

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
            smooth_depth = torch.maximum(dz_x, dz_y) < (0.04 * depth.clamp_min(0.1))

            is_hole = alpha < cfg.residual_seed_alpha_hole_threshold
            seed_score = err_map + torch.where(is_hole, 2.5 * (1.0 - alpha), torch.zeros_like(alpha))
            if alpha_hole_only:
                trigger = is_hole
            else:
                trigger = (err_map > cfg.residual_seed_error_threshold) | is_hole

            valid = (
                (mask == MASK_INSIDE_TILE_TARGET)
                & (depth > 0.25)
                & smooth_depth
                & trigger
            )
            ys, xs = torch.nonzero(valid, as_tuple=True)
            if ys.numel() == 0:
                continue

            scores_v = seed_score[ys, xs]
            if ys.numel() > per_view_cap * 3:
                top = torch.topk(scores_v, k=per_view_cap * 3, sorted=False).indices
                ys, xs = ys[top], xs[top]

            z = depth[ys, xs]
            cam_x = (xs.to(torch.float32) + 0.5 - sample.cx) * z / sample.fx
            cam_y = (ys.to(torch.float32) + 0.5 - sample.cy) * z / sample.fy
            p_cam = torch.stack([cam_x, cam_y, z], dim=-1)

            w2c = torch.as_tensor(sample.meta.world_to_camera, dtype=torch.float32, device=self.device)
            p_world = (p_cam - w2c[:3, 3][None, :]) @ w2c[:3, :3]

            # Restrict residual seeding strictly to core tile + 2.5 m seam collar (zero wasted outer halo seeds!)
            in_collar = (
                (p_world[:, 0] >= self.collar_min[0]) & (p_world[:, 0] <= self.collar_max[0])
                & (p_world[:, 1] >= self.collar_min[1]) & (p_world[:, 1] <= self.collar_max[1])
                & (p_world[:, 2] >= self.collar_min[2]) & (p_world[:, 2] <= self.collar_max[2])
            )
            if not bool(in_collar.any().item()):
                continue

            verified = torch.zeros((p_world.shape[0],), dtype=torch.bool, device=self.device)
            for v_j, other in enumerate(samples):
                if v_j == v_i:
                    continue
                ow2c = torch.as_tensor(other.meta.world_to_camera, dtype=torch.float32, device=self.device)
                op_cam = p_world @ ow2c[:3, :3].T + ow2c[:3, 3][None, :]
                oz = op_cam[:, 2]
                in_front = oz > 0.25
                if not bool(in_front.any().item()):
                    continue
                ou = torch.floor(op_cam[:, 0] * other.fx / oz.clamp_min(1e-4) + other.cx).long()
                ov = torch.floor(op_cam[:, 1] * other.fy / oz.clamp_min(1e-4) + other.cy).long()
                in_img = in_front & (ou >= 0) & (ou < other.width) & (ov >= 0) & (ov < other.height)
                if not bool(in_img.any().item()):
                    continue
                other_d = other.depth_m[0, ov[in_img], ou[in_img]]
                # Scale multi-view depth tolerance proportionally with distance up to 6 m so
                # 350-450 m upper-hemisphere views cross-verify cleanly on oblique facades.
                tol = torch.clamp(oz[in_img] * 0.035, min=0.08, max=6.0)
                match = (other_d > 0.25) & ((other_d - oz[in_img]).abs() <= tol)
                idx_in = torch.nonzero(in_img, as_tuple=False).squeeze(-1)
                verified[idx_in[match]] = True

            keep_v = verified & in_collar
            if not bool(keep_v.any().item()):
                continue

            ys_k, xs_k = ys[keep_v], xs[keep_v]
            p_k = p_world[keep_v]
            z_k = z[keep_v]
            if p_k.shape[0] > per_view_cap:
                top = torch.topk(seed_score[ys_k, xs_k], k=per_view_cap, sorted=False).indices
                ys_k, xs_k, p_k, z_k = ys_k[top], xs_k[top], p_k[top], z_k[top]

            # Lazy load normal map if present; otherwise derive crisp surface normals on GPU from depth_m
            normal_map = UrbanTileDataset.load_normal_to_device(sample.meta, self.device)
            if normal_map is not None:
                nrm_k = normal_map[:, ys_k, xs_k].T
            else:
                # Finite-difference camera-space surface normal transformed to training world frame
                h_d, w_d = depth.shape
                ys_c = ys_k.clamp(1, h_d - 2)
                xs_c = xs_k.clamp(1, w_d - 2)
                z_l = depth[ys_c, xs_c - 1]
                z_r = depth[ys_c, xs_c + 1]
                z_u = depth[ys_c - 1, xs_c]
                z_d = depth[ys_c + 1, xs_c]
                dz_dx = 0.5 * (z_r - z_l)
                dz_dy = 0.5 * (z_d - z_u)
                vx = torch.stack([z_k / sample.fx, torch.zeros_like(z_k), dz_dx], dim=-1)
                vy = torch.stack([torch.zeros_like(z_k), z_k / sample.fy, dz_dy], dim=-1)
                n_cam = torch.nn.functional.normalize(torch.linalg.cross(vy, vx, dim=-1), dim=-1)
                # Ensure normal faces camera (-Z_cam)
                flip = (n_cam[:, 2] > 0.0)[:, None]
                n_cam = torch.where(flip, -n_cam, n_cam)
                nrm_k = torch.nn.functional.normalize(n_cam @ w2c[:3, :3], dim=-1)
            focal = 0.5 * (sample.fx + sample.fy)
            gsd_k = (z_k / max(focal, 1.0)).clamp(min=0.002, max=0.45)
            seed_xyz_list.append(p_k)
            seed_col_list.append(sample.gt_srgb[:, ys_k, xs_k].T)
            seed_nrm_list.append(nrm_k)
            seed_gsd_list.append(gsd_k)
            seed_is_hole_list.append(is_hole[ys_k, xs_k])

        if not seed_xyz_list:
            return {"seeded": 0, "attenuated_parents": 0}

        seed_xyz = torch.cat(seed_xyz_list, dim=0)
        seed_col = torch.cat(seed_col_list, dim=0)
        seed_nrm = torch.cat(seed_nrm_list, dim=0)
        seed_gsd = torch.cat(seed_gsd_list, dim=0)
        seed_is_hole = torch.cat(seed_is_hole_list, dim=0)

        if seed_xyz.shape[0] > budget:
            # Always keep alpha-hole seeds ahead of non-hole RGB refinement seeds
            hole_idx = torch.nonzero(seed_is_hole, as_tuple=False).squeeze(-1)
            non_hole_idx = torch.nonzero(~seed_is_hole, as_tuple=False).squeeze(-1)
            if hole_idx.numel() >= budget:
                perm = hole_idx[torch.randperm(hole_idx.numel(), device=self.device)[:budget]]
            else:
                rem = budget - int(hole_idx.numel())
                perm_nh = non_hole_idx[torch.randperm(non_hole_idx.numel(), device=self.device)[:rem]]
                perm = torch.cat([hole_idx, perm_nh], dim=0)
            seed_xyz = seed_xyz[perm]
            seed_col = seed_col[perm]
            seed_nrm = seed_nrm[perm]
            seed_gsd = seed_gsd[perm]
            seed_is_hole = seed_is_hole[perm]

        non_hole_mask = ~seed_is_hole
        attenuated_count = (
            self._attenuate_coarse_parents(model, seed_xyz[non_hole_mask], seed_gsd[non_hole_mask])
            if bool(non_hole_mask.any().item())
            else 0
        )

        quats, has_nrm = normals_to_surfel_frames(seed_nrm)
        hp = model.hparams
        s_mult = torch.where(seed_is_hole, torch.full_like(seed_gsd, 1.45), torch.full_like(seed_gsd, 1.15))
        s_t = torch.clamp(seed_gsd * s_mult, min=hp.min_scale_m, max=hp.max_scale_m)
        s_n = torch.where(has_nrm, torch.clamp(seed_gsd * 0.40, min=hp.min_scale_m), s_t)
        scales_3d = torch.stack([s_t, s_t, s_n], dim=-1)
        init_op = torch.where(seed_is_hole, torch.full_like(seed_gsd, 0.85), torch.full_like(seed_gsd, 0.65)).unsqueeze(-1)
        op_logits = inverse_sigmoid(init_op)

        new_params = {
            "xyz": seed_xyz,
            "encoded_srgb": seed_col.clamp(0.0, float(model.hparams.max_encoded_srgb)),
            "log_scales": torch.log(scales_3d),
            "rotations": quats,
            "opacity_logits": op_logits,
        }
        keep_all = torch.ones((model.num_gaussians,), dtype=torch.bool, device=self.device)
        _, added = model.prune_and_append(keep_all, new_params)
        if added > 0:
            z_add = torch.zeros((added,), dtype=torch.int32, device=self.device)
            self.invisible_epochs = torch.cat([self.invisible_epochs, z_add], dim=0)
            self.age_epochs = torch.cat([self.age_epochs, z_add.clone()], dim=0)
            # Only called immediately after densify_and_prune, so buffers are already zero!
            self._reset_buffers(model.num_gaussians, reset_persistent=False)

        return {"seeded": int(added), "attenuated_parents": int(attenuated_count)}

    @torch.no_grad()
    def _attenuate_coarse_parents(
        self,
        model: UrbanGaussianModel,
        seed_xyz: torch.Tensor,
        seed_gsd: torch.Tensor,
        voxel_size_m: float = 0.25,
    ) -> int:
        if model.num_gaussians == 0 or seed_xyz.numel() == 0:
            return 0
        xyz = model.params["xyz"].detach()
        s_max = model.get_scales().detach().max(dim=-1).values
        coarse_thresh = max(0.03, float(seed_gsd.median().item()) * 3.0)
        coarse_idx = torch.nonzero(s_max > coarse_thresh, as_tuple=False).squeeze(-1)
        if coarse_idx.numel() == 0:
            return 0

        origin = self.halo_min - 1.0
        s_vox = torch.floor((seed_xyz - origin[None, :]) / voxel_size_m).long()
        p_vox = torch.floor((xyz[coarse_idx] - origin[None, :]) / voxel_size_m).long()

        stride_y = 65536
        stride_x = stride_y * 65536
        s_keys = torch.unique(s_vox[:, 0] * stride_x + s_vox[:, 1] * stride_y + s_vox[:, 2])
        p_keys = p_vox[:, 0] * stride_x + p_vox[:, 1] * stride_y + p_vox[:, 2]

        pos = torch.searchsorted(s_keys, p_keys).clamp(max=s_keys.numel() - 1)
        hit = s_keys[pos] == p_keys
        hit_indices = coarse_idx[hit]
        if hit_indices.numel() > 0:
            model.attenuate_opacity_by_indices(hit_indices, factor=self.cfg.residual_parent_attenuate)
        return int(hit_indices.numel())
