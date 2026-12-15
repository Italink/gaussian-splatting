from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim

from .color import extended_srgb_eotf, extended_srgb_oetf
from .dataset import (
    MASK_FREE_SPACE_THROUGH_TILE,
    MASK_INSIDE_TILE_TARGET,
)


@dataclass(frozen=True)
class LossWeights:
    l1_weight: float = 0.8
    ssim_weight: float = 0.2
    edge_weight: float = 0.14
    free_space_weight: float = 2.0
    depth_init: float = 0.42
    depth_final: float = 0.16
    depth_deadzone_m: float = 0.005
    coverage_init: float = 0.16
    coverage_final: float = 0.08
    flat_weight: float = 0.008
    flat_ratio_limit: float = 0.30
    aniso_weight: float = 0.002
    aniso_ratio_limit: float = 32.0
    opacity_sparsity_weight: float = 0.0


_SOBEL_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sobel_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _SOBEL_CACHE.get(device)
    if cached is not None:
        return cached
    kx = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0) * 0.25
    ky = torch.tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0) * 0.25
    _SOBEL_CACHE[device] = (kx, ky)
    return kx, ky


def cosine_anneal(
    step: int,
    total_steps: int,
    start_frac: float,
    end_frac: float,
    val_init: float,
    val_final: float,
) -> float:
    if total_steps <= 1:
        return val_final
    frac = step / float(total_steps - 1)
    if frac <= start_frac:
        return val_init
    if frac >= end_frac:
        return val_final
    u = (frac - start_frac) / max(end_frac - start_frac, 1e-6)
    return val_final + 0.5 * (val_init - val_final) * (1.0 + math.cos(math.pi * u))


def compute_urban_v3_loss(
    pred_linear: torch.Tensor,
    pred_alpha: torch.Tensor,
    pred_depth_premul: torch.Tensor,
    gt_srgb: torch.Tensor,
    gt_depth_m: torch.Tensor,
    gt_log_depth: torch.Tensor,
    mask_u8: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    contrib_pixels: torch.Tensor | None,
    target_bbox: tuple[int, int, int, int] | None,
    step: int,
    total_steps: int,
    in_polish: bool = False,
    weights: LossWeights | None = None,
    rand_bg_srgb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-frequency GPU loss: L1 + bbox SSIM + Sobel high-freq edge + hull free-space + annealed hull depth + RD sparsity."""
    w = weights or LossWeights()
    _, height, width = pred_linear.shape
    num_pixels = float(max(width * height, 1))

    m_target = mask_u8 == MASK_INSIDE_TILE_TARGET
    m_free = mask_u8 == MASK_FREE_SPACE_THROUGH_TILE
    m_target_f = m_target.to(dtype=pred_linear.dtype)
    m_free_f = m_free.to(dtype=pred_linear.dtype)

    # 1. Perceptual linear -> Extended sRGB photometric loss on mask == 2 with random-BG anti-cheating
    if rand_bg_srgb is not None:
        rand_bg_lin = extended_srgb_eotf(rand_bg_srgb)
        pred_linear_fg = pred_linear + (1.0 - pred_alpha) * rand_bg_lin[:, None, None]
    else:
        pred_linear_fg = pred_linear
    pred_srgb = extended_srgb_oetf(torch.clamp(pred_linear_fg, min=0.0))
    l1_loss = ((pred_srgb - gt_srgb).abs() * m_target_f).sum() / (3.0 * num_pixels)

    # Exact mathematically equivalent bbox-cropped fused_ssim + GPU Sobel high-frequency edge loss
    pred_srgb_for_ssim = torch.where(m_target.expand_as(pred_srgb), pred_srgb, gt_srgb)
    if target_bbox is not None:
        y0, y1, x0, x1 = target_bbox
        if y1 - y0 >= 11 and x1 - x0 >= 11:
            p_crop = pred_srgb_for_ssim[:, y0:y1, x0:x1].contiguous()
            g_crop = gt_srgb[:, y0:y1, x0:x1].contiguous()
            crop_scale = float((y1 - y0) * (x1 - x0)) / num_pixels
            ssim_loss = crop_scale * (
                1.0 - fused_ssim(p_crop.unsqueeze(0), g_crop.unsqueeze(0), padding="same", train=True)
            )
            if w.edge_weight > 0.0:
                kx, ky = _get_sobel_kernels(pred_linear.device)
                p_gray = (0.299 * p_crop[0] + 0.587 * p_crop[1] + 0.114 * p_crop[2]).unsqueeze(0).unsqueeze(0)
                g_gray = (0.299 * g_crop[0] + 0.587 * g_crop[1] + 0.114 * g_crop[2]).unsqueeze(0).unsqueeze(0)
                m_crop = m_target_f[:, y0:y1, x0:x1].unsqueeze(0)
                gx_diff = (F.conv2d(p_gray, kx, padding=1) - F.conv2d(g_gray, kx, padding=1)).abs()
                gy_diff = (F.conv2d(p_gray, ky, padding=1) - F.conv2d(g_gray, ky, padding=1)).abs()
                edge_loss = ((gx_diff + gy_diff) * m_crop).sum() / num_pixels
            else:
                edge_loss = pred_linear.new_zeros(())
        else:
            ssim_loss = pred_linear.new_zeros(())
            edge_loss = pred_linear.new_zeros(())
    else:
        ssim_loss = 1.0 - fused_ssim(
            pred_srgb_for_ssim.unsqueeze(0),
            gt_srgb.unsqueeze(0),
            padding="same",
            train=True,
        )
        if w.edge_weight > 0.0:
            kx, ky = _get_sobel_kernels(pred_linear.device)
            p_gray = (0.299 * pred_srgb_for_ssim[0] + 0.587 * pred_srgb_for_ssim[1] + 0.114 * pred_srgb_for_ssim[2]).unsqueeze(0).unsqueeze(0)
            g_gray = (0.299 * gt_srgb[0] + 0.587 * gt_srgb[1] + 0.114 * gt_srgb[2]).unsqueeze(0).unsqueeze(0)
            gx_diff = (F.conv2d(p_gray, kx, padding=1) - F.conv2d(g_gray, kx, padding=1)).abs()
            gy_diff = (F.conv2d(p_gray, ky, padding=1) - F.conv2d(g_gray, ky, padding=1)).abs()
            edge_loss = ((gx_diff + gy_diff) * m_target_f.unsqueeze(0)).sum() / num_pixels
        else:
            edge_loss = pred_linear.new_zeros(())

    photo_loss = w.l1_weight * l1_loss + w.ssim_weight * ssim_loss + w.edge_weight * edge_loss

    # 2. Whole-frame normalized free-space hull boundary on mask == 1 (forbids any protruding floaters)
    free_space_loss = (pred_alpha * m_free_f).sum() / num_pixels

    # 3. Dead-zone hull-anchoring depth loss (free inside +/- 2 cm, prevents multi-view parallax drift outside!)
    lambda_depth = cosine_anneal(step, total_steps, 0.15, 0.55, w.depth_init, w.depth_final)
    if lambda_depth > 1e-6:
        valid_depth = m_target & (gt_depth_m > 0.05) & (pred_alpha.detach() > 0.65)
        valid_depth_f = valid_depth.to(dtype=pred_linear.dtype)
        pred_z = pred_depth_premul / pred_alpha.clamp_min(1e-4)
        depth_excess = torch.relu(torch.abs(pred_z - gt_depth_m) - w.depth_deadzone_m)
        depth_err = torch.clamp(depth_excess, max=0.80) / (1.0 + 0.05 * gt_depth_m)
        depth_loss = (depth_err * valid_depth_f).sum() / num_pixels
    else:
        depth_loss = pred_linear.new_zeros(())

    # 4. Solid-coverage foreground constraint (never drops to 0 so dark water/shadows stay 100% solid!)
    lambda_cov = cosine_anneal(step, total_steps, 0.05, 0.35, w.coverage_init, w.coverage_final)
    if lambda_cov > 1e-6:
        cov_loss = ((1.0 - pred_alpha) * m_target_f).sum() / num_pixels
    else:
        cov_loss = pred_linear.new_zeros(())

    # 5. Gentle anti-blob flatness guard (only penalizes fat > 0.30 spheres; preserves thick low-freq volume!)
    #    + numerical-safety anisotropy guard (ratio > 32:1)
    s_min = scales.amin(dim=-1)
    s_max = scales.amax(dim=-1)
    s_mid = (scales.sum(dim=-1) - s_min - s_max).clamp_min(1e-5)
    aniso_per = torch.relu(s_max / s_mid - w.aniso_ratio_limit)
    flat_per = torch.relu(s_min / s_mid - w.flat_ratio_limit)
    if contrib_pixels is not None:
        vis_f = (contrib_pixels > 0).to(dtype=scales.dtype)
        vis_denom = vis_f.sum().clamp_min(1.0)
        aniso_loss = (aniso_per * vis_f).sum() / vis_denom
        flat_loss = (flat_per * vis_f).sum() / vis_denom
    else:
        vis_f = None
        aniso_loss = aniso_per.mean()
        flat_loss = flat_per.mean()

    # 6. Optional rate-distortion opacity sparsity (default 0.0; RadSplat max-weight handles pruning cleanly)
    lambda_op = 0.0 if in_polish else w.opacity_sparsity_weight
    if lambda_op > 0.0:
        op_flat = opacities.squeeze(-1)
        if vis_f is not None:
            op_sparsity_loss = (op_flat * vis_f).sum() / num_pixels
        else:
            op_sparsity_loss = op_flat.sum() / num_pixels
    else:
        op_sparsity_loss = pred_linear.new_zeros(())

    total_loss = (
        photo_loss
        + w.free_space_weight * free_space_loss
        + lambda_depth * depth_loss
        + lambda_cov * cov_loss
        + w.flat_weight * flat_loss
        + w.aniso_weight * aniso_loss
        + lambda_op * op_sparsity_loss
    )
    return total_loss, l1_loss.detach(), ssim_loss.detach()
