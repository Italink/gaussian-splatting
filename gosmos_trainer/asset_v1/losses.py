from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim

from ..urban_v3.color import extended_srgb_eotf, extended_srgb_oetf
from ..urban_v3.losses import _get_sobel_kernels, cosine_anneal


@dataclass(frozen=True)
class AssetLossWeights:
    """Scale-invariant loss weights for continuous Coverage Alpha and masked depth supervision."""

    l1_weight: float = 0.80
    ssim_weight: float = 0.20
    edge_weight: float = 0.10
    alpha_l1_weight: float = 1.00
    free_space_extra_weight: float = 0.50
    depth_init: float = 0.30
    depth_final: float = 0.10
    depth_deadzone_norm: float = 0.003
    flat_weight: float = 0.004
    flat_ratio_limit: float = 0.35
    aniso_weight: float = 0.002
    aniso_ratio_limit: float = 32.0


def compute_asset_loss(
    pred_color_srgb: torch.Tensor,
    pred_linear: torch.Tensor,
    pred_alpha: torch.Tensor,
    pred_depth_premul: torch.Tensor,
    gt_premul_color: torch.Tensor,
    gt_alpha: torch.Tensor,
    gt_depth_norm: torch.Tensor,
    scales: torch.Tensor,
    contrib_pixels: torch.Tensor | None,
    fg_bbox: tuple[int, int, int, int] | None,
    color_domain: str,
    step: int,
    total_steps: int,
    in_polish: bool = False,
    weights: AssetLossWeights | None = None,
    rand_bg_srgb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute photometric + continuous Coverage Alpha + zero-depth-safe depth loss."""
    w = weights or AssetLossWeights()
    _, height, width = pred_color_srgb.shape
    num_pixels = float(max(width * height, 1))

    if rand_bg_srgb is not None:
        bg_srgb = rand_bg_srgb[:, None, None]
    else:
        bg_srgb = pred_color_srgb.new_zeros((3, 1, 1))

    # 1. Background-composited perceptual photometric loss (handles opaque, AA edges, translucent)
    if color_domain == "HDR":
        bg_lin = extended_srgb_eotf(bg_srgb)
        gt_comp_srgb = extended_srgb_oetf(
            torch.clamp(gt_premul_color + (1.0 - gt_alpha) * bg_lin, min=0.0)
        )
        pred_comp_srgb = extended_srgb_oetf(
            torch.clamp(pred_linear + (1.0 - pred_alpha) * bg_lin, min=0.0)
        )
    else:
        gt_comp_srgb = gt_premul_color + (1.0 - gt_alpha) * bg_srgb
        pred_comp_srgb = pred_color_srgb + (1.0 - pred_alpha) * bg_srgb

    l1_loss = (pred_comp_srgb - gt_comp_srgb).abs().mean()

    if fg_bbox is not None:
        y0, y1, x0, x1 = fg_bbox
        if y1 - y0 >= 11 and x1 - x0 >= 11:
            p_crop = pred_comp_srgb[:, y0:y1, x0:x1].contiguous()
            g_crop = gt_comp_srgb[:, y0:y1, x0:x1].contiguous()
            crop_scale = float((y1 - y0) * (x1 - x0)) / num_pixels
            ssim_loss = crop_scale * (
                1.0 - fused_ssim(p_crop.unsqueeze(0), g_crop.unsqueeze(0), padding="same", train=True)
            )
            if w.edge_weight > 0.0:
                kx, ky = _get_sobel_kernels(pred_color_srgb.device)
                p_gray = (0.299 * p_crop[0] + 0.587 * p_crop[1] + 0.114 * p_crop[2]).unsqueeze(0).unsqueeze(0)
                g_gray = (0.299 * g_crop[0] + 0.587 * g_crop[1] + 0.114 * g_crop[2]).unsqueeze(0).unsqueeze(0)
                fg_crop = (gt_alpha[:, y0:y1, x0:x1] > 0.01).to(dtype=pred_color_srgb.dtype).unsqueeze(0)
                gx_diff = (F.conv2d(p_gray, kx, padding=1) - F.conv2d(g_gray, kx, padding=1)).abs()
                gy_diff = (F.conv2d(p_gray, ky, padding=1) - F.conv2d(g_gray, ky, padding=1)).abs()
                edge_loss = ((gx_diff + gy_diff) * fg_crop).sum() / num_pixels
            else:
                edge_loss = pred_color_srgb.new_zeros(())
        else:
            ssim_loss = pred_color_srgb.new_zeros(())
            edge_loss = pred_color_srgb.new_zeros(())
    else:
        ssim_loss = 1.0 - fused_ssim(
            pred_comp_srgb.unsqueeze(0),
            gt_comp_srgb.unsqueeze(0),
            padding="same",
            train=True,
        )
        if w.edge_weight > 0.0:
            kx, ky = _get_sobel_kernels(pred_color_srgb.device)
            p_gray = (0.299 * pred_comp_srgb[0] + 0.587 * pred_comp_srgb[1] + 0.114 * pred_comp_srgb[2]).unsqueeze(0).unsqueeze(0)
            g_gray = (0.299 * gt_comp_srgb[0] + 0.587 * gt_comp_srgb[1] + 0.114 * gt_comp_srgb[2]).unsqueeze(0).unsqueeze(0)
            fg_mask = (gt_alpha > 0.01).to(dtype=pred_color_srgb.dtype).unsqueeze(0)
            gx_diff = (F.conv2d(p_gray, kx, padding=1) - F.conv2d(g_gray, kx, padding=1)).abs()
            gy_diff = (F.conv2d(p_gray, ky, padding=1) - F.conv2d(g_gray, ky, padding=1)).abs()
            edge_loss = ((gx_diff + gy_diff) * fg_mask).sum() / num_pixels
        else:
            edge_loss = pred_color_srgb.new_zeros(())

    photo_loss = w.l1_weight * l1_loss + w.ssim_weight * ssim_loss + w.edge_weight * edge_loss

    # 2. Continuous Coverage Alpha supervision:
    #    Handles opaque (1), free space (0), antialiased edges, and translucent surfaces ((0, 1)).
    alpha_l1 = (pred_alpha - gt_alpha).abs().mean()
    free_mask = (gt_alpha < 1e-3).to(dtype=pred_alpha.dtype)
    free_space_extra = (pred_alpha * free_mask).mean()
    alpha_loss = w.alpha_l1_weight * alpha_l1 + w.free_space_extra_weight * free_space_extra

    # 3. Masked depth supervision strictly on depth > 0 pixels (clean no-op on zero-depth pixels!)
    lambda_depth = cosine_anneal(step, total_steps, 0.15, 0.60, w.depth_init, w.depth_final)
    if lambda_depth > 1e-6 and (not in_polish):
        valid_depth = (gt_depth_norm > 0.0) & (gt_alpha > 0.50) & (pred_alpha.detach() > 0.25)
        valid_depth_f = valid_depth.to(dtype=pred_color_srgb.dtype)
        pred_z = pred_depth_premul / pred_alpha.clamp_min(1e-4)
        depth_excess = torch.relu(torch.abs(pred_z - gt_depth_norm) - w.depth_deadzone_norm)
        depth_err = torch.clamp(depth_excess, max=0.50) / (1.0 + 0.10 * gt_depth_norm)
        depth_loss = (depth_err * valid_depth_f).sum() / num_pixels
    else:
        depth_loss = pred_color_srgb.new_zeros(())

    # 4. Numerical-safety flatness and anisotropy guards
    s_min = scales.amin(dim=-1)
    s_max = scales.amax(dim=-1)
    s_mid = (scales.sum(dim=-1) - s_min - s_max).clamp_min(1e-6)
    aniso_per = torch.relu(s_max / s_mid - w.aniso_ratio_limit)
    flat_per = torch.relu(s_min / s_mid - w.flat_ratio_limit)
    if contrib_pixels is not None:
        vis_f = (contrib_pixels > 0).to(dtype=scales.dtype)
        vis_denom = vis_f.sum().clamp_min(1.0)
        aniso_loss = (aniso_per * vis_f).sum() / vis_denom
        flat_loss = (flat_per * vis_f).sum() / vis_denom
    else:
        aniso_loss = aniso_per.mean()
        flat_loss = flat_per.mean()

    total_loss = (
        photo_loss
        + alpha_loss
        + lambda_depth * depth_loss
        + w.flat_weight * flat_loss
        + w.aniso_weight * aniso_loss
    )
    return total_loss, l1_loss.detach(), ssim_loss.detach(), alpha_l1.detach()
