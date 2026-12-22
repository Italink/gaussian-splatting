from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fused_ssim import fused_ssim

from .color import extended_srgb_oetf
from .dataset import (
    CachedTileViewStore,
    MASK_FREE_SPACE_THROUGH_TILE,
    MASK_INSIDE_TILE_TARGET,
    UrbanTileDataset,
    UrbanViewMeta,
    UrbanViewSample,
)
from .densification import DensificationConfig, UrbanDensifier
from .losses import LossWeights, compute_urban_v3_loss
from .model import TrainingHyperparams, UrbanGaussianModel


def _directional_edge_retention_gpu(
    pred_srgb: torch.Tensor,
    gt_srgb: torch.Tensor,
    mask_u8: torch.Tensor,
) -> float:
    p_hwc = pred_srgb.permute(1, 2, 0).detach().cpu().numpy()
    g_hwc = gt_srgb.permute(1, 2, 0).detach().cpu().numpy()
    m_hw = mask_u8.squeeze(0).detach().cpu().numpy()
    g_gray = cv2.cvtColor(g_hwc.astype(np.float32), cv2.COLOR_RGB2GRAY)
    p_gray = cv2.cvtColor(p_hwc.astype(np.float32), cv2.COLOR_RGB2GRAY)
    gx_g = cv2.Sobel(g_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(g_gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_p = cv2.Sobel(p_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_p = cv2.Sobel(p_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_g = np.hypot(gx_g, gy_g)
    valid = (m_hw == MASK_INSIDE_TILE_TARGET) & (mag_g > 0.08)
    if np.count_nonzero(valid) < 32:
        return 1.0
    proj = (gx_p[valid] * gx_g[valid] + gy_p[valid] * gy_g[valid]) / np.maximum(mag_g[valid] ** 2, 1e-6)
    return float(np.mean(np.clip(proj, 0.0, 1.25)))


@torch.no_grad()
def evaluate_samples(
    model: UrbanGaussianModel,
    samples: list[UrbanViewSample],
    compute_edges: bool = True,
) -> dict[str, float]:
    if not samples:
        return {}
    psnr_list: list[float] = []
    ssim_list: list[float] = []
    edge_list: list[float] = []
    bg_alpha_list: list[float] = []
    depth_p50_list: list[float] = []

    for sample in samples:
        out = model.render(sample)
        pred_srgb = extended_srgb_oetf(torch.clamp(out["color_linear"], min=0.0)).clamp(0.0, 1.0)
        gt_srgb = sample.gt_srgb.clamp(0.0, 1.0)

        m2 = sample.mask_u8 == MASK_INSIDE_TILE_TARGET
        m1 = sample.mask_u8 == MASK_FREE_SPACE_THROUGH_TILE
        m2_3 = m2.expand_as(pred_srgb)

        if bool(m2.any().item()):
            mse = float(((pred_srgb - gt_srgb)[m2_3] ** 2).mean().item())
            psnr_list.append(10.0 * math.log10(1.0 / max(mse, 1e-10)))
            pred_m = torch.where(m2_3, pred_srgb, gt_srgb)
            ssim_list.append(
                float(fused_ssim(pred_m.unsqueeze(0), gt_srgb.unsqueeze(0), padding="same", train=False).item())
            )
            if compute_edges:
                edge_list.append(_directional_edge_retention_gpu(pred_srgb, gt_srgb, sample.mask_u8))

        if bool(m1.any().item()):
            bg_alpha_list.append(float(out["alpha"][m1].mean().item()))

        valid_d = m2 & (sample.depth_m > 0.05) & (out["alpha"] > 0.25)
        if bool(valid_d.any().item()):
            pred_z = out["depth_premul"][valid_d] / out["alpha"][valid_d].clamp_min(1e-4)
            depth_p50_list.append(float(torch.median((pred_z - sample.depth_m[valid_d]).abs()).item()))

    return {
        "views": float(len(samples)),
        "psnr_fg": float(np.mean(psnr_list)) if psnr_list else 0.0,
        "ssim": float(np.mean(ssim_list)) if ssim_list else 0.0,
        "edge_retention": float(np.mean(edge_list)) if edge_list else 0.0,
        "bg_alpha": float(np.mean(bg_alpha_list)) if bg_alpha_list else 0.0,
        "depth_p50_m": float(np.median(depth_p50_list)) if depth_p50_list else 0.0,
    }


def evaluate_views(
    model: UrbanGaussianModel,
    views: list[UrbanViewMeta],
    device: torch.device,
) -> dict[str, float]:
    samples = [UrbanTileDataset.load_view_to_device(v, device) for v in views]
    return evaluate_samples(model, samples, compute_edges=True)


def train_tile(
    dataset_dir: Path,
    output_dir: Path,
    total_steps: int = 0,
    seed: int = 42,
    max_gaussians: int = 2_400_000,
    eval_interval: int = 1000,
    save_unclipped_halo_ply: bool = False,
    enable_auto_stop: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    dataset = UrbanTileDataset(dataset_dir)
    if not dataset.train_views:
        raise ValueError(f"Dataset {dataset_dir} has zero train views")

    # Preload entire tile into pinned host RAM (zero disk IO during training)
    t_load0 = time.perf_counter()
    store = CachedTileViewStore(dataset.train_views, device=device, seed=seed)
    preload_s = round(time.perf_counter() - t_load0, 2)

    val_samples_cached: list[UrbanViewSample] | None = None
    if dataset.val_views:
        val_samples_cached = [UrbanTileDataset.load_view_to_device(v, device) for v in dataset.val_views]

    # Pick 16 stratified monitor views from the RAM cache for sub-second convergence checks
    n_train = len(store.entries)
    mon_step = max(1, n_train // 16)
    monitor_indices = list(range(0, n_train, mon_step))[:16]

    # 4-Stage Multi-Frequency Pyramid:
    #   Stage 1  (0.25x quarter, no growth): 1 fast global low-frequency slab alignment sweep
    #   Stage 2a (0.50x half, adaptive growth): 2 mid-frequency structure & anisotropic splitting sweeps
    #   Stage 2b (1.00x full, adaptive growth + Sobel edge + RadSplat compaction + early stop)
    #   Stage 3  (1.00x polish, cosine LR tail, zero stochastic bg jitter, solid coverage floor)
    if total_steps <= 0:
        stage1_q_steps = min(900, max(350, n_train))
        stage2_h_steps = min(2200, max(800, 2 * n_train))
        polish_steps = min(4500, max(1200, 6 * n_train))
        stage2_f_steps = min(22000, max(8000, int(24 * n_train * 1.25)))
        total_steps = stage1_q_steps + stage2_h_steps + stage2_f_steps + polish_steps
        polish_start_step = stage1_q_steps + stage2_h_steps + stage2_f_steps
    else:
        polish_steps = min(2000, max(120, int(total_steps * 0.14)))
        stage1_q_steps = min(750, int(total_steps * 0.05)) if total_steps >= 2000 else 0
        stage2_h_steps = min(1800, int(total_steps * 0.10)) if total_steps >= 2000 else 0
        polish_start_step = max(stage1_q_steps + stage2_h_steps + 100, total_steps - polish_steps)

    stage1_total_coarse = stage1_q_steps + stage2_h_steps

    hparams = TrainingHyperparams(total_steps=total_steps)
    model = UrbanGaussianModel(hparams=hparams, device=device)
    init_cloud = dataset.load_initial_points()
    init_merge_stats = model.init_from_point_cloud(
        init_cloud,
        tile_min_m=dataset.tile_min_m,
        tile_max_m=dataset.tile_max_m,
    )

    densify_cfg = DensificationConfig(
        densify_from_step=(stage1_q_steps + 1) if stage1_q_steps > 0 else max(40, total_steps // 12),
        densify_until_step=max(polish_start_step - n_train, int(total_steps * 0.80)),
        max_gaussians_per_tile=max_gaussians,
    )
    densifier = UrbanDensifier(
        num_gaussians=model.num_gaussians,
        tile_min_m=dataset.tile_min_m,
        tile_max_m=dataset.tile_max_m,
        halo_min_m=dataset.halo_min_m,
        halo_max_m=dataset.halo_max_m,
        device=device,
        config=densify_cfg,
    )
    loss_weights = LossWeights()
    rng = np.random.default_rng(seed + 1337)

    telemetry_path = output_dir / "telemetry.jsonl"
    loss_accum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    l1_accum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    view_err_gpu = torch.zeros((n_train,), dtype=torch.float32, device=device)
    view_hole_gpu = torch.zeros((n_train,), dtype=torch.float32, device=device)
    view_visited = np.zeros((n_train,), dtype=bool)
    accum_count = 0

    in_polish = False
    pending_enter_polish = False
    polish_steps_remaining = polish_steps
    active_polish_start = polish_start_step
    active_total_steps = total_steps
    sweeps_completed = 0
    full_res_sweeps = 0
    last_opacity_decay_step = 0
    prev_mon_psnr = -1.0
    prev_mon_edge = -1.0
    plateau_streak = 0
    early_stopped = False

    min_auto_stop_step = max(stage1_total_coarse + 3000, int(total_steps * 0.55))

    with telemetry_path.open("w", encoding="utf-8") as tel_fp:
        step = 0
        while True:
            step += 1
            if in_polish:
                if polish_steps_remaining <= 0:
                    step -= 1
                    break
                polish_steps_remaining -= 1
            elif step >= polish_start_step:
                pending_enter_polish = True

            if in_polish or pending_enter_polish or step > stage1_total_coarse:
                scale_level = 0
                stage_name = "polish" if in_polish else "full_1.0x"
            elif step > stage1_q_steps:
                scale_level = 1
                stage_name = "half_0.5x"
            else:
                scale_level = 2
                stage_name = "quarter_0.25x"

            sample, completed_sweep = store.next_view(
                scale_level=scale_level,
                enable_error_weighting=(scale_level == 0) and (not in_polish),
            )

            model.zero_grad()
            # Stochastic PAC=0 jitter on non-polish full-res steps suppresses subpixel salt-and-pepper
            # pairs while letting Stage 3 polish converge cleanly for antialiasing=True.
            use_aa = hparams.antialiasing
            if (
                scale_level == 0
                and (not in_polish)
                and hparams.pac_jitter_prob > 0.0
                and float(rng.random()) < hparams.pac_jitter_prob
            ):
                use_aa = False
            render_out = model.render(sample, antialiasing=use_aa)
            # Achromatic random grey background prevents dark-surface alpha cheating without injecting neon color artifacts
            rand_bg_srgb = (
                torch.rand((1,), dtype=torch.float32, device=device).expand(3) * 0.70
                if (not in_polish)
                else None
            )
            loss, l1_t, ssim_t = compute_urban_v3_loss(
                pred_linear=render_out["color_linear"],
                pred_alpha=render_out["alpha"],
                pred_depth_premul=render_out["depth_premul"],
                gt_srgb=sample.gt_srgb,
                gt_depth_m=sample.depth_m,
                gt_log_depth=sample.gt_log_depth,
                mask_u8=sample.mask_u8,
                scales=render_out["scales"],
                opacities=render_out["opacities"],
                contrib_pixels=render_out["contrib_pixels"],
                target_bbox=sample.target_bbox,
                step=step - 1,
                total_steps=active_total_steps,
                in_polish=in_polish,
                weights=loss_weights,
                rand_bg_srgb=rand_bg_srgb,
            )
            loss.backward()

            densifier.accumulate_step(model, sample, render_out)
            model.step_sparse_adam(
                step=step - 1,
                contrib_pixels=render_out["contrib_pixels"],
                stage1_steps=stage1_q_steps,
                polish_start_step=active_polish_start,
                total_steps=active_total_steps,
            )
            if (step % 50 == 0) and (torch.cuda.memory_reserved(device) > 16 * 1024 * 1024 * 1024):
                torch.cuda.empty_cache()

            # 100% zero-sync GPU accumulation inside the step loop
            loss_accum_gpu += loss.detach()
            l1_accum_gpu += l1_t
            with torch.no_grad():
                fg_hole_frac = (
                    ((sample.mask_u8 == MASK_INSIDE_TILE_TARGET) & (render_out["alpha"] < 0.85))
                    .to(torch.float32)
                    .mean()
                    / max(sample.target_frac, 0.02)
                )
            view_hole_gpu[sample.view_index] = fg_hole_frac
            view_err_gpu[sample.view_index] = (
                (l1_t + 0.5 * ssim_t) / max(sample.target_frac, 0.08) + 2.0 * fg_hole_frac
            )
            view_visited[sample.view_index] = True
            accum_count += 1

            # Epoch-aligned densification, pruning, compaction, and residual seeding (exact full-sweep visibility!)
            densify_stats: dict[str, int] | None = None
            seed_stats: dict[str, int] | None = None
            if completed_sweep:
                sweeps_completed += 1
                if scale_level == 0 and not in_polish:
                    full_res_sweeps += 1
                store.update_view_errors_batch(
                    view_err_gpu.detach().cpu().numpy(),
                    view_visited,
                    hole_fracs=view_hole_gpu.detach().cpu().numpy(),
                )
                view_visited[:] = False

                if pending_enter_polish and not in_polish:
                    densify_stats = densifier.densify_and_prune(
                        model,
                        step,
                        allow_growth=False,
                        coarse_stage=False,
                        final_compaction=True,
                        reserve_headroom=15_000,
                    )
                    # Final pre-polish alpha-hole seal pass so Stage 3 Polish refines any plugged holes
                    seed_stats = densifier.replace_in_place_residual_seeding(
                        model, store, rng, alpha_hole_only=True
                    )
                    in_polish = True
                    pending_enter_polish = False
                    active_polish_start = step + 1
                    active_total_steps = step + polish_steps
                    polish_steps_remaining = polish_steps
                elif not in_polish:
                    will_seed = (
                        (scale_level == 0)
                        and (full_res_sweeps > 0)
                        and (full_res_sweeps % 2 == 0)
                        and (step <= densify_cfg.densify_until_step)
                    )
                    densify_stats = densifier.densify_and_prune(
                        model,
                        step,
                        allow_growth=(scale_level <= 1) and (step >= densify_cfg.densify_from_step),
                        coarse_stage=(scale_level >= 1),
                        final_compaction=False,
                        reserve_headroom=25_000 if will_seed else 0,
                    )
                    # Run residual seeding immediately after densify_and_prune every 2 full-res sweeps
                    if will_seed:
                        seed_stats = densifier.replace_in_place_residual_seeding(model, store, rng)
                if densify_stats is not None or seed_stats is not None:
                    torch.cuda.empty_cache()

                # Flush GPU loss accumulators & log multi-frequency volume distribution once per sweep
                with torch.no_grad():
                    ops = model.get_opacities().squeeze(-1)
                    zombie_ratio = float((ops < 0.05).float().mean().item())
                    sc = model.get_scales()
                    s_max = sc.amax(dim=-1)
                    s_p50 = float(torch.median(s_max).item())
                    s_p90 = float(torch.quantile(s_max, 0.90).item())
                    log_vol = torch.log10((4.1887902 * sc[:, 0] * sc[:, 1] * sc[:, 2]).clamp_min(1e-12))
                    lv_q = torch.quantile(log_vol, torch.tensor([0.10, 0.50, 0.90], device=device)).tolist()
                    l_mean = float(loss_accum_gpu.item()) / max(accum_count, 1)
                    l1_mean = float(l1_accum_gpu.item()) / max(accum_count, 1)
                loss_accum_gpu.zero_()
                l1_accum_gpu.zero_()
                accum_count = 0

                record: dict[str, Any] = {
                    "step": step,
                    "sweep": sweeps_completed,
                    "stage": stage_name,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "num_gaussians": model.num_gaussians,
                    "loss_mean": l_mean,
                    "l1_mean": l1_mean,
                    "zombie_ratio": zombie_ratio,
                    "scale_p50_m": s_p50,
                    "scale_p90_m": s_p90,
                    "log10_vol_p10_p50_p90": [round(x, 2) for x in lv_q],
                    "vram_peak_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
                    "vram_reserved_peak_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(device) / (1024 * 1024), 1),
                }
                if densify_stats is not None:
                    record["densify"] = densify_stats
                if seed_stats is not None:
                    record["residual_seed"] = seed_stats
                tel_fp.write(json.dumps(record, separators=(",", ":")) + "\n")
                tel_fp.flush()

            # Periodic monitor evaluation + automatic convergence early-stopping into Stage 3 Polish
            if (not in_polish) and (not pending_enter_polish) and (scale_level == 0) and (step % eval_interval == 0):
                mon_samples = (
                    val_samples_cached
                    if val_samples_cached is not None
                    else [store.get_view(i, scale_level=0) for i in monitor_indices]
                )
                ev = evaluate_samples(model, mon_samples, compute_edges=True)
                tel_fp.write(json.dumps({"step": step, "elapsed_s": round(time.perf_counter() - t0, 2), "eval": ev}, separators=(",", ":")) + "\n")
                tel_fp.flush()

                if enable_auto_stop and step >= min_auto_stop_step:
                    d_psnr = ev["psnr_fg"] - prev_mon_psnr if prev_mon_psnr > 0 else 99.0
                    d_edge = ev["edge_retention"] - prev_mon_edge if prev_mon_edge > 0 else 99.0
                    healthy = (ev["psnr_fg"] >= 30.5) and (ev["bg_alpha"] < 0.004) and (ev["depth_p50_m"] <= 0.055)
                    if healthy and d_psnr < 0.04 and d_edge < 0.004:
                        plateau_streak += 1
                    else:
                        plateau_streak = 0
                    if plateau_streak >= 2:
                        early_stopped = True
                        pending_enter_polish = True
                prev_mon_psnr = ev["psnr_fg"]
                prev_mon_edge = ev["edge_retention"]

            if (not in_polish) and (not pending_enter_polish) and step >= total_steps:
                break

    final_steps = step

    # Final strict half-open tile clip + canonical ADR-0020 PLY export
    clipped_ply_path = output_dir / f"{dataset.tile_id}_clipped.ply"
    export_info = model.export_canonical_ply(
        clipped_ply_path,
        clip_aabb_half_open=(dataset.tile_min_m, dataset.tile_max_m),
        min_opacity=0.01,
    )
    halo_ply_info = None
    if save_unclipped_halo_ply:
        halo_ply_info = model.export_canonical_ply(
            output_dir / f"{dataset.tile_id}_halo.ply",
            clip_aabb_half_open=None,
            min_opacity=0.01,
        )

    with torch.no_grad():
        ops = model.get_opacities().squeeze(-1)
        zombie_ratio_final = float((ops < 0.05).float().mean().item())
        sc = model.get_scales()
        log_vol = torch.log10((4.1887902 * sc[:, 0] * sc[:, 1] * sc[:, 2]).clamp_min(1e-12))
        lv_q = torch.quantile(log_vol, torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], device=device)).tolist()
        final_samples = (
            val_samples_cached
            if val_samples_cached is not None
            else [store.get_view(i, scale_level=0) for i in monitor_indices]
        )
        final_eval = evaluate_samples(model, final_samples, compute_edges=True)

    summary = {
        "schema": "gosmos-urban-train-result/v3",
        "tile_id": dataset.tile_id,
        "dataset_dir": str(dataset_dir),
        "total_steps_executed": final_steps,
        "total_steps_budget": total_steps,
        "early_stopped": early_stopped,
        "preload_s": preload_s,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "init_merge": init_merge_stats,
        "tile_origin_world_cm": dataset.tile_origin_world_cm.tolist(),
        "tile_bounds_training_m": {
            "min": dataset.tile_min_m.tolist(),
            "max": dataset.tile_max_m.tolist(),
        },
        "global_exposure_gain": dataset.global_exposure_gain,
        "final_num_gaussians_with_halo": model.num_gaussians,
        "zombie_ratio_final": zombie_ratio_final,
        "log10_vol_quantiles": {
            "p05": round(lv_q[0], 2), "p10": round(lv_q[1], 2), "p25": round(lv_q[2], 2),
            "p50": round(lv_q[3], 2), "p75": round(lv_q[4], 2), "p90": round(lv_q[5], 2), "p95": round(lv_q[6], 2),
        },
        "vram_peak_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
        "export_clipped": export_info,
        "export_halo": halo_ply_info,
        "final_eval": final_eval,
    }
    (output_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gosmos Urban 3DGS Trainer v4 (Multi-Frequency 128m Compact+Fast)")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=0, help="0 = automatic sweep-scaled budget with early stop")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-gaussians", type=int, default=2_400_000)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--save-halo-ply", action="store_true")
    parser.add_argument("--no-auto-stop", action="store_true")
    args = parser.parse_args(argv)

    summary = train_tile(
        dataset_dir=args.dataset,
        output_dir=args.output,
        total_steps=args.steps,
        seed=args.seed,
        max_gaussians=args.max_gaussians,
        eval_interval=args.eval_interval,
        save_unclipped_halo_ply=args.save_halo_ply,
        enable_auto_stop=not args.no_auto_stop,
    )
    print(json.dumps(summary, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
