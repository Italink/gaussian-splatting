from __future__ import annotations

import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch

from ..contract import ASSET_EVENT_SCHEMA, ASSET_SUMMARY_SCHEMA, ContractError
from ..probe import build_capabilities
from ..urban_v3.color import extended_srgb_oetf
from .dataset import AssetDataset, AssetViewSample, CachedAssetViewStore
from .densification import AssetDensificationConfig, AssetDensifier
from .losses import AssetLossWeights, compute_asset_loss
from .model import AssetGaussianModel, AssetTrainingHyperparams

EXIT_CODE_OK = 0
EXIT_CODE_FAILED = 1
EXIT_CODE_CANCELLED = 130


@dataclass(frozen=True)
class QualityPresetSpec:
    name: str
    default_max_gaussians: int
    steps_per_view: float
    min_auto_steps: int
    max_auto_steps: int
    polish_fraction: float


QUALITY_PRESETS: dict[str, QualityPresetSpec] = {
    "Fast": QualityPresetSpec(
        name="Fast",
        default_max_gaussians=300_000,
        steps_per_view=60.0,
        min_auto_steps=1500,
        max_auto_steps=6000,
        polish_fraction=0.15,
    ),
    "Balanced": QualityPresetSpec(
        name="Balanced",
        default_max_gaussians=800_000,
        steps_per_view=110.0,
        min_auto_steps=3000,
        max_auto_steps=12000,
        polish_fraction=0.18,
    ),
    "High": QualityPresetSpec(
        name="High",
        default_max_gaussians=2_000_000,
        steps_per_view=180.0,
        min_auto_steps=6000,
        max_auto_steps=20000,
        polish_fraction=0.20,
    ),
}


def resolve_quality_preset(name: str) -> QualityPresetSpec:
    normalized = str(name).strip().lower()
    for key, spec in QUALITY_PRESETS.items():
        if key.lower() == normalized:
            return spec
    raise ContractError(
        "invalid_quality_preset",
        f"Unsupported quality preset '{name}'; expected one of {list(QUALITY_PRESETS.keys())}",
    )


class AssetEventEmitter:
    """Emits structured line-delimited JSONL progress events to stdout (or a provided stream)."""

    def __init__(self, stream: TextIO | None = None):
        self._stream = stream if stream is not None else sys.stdout
        self._t0 = time.perf_counter()

    def elapsed_sec(self) -> float:
        return round(time.perf_counter() - self._t0, 3)

    def emit(
        self,
        event: str,
        stage: str,
        *,
        step: int = 0,
        total_steps: int = 0,
        gaussian_count: int = 0,
        active_sh_degree: int = 0,
        loss: float | None = None,
        psnr: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": ASSET_EVENT_SCHEMA,
            "event": event,
            "stage": stage,
            "step": int(step),
            "total_steps": int(total_steps),
            "gaussian_count": int(gaussian_count),
            "active_sh_degree": int(active_sh_degree),
            "loss": round(float(loss), 6) if loss is not None and math.isfinite(loss) else None,
            "psnr": round(float(psnr), 3) if psnr is not None and math.isfinite(psnr) else None,
            "elapsed_sec": self.elapsed_sec(),
        }
        if extra:
            payload.update(extra)
        self._stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._stream.flush()
        return payload


@torch.no_grad()
def evaluate_asset_samples(
    model: AssetGaussianModel,
    samples: list[AssetViewSample],
    radius_m: float,
) -> dict[str, float]:
    if not samples:
        return {"views": 0.0, "psnr": 0.0, "alpha_l1": 0.0, "depth_p50_m": 0.0}

    psnr_list: list[float] = []
    alpha_l1_list: list[float] = []
    depth_p50_list: list[float] = []

    for sample in samples:
        out = model.render(sample)
        pred_alpha = out["alpha"]
        gt_alpha = sample.gt_alpha
        alpha_l1_list.append(float((pred_alpha - gt_alpha).abs().mean().item()))

        if model.color_domain == "HDR":
            pred_srgb = extended_srgb_oetf(torch.clamp(out["color_linear"], min=0.0)).clamp(0.0, 1.0)
            gt_srgb = extended_srgb_oetf(torch.clamp(sample.gt_premul_color, min=0.0)).clamp(0.0, 1.0)
        else:
            pred_srgb = out["color_srgb"].clamp(0.0, 1.0)
            gt_srgb = sample.gt_premul_color.clamp(0.0, 1.0)

        fg = gt_alpha > 0.02
        fg3 = fg.expand_as(pred_srgb)
        if bool(fg.any().item()):
            mse = float(((pred_srgb - gt_srgb)[fg3] ** 2).mean().item())
        else:
            mse = float(((pred_srgb - gt_srgb) ** 2).mean().item())
        psnr_list.append(10.0 * math.log10(1.0 / max(mse, 1e-10)))

        valid_d = (sample.depth_norm > 0.0) & (gt_alpha > 0.50) & (pred_alpha > 0.25)
        if bool(valid_d.any().item()):
            pred_z = out["depth_premul"][valid_d] / pred_alpha[valid_d].clamp_min(1e-4)
            depth_p50_list.append(
                float(torch.median((pred_z - sample.depth_norm[valid_d]).abs()).item()) * radius_m
            )

    return {
        "views": float(len(samples)),
        "psnr": float(np.mean(psnr_list)) if psnr_list else 0.0,
        "alpha_l1": float(np.mean(alpha_l1_list)) if alpha_l1_list else 0.0,
        "depth_p50_m": float(np.median(depth_p50_list)) if depth_p50_list else 0.0,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".summary_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, ensure_ascii=False)
            fp.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _collect_trainer_fingerprint() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    caps = build_capabilities(repo_root, environment={"skipped": True})
    return {
        "source_id": str(caps["source"]["id"]),
        "content_sha256": str(caps["source"]["content_sha256"]),
        "capability_sha256": str(caps["capability_sha256"]),
        "license_sha256": str(caps["license"]["sha256"]),
    }


def train_asset(
    dataset_dir: Path,
    output_dir: Path | None = None,
    quality_preset: str = "Balanced",
    max_steps: int = 0,
    max_gaussians: int = 0,
    seed: int = 42,
    event_stream: TextIO | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Train a 3DGS model from a compact gosmos-asset-capture/v1 dataset."""
    t0 = time.perf_counter()
    dataset_dir = Path(dataset_dir)
    resolved_output = Path(output_dir) if output_dir is not None else (dataset_dir / "trained")
    resolved_output.mkdir(parents=True, exist_ok=True)

    preset = resolve_quality_preset(quality_preset)
    effective_max_gaussians = int(max_gaussians) if int(max_gaussians) > 0 else preset.default_max_gaussians
    if effective_max_gaussians < 64:
        raise ContractError("invalid_max_gaussians", f"max_gaussians must be >= 64, got {effective_max_gaussians}")
    if int(max_steps) < 0:
        raise ContractError("invalid_max_steps", f"max_steps must be >= 0, got {max_steps}")

    emitter = AssetEventEmitter(stream=event_stream)
    signal_cancelled = threading.Event()

    def _is_cancelled() -> bool:
        return signal_cancelled.is_set() or (cancel_event is not None and cancel_event.is_set())

    prev_sigint = None
    prev_sigterm = None
    installed_signals = False
    if threading.current_thread() is threading.main_thread():
        def _handle_cancel(_signum: int, _frame: Any) -> None:
            signal_cancelled.set()

        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_cancel)
        if hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_cancel)
        installed_signals = True

    try:
        emitter.emit("stage", "loading")
        torch.manual_seed(seed)
        np.random.seed(seed)
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)

        dataset = AssetDataset(dataset_dir)
        store = CachedAssetViewStore(dataset, dataset.train_views, device=device, seed=seed)
        val_store = (
            CachedAssetViewStore(dataset, dataset.val_views, device=device, seed=seed + 1)
            if dataset.val_views
            else None
        )
        n_train = len(store.entries)
        mon_step = max(1, n_train // 8)
        monitor_indices = list(range(0, n_train, mon_step))[:8]

        auto_mode = int(max_steps) == 0
        if auto_mode:
            raw_steps = int(round(n_train * preset.steps_per_view))
            total_steps = max(preset.min_auto_steps, min(preset.max_auto_steps, raw_steps))
        else:
            total_steps = int(max_steps)

        polish_steps = max(20, int(round(total_steps * preset.polish_fraction)))
        if total_steps < 120:
            polish_steps = max(10, total_steps // 5)
        coarse_steps = min(max(n_train, int(total_steps * 0.12)), total_steps // 4) if total_steps >= 200 else 0
        polish_start_step = max(coarse_steps + 1, total_steps - polish_steps)

        # Progressive SH ramp schedule when effective_sh_degree == 3
        sh_advance_steps: list[int] = []
        if dataset.effective_sh_degree == 3:
            refine_span = max(polish_start_step - coarse_steps, 3)
            sh_advance_steps = [
                max(1, coarse_steps + int(refine_span * 0.15)),
                max(2, coarse_steps + int(refine_span * 0.35)),
                max(3, coarse_steps + int(refine_span * 0.55)),
            ]

        emitter.emit("stage", "initializing", total_steps=total_steps)
        hparams = AssetTrainingHyperparams(total_steps=total_steps)
        model = AssetGaussianModel(
            sh_degree=dataset.effective_sh_degree,
            color_domain=dataset.color_domain,
            hparams=hparams,
            device=device,
        )
        init_cloud = dataset.load_initial_points()
        mean_fg_srgb = store.estimate_mean_foreground_srgb() if (init_cloud is None or len(init_cloud.positions_norm) < hparams.min_init_points) else None
        init_info = model.init_from_point_cloud_or_aabb(
            cloud=init_cloud,
            normalization=dataset.normalization,
            seed=seed,
            mean_fg_srgb=mean_fg_srgb,
        )

        densify_cfg = AssetDensificationConfig(
            densify_from_step=max(20, coarse_steps + 1) if total_steps >= 100 else max(10, total_steps // 6),
            densify_until_step=max(polish_start_step - n_train, int(total_steps * 0.78)),
            max_gaussians=effective_max_gaussians,
        )
        densifier = AssetDensifier(
            num_gaussians=model.num_gaussians,
            normalization=dataset.normalization,
            device=device,
            config=densify_cfg,
        )
        loss_weights = AssetLossWeights()
        rng = np.random.default_rng(seed + 1337)

        loss_accum_gpu = torch.zeros((), dtype=torch.float32, device=device)
        l1_accum_gpu = torch.zeros((), dtype=torch.float32, device=device)
        view_err_gpu = torch.zeros((n_train,), dtype=torch.float32, device=device)
        view_visited = np.zeros((n_train,), dtype=bool)
        accum_count = 0

        in_polish = False
        pending_enter_polish = False
        polish_steps_remaining = polish_steps
        active_polish_start = polish_start_step
        active_total_steps = total_steps
        full_res_sweeps = 0
        last_stage = "initializing"
        last_progress_time = time.perf_counter()
        last_loss_val = 0.0
        last_psnr_val = 0.0

        eval_interval = max(n_train * 4, 200)
        min_auto_stop_step = max(coarse_steps + max(n_train * 8, 400), int(total_steps * 0.50))
        prev_mon_psnr = -1.0
        plateau_streak = 0
        early_stopped = False
        cancelled = False

        step = 0
        while True:
            if _is_cancelled():
                cancelled = True
                break

            step += 1
            if in_polish:
                if polish_steps_remaining <= 0:
                    step -= 1
                    break
                polish_steps_remaining -= 1
            elif step >= polish_start_step:
                pending_enter_polish = True

            # Advance active SH degree progressively on SH3 assets
            if dataset.effective_sh_degree == 3:
                while (
                    model.active_sh_degree < 3
                    and step >= sh_advance_steps[model.active_sh_degree]
                ):
                    model.advance_sh_degree()

            if in_polish or pending_enter_polish or step > coarse_steps:
                scale_level = 0
                stage_name = "polish" if in_polish else "refining"
            else:
                scale_level = 1
                stage_name = "coarse"

            if stage_name != last_stage:
                last_stage = stage_name
                emitter.emit(
                    "stage",
                    stage_name,
                    step=step - 1,
                    total_steps=active_total_steps,
                    gaussian_count=model.num_gaussians,
                    active_sh_degree=model.active_sh_degree,
                    loss=last_loss_val if step > 1 else None,
                    psnr=last_psnr_val if step > 1 else None,
                )

            sample, completed_sweep = store.next_view(
                scale_level=scale_level,
                enable_error_weighting=(scale_level == 0) and (not in_polish),
            )

            model.zero_grad()
            use_aa = hparams.antialiasing
            if (
                scale_level == 0
                and (not in_polish)
                and hparams.pac_jitter_prob > 0.0
                and float(rng.random()) < hparams.pac_jitter_prob
            ):
                use_aa = False

            render_out = model.render(sample, antialiasing=use_aa)
            rand_bg_srgb = (
                torch.rand((3,), dtype=torch.float32, device=device) * 0.85
                if (not in_polish)
                else None
            )
            loss, l1_t, ssim_t, _ = compute_asset_loss(
                pred_color_srgb=render_out["color_srgb"],
                pred_linear=render_out["color_linear"],
                pred_alpha=render_out["alpha"],
                pred_depth_premul=render_out["depth_premul"],
                gt_premul_color=sample.gt_premul_color,
                gt_alpha=sample.gt_alpha,
                gt_depth_norm=sample.depth_norm,
                scales=render_out["scales"],
                contrib_pixels=render_out["contrib_pixels"],
                fg_bbox=sample.fg_bbox,
                color_domain=dataset.color_domain,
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
                stage1_steps=coarse_steps,
                polish_start_step=active_polish_start,
                total_steps=active_total_steps,
            )

            loss_accum_gpu += loss.detach()
            l1_accum_gpu += l1_t
            view_err_gpu[sample.view_index] = (l1_t + 0.5 * ssim_t) / max(sample.fg_frac, 0.08)
            view_visited[sample.view_index] = True
            accum_count += 1

            # Handle polish transition on fixed short runs where polish starts mid-sweep
            if pending_enter_polish and not in_polish and (completed_sweep or step >= polish_start_step + n_train):
                if dataset.effective_sh_degree == 3:
                    while model.active_sh_degree < 3:
                        model.advance_sh_degree()
                densifier.densify_and_prune(
                    model,
                    step,
                    allow_growth=False,
                    coarse_stage=False,
                    final_compaction=True,
                )
                in_polish = True
                pending_enter_polish = False
                active_polish_start = step + 1
                active_total_steps = step + polish_steps if auto_mode else total_steps
                polish_steps_remaining = (
                    polish_steps if auto_mode else max(0, total_steps - step)
                )

            if completed_sweep:
                if scale_level == 0 and not in_polish:
                    full_res_sweeps += 1
                store.update_view_errors_batch(view_err_gpu.detach().cpu().numpy(), view_visited)
                view_visited[:] = False

                if not in_polish and not pending_enter_polish:
                    will_seed = (
                        store.any_view_has_depth
                        and (scale_level == 0)
                        and (full_res_sweeps > 0)
                        and (full_res_sweeps % 3 == 0)
                        and (step <= densify_cfg.densify_until_step)
                    )
                    densifier.densify_and_prune(
                        model,
                        step,
                        allow_growth=(step >= densify_cfg.densify_from_step),
                        coarse_stage=(scale_level >= 1),
                        final_compaction=False,
                        reserve_headroom=densify_cfg.residual_seed_max_points_per_pass if will_seed else 0,
                    )
                    if will_seed:
                        densifier.depth_residual_seeding(model, store, rng)

            now = time.perf_counter()
            should_emit_progress = (
                step == 1
                or completed_sweep
                or (now - last_progress_time >= 0.5)
                or (step >= active_total_steps)
            )
            if should_emit_progress and accum_count > 0:
                last_loss_val = float(loss_accum_gpu.item()) / max(accum_count, 1)
                mean_l1 = float(l1_accum_gpu.item()) / max(accum_count, 1)
                # Smooth proxy PSNR between full monitor evaluations
                est_psnr = last_psnr_val if last_psnr_val > 0.0 else (
                    10.0 * math.log10(1.0 / max(mean_l1 * mean_l1, 1e-8))
                )
                loss_accum_gpu.zero_()
                l1_accum_gpu.zero_()
                accum_count = 0
                last_progress_time = now
                emitter.emit(
                    "progress",
                    stage_name,
                    step=step,
                    total_steps=active_total_steps,
                    gaussian_count=model.num_gaussians,
                    active_sh_degree=model.active_sh_degree,
                    loss=last_loss_val,
                    psnr=est_psnr,
                )

            # Periodic monitor evaluation + convergence early-stopping in auto mode
            if (not in_polish) and (not pending_enter_polish) and (scale_level == 0) and (step % eval_interval == 0):
                mon_samples = (
                    [val_store.get_view(i, scale_level=0) for i in range(len(val_store.entries))]
                    if val_store is not None
                    else [store.get_view(i, scale_level=0) for i in monitor_indices]
                )
                ev = evaluate_asset_samples(model, mon_samples, dataset.normalization.radius_m)
                last_psnr_val = ev["psnr"]
                emitter.emit(
                    "progress",
                    stage_name,
                    step=step,
                    total_steps=active_total_steps,
                    gaussian_count=model.num_gaussians,
                    active_sh_degree=model.active_sh_degree,
                    loss=last_loss_val,
                    psnr=last_psnr_val,
                )

                if auto_mode and step >= min_auto_stop_step:
                    d_psnr = last_psnr_val - prev_mon_psnr if prev_mon_psnr > 0.0 else 99.0
                    healthy = (last_psnr_val >= 32.0) and (ev["alpha_l1"] < 0.015)
                    if healthy and d_psnr < 0.05:
                        plateau_streak += 1
                    else:
                        plateau_streak = 0
                    if plateau_streak >= 2:
                        early_stopped = True
                        pending_enter_polish = True
                prev_mon_psnr = last_psnr_val

            if (not auto_mode) and step >= total_steps:
                break
            if (not in_polish) and (not pending_enter_polish) and step >= total_steps:
                break

        steps_executed = step
        summary_path = resolved_output / "training_summary.json"
        trained_ply_path = resolved_output / "trained.ply"
        fingerprint = _collect_trainer_fingerprint()

        if cancelled or _is_cancelled():
            summary: dict[str, Any] = {
                "schema": ASSET_SUMMARY_SCHEMA,
                "status": "cancelled",
                "dataset_dir": str(dataset_dir),
                "source_asset_path": dataset.source_asset_path,
                "color_domain": dataset.color_domain,
                "effective_sh_degree": dataset.effective_sh_degree,
                "quality_preset": preset.name,
                "seed": int(seed),
                "max_gaussians": effective_max_gaussians,
                "steps_executed": steps_executed,
                "steps_budget": active_total_steps,
                "early_stopped": False,
                "num_views": len(dataset.views),
                "init_source": init_info["init_source"],
                "init_point_count": init_info["init_count"],
                "final_gaussian_count": model.num_gaussians,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "trainer_fingerprint": fingerprint,
            }
            _atomic_write_json(summary_path, summary)
            emitter.emit(
                "cancelled",
                "cancelled",
                step=steps_executed,
                total_steps=active_total_steps,
                gaussian_count=model.num_gaussians,
                active_sh_degree=model.active_sh_degree,
                loss=last_loss_val,
                psnr=last_psnr_val if last_psnr_val > 0.0 else None,
                extra={"summary_path": str(summary_path)},
            )
            return summary

        emitter.emit(
            "stage",
            "exporting",
            step=steps_executed,
            total_steps=active_total_steps,
            gaussian_count=model.num_gaussians,
            active_sh_degree=model.active_sh_degree,
            loss=last_loss_val,
            psnr=last_psnr_val if last_psnr_val > 0.0 else None,
        )

        export_info = model.export_canonical_ply(
            trained_ply_path,
            normalization=dataset.normalization,
            min_opacity=0.005,
        )

        final_samples = (
            [val_store.get_view(i, scale_level=0) for i in range(len(val_store.entries))]
            if val_store is not None
            else [store.get_view(i, scale_level=0) for i in monitor_indices]
        )
        final_eval = evaluate_asset_samples(model, final_samples, dataset.normalization.radius_m)

        summary = {
            "schema": ASSET_SUMMARY_SCHEMA,
            "status": "succeeded",
            "dataset_dir": str(dataset_dir),
            "source_asset_path": dataset.source_asset_path,
            "color_domain": dataset.color_domain,
            "effective_sh_degree": dataset.effective_sh_degree,
            "quality_preset": preset.name,
            "seed": int(seed),
            "max_gaussians": effective_max_gaussians,
            "steps_executed": steps_executed,
            "steps_budget": active_total_steps,
            "early_stopped": early_stopped,
            "num_views": len(dataset.views),
            "init_source": init_info["init_source"],
            "init_point_count": init_info["init_count"],
            "final_gaussian_count": export_info["exported_count"],
            "normalization": {
                "center_m": dataset.normalization.center_m.tolist(),
                "radius_m": dataset.normalization.radius_m,
                "aabb_min_cm": dataset.normalization.aabb_min_cm.tolist(),
                "aabb_max_cm": dataset.normalization.aabb_max_cm.tolist(),
            },
            "metrics": {
                "loss": round(last_loss_val, 6),
                "psnr": round(final_eval["psnr"], 3),
                "alpha_l1": round(final_eval["alpha_l1"], 6),
                "depth_p50_m": round(final_eval["depth_p50_m"], 6),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
            "trained_ply": str(trained_ply_path),
            "export": export_info,
            "trainer_fingerprint": fingerprint,
        }
        _atomic_write_json(summary_path, summary)

        emitter.emit(
            "completed",
            "completed",
            step=steps_executed,
            total_steps=active_total_steps,
            gaussian_count=export_info["exported_count"],
            active_sh_degree=model.active_sh_degree,
            loss=last_loss_val,
            psnr=final_eval["psnr"],
            extra={
                "trained_ply": str(trained_ply_path),
                "summary_path": str(summary_path),
            },
        )
        return summary
    finally:
        if installed_signals:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
