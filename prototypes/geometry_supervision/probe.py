from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.graphics_utils import getProjectionMatrix


ABLATIONS = ("rgb", "inverse_depth", "coverage", "normal", "combined")
ABLATION_LABELS = {
    "rgb": "RGB-only",
    "inverse_depth": "Exact inverse-Z",
    "coverage": "Coverage Alpha",
    "normal": "Exact Normal",
    "combined": "Combined",
}


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(quaternion, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(-1, 3, 3)


def axis_angle_quaternion(axis: tuple[float, float, float], degrees: float) -> list[float]:
    radians = math.radians(degrees) * 0.5
    sine = math.sin(radians)
    return [math.cos(radians), axis[0] * sine, axis[1] * sine, axis[2] * sine]


def logit(value: float) -> float:
    return math.log(value / (1.0 - value))


def tensor(value: Any, device: torch.device) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32, device=device)


class ProbeRenderer:
    def __init__(self, image_size: int, device: torch.device) -> None:
        self.image_size = image_size
        self.device = device
        self.fov = math.radians(60.0)
        self.view = torch.eye(4, dtype=torch.float32, device=device).transpose(0, 1)
        projection = getProjectionMatrix(0.1, 10.0, self.fov, self.fov)
        self.projection = projection.transpose(0, 1).to(device)
        self.full_projection = self.view @ self.projection
        self.camera_position = torch.zeros(3, dtype=torch.float32, device=device)

    def settings(self, background: tuple[float, float, float]) -> GaussianRasterizationSettings:
        return GaussianRasterizationSettings(
            image_height=self.image_size,
            image_width=self.image_size,
            tanfovx=math.tan(self.fov * 0.5),
            tanfovy=math.tan(self.fov * 0.5),
            bg=tensor(background, self.device),
            scale_modifier=1.0,
            viewmatrix=self.view,
            projmatrix=self.full_projection,
            sh_degree=0,
            campos=self.camera_position,
            prefiltered=False,
            debug=False,
            antialiasing=False,
        )

    def raster(
        self,
        xyz: torch.Tensor,
        opacity: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        colors: torch.Tensor,
        track_screen_gradient: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means2d = torch.zeros_like(xyz, requires_grad=track_screen_gradient)
        if track_screen_gradient:
            means2d.retain_grad()
        rasterizer = GaussianRasterizer(raster_settings=self.settings((0.0, 0.0, 0.0)))
        rendered, radii, inverse_depth = rasterizer(
            means3D=xyz,
            means2D=means2d,
            shs=None,
            colors_precomp=colors,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
        )
        return rendered, radii, inverse_depth, means2d

    def render_all(self, parameters: dict[str, torch.Tensor], track: bool) -> dict[str, Any]:
        xyz = parameters["xyz"]
        opacity = torch.sigmoid(parameters["opacity_logits"])
        scales = torch.exp(parameters["log_scales"])
        rotations = torch.nn.functional.normalize(parameters["rotations"], dim=-1)
        colors = parameters["colors"]

        rgb, radii, inverse_depth, rgb_means2d = self.raster(
            xyz, opacity, scales, rotations, colors, track
        )
        coverage_rgb, _, _, coverage_means2d = self.raster(
            xyz, opacity, scales, rotations, torch.ones_like(colors), track
        )
        coverage = coverage_rgb[:1]

        rotation_matrices = quaternion_to_matrix(rotations)
        normals = rotation_matrices[:, :, 2]
        view_direction = torch.nn.functional.normalize(-xyz, dim=-1)
        facing = torch.where(
            (normals * view_direction).sum(dim=-1, keepdim=True).detach() >= 0,
            torch.ones_like(normals[:, :1]),
            -torch.ones_like(normals[:, :1]),
        )
        normals = normals * facing
        encoded_normals = (normals + 1.0) * 0.5
        normal_encoded, _, _, normal_means2d = self.raster(
            xyz, opacity, scales, rotations, encoded_normals, track
        )
        premultiplied_normal = 2.0 * normal_encoded - coverage.expand_as(normal_encoded)

        return {
            "rgb": rgb,
            "coverage": coverage,
            "inverse_depth": inverse_depth,
            "normal": premultiplied_normal,
            "radii": radii,
            "screen_tensors": {
                "rgb_native_depth": rgb_means2d,
                "coverage": coverage_means2d,
                "normal": normal_means2d,
            },
        }


def make_parameters(specification: dict[str, Any], device: torch.device, gradients: bool) -> dict[str, torch.Tensor]:
    parameters = {
        key: tensor(value, device)
        for key, value in specification.items()
    }
    if gradients:
        for key in ("xyz", "opacity_logits", "log_scales", "rotations"):
            parameters[key].requires_grad_(True)
    return parameters


def scene_specifications() -> list[dict[str, Any]]:
    identity = [1.0, 0.0, 0.0, 0.0]
    black = [0.0, 0.0, 0.0]
    dim = [0.018, 0.018, 0.018]
    return [
        {
            "id": "black_floater",
            "label": "黑色悬浮 Gaussian",
            "question": "RGB 完全为黑时，额外悬浮 Gaussian 是否仍能收到可消除它的梯度？",
            "expected": "Coverage / inverse-Z 应推动悬浮点降低 opacity 或退出错误空间，RGB-only 应近乎失明。",
            "focus": 1,
            "teacher": {
                "xyz": [[-0.10, 0.0, 2.0]],
                "opacity_logits": [[logit(0.97)]],
                "log_scales": [[math.log(0.34), math.log(0.34), math.log(0.045)]],
                "rotations": [identity],
                "colors": [black],
            },
            "student": {
                "xyz": [[-0.10, 0.0, 2.0], [0.56, 0.0, 1.55]],
                "opacity_logits": [[logit(0.97)], [logit(0.58)]],
                "log_scales": [
                    [math.log(0.34), math.log(0.34), math.log(0.045)],
                    [math.log(0.18), math.log(0.18), math.log(0.04)],
                ],
                "rotations": [identity, identity],
                "colors": [black, black],
            },
        },
        {
            "id": "weak_depth",
            "label": "弱纹理错误深度",
            "question": "投影大小近似相同、颜色接近黑色时，inverse-Z 能否纠正错误 z？",
            "expected": "Exact inverse-Z 的 descent direction 应把 student 从 z=2.6 拉回 z=2.0。",
            "focus": 0,
            "teacher": {
                "xyz": [[0.0, 0.0, 2.0]],
                "opacity_logits": [[logit(0.96)]],
                "log_scales": [[math.log(0.32), math.log(0.32), math.log(0.04)]],
                "rotations": [identity],
                "colors": [dim],
            },
            "student": {
                "xyz": [[0.0, 0.0, 2.6]],
                "opacity_logits": [[logit(0.96)]],
                "log_scales": [[math.log(0.416), math.log(0.416), math.log(0.052)]],
                "rotations": [identity],
                "colors": [dim],
            },
        },
        {
            "id": "thin_normal",
            "label": "薄片 Normal 偏转",
            "question": "薄片颜色与 silhouette 信息弱时，Normal moment 能否纠正 orientation？",
            "expected": "Exact Normal 应对 quaternion 给出明显梯度，并在小步更新后降低 normal loss。",
            "focus": 0,
            "teacher": {
                "xyz": [[0.0, 0.0, 2.0]],
                "opacity_logits": [[logit(0.96)]],
                "log_scales": [[math.log(0.40), math.log(0.12), math.log(0.025)]],
                "rotations": [identity],
                "colors": [black],
            },
            "student": {
                "xyz": [[0.0, 0.0, 2.0]],
                "opacity_logits": [[logit(0.96)]],
                "log_scales": [[math.log(0.40), math.log(0.12), math.log(0.025)]],
                "rotations": [axis_angle_quaternion((0.0, 1.0, 0.0), 38.0)],
                "colors": [black],
            },
        },
        {
            "id": "masked_edge",
            "label": "Masked 边缘错误填充",
            "question": "黑色 masked gap 被错误 Gaussian 填充时，Coverage 是否直接监督 free-space？",
            "expected": "Coverage 应对 gap 中 Gaussian 的 opacity 给出下降方向，而 RGB-only 仍接近零。",
            "focus": 2,
            "teacher": {
                "xyz": [[-0.32, 0.0, 2.0], [0.32, 0.0, 2.0]],
                "opacity_logits": [[logit(0.97)], [logit(0.97)]],
                "log_scales": [
                    [math.log(0.18), math.log(0.42), math.log(0.03)],
                    [math.log(0.18), math.log(0.42), math.log(0.03)],
                ],
                "rotations": [identity, identity],
                "colors": [black, black],
            },
            "student": {
                "xyz": [[-0.32, 0.0, 2.0], [0.32, 0.0, 2.0], [0.0, 0.0, 1.9]],
                "opacity_logits": [[logit(0.97)], [logit(0.97)], [logit(0.64)]],
                "log_scales": [
                    [math.log(0.18), math.log(0.42), math.log(0.03)],
                    [math.log(0.18), math.log(0.42), math.log(0.03)],
                    [math.log(0.13), math.log(0.32), math.log(0.025)],
                ],
                "rotations": [identity, identity, identity],
                "colors": [black, black, black],
            },
        },
    ]


def calculate_losses(prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, torch.Tensor]:
    components = {
        name: torch.nn.functional.l1_loss(prediction[name], target[name])
        for name in ("rgb", "inverse_depth", "coverage", "normal")
    }
    components["combined"] = sum(components.values())
    return components


def stepped_parameters(
    parameters: dict[str, torch.Tensor],
    step_sizes: dict[str, float],
) -> dict[str, torch.Tensor]:
    stepped: dict[str, torch.Tensor] = {}
    for key, value in parameters.items():
        if value.grad is None or key not in step_sizes:
            stepped[key] = value.detach().clone()
            continue
        gradient = value.grad.detach()
        norm = torch.linalg.vector_norm(gradient)
        stepped[key] = value.detach() - step_sizes[key] * gradient / (norm + 1e-12)
    return stepped


def gradient_record(parameters: dict[str, torch.Tensor], focus: int) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in ("xyz", "opacity_logits", "log_scales", "rotations"):
        gradient = parameters[key].grad
        record[key] = {
            "norm": float(torch.linalg.vector_norm(gradient).item()) if gradient is not None else 0.0,
            "focus": gradient[focus].detach().cpu().tolist() if gradient is not None else [],
            "descent_focus": (-gradient[focus]).detach().cpu().tolist() if gradient is not None else [],
        }
    return record


def screen_gradient_record(rendered: dict[str, Any]) -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in rendered["screen_tensors"].items():
        output[key] = float(torch.linalg.vector_norm(value.grad).item()) if value.grad is not None else 0.0
    return output


def to_numpy(image: torch.Tensor) -> np.ndarray:
    return image.detach().float().cpu().numpy()


def checkerboard(height: int, width: int) -> np.ndarray:
    yy, xx = np.indices((height, width))
    cells = ((xx // 8 + yy // 8) % 2).astype(np.float32)
    return 0.70 + cells[..., None] * 0.18


def rgb_composite(rgb: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    rgb_hwc = np.moveaxis(np.clip(rgb, 0.0, 1.0), 0, -1)
    alpha = np.clip(coverage[0], 0.0, 1.0)[..., None]
    return rgb_hwc + checkerboard(alpha.shape[0], alpha.shape[1]) * (1.0 - alpha)


def scalar_visual(
    values: np.ndarray,
    signed: bool = False,
    maximum: float | None = None,
) -> np.ndarray:
    scalar = values[0] if values.ndim == 3 else values
    if signed:
        scale = max(maximum if maximum is not None else float(np.max(np.abs(scalar))), 1e-8)
        normalized = np.clip(scalar / scale, -1.0, 1.0)
        return np.stack(
            (
                np.clip(normalized, 0.0, 1.0),
                0.18 * (1.0 - np.abs(normalized)),
                np.clip(-normalized, 0.0, 1.0),
            ),
            axis=-1,
        )
    scale = max(maximum if maximum is not None else float(np.max(scalar)), 1e-8)
    normalized = np.clip(scalar / scale, 0.0, 1.0)
    return np.stack((normalized, np.sqrt(normalized), 1.0 - normalized), axis=-1)


def normal_visual(normal: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    alpha = np.clip(coverage[0], 0.0, 1.0)
    straight = np.moveaxis(normal, 0, -1) / np.maximum(alpha[..., None], 1e-5)
    encoded = np.clip(straight * 0.5 + 0.5, 0.0, 1.0)
    return encoded * alpha[..., None] + checkerboard(*alpha.shape) * (1.0 - alpha[..., None])


def png_data_url(array: np.ndarray, max_size: int | None = None) -> str:
    uint8 = np.round(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    mode = "L" if uint8.ndim == 2 else "RGB"
    image = Image.fromarray(uint8, mode=mode)
    if max_size is not None:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def error_scalar(prediction: dict[str, Any], target: dict[str, Any], ablation: str) -> np.ndarray:
    if ablation == "combined":
        errors = [
            np.mean(np.abs(to_numpy(prediction[name]) - to_numpy(target[name])), axis=0)
            for name in ("rgb", "inverse_depth", "coverage", "normal")
        ]
        normalized = [value / max(float(np.max(value)), 1e-8) for value in errors]
        scalar = np.mean(normalized, axis=0)
    else:
        difference = np.abs(to_numpy(prediction[ablation]) - to_numpy(target[ablation]))
        scalar = np.mean(difference, axis=0)
    return scalar


def run_ablation(
    renderer: ProbeRenderer,
    scene: dict[str, Any],
    target: dict[str, Any],
    ablation: str,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    parameters = make_parameters(scene["student"], device, gradients=True)
    prediction = renderer.render_all(parameters, track=True)
    losses = calculate_losses(prediction, target)
    selected = losses[ablation]
    selected.backward()

    gradients = gradient_record(parameters, scene["focus"])
    screen_gradients = screen_gradient_record(prediction)
    stepped = stepped_parameters(
        parameters,
        {"xyz": 0.02, "opacity_logits": 0.10, "log_scales": 0.04, "rotations": 0.04},
    )
    with torch.no_grad():
        after_prediction = renderer.render_all(stepped, track=False)
        after_losses = calculate_losses(after_prediction, target)

    before_error = error_scalar(prediction, target, ablation)
    after_error = error_scalar(after_prediction, target, ablation)
    shared_error_scale = max(float(np.max(before_error)), float(np.max(after_error)), 1e-8)

    result = {
        "label": ABLATION_LABELS[ablation],
        "loss_before": float(selected.detach().item()),
        "loss_after": float(after_losses[ablation].detach().item()),
        "loss_components": {name: float(value.detach().item()) for name, value in losses.items()},
        "gradients": gradients,
        "screen_gradients": screen_gradients,
        "images": {
            "error_before": png_data_url(scalar_visual(before_error, maximum=shared_error_scale)),
            "error_after": png_data_url(scalar_visual(after_error, maximum=shared_error_scale)),
        },
    }
    return result, prediction, after_prediction


def summarize_scene(
    renderer: ProbeRenderer,
    scene: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    teacher_parameters = make_parameters(scene["teacher"], device, gradients=False)
    with torch.no_grad():
        target = renderer.render_all(teacher_parameters, track=False)

    ablations: dict[str, Any] = {}
    first_prediction: dict[str, Any] | None = None
    for ablation in ABLATIONS:
        result, prediction, _ = run_ablation(renderer, scene, target, ablation, device)
        ablations[ablation] = result
        if first_prediction is None:
            first_prediction = prediction
    assert first_prediction is not None

    target_coverage = to_numpy(target["coverage"])
    predicted_coverage = to_numpy(first_prediction["coverage"])
    target_inverse_depth = to_numpy(target["inverse_depth"])
    predicted_inverse_depth = to_numpy(first_prediction["inverse_depth"])
    inverse_depth_scale = max(
        float(np.max(target_inverse_depth)),
        float(np.max(predicted_inverse_depth)),
        1e-8,
    )
    shared_images = {
        "target_rgb": png_data_url(rgb_composite(to_numpy(target["rgb"]), target_coverage)),
        "student_rgb": png_data_url(rgb_composite(to_numpy(first_prediction["rgb"]), predicted_coverage)),
        "target_coverage": png_data_url(np.repeat(target_coverage.transpose(1, 2, 0), 3, axis=2)),
        "student_coverage": png_data_url(np.repeat(predicted_coverage.transpose(1, 2, 0), 3, axis=2)),
        "target_inverse_depth": png_data_url(scalar_visual(target_inverse_depth, maximum=inverse_depth_scale)),
        "student_inverse_depth": png_data_url(scalar_visual(predicted_inverse_depth, maximum=inverse_depth_scale)),
        "target_normal": png_data_url(normal_visual(to_numpy(target["normal"]), target_coverage)),
        "student_normal": png_data_url(normal_visual(to_numpy(first_prediction["normal"]), predicted_coverage)),
    }

    rgb_norm = sum(
        ablations["rgb"]["gradients"][key]["norm"]
        for key in ("xyz", "opacity_logits", "log_scales", "rotations")
    )
    relevant = {
        "black_floater": "coverage",
        "weak_depth": "inverse_depth",
        "thin_normal": "normal",
        "masked_edge": "coverage",
    }[scene["id"]]
    relevant_norm = sum(
        ablations[relevant]["gradients"][key]["norm"]
        for key in ("xyz", "opacity_logits", "log_scales", "rotations")
    )
    focus_gradients = ablations[relevant]["gradients"]
    if scene["id"] in ("black_floater", "masked_edge"):
        interpretable_direction = focus_gradients["opacity_logits"]["descent_focus"][0] < 0.0
    elif scene["id"] == "weak_depth":
        interpretable_direction = focus_gradients["xyz"]["descent_focus"][2] < 0.0
    else:
        interpretable_direction = focus_gradients["rotations"]["norm"] > 1e-4
    checks = {
        "rgb_blind_or_weak": rgb_norm < 1e-4,
        "relevant_gradient_nonzero": relevant_norm > 1e-7,
        "descent_direction_interpretable": interpretable_direction,
        "relevant_step_reduces_loss": ablations[relevant]["loss_after"] < ablations[relevant]["loss_before"],
    }
    return {
        "id": scene["id"],
        "label": scene["label"],
        "question": scene["question"],
        "expected": scene["expected"],
        "relevant_ablation": relevant,
        "checks": checks,
        "shared_images": shared_images,
        "ablations": ablations,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def find_first(root: Path, candidates: list[str]) -> Path:
    for candidate in candidates:
        path = root / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not locate any candidate under {root}: {candidates}")


def vintage_baseline(gosmos_root: Path) -> dict[str, Any]:
    asset = gosmos_root / ".scratch" / "LODModels" / "VintageCamera" / "Camera_01_4k.gltf"
    capture_root = gosmos_root / ".scratch" / "LODModels" / "VintageCamera" / "Camera_01_4k_capture_production_2k"
    image_path = find_first(capture_root, ["Images/Train/train_002.png", "Images/Train/train_001.png"])
    mask_path = find_first(capture_root, ["Masks/Train/train_002.png", "Masks/Train/train_001.png"])
    report_path = find_first(capture_root, ["CaptureReport.json", "Report.json"])

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    with Image.open(mask_path) as source:
        mask_image = source.convert("L")
        mask = np.asarray(mask_image, dtype=np.float32) / 255.0
    covered = mask > 0.5
    luminance = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    covered_luminance = luminance[covered]

    gltf = json.loads(asset.read_text(encoding="utf-8"))
    transmissive_materials = []
    for material in gltf.get("materials", []):
        extension = material.get("extensions", {}).get("KHR_materials_transmission")
        if extension and float(extension.get("transmissionFactor", 0.0)) > 0.0:
            transmissive_materials.append(
                {
                    "name": material.get("name", "<unnamed>"),
                    "transmission_factor": float(extension.get("transmissionFactor", 0.0)),
                }
            )
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))

    return {
        "asset": str(asset),
        "asset_sha256": sha256(asset),
        "capture_image": str(image_path),
        "capture_mask": str(mask_path),
        "capture": png_data_url(rgb, max_size=640),
        "mask": png_data_url(np.repeat(mask[..., None], 3, axis=2), max_size=640),
        "covered_pixel_count": int(covered_luminance.size),
        "covered_luminance_mean": float(np.mean(covered_luminance)),
        "covered_luminance_median": float(np.median(covered_luminance)),
        "covered_luminance_p10": float(np.percentile(covered_luminance, 10)),
        "covered_dark_fraction_lt_0_10": float(np.mean(covered_luminance < 0.10)),
        "covered_weak_fraction_lt_0_20": float(np.mean(covered_luminance < 0.20)),
        "transmissive_materials": transmissive_materials,
        "capture_report_summary": {
            "triangle_count": report.get("TriangleCount", report.get("triangle_count")),
            "view_count": report.get("ImageCount", report.get("view_count")),
            "resolution": report.get("Settings", {}).get("resolution", report.get("resolution")),
        },
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Exact Geometry Supervision Prototype</title>
<style>
:root { color-scheme: dark; --bg:#0b0e13; --panel:#151a22; --line:#293241; --text:#e9edf4; --muted:#9aa6b6; --accent:#72e0bd; --warn:#ffca6a; --bad:#ff7474; }
* { box-sizing:border-box; }
body { margin:0; background:radial-gradient(circle at 15% 0,#172333 0,var(--bg) 38%); color:var(--text); font:14px/1.55 Inter,Segoe UI,sans-serif; }
main { max-width:1440px; margin:auto; padding:28px; }
h1,h2,h3,p { margin-top:0; }
h1 { font-size:28px; margin-bottom:8px; }
h2 { font-size:18px; }
.badge { display:inline-block; padding:4px 9px; border:1px solid var(--warn); color:var(--warn); border-radius:999px; font-size:11px; letter-spacing:.08em; }
.question { max-width:1000px; color:#cfd8e7; font-size:16px; }
.layout { display:grid; grid-template-columns:300px minmax(0,1fr); gap:18px; }
.panel { background:rgba(21,26,34,.94); border:1px solid var(--line); border-radius:14px; padding:16px; box-shadow:0 16px 45px rgba(0,0,0,.22); }
.sticky { position:sticky; top:16px; align-self:start; }
.button-grid { display:flex; flex-wrap:wrap; gap:7px; margin-bottom:16px; }
button { border:1px solid #344154; background:#1c2430; color:var(--text); padding:8px 10px; border-radius:8px; cursor:pointer; }
button:hover { border-color:var(--accent); }
button.active { background:#163b35; border-color:var(--accent); color:#baffeb; }
.metric-grid { display:grid; grid-template-columns:repeat(4,minmax(130px,1fr)); gap:10px; margin:12px 0; }
.metric { background:#10151c; border:1px solid var(--line); border-radius:10px; padding:11px; }
.metric b { display:block; font-size:18px; color:var(--accent); }
.metric small,.muted { color:var(--muted); }
.images { display:grid; grid-template-columns:repeat(4,minmax(140px,1fr)); gap:10px; }
figure { margin:0; background:#0e1319; border:1px solid var(--line); border-radius:10px; overflow:hidden; }
figure img { width:100%; display:block; image-rendering:pixelated; aspect-ratio:1; object-fit:contain; background:#111; }
figcaption { padding:7px 9px; color:var(--muted); }
table { width:100%; border-collapse:collapse; margin-top:10px; }
th,td { text-align:left; border-bottom:1px solid var(--line); padding:7px; font-variant-numeric:tabular-nums; }
.pass { color:var(--accent); }
.fail { color:var(--bad); }
.walkthrough { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 18px; }
.callout { border-left:3px solid var(--accent); padding:9px 12px; background:#10211f; margin:12px 0; }
.warning { border-color:var(--warn); background:#241e13; }
.vintage { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.vintage img { width:100%; border-radius:10px; border:1px solid var(--line); }
code { color:#b8d6ff; }
@media (max-width:900px) { .layout{grid-template-columns:1fr}.sticky{position:static}.metric-grid,.images{grid-template-columns:repeat(2,1fr)} }
</style>
</head>
<body><main>
<span class="badge">THROWAWAY PROTOTYPE · ISSUE #43</span>
<h1>Coverage Alpha 与 Exact Geometry Supervision</h1>
<p class="question">验证问题：在 isolated black / weak-texture、transparent background 与 thin / masked edge 场景里，当前 Italink fork 是否已经能提供稳定、可解释的 differentiable Coverage、inverse-Z 与 Normal 梯度，从而补足 RGB-only 的盲区？</p>
<div class="walkthrough" id="walkthrough"></div>
<div class="layout">
  <aside class="panel sticky">
    <h2>自由检查</h2>
    <div class="muted">Synthetic scenario</div><div class="button-grid" id="scenario-buttons"></div>
    <div class="muted">Supervision signal</div><div class="button-grid" id="ablation-buttons"></div>
    <div class="callout warning"><b>边界</b><br>这里验证 gradient availability，不决定最终 loss weight；Naive Combined 会暴露 zero-error L1 cusp 与 signal balancing 问题。Vintage Camera 在本轮只验证 baseline 条件。</div>
    <button id="vintage-button">查看 Vintage Camera baseline</button>
  </aside>
  <section id="content"></section>
</div>
</main>
<script type="module">
const DATA = __DATA__;
const initialState = { mode:"synthetic", scenario:"black_floater", ablation:"rgb", guide:"black" };
let state = initialState;
function reduce(current, action) {
  if (action.type === "selectScenario") return {...current, mode:"synthetic", scenario:action.value};
  if (action.type === "selectAblation") return {...current, mode:"synthetic", ablation:action.value};
  if (action.type === "vintage") return {...current, mode:"vintage"};
  if (action.type === "guide") return {...current, mode:"synthetic", guide:action.value, scenario:action.scenario, ablation:action.ablation};
  return current;
}
function dispatch(action) { state = reduce(state, action); render(); }
const fmt = value => Number(value).toExponential(3);
const pct = value => `${(100*Number(value)).toFixed(1)}%`;
function button(label, active, action) {
  const node = document.createElement("button"); node.textContent=label; node.className=active?"active":""; node.onclick=()=>dispatch(action); return node;
}
function renderButtons() {
  const scenarios=document.querySelector("#scenario-buttons"); scenarios.replaceChildren();
  DATA.scenes.forEach(scene=>scenarios.append(button(scene.label,state.mode==="synthetic"&&state.scenario===scene.id,{type:"selectScenario",value:scene.id})));
  const ablations=document.querySelector("#ablation-buttons"); ablations.replaceChildren();
  Object.entries(DATA.ablation_labels).forEach(([id,label])=>ablations.append(button(label,state.mode==="synthetic"&&state.ablation===id,{type:"selectAblation",value:id})));
  document.querySelector("#vintage-button").className=state.mode==="vintage"?"active":"";
}
function renderWalkthrough() {
  const root=document.querySelector("#walkthrough"); root.replaceChildren();
  [
    ["black","1. 黑色悬浮点","black_floater","coverage"],
    ["depth","2. 错误深度","weak_depth","inverse_depth"],
    ["normal","3. 薄片方向","thin_normal","normal"],
    ["edge","4. Masked gap","masked_edge","coverage"],
  ].forEach(([guide,label,scenario,ablation])=>root.append(button(label,state.guide===guide&&state.mode==="synthetic",{type:"guide",value:guide,scenario,ablation})));
  root.append(button("5. Vintage baseline",state.mode==="vintage",{type:"vintage"}));
}
function renderSynthetic() {
  const scene=DATA.scenes.find(item=>item.id===state.scenario); const result=scene.ablations[state.ablation];
  const verdict=DATA.automatic_verdict;
  const checks=Object.entries(scene.checks).map(([key,value])=>`<span class="${value?'pass':'fail'}">${value?'PASS':'FAIL'} · ${key}</span>`).join("<br>");
  const gradRows=Object.entries(result.gradients).map(([key,value])=>`<tr><td>${key}</td><td>${fmt(value.norm)}</td><td><code>${value.descent_focus.map(x=>Number(x).toFixed(5)).join(", ")}</code></td></tr>`).join("");
  const screenRows=Object.entries(result.screen_gradients).map(([key,value])=>`<tr><td>${key}</td><td>${fmt(value)}</td></tr>`).join("");
  return `<div class="panel"><h2>${scene.label} · ${result.label}</h2><p>${scene.question}</p><div class="callout"><b>Capability verdict：${verdict.signal_capability_passed?'PASS':'FAIL'} · ${verdict.checks_passed}/${verdict.checks_total}</b><br>Naive Combined diagnostic step：${verdict.naive_combined_steps_reduced}/${verdict.naive_combined_steps_total} 场景下降；这不是最终 loss recipe。</div><div class="callout">预期：${scene.expected}</div>
  <div class="metric-grid"><div class="metric"><small>selected loss · before</small><b>${fmt(result.loss_before)}</b></div><div class="metric"><small>normalized step · after</small><b>${fmt(result.loss_after)}</b></div><div class="metric"><small>relative change</small><b>${pct((result.loss_after-result.loss_before)/Math.max(result.loss_before,1e-12))}</b></div><div class="metric"><small>scene checks</small>${checks}</div></div>
  <div class="images"><figure><img src="${scene.shared_images.target_rgb}"><figcaption>Target RGB · checker composite</figcaption></figure><figure><img src="${scene.shared_images.student_rgb}"><figcaption>Student RGB · checker composite</figcaption></figure><figure><img src="${result.images.error_before}"><figcaption>${result.label} error · before · shared scale</figcaption></figure><figure><img src="${result.images.error_after}"><figcaption>${result.label} error · after · shared scale</figcaption></figure></div><div class="muted">Error heatmap：blue = 0，yellow = high；before / after 使用同一 color scale，可以直接比较亮度。</div>
  <h3>Geometry moments</h3><div class="images"><figure><img src="${scene.shared_images.target_coverage}"><figcaption>Target Coverage</figcaption></figure><figure><img src="${scene.shared_images.student_coverage}"><figcaption>Student Coverage</figcaption></figure><figure><img src="${scene.shared_images.target_inverse_depth}"><figcaption>Target inverse-Z</figcaption></figure><figure><img src="${scene.shared_images.student_inverse_depth}"><figcaption>Student inverse-Z</figcaption></figure><figure><img src="${scene.shared_images.target_normal}"><figcaption>Target premultiplied Normal</figcaption></figure><figure><img src="${scene.shared_images.student_normal}"><figcaption>Student premultiplied Normal</figcaption></figure></div>
  <h3>Parameter gradient</h3><table><thead><tr><th>parameter</th><th>L2 norm</th><th>focus Gaussian descent direction</th></tr></thead><tbody>${gradRows}</tbody></table>
  <h3>Screen-space density gradient by pass</h3><table><thead><tr><th>pass tensor</th><th>L2 norm</th></tr></thead><tbody>${screenRows}</tbody></table>
  <div class="callout warning">Coverage 与 Normal 当前通过额外 raster pass 暴露，所以它们的 <code>means2D</code> gradient 分属不同 tensor。这个 prototype 证明信号可微，不声称已具备 production single-pass ABI。</div></div>`;
}
function renderVintage() {
  const v=DATA.vintage;
  const materials=v.transmissive_materials.map(item=>`${item.name} (transmission=${item.transmission_factor})`).join(", ")||"无";
  return `<div class="panel"><h2>Vintage Camera baseline qualification</h2><p>这是真实 2K capture 与 exact mask 的抽样，不是 synthetic substitute。它确认资产确实包含大量黑色/弱纹理 foreground，并带透明背景，因此适合作为后续 end-to-end benchmark。</p>
  <div class="vintage"><div><img src="${v.capture}"><div class="muted">真实 RGBA capture 的 RGB</div></div><div><img src="${v.mask}"><div class="muted">exact foreground mask / Coverage target</div></div></div>
  <div class="metric-grid"><div class="metric"><small>covered mean luminance</small><b>${v.covered_luminance_mean.toFixed(3)}</b></div><div class="metric"><small>covered median luminance</small><b>${v.covered_luminance_median.toFixed(3)}</b></div><div class="metric"><small>foreground &lt; 0.10</small><b>${pct(v.covered_dark_fraction_lt_0_10)}</b></div><div class="metric"><small>foreground &lt; 0.20</small><b>${pct(v.covered_weak_fraction_lt_0_20)}</b></div></div>
  <table><tbody><tr><th>Asset SHA-256</th><td><code>${v.asset_sha256}</code></td></tr><tr><th>Covered pixels</th><td>${v.covered_pixel_count.toLocaleString()}</td></tr><tr><th>Transmissive materials</th><td>${materials}</td></tr><tr><th>Capture</th><td><code>${v.capture_image}</code></td></tr></tbody></table>
  <div class="callout warning"><b>Contract handling</b><br>Transmission lens 不进入 opaque/masked pass/fail；正式 Dataset 需 explicit opaque override 或排除该 primitive。黑色 body、lens barrel 与 strap 保留为监督基线。</div></div>`;
}
function render() { renderButtons(); renderWalkthrough(); document.querySelector("#content").innerHTML=state.mode==="vintage"?renderVintage():renderSynthetic(); }
document.querySelector("#vintage-button").onclick=()=>dispatch({type:"vintage"}); render();
</script></body></html>"""


def build_payload(gosmos_root: Path, image_size: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real differentiability probe")
    torch.manual_seed(7)
    device = torch.device("cuda")
    renderer = ProbeRenderer(image_size, device)
    scenes = [summarize_scene(renderer, scene, device) for scene in scene_specifications()]
    all_checks = [value for scene in scenes for value in scene["checks"].values()]
    combined_steps_reduced = sum(
        scene["ablations"]["combined"]["loss_after"] < scene["ablations"]["combined"]["loss_before"]
        for scene in scenes
    )
    return {
        "schema": "gosmos-geometry-supervision-prototype/v1",
        "question": "Can exact Coverage, inverse-Z and Normal gradients complement RGB-only supervision?",
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "image_size": image_size,
        },
        "ablation_labels": ABLATION_LABELS,
        "scenes": scenes,
        "vintage": vintage_baseline(gosmos_root),
        "automatic_verdict": {
            "signal_capability_passed": all(all_checks),
            "checks_passed": sum(bool(value) for value in all_checks),
            "checks_total": len(all_checks),
            "naive_combined_steps_reduced": combined_steps_reduced,
            "naive_combined_steps_total": len(scenes),
            "requires_hitl": True,
        },
        "limitations": [
            "Loss weights are deliberately untuned.",
            "Naive unweighted L1 combination has a zero-error cusp and is not a proposed optimizer recipe.",
            "Coverage and Normal use extra raster passes with separate means2D tensors.",
            "Vintage Camera is baseline qualification, not an end-to-end training result in this prototype.",
            "Transmissive lens material is excluded unless explicitly overridden as opaque.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gosmos-root", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()

    payload = build_payload(arguments.gosmos_root.resolve(), arguments.image_size)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = arguments.output_dir / "run-summary.json"
    html_path = arguments.output_dir / "prototype.html"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    embedded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_path.write_text(HTML_TEMPLATE.replace("__DATA__", embedded), encoding="utf-8")

    verdict = payload["automatic_verdict"]
    print(json.dumps({"summary": str(summary_path), "html": str(html_path), "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()
