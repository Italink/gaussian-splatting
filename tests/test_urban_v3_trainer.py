import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT))

from gosmos_trainer.probe import build_capabilities
from gosmos_trainer.urban_v3.color import (
    SH_C0,
    extended_srgb_eotf_np,
    extended_srgb_oetf,
    f_dc_to_linear_np,
)
from gosmos_trainer.urban_v3.dataset import (
    InitialPointCloud,
    MASK_FREE_SPACE_THROUGH_TILE,
    MASK_FRONT_OCCLUDED_IGNORE,
    MASK_INSIDE_TILE_TARGET,
    URBAN_CAMERAS_SCHEMA,
    URBAN_CAPTURE_SCHEMA,
)
from gosmos_trainer.urban_v3.densification import DensificationConfig, UrbanDensifier
from gosmos_trainer.urban_v3.losses import LossWeights, compute_urban_v3_loss
from gosmos_trainer.urban_v3.model import (
    TrainingHyperparams,
    UrbanGaussianModel,
    hierarchical_planar_color_merge,
    normals_to_surfel_frames,
)
from gosmos_trainer.urban_v3.train_tile import train_tile


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray = np.array([0.0, -1.0, 0.0])) -> np.ndarray:
    """Build OpenCV-style W2C (+X right, +Y down, +Z forward) in training meter space."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(up_hint, fwd)
    if np.linalg.norm(right) < 1e-5:
        right = np.cross(np.array([1.0, 0.0, 0.0]), fwd)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    down = down / np.linalg.norm(down)
    R = np.stack([right, down, fwd], axis=0).astype(np.float32)
    t = (-R @ eye).astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def _write_synthetic_textured_plane_dataset(
    root: Path,
    width: int = 160,
    height: int = 120,
    resolutions_cycle: list[tuple[int, int]] | None = None,
) -> None:
    """Synthesize a multi-view gosmos-urban-capture/v3 dataset of a high-frequency textured planar wall."""
    (root / "views").mkdir(parents=True, exist_ok=True)
    fov_x = math.radians(60.0)
    tan_x = math.tan(fov_x * 0.5)

    # Textured vertical plane at z = 0, x in [-1.5, 1.5], y in [-1.0, 1.0], normal (0, 0, -1)
    # Linear RGB texture: crisp multi-frequency stripes + checkerboard + dark band
    def sample_plane_linear_rgb(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        s1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * px * 2.5)
        s2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * py * 3.0)
        checker = ((np.floor(px * 4.0) + np.floor(py * 4.0)) % 2 == 0).astype(np.float32)
        r = 0.08 + 0.55 * s1 * (0.5 + 0.5 * checker)
        g = 0.06 + 0.45 * s2
        b = 0.05 + 0.50 * (1.0 - s1) * checker
        return np.stack([r, g, b], axis=-1).astype(np.float32)

    views_meta = []
    # 16 train views + 4 held-out val views on an arc in front of the plane (z < 0)
    cam_specs = []
    for i in range(16):
        ang = -0.55 + 1.10 * (i / 15.0)
        elev = -0.35 + 0.70 * ((i % 4) / 3.0)
        dist = 3.2 + 0.5 * (i % 3)
        eye = np.array([math.sin(ang) * dist, elev, -math.cos(ang) * dist], dtype=np.float32)
        target = np.array([0.1 * math.sin(i), 0.05 * math.cos(i), 0.0], dtype=np.float32)
        cam_specs.append(("train", eye, target))
    for j in range(4):
        ang = -0.40 + 0.80 * (j / 3.0)
        elev = -0.15 + 0.30 * (j % 2)
        dist = 3.4
        eye = np.array([math.sin(ang) * dist, elev, -math.cos(ang) * dist], dtype=np.float32)
        target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        cam_specs.append(("val", eye, target))

    # 2x2 box-filtered supersampling matching UE SampleGrid=2 capture anti-aliasing
    sub_offsets = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]

    for idx, (split, eye, target) in enumerate(cam_specs):
        vid = f"{idx:06d}"
        if resolutions_cycle and split == "train":
            vw, vh = resolutions_cycle[idx % len(resolutions_cycle)]
        else:
            vw, vh = width, height
        tan_y = tan_x * (vh / vw)
        fov_y = 2.0 * math.atan(tan_y)
        fx = vw / (2.0 * tan_x)
        fy = vh / (2.0 * tan_y)
        cx = vw * 0.5
        cy = vh * 0.5
        ys, xs = np.meshgrid(np.arange(vh, dtype=np.float32), np.arange(vw, dtype=np.float32), indexing="ij")
        w2c = _look_at_w2c(eye, target)
        R = w2c[:3, :3]
        rgb_acc = np.zeros((vh, vw, 3), dtype=np.float32)
        depth_acc = np.zeros((vh, vw), dtype=np.float32)
        hit_count = np.zeros((vh, vw), dtype=np.float32)
        for ox, oy in sub_offsets:
            dir_x = (xs + ox - cx) / fx
            dir_y = (ys + oy - cy) / fy
            dirs_cam = np.stack([dir_x, dir_y, np.ones_like(dir_x)], axis=-1)
            dirs_w = np.einsum("ij,hwj->hwi", R.T, dirs_cam)
            denom = dirs_w[..., 2]
            valid_ray = np.abs(denom) > 1e-5
            z_hit = np.where(valid_ray, -eye[2] / np.where(valid_ray, denom, 1.0), -1.0)
            p_hit = eye[None, None, :] + z_hit[..., None] * dirs_w
            on_plane = (
                (z_hit > 0.2)
                & (p_hit[..., 0] >= -1.5) & (p_hit[..., 0] <= 1.5)
                & (p_hit[..., 1] >= -1.0) & (p_hit[..., 1] <= 1.0)
            )
            plane_rgb = sample_plane_linear_rgb(p_hit[..., 0], p_hit[..., 1])
            rgb_acc += np.where(on_plane[..., None], plane_rgb, 0.0)
            depth_acc += np.where(on_plane, z_hit, 0.0)
            hit_count += on_plane.astype(np.float32)

        on_plane = hit_count >= 2.0
        rgb = np.zeros((vh, vw, 3), dtype=np.float16)
        depth = np.zeros((vh, vw), dtype=np.float32)
        normal = np.zeros((vh, vw, 3), dtype=np.float16)
        mask = np.full((vh, vw), MASK_FREE_SPACE_THROUGH_TILE, dtype=np.uint8)

        rgb[on_plane] = (rgb_acc[on_plane] / hit_count[on_plane, None]).astype(np.float16)
        depth[on_plane] = (depth_acc[on_plane] / hit_count[on_plane]).astype(np.float32)
        normal[on_plane] = np.array([0.0, 0.0, -1.0], dtype=np.float16)
        mask[on_plane] = MASK_INSIDE_TILE_TARGET

        # Mark top-left 8x8 corner as front-occluded ignore on train views to verify mask==0 handling
        if split == "train":
            mask[:8, :8] = MASK_FRONT_OCCLUDED_IGNORE
            rgb[:8, :8] = np.array([5.0, 0.0, 5.0], dtype=np.float16)

        rgb_rel = f"views/{vid}_rgb.fp16.npy"
        depth_rel = f"views/{vid}_depth.fp32.npy"
        mask_rel = f"views/{vid}_mask.u8.png"
        normal_rel = f"views/{vid}_normal.fp16.npy"

        np.save(root / rgb_rel, rgb)
        np.save(root / depth_rel, depth)
        Image.fromarray(mask, mode="L").save(root / mask_rel)
        np.save(root / normal_rel, normal)

        views_meta.append({
            "id": vid,
            "split": split,
            "tier": "tier2_facade",
            "width": vw,
            "height": vh,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "fov_x_rad": fov_x,
            "fov_y_rad": fov_y,
            "world_to_camera": w2c.tolist(),
            "camera_position_training_m": eye.tolist(),
            "rgb_file": rgb_rel,
            "depth_file": depth_rel,
            "mask_file": mask_rel,
            "normal_file": normal_rel,
            "vt_warmup_frames": 2,
            "vt_pending_after_warmup": 0,
        })

    # Write a coarse initial point cloud (48x32 = 1536 coarse surfels) to force real densification
    gx = np.linspace(-1.48, 1.48, 48, dtype=np.float32)
    gy = np.linspace(-0.98, 0.98, 32, dtype=np.float32)
    px, py = np.meshgrid(gx, gy)
    px = px.reshape(-1)
    py = py.reshape(-1)
    pz = np.zeros_like(px)
    init_rgb = sample_plane_linear_rgb(px, py)
    n = px.shape[0]
    verts = np.empty(
        n,
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
            ("r", "f4"), ("g", "f4"), ("b", "f4"),
            ("scale", "f4"),
        ],
    )
    verts["x"] = px
    verts["y"] = py
    verts["z"] = pz
    verts["nx"] = 0.0
    verts["ny"] = 0.0
    verts["nz"] = -1.0
    verts["r"] = init_rgb[:, 0]
    verts["g"] = init_rgb[:, 1]
    verts["b"] = init_rgb[:, 2]
    verts["scale"] = 0.055
    with (root / "initial_points.ply").open("wb") as fp:
        PlyData([PlyElement.describe(verts, "vertex")], text=False).write(fp)

    manifest = {
        "schema": URBAN_CAPTURE_SCHEMA,
        "tile_id": "synthetic_wall",
        "global_exposure_gain": 1.0,
        "tile_origin_world_cm": [0.0, 0.0, 0.0],
        "tile_bounds_training_m": {"min": [-1.6, -1.1, -0.5], "max": [1.6, 1.1, 0.5]},
        "halo_bounds_training_m": {"min": [-2.0, -1.5, -1.0], "max": [2.0, 1.5, 1.0]},
        "initial_points_file": "initial_points.ply",
        "views_count": len(views_meta),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (root / "cameras.json").write_text(
        json.dumps({"schema": URBAN_CAMERAS_SCHEMA, "views": views_meta}, indent=2),
        encoding="utf-8",
    )


class TestUrbanV3Trainer(unittest.TestCase):
    def test_probe_reports_v3_ready(self):
        caps = build_capabilities(TRAINER_ROOT)
        self.assertTrue(caps["ready"], f"Probe not ready: {caps}")
        self.assertEqual(caps["contracts"]["rasterizers"], ["gosmos-urban-raster/v3"])
        self.assertEqual(caps["contracts"]["datasets"], ["gosmos-urban-capture/v3"])

    def test_free_space_gradient_invariance_174_vs_high_sky(self):
        """Per-pixel free-space gradient must be identical whether 174 pixels or 90% of frame are sky."""
        h, w = 256, 256
        scales = torch.full((4, 3), 0.05, device="cuda", dtype=torch.float32)
        opacities = torch.full((4, 1), 0.70, device="cuda", dtype=torch.float32)
        gt_lin = torch.full((3, h, w), 0.2, device="cuda", dtype=torch.float32)
        gt_srgb = extended_srgb_oetf(gt_lin)
        gt_depth = torch.full((1, h, w), 5.0, device="cuda", dtype=torch.float32)
        gt_log_depth = torch.log(gt_depth + 0.1)

        def grad_on_sky(sky_pixels: int) -> float:
            pred_lin = torch.full((3, h, w), 0.2, device="cuda", dtype=torch.float32, requires_grad=True)
            pred_alpha = torch.full((1, h, w), 0.5, device="cuda", dtype=torch.float32, requires_grad=True)
            pred_depth = torch.full((1, h, w), 2.5, device="cuda", dtype=torch.float32, requires_grad=True)
            mask = torch.full((1, h, w), MASK_INSIDE_TILE_TARGET, device="cuda", dtype=torch.uint8)
            flat = mask.view(-1)
            flat[:sky_pixels] = MASK_FREE_SPACE_THROUGH_TILE
            loss, _, _ = compute_urban_v3_loss(
                pred_lin, pred_alpha, pred_depth, gt_srgb, gt_depth, gt_log_depth,
                mask, scales, opacities, None, None,
                step=100, total_steps=1000, in_polish=False, weights=LossWeights(),
            )
            loss.backward()
            sky_grad = pred_alpha.grad.view(-1)[:sky_pixels]
            return float(sky_grad.abs().max().item())

        g_tiny_gap = grad_on_sky(174)
        g_huge_sky = grad_on_sky(int(h * w * 0.90))
        rel_diff = abs(g_tiny_gap - g_huge_sky) / max(g_huge_sky, 1e-12)
        self.assertLess(
            rel_diff,
            0.01,
            f"Free-space gradient scaled with sky area: 174px={g_tiny_gap} vs 90%={g_huge_sky}",
        )

    def test_bbox_cropped_ssim_bit_equivalence(self):
        """Bbox-cropped fused_ssim with 6px padding must match full-frame loss & gradients."""
        torch.manual_seed(123)
        h, w = 160, 200
        scales = torch.full((4, 3), 0.05, device="cuda", dtype=torch.float32)
        opacities = torch.full((4, 1), 0.70, device="cuda", dtype=torch.float32)
        gt_srgb = torch.rand((3, h, w), device="cuda", dtype=torch.float32)
        gt_depth = torch.full((1, h, w), 4.0, device="cuda", dtype=torch.float32)
        gt_log_depth = torch.log(gt_depth + 0.1)
        mask = torch.full((1, h, w), MASK_FREE_SPACE_THROUGH_TILE, device="cuda", dtype=torch.uint8)
        mask[:, 40:105, 55:130] = MASK_INSIDE_TILE_TARGET
        bbox = (40 - 10, 105 + 10, 55 - 10, 130 + 10)

        base_pred = torch.rand((3, h, w), device="cuda", dtype=torch.float32) * 0.8 + 0.05
        pred_full = base_pred.clone().detach().requires_grad_(True)
        pred_crop = base_pred.clone().detach().requires_grad_(True)
        alpha = torch.full((1, h, w), 0.9, device="cuda", dtype=torch.float32)
        depth = torch.full((1, h, w), 3.6, device="cuda", dtype=torch.float32)

        l_full, _, ssim_full = compute_urban_v3_loss(
            pred_full, alpha, depth, gt_srgb, gt_depth, gt_log_depth,
            mask, scales, opacities, None, None, 100, 1000, False, LossWeights(),
        )
        l_full.backward()

        l_crop, _, ssim_crop = compute_urban_v3_loss(
            pred_crop, alpha, depth, gt_srgb, gt_depth, gt_log_depth,
            mask, scales, opacities, None, bbox, 100, 1000, False, LossWeights(),
        )
        l_crop.backward()

        self.assertLess(abs(float(ssim_full.item()) - float(ssim_crop.item())), 1e-6)
        self.assertLess(abs(float(l_full.item()) - float(l_crop.item())), 1e-6)
        max_grad_diff = float((pred_full.grad - pred_crop.grad).abs().max().item())
        self.assertLess(max_grad_diff, 1e-6, f"Bbox SSIM grad mismatch: {max_grad_diff}")

    def test_fused_sparse_adam_zero_coasting_and_clamps(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        cloud = InitialPointCloud(
            positions=pts,
            normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            linear_rgb=np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float32),
            scales=np.array([0.05, 0.05], dtype=np.float32),
        )
        model = UrbanGaussianModel(device="cuda")
        model.init_from_point_cloud(cloud)
        p1_before = {k: v[1].detach().clone() for k, v in model.params.items()}
        for p in model.params.values():
            p.grad = torch.ones_like(p) * 0.25
        # Point 0 visible (12 px), point 1 unseen (0 px) -> point 1 must NOT move or increment step_count
        contrib = torch.tensor([12, 0], dtype=torch.int32, device="cuda")
        model.step_sparse_adam(step=10, contrib_pixels=contrib)

        self.assertEqual(int(model.step_count["xyz"][0].item()), 1)
        self.assertEqual(int(model.step_count["xyz"][1].item()), 0)
        for k in UrbanGaussianModel.PARAM_NAMES:
            self.assertTrue(
                torch.equal(model.params[k][1].detach(), p1_before[k]),
                f"Unseen Gaussian parameter '{k}' coasted!",
            )
            self.assertFalse(
                torch.equal(model.params[k][0].detach(), p1_before[k]),
                f"Visible Gaussian parameter '{k}' did not update!",
            )
        rot0_norm = float(torch.linalg.norm(model.params["rotations"][0].detach()).item())
        self.assertAlmostEqual(rot0_norm, 1.0, places=5)

    def test_hierarchical_planar_color_merge_preserves_edges(self):
        # Build a 64x64 planar grid (4096 pts): left half uniform color, right half high-contrast checkerboard
        gx = np.linspace(0.0, 4.0, 64, dtype=np.float32)
        gy = np.linspace(0.0, 4.0, 64, dtype=np.float32)
        px, py = np.meshgrid(gx, gy)
        px, py = px.reshape(-1), py.reshape(-1)
        xyz = torch.from_numpy(np.stack([px, py, np.zeros_like(px)], axis=-1)).cuda()
        nrm = torch.tensor([[0.0, 0.0, 1.0]], device="cuda").expand_as(xyz).contiguous()
        col = torch.full_like(xyz, 0.5)
        right = xyz[:, 0] >= 2.0
        checker = ((torch.floor(xyz[:, 0] * 12.0) + torch.floor(xyz[:, 1] * 12.0)) % 2) == 0
        col[right & checker] = 0.95
        col[right & (~checker)] = 0.05
        quats, _ = normals_to_surfel_frames(nrm)
        scales_3d = torch.tensor([[0.04, 0.04, 0.01]], device="cuda").expand_as(xyz).contiguous()

        m_xyz, _, _, _, _, stats = hierarchical_planar_color_merge(
            xyz, nrm, col, scales_3d, quats,
            tile_min_m=np.array([0.0, 0.0, -1.0]),
            tile_max_m=np.array([4.0, 4.0, 1.0]),
        )
        left_after = int((m_xyz[:, 0] < 1.9).sum().item())
        right_after = int((m_xyz[:, 0] >= 2.1).sum().item())
        self.assertLess(left_after, 400, f"Uniform planar region did not merge: {left_after} pts left")
        self.assertGreater(right_after, 1500, f"High-contrast checkerboard over-merged: {right_after} pts left")
        self.assertLess(stats["after"], int(stats["before"] * 0.65))

    def test_extended_srgb_ply_roundtrip_under_1e6(self):
        lin_values = np.array(
            [
                [0.0, 0.0005, 0.0031308],
                [0.02, 0.18, 0.50],
                [1.0, 2.5, 6.0],
                [0.001, 0.85, 1.75],
            ],
            dtype=np.float32,
        )
        n = lin_values.shape[0]
        cloud = InitialPointCloud(
            positions=np.zeros((n, 3), dtype=np.float32),
            normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
            linear_rgb=lin_values,
            scales=np.full((n,), 0.05, dtype=np.float32),
        )
        model = UrbanGaussianModel(device="cuda")
        model.init_from_point_cloud(cloud)

        with tempfile.TemporaryDirectory() as tmp:
            ply_path = Path(tmp) / "roundtrip.ply"
            model.export_canonical_ply(ply_path, clip_aabb_half_open=None, min_opacity=0.0)
            with ply_path.open("rb") as fp:
                ply = PlyData.read(fp, mmap=False)
            v = ply["vertex"].data
            f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1)
            reloaded_lin = f_dc_to_linear_np(f_dc)
            sdr_mask = lin_values <= 1.0
            max_sdr_err = float(np.max(np.abs(reloaded_lin[sdr_mask] - lin_values[sdr_mask])))
            max_rel_err = float(
                np.max(np.abs(reloaded_lin - lin_values) / np.maximum(lin_values, 1.0))
            )
            self.assertLess(max_sdr_err, 1e-6, f"PLY SDR round-trip max err {max_sdr_err}")
            self.assertLess(max_rel_err, 1e-6, f"PLY HDR round-trip max rel err {max_rel_err}")

    def test_half_open_aabb_clipping_exact_partition(self):
        pts = np.array(
            [
                [0.0, 0.0, 0.0],     # left tile min corner -> tile A only
                [64.0, 10.0, 5.0],   # exact seam X=64 -> tile B only
                [63.999, 10.0, 5.0], # inside tile A only
                [128.0, 10.0, 5.0],  # outside both
            ],
            dtype=np.float32,
        )
        n = pts.shape[0]
        cloud = InitialPointCloud(
            positions=pts,
            normals=np.zeros((n, 3), dtype=np.float32),
            linear_rgb=np.full((n, 3), 0.5, dtype=np.float32),
            scales=np.full((n,), 0.05, dtype=np.float32),
        )
        model = UrbanGaussianModel(device="cuda")
        model.init_from_point_cloud(cloud)

        with tempfile.TemporaryDirectory() as tmp:
            p_a = Path(tmp) / "a.ply"
            p_b = Path(tmp) / "b.ply"
            info_a = model.export_canonical_ply(
                p_a,
                clip_aabb_half_open=(np.array([0.0, 0.0, 0.0]), np.array([64.0, 64.0, 64.0])),
                min_opacity=0.0,
            )
            info_b = model.export_canonical_ply(
                p_b,
                clip_aabb_half_open=(np.array([64.0, 0.0, 0.0]), np.array([128.0, 64.0, 64.0])),
                min_opacity=0.0,
            )
            self.assertEqual(info_a["exported_count"], 2)  # [0,0,0] and [63.999,10,5]
            self.assertEqual(info_b["exported_count"], 1)  # [64,10,5]

    def test_sparse_adam_1x2_2x2_split_and_radsplat_prune_alignment(self):
        pts = np.array(
            [
                [0.0, 0.0, 0.0],   # idx 0: isotropic high grad & large -> 2x2 split (1 -> 4)
                [0.5, 0.0, 0.0],   # idx 1: anisotropic elongated high grad & large -> 1x2 split (1 -> 2)
                [1.0, 0.0, 0.0],   # idx 2: high grad & small -> clone (1 -> 2)
                [2.0, 0.0, 0.0],   # idx 3: low opacity -> pruned
                [3.0, 0.0, 0.0],   # idx 4: normal survivor -> kept with exact step_count=77
                [4.0, 0.0, 0.0],   # idx 5: mature low max_weight -> RadSplat pruned on epoch >= 2
            ],
            dtype=np.float32,
        )
        cloud = InitialPointCloud(
            positions=pts,
            normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1)),
            linear_rgb=np.full((6, 3), 0.3, dtype=np.float32),
            scales=np.array([0.20, 0.20, 0.005, 0.05, 0.05, 0.05], dtype=np.float32),
        )
        model = UrbanGaussianModel(device="cuda")
        model.init_from_point_cloud(cloud)
        with torch.no_grad():
            # Make idx 1 strongly elongated (ratio 0.20 / 0.04 = 5.0 > 1.8)
            model.params["log_scales"][1] = torch.log(torch.tensor([0.20, 0.04, 0.01], device="cuda"))
            model.params["opacity_logits"][3, 0] = -8.0  # opacity < 0.001
            model.step_count["xyz"][4] = 77

        densifier = UrbanDensifier(
            num_gaussians=6,
            tile_min_m=np.array([-5.0, -5.0, -5.0]),
            tile_max_m=np.array([5.0, 5.0, 5.0]),
            halo_min_m=np.array([-10.0, -10.0, -10.0]),
            halo_max_m=np.array([10.0, 10.0, 10.0]),
            device=torch.device("cuda"),
            config=DensificationConfig(densify_from_step=1, densify_until_step=100, grad_threshold=0.001),
        )
        # Age all points to 1 so next densify_and_prune reaches age_epochs == 2 (RadSplat active)
        densifier.age_epochs[:] = 1
        densifier.absgrad_weighted_sum[:] = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0001, 0.0001], device="cuda")
        densifier.contrib_pixels_sum[:] = torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0], device="cuda")
        densifier.epoch_max_weight[:] = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.001], device="cuda")
        densifier.min_obs_gsd[:] = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01, 0.01], device="cuda")

        stats = densifier.densify_and_prune(model, step=50)
        self.assertEqual(stats["split_1x2"], 1)
        self.assertEqual(stats["split_2x2"], 1)
        self.assertEqual(stats["split_parents"], 2)
        self.assertEqual(stats["cloned"], 1)
        self.assertEqual(stats["pruned"], 2)  # idx 3 (low op) + idx 5 (RadSplat low max_weight)
        # Kept: idx 2 (clone parent) + idx 4 (survivor) = 2; Added: 2 (1x2) + 4 (2x2) + 1 (clone) = 7 => total 9
        self.assertEqual(model.num_gaussians, 9)
        for name in UrbanGaussianModel.PARAM_NAMES:
            self.assertEqual(model.params[name].shape[0], 9)
            self.assertEqual(model.exp_avg[name].shape[0], 9)
            self.assertEqual(model.exp_avg_sq[name].shape[0], 9)
            self.assertEqual(model.step_count[name].shape[0], 9)
        # Survivor (was idx 4, now idx 1 after idx 0,1 split & idx 3,5 pruned) preserved step_count == 77
        self.assertEqual(model.step_count["xyz"][1].item(), 77)
        # Newly created 7 children start at step_count == 0 and age_epochs == 0 (1-epoch grace!)
        self.assertTrue(torch.all(model.step_count["xyz"][2:] == 0).item())
        self.assertTrue(torch.all(densifier.age_epochs[2:] == 0).item())

    def test_synthetic_multiview_convergence_over_32db(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "dataset"
            out_dir = tmp_path / "out"
            _write_synthetic_textured_plane_dataset(ds_dir, width=160, height=120)

            summary = train_tile(
                dataset_dir=ds_dir,
                output_dir=out_dir,
                total_steps=800,
                seed=7,
                max_gaussians=50_000,
                eval_interval=200,
            )
            ev = summary["final_eval"]
            self.assertGreaterEqual(
                ev["psnr_fg"],
                32.0,
                f"Expected >= 32 dB on held-out synthetic textured wall, got {ev}",
            )
            self.assertLess(ev["bg_alpha"], 0.005, f"Expected clean sky alpha < 0.5%, got {ev}")
            self.assertLess(ev["depth_p50_m"], 0.03, f"Expected depth P50 < 3 cm, got {ev}")
            self.assertTrue(Path(summary["export_clipped"]["path"]).is_file())
            self.assertGreater(summary["export_clipped"]["exported_count"], 1536)

    def test_mixed_resolution_adaptive_view_store_and_training(self):
        """Per-camera adaptive resolutions must pack into per-bucket pinned pools and converge cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "dataset_mixed"
            out_dir = tmp_path / "out_mixed"
            buckets = [(96, 72), (128, 96), (160, 120), (192, 144)]
            _write_synthetic_textured_plane_dataset(
                ds_dir, width=160, height=120, resolutions_cycle=buckets
            )

            from gosmos_trainer.urban_v3.dataset import CachedTileViewStore, UrbanTileDataset
            ds = UrbanTileDataset(ds_dir)
            store = CachedTileViewStore(ds.train_views, device=torch.device("cuda"), seed=11)
            self.assertEqual(len(store._bucket_pools), 4)
            for lvl, div in ((0, 1), (1, 2), (2, 4)):
                for i in range(4):
                    s = store.get_view(i, scale_level=lvl)
                    ew, eh = buckets[i][0] // div, buckets[i][1] // div
                    self.assertEqual((s.width, s.height), (ew, eh))
                    self.assertEqual(tuple(s.gt_srgb.shape), (3, eh, ew))

            summary = train_tile(
                dataset_dir=ds_dir,
                output_dir=out_dir,
                total_steps=800,
                seed=11,
                max_gaussians=50_000,
                eval_interval=400,
            )
            ev = summary["final_eval"]
            self.assertGreaterEqual(
                ev["psnr_fg"],
                31.0,
                f"Expected >= 31 dB with 4-bucket mixed adaptive resolutions, got {ev}",
            )
            self.assertLess(ev["bg_alpha"], 0.005)
            self.assertLess(ev["depth_p50_m"], 0.03)

            # Verify P2 ADR-0067 Display-sRGB alignment & anti-spike ceiling on exported PLY
            with Path(summary["export_clipped"]["path"]).open("rb") as fp:
                exported_ply = PlyData.read(fp, mmap=False)["vertex"].data
            f_dc = np.stack([exported_ply["f_dc_0"], exported_ply["f_dc_1"], exported_ply["f_dc_2"]], axis=-1)
            encoded_srgb = f_dc * SH_C0 + 0.5
            self.assertLessEqual(
                float(encoded_srgb.max()),
                TrainingHyperparams.max_encoded_srgb + 1e-4,
                "Exported encoded_srgb must obey max_encoded_srgb anti-spike ceiling",
            )
            self.assertGreaterEqual(
                float(encoded_srgb.min()),
                -1e-4,
                "Exported encoded_srgb must remain non-negative",
            )


if __name__ == "__main__":
    unittest.main()
