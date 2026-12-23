from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT))

from gosmos_trainer.asset_v1 import (
    QUALITY_PRESETS,
    SH3_REST_BASES,
    SH3_REST_FLOATS,
    AssetDataset,
    AssetGaussianModel,
    AssetNormalization,
    CachedAssetViewStore,
    decode_depth_png_16bit,
    encode_depth_png_16bit,
    resolve_quality_preset,
    train_asset,
)
from gosmos_trainer.contract import (
    ASSET_DATASET_SCHEMA,
    ASSET_EVENT_SCHEMA,
    ASSET_REQUEST_SCHEMA,
    ASSET_SUMMARY_SCHEMA,
    CAPABILITIES_SCHEMA,
    ContractError,
    sha256_json,
)
from gosmos_trainer.probe import build_capabilities
from gosmos_trainer.urban_v3.color import SH_C0, extended_srgb_oetf_np, f_dc_to_linear_np


def _look_at_w2c(
    eye: np.ndarray,
    target: np.ndarray,
    up_hint: np.ndarray = np.array([0.0, -1.0, 0.0], dtype=np.float64),
) -> np.ndarray:
    """Build OpenCV W2C (+X right, +Y down, +Z forward) in training meters."""
    eye_d = np.asarray(eye, dtype=np.float64)
    tgt_d = np.asarray(target, dtype=np.float64)
    fwd = tgt_d - eye_d
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(up_hint, fwd)
    if np.linalg.norm(right) < 1e-5:
        right = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), fwd)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    down = down / np.linalg.norm(down)
    R = np.stack([right, down, fwd], axis=0)
    t = -(R @ eye_d)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R.astype(np.float32)
    w2c[:3, 3] = t.astype(np.float32)
    return w2c


def _save_depth_png_16bit(path: Path, depth_m: np.ndarray, near_m: float, far_m: float) -> None:
    q = encode_depth_png_16bit(depth_m, near_m=near_m, far_m=far_m)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(q).save(path)


def _save_exr_rgba_fp16(path: Path, rgba_f32: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba_f16 = np.ascontiguousarray(rgba_f32.astype(np.float16))
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"RGBA": rgba_f16}) as outfile:
        outfile.write(str(path))


def _write_synthetic_sphere_asset_dataset(
    root: Path,
    *,
    scale_m: float = 1.0,
    center_ue_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    image_format: str = "png",
    color_domain: str = "LDR",
    effective_sh_degree: int = 0,
    translucent_alpha: float = 1.0,
    zero_depth: bool = False,
    initial_points_mode: str = "surface",  # "surface" | "empty_ply" | "missing"
    num_views: int = 12,
    width: int = 96,
    height: int = 96,
    hdr_boost: float = 1.0,
    specular_highlight: bool = False,
) -> Path:
    """Synthesize a compact gosmos-asset-capture/v1 multi-view dataset of a sphere at arbitrary scale."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    (root / "depths").mkdir(exist_ok=True)
    if image_format == "jpg":
        (root / "masks").mkdir(exist_ok=True)

    # Asset AABB in UE cm centered at center_ue_cm with side = 2 * sphere_radius_cm
    sphere_r_m = 0.45 * scale_m
    half_box_cm = 0.50 * scale_m * 100.0
    cx_cm, cy_cm, cz_cm = center_ue_cm
    bounds_min_cm = [cx_cm - half_box_cm, cy_cm - half_box_cm, cz_cm - half_box_cm]
    bounds_max_cm = [cx_cm + half_box_cm, cy_cm + half_box_cm, cz_cm + half_box_cm]

    norm = AssetNormalization.from_asset_bounds_cm(bounds_min_cm, bounds_max_cm)
    center_m = norm.center_m.astype(np.float64)

    cam_dist_m = 1.65 * scale_m
    near_m = max(1e-4, 0.25 * scale_m)
    far_m = 4.0 * scale_m

    fov_x = math.radians(55.0)
    tan_x = math.tan(fov_x * 0.5)
    tan_y = tan_x * (height / width)
    fov_y = 2.0 * math.atan(tan_y)
    fx = width / (2.0 * tan_x)
    fy = height / (2.0 * tan_y)
    cx = width * 0.5
    cy = height * 0.5

    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    light_dir = np.array([0.45, -0.75, -0.48], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    cameras: list[dict] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for idx in range(num_views):
        t_y = 1.0 - (2.0 * (idx + 0.5) / num_views)
        r_xz = math.sqrt(max(1.0 - t_y * t_y, 0.0))
        theta = golden_angle * idx
        dir_vec = np.array([math.cos(theta) * r_xz, -0.65 * t_y, math.sin(theta) * r_xz], dtype=np.float64)
        dir_vec /= np.linalg.norm(dir_vec)
        eye_m = center_m + dir_vec * cam_dist_m
        w2c = _look_at_w2c(eye_m, center_m)
        R = w2c[:3, :3].astype(np.float64)

        dir_cam = np.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy, np.ones_like(xs)], axis=-1)
        ray_dirs = np.einsum("ij,hwj->hwi", R.T, dir_cam)
        ray_lens = np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
        ray_dirs_u = ray_dirs / ray_lens

        oc = eye_m - center_m
        b = np.sum(ray_dirs_u * oc[None, None, :], axis=-1)
        c_val = float(np.dot(oc, oc) - sphere_r_m * sphere_r_m)
        disc = b * b - c_val
        hit = disc > 0.0
        t_hit = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 0.0)
        hit = hit & (t_hit > 0.0)

        p_hit = eye_m[None, None, :] + t_hit[..., None] * ray_dirs_u
        nrm = (p_hit - center_m[None, None, :]) / max(sphere_r_m, 1e-8)

        # Camera-space Z depth along camera forward axis
        z_cam = np.where(hit, t_hit / np.maximum(ray_lens[..., 0], 1e-8), 0.0)

        # Multi-frequency surface albedo + optional view-dependent specular lobe
        u_ang = np.arctan2(nrm[..., 2], nrm[..., 0])
        v_ang = np.arcsin(np.clip(nrm[..., 1], -1.0, 1.0))
        stripe = 0.5 + 0.5 * np.sin(u_ang * 4.0) * np.cos(v_ang * 4.0)
        r_lin = (0.12 + 0.45 * stripe) * hdr_boost
        g_lin = (0.10 + 0.35 * (1.0 - stripe)) * hdr_boost
        b_lin = (0.14 + 0.40 * (0.5 + 0.5 * nrm[..., 1])) * hdr_boost

        if specular_highlight:
            view_dir = -ray_dirs_u
            half_vec = view_dir + light_dir[None, None, :]
            half_vec /= np.maximum(np.linalg.norm(half_vec, axis=-1, keepdims=True), 1e-8)
            spec = np.power(np.maximum(np.sum(nrm * half_vec, axis=-1), 0.0), 10.0) * 0.65
            r_lin = r_lin + spec
            g_lin = g_lin + spec * 0.9
            b_lin = b_lin + spec * 0.7

        lin_rgb = np.stack([r_lin, g_lin, b_lin], axis=-1).astype(np.float32)
        alpha = np.where(hit, float(translucent_alpha), 0.0).astype(np.float32)
        depth_m = np.zeros((height, width), dtype=np.float32) if zero_depth else z_cam.astype(np.float32)

        vid = f"{idx:04d}"
        depth_rel = f"depths/{vid}.png"
        _save_depth_png_16bit(root / depth_rel, depth_m, near_m=near_m, far_m=far_m)

        mask_rel: str | None = None
        if image_format == "png":
            assert color_domain == "LDR"
            srgb = np.clip(extended_srgb_oetf_np(lin_rgb), 0.0, 1.0)
            srgb = np.where(hit[..., None], srgb, 0.0)
            rgba_u8 = np.zeros((height, width, 4), dtype=np.uint8)
            rgba_u8[..., :3] = np.rint(srgb * 255.0).astype(np.uint8)
            rgba_u8[..., 3] = np.rint(alpha * 255.0).astype(np.uint8)
            img_rel = f"images/{vid}.png"
            Image.fromarray(rgba_u8, mode="RGBA").save(root / img_rel)
        elif image_format == "jpg":
            assert color_domain == "LDR"
            srgb = np.clip(extended_srgb_oetf_np(lin_rgb), 0.0, 1.0)
            # JPEG over black = premultiplied sRGB
            premul_u8 = np.rint(srgb * alpha[..., None] * 255.0).astype(np.uint8)
            mask_u8 = np.rint(alpha * 255.0).astype(np.uint8)
            img_rel = f"images/{vid}.jpg"
            mask_rel = f"masks/{vid}.png"
            Image.fromarray(premul_u8, mode="RGB").save(root / img_rel, quality=96)
            Image.fromarray(mask_u8, mode="L").save(root / mask_rel)
        elif image_format == "exr":
            assert color_domain == "HDR"
            rgba_f32 = np.zeros((height, width, 4), dtype=np.float32)
            # OpenEXR premultiplied linear HDR
            rgba_f32[..., :3] = np.maximum(lin_rgb, 0.0) * alpha[..., None]
            rgba_f32[..., 3] = alpha
            img_rel = f"images/{vid}.exr"
            _save_exr_rgba_fp16(root / img_rel, rgba_f32)
        else:
            raise ValueError(f"Unsupported test image_format: {image_format}")

        cam_entry = {
            "id": vid,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "fov_x_rad": fov_x,
            "fov_y_rad": fov_y,
            "world_to_camera": w2c.tolist(),
            "camera_position_training_m": eye_m.astype(np.float32).tolist(),
            "image_file": img_rel,
            "depth_file": depth_rel,
        }
        if mask_rel is not None:
            cam_entry["mask_file"] = mask_rel
        cameras.append(cam_entry)

    init_ply_path = root / "initial_points.ply"
    if initial_points_mode == "surface":
        rng = np.random.default_rng(123)
        n_pts = 1200
        dirs = rng.normal(size=(n_pts, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        pts = (center_m[None, :] + dirs * sphere_r_m).astype(np.float32)
        u_a = np.arctan2(dirs[:, 2], dirs[:, 0])
        v_a = np.arcsin(np.clip(dirs[:, 1], -1.0, 1.0))
        st = 0.5 + 0.5 * np.sin(u_a * 4.0) * np.cos(v_a * 4.0)
        lin_c = np.stack(
            [
                (0.12 + 0.45 * st) * hdr_boost,
                (0.10 + 0.35 * (1.0 - st)) * hdr_boost,
                (0.14 + 0.40 * (0.5 + 0.5 * dirs[:, 1])) * hdr_boost,
            ],
            axis=-1,
        ).astype(np.float32)
        verts = np.empty(
            n_pts,
            dtype=[
                ("x", "f4"), ("y", "f4"), ("z", "f4"),
                ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                ("r", "f4"), ("g", "f4"), ("b", "f4"),
                ("scale", "f4"),
            ],
        )
        verts["x"], verts["y"], verts["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        verts["nx"], verts["ny"], verts["nz"] = dirs[:, 0], dirs[:, 1], dirs[:, 2]
        verts["r"], verts["g"], verts["b"] = lin_c[:, 0], lin_c[:, 1], lin_c[:, 2]
        verts["scale"] = float(0.05 * scale_m)
        with init_ply_path.open("wb") as fp:
            PlyData([PlyElement.describe(verts, "vertex")], text=False).write(fp)
    elif initial_points_mode == "empty_ply":
        empty_verts = np.empty(0, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
        with init_ply_path.open("wb") as fp:
            PlyData([PlyElement.describe(empty_verts, "vertex")], text=False).write(fp)

    dataset_doc = {
        "schema": ASSET_DATASET_SCHEMA,
        "source_asset_path": "/Game/Test/SM_SyntheticSphere.SM_SyntheticSphere",
        "color_domain": color_domain,
        "image_format": image_format,
        "effects": {
            "direct_lighting": True,
            "sky_environment_diffuse": True,
            "ambient_occlusion": False,
            "global_illumination": False,
            "emissive": True,
            "specular": bool(effective_sh_degree == 3),
            "reflections": False,
        },
        "effective_sh_degree": int(effective_sh_degree),
        "asset_bounds_cm": {
            "min": bounds_min_cm,
            "max": bounds_max_cm,
        },
        "depth_range_m": {
            "near_m": near_m,
            "far_m": far_m,
        },
        "initial_points_file": "initial_points.ply",
        "cameras": cameras,
    }
    (root / "dataset.json").write_text(json.dumps(dataset_doc, indent=2), encoding="utf-8")
    return root


class TestAssetV1Trainer(unittest.TestCase):
    def test_probe_capabilities_and_deterministic_fingerprint(self):
        caps_a = build_capabilities(TRAINER_ROOT)
        caps_b = build_capabilities(TRAINER_ROOT)

        self.assertTrue(caps_a["ready"], f"Trainer probe not ready: {caps_a}")
        self.assertEqual(caps_a["schema"], CAPABILITIES_SCHEMA)
        # Exact root shape required by GosmosEnvironmentValidator.cpp
        self.assertEqual(
            set(caps_a.keys()),
            {
                "schema",
                "contracts",
                "features",
                "license",
                "capability_sha256",
                "source",
                "environment",
                "ready",
            },
        )
        self.assertEqual(
            set(caps_a["contracts"].keys()),
            {"requests", "datasets", "rasterizers", "output_profiles"},
        )
        self.assertIn(ASSET_DATASET_SCHEMA, caps_a["contracts"]["datasets"])
        self.assertIn("gosmos-urban-capture/v3", caps_a["contracts"]["datasets"])
        self.assertIn(ASSET_REQUEST_SCHEMA, caps_a["contracts"]["requests"])
        self.assertIn("gosmos-urban-train-request/v3", caps_a["contracts"]["requests"])
        self.assertEqual(caps_a["contracts"]["rasterizers"], ["gosmos-urban-raster/v3"])
        self.assertIn("train_asset", caps_a["features"])
        self.assertIn("asset_compact_capture_v1", caps_a["features"])

        surface = {
            "schema": caps_a["schema"],
            "contracts": caps_a["contracts"],
            "features": caps_a["features"],
            "license": caps_a["license"],
        }
        self.assertEqual(caps_a["capability_sha256"], sha256_json(surface))
        # Deterministic Trainer Fingerprint
        self.assertEqual(caps_a["source"]["content_sha256"], caps_b["source"]["content_sha256"])
        self.assertEqual(caps_a["capability_sha256"], caps_b["capability_sha256"])
        self.assertEqual(caps_a["license"]["sha256"], caps_b["license"]["sha256"])

        # Subprocess probe parity
        proc = subprocess.run(
            [sys.executable, str(TRAINER_ROOT / "gosmos_trainer.py"), "probe"],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_caps = json.loads(proc.stdout)
        self.assertEqual(cli_caps["capability_sha256"], caps_a["capability_sha256"])
        self.assertEqual(cli_caps["source"]["content_sha256"], caps_a["source"]["content_sha256"])

    def test_compact_dataset_loaders_all_three_formats_and_depth16_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Exact 16-bit depth round-trip including 0 = no depth
            near_m, far_m = 0.05, 25.0
            gt_depth = np.array(
                [[0.0, near_m, 1.25, 12.5], [far_m, 0.0, 5.0, 20.0]],
                dtype=np.float32,
            )
            depth_path = tmp_path / "d16.png"
            _save_depth_png_16bit(depth_path, gt_depth, near_m=near_m, far_m=far_m)
            dec_depth = decode_depth_png_16bit(depth_path, near_m=near_m, far_m=far_m, expected_hw=(2, 4))
            self.assertEqual(float(dec_depth[0, 0]), 0.0)
            self.assertEqual(float(dec_depth[1, 1]), 0.0)
            self.assertAlmostEqual(float(dec_depth[0, 1]), near_m, places=5)
            self.assertAlmostEqual(float(dec_depth[1, 0]), far_m, places=5)
            max_step = (far_m - near_m) / 65534.0
            self.assertLess(float(np.max(np.abs(dec_depth - gt_depth))), max_step)

            # 2. LDR RGBA PNG (no masks/ dir!)
            ds_png_dir = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_png",
                image_format="png",
                color_domain="LDR",
                translucent_alpha=0.6,
                num_views=4,
                width=64,
                height=64,
            )
            self.assertFalse((ds_png_dir / "masks").exists())
            ds_png = AssetDataset(ds_png_dir)
            store_png = CachedAssetViewStore(ds_png, ds_png.train_views, device=torch.device("cuda"), seed=1)
            s_full = store_png.get_view(0, scale_level=0)
            s_half = store_png.get_view(0, scale_level=1)
            self.assertEqual((s_full.width, s_full.height), (64, 64))
            self.assertEqual((s_half.width, s_half.height), (32, 32))
            self.assertGreater(float(s_full.gt_alpha.max().item()), 0.55)
            self.assertLess(float(s_full.gt_alpha.max().item()), 0.65)

            # 3. LDR JPEG + masks/*.png
            ds_jpg_dir = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_jpg",
                image_format="jpg",
                color_domain="LDR",
                num_views=4,
                width=64,
                height=64,
            )
            self.assertTrue((ds_jpg_dir / "masks").is_dir())
            ds_jpg = AssetDataset(ds_jpg_dir)
            store_jpg = CachedAssetViewStore(ds_jpg, ds_jpg.train_views, device=torch.device("cuda"), seed=1)
            s_jpg = store_jpg.get_view(0, scale_level=0)
            self.assertGreater(float(s_jpg.gt_alpha.max().item()), 0.95)
            self.assertEqual(float(s_jpg.gt_alpha.min().item()), 0.0)

            # 4. HDR RGBA EXR (float16) preserves linear HDR values > 1.0
            ds_exr_dir = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_exr",
                image_format="exr",
                color_domain="HDR",
                hdr_boost=4.0,
                num_views=4,
                width=64,
                height=64,
            )
            self.assertFalse((ds_exr_dir / "masks").exists())
            ds_exr = AssetDataset(ds_exr_dir)
            store_exr = CachedAssetViewStore(ds_exr, ds_exr.train_views, device=torch.device("cuda"), seed=1)
            s_exr = store_exr.get_view(0, scale_level=0)
            self.assertGreater(float(s_exr.gt_premul_color.max().item()), 1.8)

            # 5. Contract validation rejects bad schema and inconsistent SH degree
            bad_doc = json.loads((ds_png_dir / "dataset.json").read_text(encoding="utf-8"))
            bad_doc["effective_sh_degree"] = 3  # specular/reflections are both False
            bad_dir = tmp_path / "ds_bad_sh"
            bad_dir.mkdir()
            (bad_dir / "dataset.json").write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(ContractError):
                AssetDataset(bad_dir)

    def test_train_asset_sh0_and_sh3_cuda_and_ply_schema_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # SH0 run
            ds_sh0 = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_sh0",
                image_format="png",
                color_domain="LDR",
                effective_sh_degree=0,
                num_views=12,
                width=96,
                height=96,
            )
            buf0 = io.StringIO()
            sum0 = train_asset(
                dataset_dir=ds_sh0,
                quality_preset="Fast",
                max_steps=160,
                max_gaussians=20_000,
                seed=42,
                event_stream=buf0,
            )
            self.assertEqual(sum0["status"], "succeeded")
            self.assertEqual(sum0["effective_sh_degree"], 0)
            self.assertGreater(sum0["metrics"]["psnr"], 24.0)
            ply0_path = Path(sum0["trained_ply"])
            self.assertTrue(ply0_path.is_file())
            with ply0_path.open("rb") as fp:
                ply0 = PlyData.read(fp, mmap=False)
            names0 = list(ply0["vertex"].data.dtype.names)
            self.assertFalse(any(n.startswith("f_rest_") for n in names0))
            self.assertEqual(
                names0,
                [
                    "x", "y", "z", "nx", "ny", "nz",
                    "f_dc_0", "f_dc_1", "f_dc_2",
                    "opacity", "scale_0", "scale_1", "scale_2",
                    "rot_0", "rot_1", "rot_2", "rot_3",
                ],
            )

            # Verify zero SH VRAM overhead when sh_degree == 0
            m0 = AssetGaussianModel(sh_degree=0, device="cuda")
            self.assertNotIn("features_rest", m0.param_names)

            # Verify exact channel-major f_rest_0..44 layout matching FGosmosPlyReader.cpp
            # (f_rest_{channel * 15 + basis} == features_rest[:, basis, channel])
            norm_unit = AssetNormalization.from_asset_bounds_cm([-100.0, -100.0, -100.0], [100.0, 100.0, 100.0])
            m3_check = AssetGaussianModel(sh_degree=3, device="cuda")
            m3_check.init_from_point_cloud_or_aabb(None, norm_unit, seed=1)
            with torch.no_grad():
                m3_check.params["opacity_logits"].fill_(3.0)
                for basis in range(SH3_REST_BASES):
                    for channel in range(3):
                        m3_check.params["features_rest"][:, basis, channel] = float(basis * 10 + channel + 1)
            sh_check_ply = tmp_path / "sh3_layout_check.ply"
            m3_check.export_canonical_ply(sh_check_ply, normalization=norm_unit, min_opacity=0.0)
            with sh_check_ply.open("rb") as fp:
                v_chk = PlyData.read(fp, mmap=False)["vertex"].data
            for channel in range(3):
                for basis in range(SH3_REST_BASES):
                    expected_val = float(basis * 10 + channel + 1)
                    got_val = float(v_chk[f"f_rest_{channel * SH3_REST_BASES + basis}"][0])
                    self.assertAlmostEqual(got_val, expected_val, places=5)

            # Verify SH3 densification (1x2 split, 2x2 split, clone, prune) preserves features_rest alignment
            from gosmos_trainer.asset_v1 import AssetDensificationConfig, AssetDensifier
            m3_den = AssetGaussianModel(sh_degree=3, device="cuda")
            m3_den.init_from_point_cloud_or_aabb(None, norm_unit, seed=2)
            with torch.no_grad():
                keep_6 = torch.zeros((m3_den.num_gaussians,), dtype=torch.bool, device="cuda")
                keep_6[:6] = True
                m3_den.prune_and_append(keep_6)
                m3_den.params["xyz"][:] = torch.tensor(
                    [
                        [0.0, 0.0, 0.0],   # 0: 2x2 split
                        [0.1, 0.0, 0.0],   # 1: 1x2 split
                        [0.2, 0.0, 0.0],   # 2: clone
                        [0.3, 0.0, 0.0],   # 3: low opacity prune
                        [0.4, 0.0, 0.0],   # 4: survivor
                        [0.5, 0.0, 0.0],   # 5: RadSplat low weight prune
                    ],
                    device="cuda",
                )
                m3_den.params["log_scales"][:] = torch.log(
                    torch.tensor(
                        [
                            [0.12, 0.12, 0.02],
                            [0.12, 0.02, 0.01],
                            [0.004, 0.004, 0.004],
                            [0.03, 0.03, 0.03],
                            [0.03, 0.03, 0.03],
                            [0.03, 0.03, 0.03],
                        ],
                        device="cuda",
                    )
                )
                m3_den.params["opacity_logits"][:] = 2.0
                m3_den.params["opacity_logits"][3, 0] = -8.0
                m3_den.params["features_rest"][4, :, :] = 0.77
                m3_den.step_count["features_rest"][4] = 55
            den = AssetDensifier(
                num_gaussians=6,
                normalization=norm_unit,
                device=torch.device("cuda"),
                config=AssetDensificationConfig(densify_from_step=1, densify_until_step=100, grad_threshold=0.001),
            )
            den.age_epochs[:] = 1
            den.absgrad_weighted_sum[:] = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0001, 0.0001], device="cuda")
            den.contrib_pixels_sum[:] = torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0], device="cuda")
            den.epoch_max_weight[:] = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0005], device="cuda")
            den.min_obs_gsd[:] = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01, 0.01], device="cuda")
            dstats = den.densify_and_prune(m3_den, step=50)
            self.assertEqual(dstats["split_2x2"], 1)
            self.assertEqual(dstats["split_1x2"], 1)
            self.assertEqual(dstats["cloned"], 1)
            self.assertEqual(dstats["pruned"], 2)
            self.assertEqual(m3_den.num_gaussians, 9)
            self.assertEqual(m3_den.params["features_rest"].shape, (9, SH3_REST_BASES, 3))
            self.assertEqual(m3_den.step_count["features_rest"][1].item(), 55)
            self.assertAlmostEqual(float(m3_den.params["features_rest"][1, 0, 0].item()), 0.77, places=5)

            # SH3 run with view-dependent specular highlight
            ds_sh3 = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_sh3",
                image_format="png",
                color_domain="LDR",
                effective_sh_degree=3,
                specular_highlight=True,
                num_views=12,
                width=96,
                height=96,
            )
            buf3 = io.StringIO()
            sum3 = train_asset(
                dataset_dir=ds_sh3,
                quality_preset="Fast",
                max_steps=200,
                max_gaussians=20_000,
                seed=42,
                event_stream=buf3,
            )
            self.assertEqual(sum3["status"], "succeeded")
            self.assertEqual(sum3["effective_sh_degree"], 3)
            self.assertGreater(sum3["metrics"]["psnr"], 24.0)
            ply3_path = Path(sum3["trained_ply"])
            self.assertTrue(ply3_path.is_file())
            with ply3_path.open("rb") as fp:
                ply3 = PlyData.read(fp, mmap=False)
            v3 = ply3["vertex"].data
            names3 = list(v3.dtype.names)
            expected_rest = [f"f_rest_{i}" for i in range(SH3_REST_FLOATS)]
            actual_rest = [n for n in names3 if n.startswith("f_rest_")]
            self.assertEqual(actual_rest, expected_rest)
            sh_vals = np.stack([v3[name] for name in expected_rest], axis=-1)
            self.assertTrue(np.all(np.isfinite(sh_vals)))
            self.assertGreater(
                float(np.abs(sh_vals).max()),
                1e-4,
                "Expected SH3 progressive optimization to learn non-zero higher-order f_rest coefficients",
            )

    def test_train_asset_ldr_jpeg_mask_and_hdr_exr_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # LDR JPEG + masks
            ds_jpg = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_jpg",
                image_format="jpg",
                color_domain="LDR",
                num_views=10,
                width=96,
                height=96,
            )
            sum_jpg = train_asset(
                dataset_dir=ds_jpg,
                quality_preset="Fast",
                max_steps=140,
                max_gaussians=15_000,
                seed=7,
                event_stream=io.StringIO(),
            )
            self.assertEqual(sum_jpg["status"], "succeeded")
            self.assertGreater(sum_jpg["metrics"]["psnr"], 23.0)
            self.assertLess(sum_jpg["metrics"]["alpha_l1"], 0.05)

            # HDR RGBA EXR with bright radiance > 1.0
            ds_exr = _write_synthetic_sphere_asset_dataset(
                tmp_path / "ds_exr",
                image_format="exr",
                color_domain="HDR",
                hdr_boost=3.5,
                num_views=10,
                width=96,
                height=96,
            )
            sum_exr = train_asset(
                dataset_dir=ds_exr,
                quality_preset="Fast",
                max_steps=140,
                max_gaussians=15_000,
                seed=7,
                event_stream=io.StringIO(),
            )
            self.assertEqual(sum_exr["status"], "succeeded")
            self.assertEqual(sum_exr["color_domain"], "HDR")
            with Path(sum_exr["trained_ply"]).open("rb") as fp:
                v_exr = PlyData.read(fp, mmap=False)["vertex"].data
            f_dc = np.stack([v_exr["f_dc_0"], v_exr["f_dc_1"], v_exr["f_dc_2"]], axis=-1)
            lin_out = f_dc_to_linear_np(f_dc)
            self.assertGreater(
                float(np.percentile(lin_out, 95)),
                1.2,
                "HDR EXR training must preserve linear radiance > 1.0 in exported PLY",
            )

    def test_scale_normalization_roundtrip_5cm_prop_and_100m_building(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 5 cm prop (scale_m = 0.05, centered at (10, -20, 5) cm)
            ds_5cm = _write_synthetic_sphere_asset_dataset(
                tmp_path / "prop_5cm",
                scale_m=0.05,
                center_ue_cm=(10.0, -20.0, 5.0),
                num_views=12,
                width=96,
                height=96,
            )
            norm_5cm = AssetDataset(ds_5cm).normalization
            sum_5cm = train_asset(
                dataset_dir=ds_5cm,
                quality_preset="Fast",
                max_steps=150,
                max_gaussians=15_000,
                seed=11,
                event_stream=io.StringIO(),
            )
            self.assertEqual(sum_5cm["status"], "succeeded")
            self.assertGreater(sum_5cm["metrics"]["psnr"], 23.0)
            with Path(sum_5cm["trained_ply"]).open("rb") as fp:
                v_5cm = PlyData.read(fp, mmap=False)["vertex"].data
            xyz_5cm = np.stack([v_5cm["x"], v_5cm["y"], v_5cm["z"]], axis=-1)
            sc_5cm = np.exp(np.stack([v_5cm["scale_0"], v_5cm["scale_1"], v_5cm["scale_2"]], axis=-1))
            margin_5cm = norm_5cm.radius_m * 0.65
            in_5cm = np.all(
                (xyz_5cm >= norm_5cm.aabb_min_m[None, :] - margin_5cm)
                & (xyz_5cm <= norm_5cm.aabb_max_m[None, :] + margin_5cm),
                axis=-1,
            )
            self.assertGreater(float(np.mean(in_5cm)), 0.95)
            # Centroid close to original 5 cm asset center in training meters
            centroid_err_5cm = float(np.linalg.norm(xyz_5cm.mean(axis=0) - norm_5cm.center_m))
            self.assertLess(centroid_err_5cm, 0.015)

            # 100 m building (scale_m = 100.0, centered at (2000, 3000, 5000) cm)
            ds_100m = _write_synthetic_sphere_asset_dataset(
                tmp_path / "building_100m",
                scale_m=100.0,
                center_ue_cm=(2000.0, 3000.0, 5000.0),
                num_views=12,
                width=96,
                height=96,
            )
            norm_100m = AssetDataset(ds_100m).normalization
            sum_100m = train_asset(
                dataset_dir=ds_100m,
                quality_preset="Fast",
                max_steps=150,
                max_gaussians=15_000,
                seed=11,
                event_stream=io.StringIO(),
            )
            self.assertEqual(sum_100m["status"], "succeeded")
            self.assertGreater(sum_100m["metrics"]["psnr"], 23.0)
            with Path(sum_100m["trained_ply"]).open("rb") as fp:
                v_100m = PlyData.read(fp, mmap=False)["vertex"].data
            xyz_100m = np.stack([v_100m["x"], v_100m["y"], v_100m["z"]], axis=-1)
            sc_100m = np.exp(np.stack([v_100m["scale_0"], v_100m["scale_1"], v_100m["scale_2"]], axis=-1))
            margin_100m = norm_100m.radius_m * 0.65
            in_100m = np.all(
                (xyz_100m >= norm_100m.aabb_min_m[None, :] - margin_100m)
                & (xyz_100m <= norm_100m.aabb_max_m[None, :] + margin_100m),
                axis=-1,
            )
            self.assertGreater(float(np.mean(in_100m)), 0.95)
            centroid_err_100m = float(np.linalg.norm(xyz_100m.mean(axis=0) - norm_100m.center_m))
            self.assertLess(centroid_err_100m, 30.0)

            # Scale ratio between 100 m building and 5 cm prop should be ~2000x
            med_5cm = float(np.median(sc_5cm))
            med_100m = float(np.median(sc_100m))
            ratio = med_100m / max(med_5cm, 1e-9)
            self.assertGreater(ratio, 500.0)
            self.assertLess(ratio, 8000.0)

    def test_translucent_zero_depth_empty_initial_points_convergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = _write_synthetic_sphere_asset_dataset(
                tmp_path / "translucent_zero_depth",
                image_format="png",
                color_domain="LDR",
                translucent_alpha=0.45,
                zero_depth=True,
                initial_points_mode="empty_ply",
                num_views=14,
                width=96,
                height=96,
            )

            summary = train_asset(
                dataset_dir=ds_dir,
                quality_preset="Fast",
                max_steps=260,
                max_gaussians=25_000,
                seed=42,
                event_stream=io.StringIO(),
            )
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["init_source"], "aabb_uniform")
            self.assertEqual(summary["metrics"]["depth_p50_m"], 0.0)
            self.assertLess(
                summary["metrics"]["alpha_l1"],
                0.08,
                f"Translucent Coverage Alpha did not converge: {summary['metrics']}",
            )
            self.assertGreater(summary["metrics"]["psnr"], 20.0)
            self.assertTrue(Path(summary["trained_ply"]).is_file())
            self.assertGreater(summary["final_gaussian_count"], 50)

            # Verify continuous alpha prediction matches ~0.45 translucent interior (not 0 or 1) and clean background
            ds_obj = AssetDataset(ds_dir)
            store_t = CachedAssetViewStore(ds_obj, ds_obj.train_views, device=torch.device("cuda"), seed=1)
            with Path(summary["trained_ply"]).open("rb") as fp:
                v_t = PlyData.read(fp, mmap=False)["vertex"].data
            reloaded = AssetGaussianModel(sh_degree=0, device="cuda")
            norm_t = ds_obj.normalization
            xyz_n = norm_t.normalize_positions(np.stack([v_t["x"], v_t["y"], v_t["z"]], axis=-1))
            f_dc_t = np.stack([v_t["f_dc_0"], v_t["f_dc_1"], v_t["f_dc_2"]], axis=-1)
            enc_t = np.clip(SH_C0 * f_dc_t + 0.5, 0.0, 2.4).astype(np.float32)
            log_s_n = np.stack([v_t["scale_0"], v_t["scale_1"], v_t["scale_2"]], axis=-1) - math.log(norm_t.radius_m)
            rot_t = np.stack([v_t["rot_0"], v_t["rot_1"], v_t["rot_2"], v_t["rot_3"]], axis=-1)
            op_t = v_t["opacity"][:, None]
            reloaded.params = {
                "xyz": torch.from_numpy(xyz_n).cuda(),
                "encoded_srgb": torch.from_numpy(enc_t).cuda(),
                "log_scales": torch.from_numpy(log_s_n.astype(np.float32)).cuda(),
                "rotations": torch.from_numpy(rot_t.astype(np.float32)).cuda(),
                "opacity_logits": torch.from_numpy(op_t.astype(np.float32)).cuda(),
            }
            with torch.no_grad():
                sample0 = store_t.get_view(0, scale_level=0)
                out0 = reloaded.render(sample0)
                fg_mask = sample0.gt_alpha > 0.2
                bg_mask = sample0.gt_alpha < 0.01
                mean_fg_alpha = float(out0["alpha"][fg_mask].mean().item())
                mean_bg_alpha = float(out0["alpha"][bg_mask].mean().item())
            self.assertGreater(mean_fg_alpha, 0.33, f"Translucent alpha collapsed too low: {mean_fg_alpha}")
            self.assertLess(mean_fg_alpha, 0.57, f"Translucent alpha pushed too opaque: {mean_fg_alpha}")
            self.assertLess(mean_bg_alpha, 0.03, f"Background alpha not clean: {mean_bg_alpha}")

            # Also verify missing initial_points.ply (file absent) works identically
            ds_missing = _write_synthetic_sphere_asset_dataset(
                tmp_path / "translucent_missing_ply",
                image_format="png",
                color_domain="LDR",
                translucent_alpha=0.50,
                zero_depth=True,
                initial_points_mode="missing",
                num_views=8,
                width=64,
                height=64,
            )
            self.assertFalse((ds_missing / "initial_points.ply").exists())
            sum_m = train_asset(
                dataset_dir=ds_missing,
                quality_preset="Fast",
                max_steps=60,
                max_gaussians=10_000,
                seed=42,
                event_stream=io.StringIO(),
            )
            self.assertEqual(sum_m["status"], "succeeded")
            self.assertEqual(sum_m["init_source"], "aabb_uniform")

    def test_cli_jsonl_events_summary_presets_and_cancellation(self):
        # Verify single-source QualityPreset defaults
        self.assertEqual(resolve_quality_preset("Fast").default_max_gaussians, 300_000)
        self.assertEqual(resolve_quality_preset("Balanced").default_max_gaussians, 800_000)
        self.assertEqual(resolve_quality_preset("High").default_max_gaussians, 2_000_000)
        self.assertEqual(resolve_quality_preset("balanced").name, "Balanced")
        self.assertEqual(set(QUALITY_PRESETS.keys()), {"Fast", "Balanced", "High"})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = _write_synthetic_sphere_asset_dataset(
                tmp_path / "cli_asset",
                image_format="png",
                color_domain="LDR",
                num_views=8,
                width=64,
                height=64,
            )

            # Run real CLI subprocess using default output (<dataset>/trained)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TRAINER_ROOT / "gosmos_trainer.py"),
                    "train-asset",
                    "--dataset",
                    str(ds_dir),
                    "--quality-preset",
                    "Fast",
                    "--max-steps",
                    "60",
                    "--seed",
                    "42",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}")

            lines = [line for line in proc.stdout.splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 4)
            events = [json.loads(line) for line in lines]
            for ev in events:
                self.assertEqual(ev["schema"], ASSET_EVENT_SCHEMA)
                for req in ("event", "stage", "step", "total_steps", "gaussian_count", "loss", "psnr", "elapsed_sec"):
                    self.assertIn(req, ev)

            event_types = [ev["event"] for ev in events]
            self.assertIn("stage", event_types)
            self.assertIn("progress", event_types)
            self.assertEqual(event_types[-1], "completed")

            trained_dir = ds_dir / "trained"
            ply_path = trained_dir / "trained.ply"
            summary_path = trained_dir / "training_summary.json"
            self.assertTrue(ply_path.is_file())
            self.assertTrue(summary_path.is_file())

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["schema"], ASSET_SUMMARY_SCHEMA)
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["quality_preset"], "Fast")
            self.assertEqual(summary["max_gaussians"], 300_000)
            self.assertEqual(summary["steps_executed"], 60)
            self.assertIn("trainer_fingerprint", summary)
            self.assertEqual(len(summary["trainer_fingerprint"]["content_sha256"]), 64)

            # Test mid-training clean cancellation via cancel_event triggered during progress emission
            cancel_out = tmp_path / "cancelled_out"
            cancel_flag = threading.Event()
            cancel_buf = io.StringIO()

            class _CancelAfterStepStream(io.StringIO):
                def write(self, s: str) -> int:
                    n_written = super().write(s)
                    for line in s.splitlines():
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        if ev.get("event") == "progress" and ev.get("step", 0) >= 5:
                            cancel_flag.set()
                    return n_written

            cancel_buf = _CancelAfterStepStream()
            cancel_sum = train_asset(
                dataset_dir=ds_dir,
                output_dir=cancel_out,
                quality_preset="Fast",
                max_steps=100,
                seed=42,
                event_stream=cancel_buf,
                cancel_event=cancel_flag,
            )
            self.assertEqual(cancel_sum["status"], "cancelled")
            self.assertGreaterEqual(cancel_sum["steps_executed"], 5)
            self.assertLess(cancel_sum["steps_executed"], 100)
            self.assertFalse((cancel_out / "trained.ply").exists())
            cancel_events = [json.loads(line) for line in cancel_buf.getvalue().splitlines() if line.strip()]
            self.assertEqual(cancel_events[-1]["event"], "cancelled")


if __name__ == "__main__":
    unittest.main()
