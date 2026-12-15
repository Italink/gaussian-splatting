import math
import sys
import unittest
from pathlib import Path
import torch

RASTER_ROOT = Path(__file__).resolve().parents[1] / "submodules" / "diff-gaussian-rasterization"
if str(RASTER_ROOT) not in sys.path:
    sys.path.insert(0, str(RASTER_ROOT))

from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    RASTERIZER_CONTRACT,
    rasterizer_contract,
    sparse_gaussian_adam_step,
)


def make_camera(width: int = 64, height: int = 64, fov_deg: float = 60.0, device: str = "cuda"):
    tan_half_x = math.tan(math.radians(fov_deg) * 0.5)
    tan_half_y = tan_half_x * (height / width)
    znear = 0.01
    zfar = 1000.0
    view = torch.eye(4, dtype=torch.float32, device=device)
    P = torch.zeros((4, 4), dtype=torch.float32, device=device)
    P[0, 0] = 1.0 / tan_half_x
    P[1, 1] = 1.0 / tan_half_y
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    view_t = view.transpose(0, 1).contiguous()
    proj_t = (P @ view).transpose(0, 1).contiguous()
    campos = torch.zeros(3, dtype=torch.float32, device=device)
    bg = torch.zeros(3, dtype=torch.float32, device=device)
    return GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=tan_half_x,
        tanfovy=tan_half_y,
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=view_t,
        projmatrix=proj_t,
        sh_degree=0,
        campos=campos,
        prefiltered=False,
        debug=False,
        antialiasing=True,
        transmittance_early_out=True,
    )


def fp64_reference_single_gaussian_render(
    mean3d_64: torch.Tensor,
    scale_64: torch.Tensor,
    quat_64: torch.Tensor,
    opacity_64: torch.Tensor,
    color_64: torch.Tensor,
    width: int,
    height: int,
    fov_deg: float,
    antialiasing: bool,
):
    """Exact FP64 PyTorch autograd reference matching CUDA forward.cu for a single Gaussian."""
    tan_x = math.tan(math.radians(fov_deg) * 0.5)
    tan_y = tan_x * (height / width)
    focal_x = width / (2.0 * tan_x)
    focal_y = height / (2.0 * tan_y)

    r, x, y, z = quat_64[0], quat_64[1], quat_64[2], quat_64[3]
    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)]),
        torch.stack([2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)]),
        torch.stack([2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]),
    ])
    M = R @ torch.diag(scale_64)
    Sigma = M @ M.T

    tx, ty, tz = mean3d_64[0], mean3d_64[1], mean3d_64[2]
    J = torch.stack([
        torch.stack([focal_x / tz, torch.zeros_like(tz), -(focal_x * tx) / (tz * tz)]),
        torch.stack([torch.zeros_like(tz), focal_y / tz, -(focal_y * ty) / (tz * tz)]),
    ])
    cov2d = J @ Sigma @ J.T
    orig_xx = cov2d[0, 0]
    orig_xy = cov2d[0, 1]
    orig_yy = cov2d[1, 1]

    h_var = 0.3
    det_orig = orig_xx * orig_yy - orig_xy * orig_xy
    filt_xx = orig_xx + h_var
    filt_yy = orig_yy + h_var
    det_filt = filt_xx * filt_yy - orig_xy * orig_xy

    if antialiasing:
        comp = torch.sqrt(torch.clamp(det_orig / det_filt, min=0.000025))
    else:
        comp = torch.ones_like(det_orig)

    eff_op = opacity_64 * comp
    inv_det = 1.0 / det_filt
    conic_x = filt_yy * inv_det
    conic_y = -orig_xy * inv_det
    conic_z = filt_xx * inv_det

    # Screen coordinates match ndc2Pix((x / z) / tan_x, W)
    p_ndc_x = (tx / tz) / tan_x
    p_ndc_y = (ty / tz) / tan_y
    px_mean = ((p_ndc_x + 1.0) * width - 1.0) * 0.5
    py_mean = ((p_ndc_y + 1.0) * height - 1.0) * 0.5

    ys = torch.arange(height, dtype=torch.float64, device=mean3d_64.device)
    xs = torch.arange(width, dtype=torch.float64, device=mean3d_64.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    dx = px_mean - grid_x
    dy = py_mean - grid_y
    power = -0.5 * (conic_x * dx * dx + conic_z * dy * dy) - conic_y * dx * dy
    G = torch.exp(power)
    alpha_raw = eff_op * G
    valid = (power <= 0.0) & (alpha_raw >= (1.0 / 255.0))
    alpha = torch.where(valid, torch.clamp(alpha_raw, max=0.99), torch.zeros_like(alpha_raw))

    out_c = color_64[:, None, None] * alpha[None, :, :]
    out_a = alpha[None, :, :]
    out_d = (alpha * tz)[None, :, :]
    return out_c, out_a, out_d


class TestUrbanV3Kernels(unittest.TestCase):
    def test_contract_v3(self):
        self.assertEqual(rasterizer_contract(), "gosmos-urban-raster/v3")
        self.assertEqual(RASTERIZER_CONTRACT, "gosmos-urban-raster/v3")

    def test_aa_covariance_and_depth_gradients_against_fp64_reference_10_cases(self):
        cases = [
            (0.015, 0.015, 0.015, 0.0, 0.0, 5.0, True),
            (0.06, 0.06, 0.06, 0.0, 0.0, 5.0, True),
            (0.02, 0.14, 0.03, 0.45, 0.15, 5.0, True),
            (0.18, 0.025, 0.04, -0.7, 0.2, 5.0, True),
            (0.008, 0.008, 0.008, 0.1, -0.2, 10.0, True),
            (0.03, 0.09, 0.015, 0.9, 0.35, 3.5, True),
            (0.12, 0.12, 0.02, -0.3, 0.5, 6.0, True),
            (0.04, 0.07, 0.05, 1.1, -0.4, 8.0, True),
            (0.025, 0.05, 0.01, -0.5, 0.25, 4.5, True),
            (0.05, 0.12, 0.02, 0.3, -0.1, 4.0, False),
        ]
        self.assertEqual(len(cases), 10)
        torch.manual_seed(42)
        w_col = torch.randn((3, 32, 32), device="cuda", dtype=torch.float32)
        w_alp = torch.randn((1, 32, 32), device="cuda", dtype=torch.float32)
        w_dep = torch.randn((1, 32, 32), device="cuda", dtype=torch.float32)

        for idx, (sx, sy, sz, az, ax, z_dist, aa) in enumerate(cases):
            with self.subTest(case=idx, aa=aa):
                settings = make_camera(32, 32, 60.0)._replace(antialiasing=aa)
                rasterizer = GaussianRasterizer(settings)

                # Build unit quaternion from z then x rotations
                cz, sz_r = math.cos(az * 0.5), math.sin(az * 0.5)
                cx, sx_r = math.cos(ax * 0.5), math.sin(ax * 0.5)
                q = [cz * cx, cz * sx_r, sz_r * sx_r, sz_r * cx]

                m3 = torch.tensor([[0.05, -0.04, z_dist]], device="cuda", dtype=torch.float32, requires_grad=True)
                m2 = torch.zeros_like(m3, requires_grad=True)
                col = torch.tensor([[0.8, 0.4, 0.2]], device="cuda", dtype=torch.float32, requires_grad=True)
                op = torch.tensor([[0.65]], device="cuda", dtype=torch.float32, requires_grad=True)
                sc = torch.tensor([[sx, sy, sz]], device="cuda", dtype=torch.float32, requires_grad=True)
                rot = torch.tensor([q], device="cuda", dtype=torch.float32, requires_grad=True)

                out_c, out_a, out_d, _, _, _, _ = rasterizer(
                    means3D=m3,
                    means2D=m2,
                    opacities=op,
                    colors_precomp=col,
                    scales=sc,
                    rotations=rot,
                )
                loss = (out_c * w_col).sum() + (out_a * w_alp).sum() + (out_d * w_dep).sum()
                loss.backward()

                # Exact FP64 reference autograd
                m3_64 = m3.detach().double().squeeze(0).requires_grad_(True)
                sc_64 = sc.detach().double().squeeze(0).requires_grad_(True)
                rot_64 = rot.detach().double().squeeze(0).requires_grad_(True)
                op_64 = op.detach().double().squeeze().requires_grad_(True)
                col_64 = col.detach().double().squeeze(0).requires_grad_(True)

                rc, ra, rd = fp64_reference_single_gaussian_render(
                    m3_64, sc_64, rot_64, op_64, col_64, 32, 32, 60.0, aa
                )
                loss_64 = (
                    (rc * w_col.double()).sum()
                    + (ra * w_alp.double()).sum()
                    + (rd * w_dep.double()).sum()
                )
                loss_64.backward()

                # Forward parity check
                self.assertLess((out_c.double() - rc).abs().max().item(), 1e-5)
                self.assertLess((out_a.double() - ra).abs().max().item(), 1e-5)
                self.assertLess((out_d.double() - rd).abs().max().item(), 1e-5)

                # Backward parity check (scales, opacity, means3D, rotations, color)
                for name, got, ref in [
                    ("scales", sc.grad.squeeze(0).double(), sc_64.grad),
                    ("opacity", op.grad.squeeze().double(), op_64.grad),
                    ("means3D", m3.grad.squeeze(0).double(), m3_64.grad),
                    ("rotations", rot.grad.squeeze(0).double(), rot_64.grad),
                    ("color", col.grad.squeeze(0).double(), col_64.grad),
                ]:
                    err = (got - ref).abs().max().item()
                    denom = max(1.0, ref.abs().max().item())
                    self.assertLess(
                        err / denom,
                        1e-5,
                        f"Case {idx} (aa={aa}) {name} rel err={err/denom:.3e} got={got.tolist()} ref={ref.tolist()}",
                    )

    def test_absgrad_detects_cancelling_stripe_gradients(self):
        settings = make_camera(32, 32, 60.0)
        rasterizer = GaussianRasterizer(settings)
        means3D = torch.tensor([[0.0, 0.0, 5.0]], device="cuda", dtype=torch.float32, requires_grad=True)
        means2D = torch.zeros_like(means3D, requires_grad=True)
        means2D_abs = torch.zeros((1, 2), device="cuda", dtype=torch.float32, requires_grad=True)
        colors = torch.tensor([[0.5, 0.5, 0.5]], device="cuda", dtype=torch.float32, requires_grad=True)
        opacities = torch.tensor([[0.8]], device="cuda", dtype=torch.float32, requires_grad=True)
        scales = torch.tensor([[0.3, 0.3, 0.05]], device="cuda", dtype=torch.float32, requires_grad=True)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)

        out_c, out_a, out_d, radii, contrib_px, contrib_w, max_w = rasterizer(
            means3D=means3D,
            means2D=means2D,
            means2D_abs=means2D_abs,
            opacities=opacities,
            colors_precomp=colors,
            scales=scales,
            rotations=rotations,
        )
        target = torch.ones_like(out_c)
        loss = (out_c - target).abs().mean()
        loss.backward()

        signed_x = float(means2D.grad[0, 0].abs().item())
        abs_x = float(means2D_abs.grad[0, 0].item())
        self.assertGreater(contrib_px[0].item(), 10)
        self.assertGreater(contrib_w[0].item(), 1.0)
        self.assertGreater(max_w[0].item(), 0.2)
        self.assertGreater(
            abs_x,
            10.0 * max(signed_x, 1e-7),
            f"AbsGrad did not beat cancelled signed grad: abs={abs_x}, signed={signed_x}",
        )

    def test_contrib_pixels_excludes_fully_occluded_gaussian(self):
        settings = make_camera(32, 32, 60.0)
        rasterizer = GaussianRasterizer(settings)
        means3D = torch.tensor(
            [[0.0, 0.0, 2.0], [0.0, 0.0, 2.01], [0.0, 0.0, 2.02], [0.0, 0.0, 4.0]],
            device="cuda",
            dtype=torch.float32,
        )
        means2D = torch.zeros_like(means3D)
        colors = torch.ones((4, 3), device="cuda", dtype=torch.float32)
        opacities = torch.tensor([[0.999], [0.999], [0.999], [0.8]], device="cuda", dtype=torch.float32)
        scales = torch.tensor(
            [[2.0, 2.0, 0.01], [2.0, 2.0, 0.01], [2.0, 2.0, 0.01], [0.05, 0.05, 0.01]],
            device="cuda",
            dtype=torch.float32,
        )
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device="cuda", dtype=torch.float32)

        _, _, _, radii, contrib_px, contrib_w, max_w = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=opacities,
            colors_precomp=colors,
            scales=scales,
            rotations=rotations,
        )
        self.assertGreater(radii[3].item(), 0)
        self.assertEqual(contrib_px[3].item(), 0)
        self.assertEqual(contrib_w[3].item(), 0.0)
        self.assertEqual(max_w[3].item(), 0.0)

    def test_sparse_gaussian_adam_zero_coasting_and_per_point_step(self):
        param = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device="cuda", dtype=torch.float32)
        grad = torch.tensor([[0.5, -0.5], [0.0, 0.0], [0.25, -0.25]], device="cuda", dtype=torch.float32)
        exp_avg = torch.tensor([[0.0, 0.0], [0.8, -0.8], [0.1, -0.1]], device="cuda", dtype=torch.float32)
        exp_avg_sq = torch.tensor([[0.0, 0.0], [0.01, 0.01], [0.04, 0.04]], device="cuda", dtype=torch.float32)
        step_count = torch.tensor([0, 100, 5000], device="cuda", dtype=torch.int32)
        contrib = torch.tensor([12, 0, 5], device="cuda", dtype=torch.int32)
        per_lr = torch.tensor([2.0, 1.0, 0.5], device="cuda", dtype=torch.float32)

        orig_p1 = param[1].clone()
        orig_m1 = exp_avg[1].clone()
        orig_v1 = exp_avg_sq[1].clone()

        sparse_gaussian_adam_step(
            param, grad, exp_avg, exp_avg_sq, step_count, contrib, per_lr,
            scalar_lr=0.01, beta1=0.9, beta2=0.999, eps=1e-15,
        )

        # Invisible point 1: bit-exact zero coasting
        self.assertTrue(torch.equal(param[1], orig_p1))
        self.assertTrue(torch.equal(exp_avg[1], orig_m1))
        self.assertTrue(torch.equal(exp_avg_sq[1], orig_v1))
        self.assertEqual(step_count[1].item(), 100)

        # Newborn point 0: step=1, lr = 2.0 * 0.01 = 0.02, exact step = -0.02 * sign(g)
        self.assertEqual(step_count[0].item(), 1)
        self.assertAlmostEqual(param[0, 0].item(), 1.0 - 0.02, places=6)
        self.assertAlmostEqual(param[0, 1].item(), 2.0 + 0.02, places=6)

        # Old point 2 incremented independently
        self.assertEqual(step_count[2].item(), 5001)


if __name__ == "__main__":
    unittest.main()
