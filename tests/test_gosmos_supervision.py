import math
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import torch

    from gosmos_trainer.contract import (
        DATASET_SCHEMA,
        RASTERIZER_CONTRACT,
        RGB_ONLY_SUPERVISION_PROFILE,
        SUPERVISION_PROFILE,
    )
    from gosmos_trainer.supervision import (
        ALL_TERMS,
        GEOMETRY_BOOTSTRAP,
        JOINT_ALLOCATION,
        SURFACE_REFINEMENT,
        TERM_AXIS_ALIGNMENT,
        TERM_COVERAGE,
        TERM_DEPTH_CONDITIONAL,
        TERM_DEPTH_MOMENT,
        TERM_FREE_SPACE,
        TERM_NORMAL_DIRECTION,
        TERM_NORMAL_MOMENT,
        TERM_NORMAL_THICKNESS,
        TERM_RAY_CONCENTRATION,
        TERM_RGB_DSSIM,
        TERM_RGB_L1,
        TERM_SURFACE_SHELL,
        RasterAttribution,
        RenderMoments,
        SupervisionContractError,
        SurfaceBatch,
        TargetMoments,
        _masked_dssim,
        load_supervision_profile,
    )
except (ImportError, OSError):
    torch = None


def _tensor(value, *, requires_grad=False):
    return torch.tensor(value, dtype=torch.float32, requires_grad=requires_grad)


def _image(value: float, channels: int, height: int = 3, width: int = 3):
    return torch.full((channels, height, width), value, dtype=torch.float32)


def _fixture(
    *,
    coverage: float = 1.0,
    inverse_depth: float = 0.5,
    point_count: int = 2,
):
    target = TargetMoments(
        color=_image(0.0, 3),
        coverage=_image(coverage, 1),
        inverse_depth=_image(inverse_depth, 1),
        normal=torch.cat((_image(0.0, 2), _image(coverage, 1))),
    )
    render = RenderMoments(
        color=_image(0.0, 3).requires_grad_(),
        alpha=_image(coverage, 1).requires_grad_(),
        inverse_depth=_image(inverse_depth, 1).requires_grad_(),
        normal=torch.cat((_image(0.0, 2), _image(coverage, 1)))
        .clone()
        .requires_grad_(),
        inverse_depth_squared=_image(
            inverse_depth * inverse_depth / max(coverage, 1.0e-6), 1
        ).requires_grad_(),
    )
    centers = torch.zeros((point_count, 3), dtype=torch.float32, requires_grad=True)
    surface = SurfaceBatch(
        centers=centers,
        scales=torch.full(
            (point_count, 3), 0.0005, dtype=torch.float32, requires_grad=True
        ),
        rotations=torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * point_count,
            dtype=torch.float32,
            requires_grad=True,
        ),
        closest_points=torch.zeros((point_count, 3), dtype=torch.float32),
        reference_normals=torch.tensor(
            [[0.0, 0.0, 1.0]] * point_count, dtype=torch.float32
        ),
        valid=torch.ones(point_count, dtype=torch.bool),
    )
    attribution = RasterAttribution(
        visibility=torch.ones(point_count, dtype=torch.bool),
        contribution=torch.ones(point_count, dtype=torch.float32),
        projected_footprint=torch.ones(point_count, dtype=torch.float32),
        means2d=torch.zeros((point_count, 3), dtype=torch.float32, requires_grad=True),
    )
    return target, render, surface, attribution


def _evaluate(target, render, surface, attribution, *, extent=1.0, update=50):
    return load_supervision_profile(SUPERVISION_PROFILE).evaluate(
        target,
        render,
        surface,
        attribution,
        update=update,
        total_updates=100,
        asset_extent_meters=extent,
    )


@unittest.skipUnless(torch is not None, "PyTorch required")
class ExactGeometrySupervisionTests(unittest.TestCase):
    def test_rgb_fast_path_matches_full_loss_when_geometry_is_exact(self):
        target, render, surface, attribution = _fixture()
        render = replace(render, color=_image(0.2, 3).requires_grad_())
        profile = load_supervision_profile(SUPERVISION_PROFILE)

        full = profile.evaluate(
            target,
            render,
            surface,
            attribution,
            update=50,
            total_updates=100,
            asset_extent_meters=1.0,
            collect_support=False,
            collect_evidence=False,
        )
        fast = profile.evaluate_rgb_fast(
            target,
            render.color,
            update=50,
            total_updates=100,
            asset_extent_meters=1.0,
        )

        self.assertTrue(torch.allclose(full.total_loss, fast.total_loss, atol=1.0e-7))
        self.assertIsNone(fast.evidence)
        self.assertEqual(full.phase, fast.phase)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(), "CUDA required"
    )
    def test_cuda_masked_dssim_uses_fused_path_and_masks_background_gradient(self):
        prediction = torch.rand(
            (3, 32, 32), dtype=torch.float32, device="cuda", requires_grad=True
        )
        target = torch.rand((3, 32, 32), dtype=torch.float32, device="cuda")
        mask = torch.zeros((1, 32, 32), dtype=torch.bool, device="cuda")
        mask[:, 8:24, 8:24] = True

        with patch(
            "gosmos_trainer.supervision.F.conv2d",
            side_effect=AssertionError("CUDA D-SSIM used the reference conv2d path"),
        ):
            loss, valid = _masked_dssim(prediction, target, mask)
            loss[valid].mean().backward()

        self.assertTrue(valid.equal(mask))
        self.assertGreater(prediction.grad[:, 8:24, 8:24].abs().sum().item(), 0.0)
        outside = prediction.grad.clone()
        outside[:, 8:24, 8:24] = 0.0
        self.assertEqual(0.0, outside.abs().sum().item())

    def test_rgb_only_control_keeps_schedule_but_removes_geometry_pressure(self):
        exact = load_supervision_profile(SUPERVISION_PROFILE)
        rgb_only = load_supervision_profile(RGB_ONLY_SUPERVISION_PROFILE)
        self.assertNotEqual(
            exact.fingerprint(1.0, 100), rgb_only.fingerprint(1.0, 100)
        )
        exact_phase = exact.phase_for_update(50, 100)
        rgb_phase = rgb_only.phase_for_update(50, 100)
        self.assertEqual(
            (
                exact_phase.name,
                exact_phase.start_update,
                exact_phase.end_update,
                exact_phase.allows_net_densification,
                exact_phase.allows_budget_neutral_reallocation,
            ),
            (
                rgb_phase.name,
                rgb_phase.start_update,
                rgb_phase.end_update,
                rgb_phase.allows_net_densification,
                rgb_phase.allows_budget_neutral_reallocation,
            ),
        )
        self.assertGreater(rgb_phase.weight(TERM_RGB_L1), 0.0)
        self.assertGreater(rgb_phase.weight(TERM_RGB_DSSIM), 0.0)
        self.assertTrue(
            all(
                rgb_phase.weight(term) == 0.0
                for term in set(ALL_TERMS) - {TERM_RGB_L1, TERM_RGB_DSSIM}
            )
        )

        target, render, surface, attribution = _fixture()
        target = replace(
            target,
            color=_image(0.75, 3),
            coverage=_image(0.25, 1),
            inverse_depth=_image(0.25, 1),
        )
        result = rgb_only.evaluate(
            target,
            render,
            surface,
            attribution,
            update=50,
            total_updates=100,
            asset_extent_meters=1.0,
        )
        expected = (
            result.diagnostic(TERM_RGB_L1).weighted_value
            + result.diagnostic(TERM_RGB_DSSIM).weighted_value
        )
        self.assertAlmostEqual(expected.item(), result.total_loss.item(), places=6)
        self.assertEqual(
            [TERM_RGB_L1],
            [channel.name for channel in result.evidence.pixel_channels],
        )
        self.assertTrue(result.evidence.gaussian.hard_shell_eligible.all().item())
        self.assertTrue(
            (result.evidence.gaussian.surface_distance_meters == 0.0).all().item()
        )

    def test_profile_input_is_strict_and_never_clamped(self):
        for invalid in (0.49, 2.01, float("nan"), True, "1.0"):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(SupervisionContractError),
            ):
                load_supervision_profile(SUPERVISION_PROFILE, invalid)
        with self.assertRaisesRegex(SupervisionContractError, "Unsupported"):
            load_supervision_profile("unknown-profile")

        lower = load_supervision_profile(SUPERVISION_PROFILE, 0.5)
        upper = load_supervision_profile(SUPERVISION_PROFILE, 2.0)
        self.assertEqual(0.5, lower.shell_multiplier)
        self.assertEqual(2.0, upper.shell_multiplier)

    def test_phases_are_immutable_and_only_joint_allows_net_densification(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)
        bootstrap = profile.phase_for_update(19, 100)
        joint = profile.phase_for_update(20, 100)
        joint_end = profile.phase_for_update(79, 100)
        refinement = profile.phase_for_update(80, 100)

        self.assertEqual(GEOMETRY_BOOTSTRAP, bootstrap.name)
        self.assertEqual((0, 20), (bootstrap.start_update, bootstrap.end_update))
        self.assertFalse(bootstrap.allows_net_densification)
        self.assertEqual(JOINT_ALLOCATION, joint.name)
        self.assertEqual(JOINT_ALLOCATION, joint_end.name)
        self.assertTrue(joint.allows_net_densification)
        self.assertEqual(SURFACE_REFINEMENT, refinement.name)
        self.assertEqual((80, 100), (refinement.start_update, refinement.end_update))
        self.assertFalse(refinement.allows_net_densification)

        geometry_terms = set(ALL_TERMS) - {TERM_RGB_L1, TERM_RGB_DSSIM}
        self.assertTrue(all(refinement.weight(term) > 0.0 for term in geometry_terms))
        self.assertEqual(GEOMETRY_BOOTSTRAP, profile.phase_for_update(0, 3).name)
        self.assertEqual(JOINT_ALLOCATION, profile.phase_for_update(1, 3).name)
        self.assertEqual(SURFACE_REFINEMENT, profile.phase_for_update(2, 3).name)
        with self.assertRaises(SupervisionContractError):
            profile.phase_for_update(100, 100)

    def test_capability_requirements_and_fingerprint_are_resume_stable(self):
        profile = load_supervision_profile(SUPERVISION_PROFILE)
        capabilities = {
            "contracts": {
                "datasets": [DATASET_SCHEMA],
                "rasterizers": [RASTERIZER_CONTRACT],
                "supervision_profiles": [SUPERVISION_PROFILE],
            },
            "features": [
                "native_dataset_adapter",
                "raw_png16_moments",
                "deterministic_surface_queries",
                "native_raster_geometry_moments",
                "raster_attribution_v1",
                "exact_geometry_supervision_draft",
                "typed_density_evidence",
                "dual_band_surface_shell",
                "fused_masked_ssim_v1",
                "sparse_exact_supervision_v1",
                "basecolor_sh0_v1",
                "packed_mixed_precision_target_cache_v1",
                "free_space_tail_regularization_v1",
            ],
        }
        profile.validate_capabilities(capabilities)
        missing = {**capabilities, "features": capabilities["features"][:-1]}
        with self.assertRaisesRegex(SupervisionContractError, "Missing"):
            profile.validate_capabilities(missing)

        first = profile.fingerprint(1.0, 100)
        self.assertEqual(first, profile.fingerprint(1.0, 100))
        self.assertEqual(64, len(first))
        self.assertNotEqual(first, profile.fingerprint(1.1, 100))
        self.assertNotEqual(first, profile.fingerprint(1.0, 101))
        self.assertNotEqual(
            first,
            load_supervision_profile(SUPERVISION_PROFILE, 1.5).fingerprint(1.0, 100),
        )

    def test_perfect_fixture_has_zero_loss_and_deterministic_support(self):
        result = _evaluate(*_fixture())
        self.assertAlmostEqual(0.0, result.total_loss.item(), places=6)
        expected_image_support = 9
        for term in ALL_TERMS:
            diagnostic = result.diagnostic(term)
            self.assertAlmostEqual(0.0, diagnostic.value.item(), places=6, msg=term)
            expected = (
                2
                if term
                in {
                    TERM_AXIS_ALIGNMENT,
                    TERM_NORMAL_THICKNESS,
                    TERM_SURFACE_SHELL,
                }
                else expected_image_support
            )
            if term == TERM_FREE_SPACE:
                expected = 0
            self.assertEqual(expected, diagnostic.support_count, term)

        partial = _evaluate(*_fixture(coverage=0.5, inverse_depth=0.25))
        self.assertAlmostEqual(0.0, partial.total_loss.item(), places=6)
        self.assertEqual(9, partial.diagnostic(TERM_COVERAGE).support_count)
        self.assertEqual(0, partial.diagnostic(TERM_RAY_CONCENTRATION).support_count)

    def test_background_is_excluded_from_rgb_but_has_free_space_pressure(self):
        target, render, surface, attribution = _fixture(coverage=0.0, inverse_depth=0.0)
        render = replace(
            render,
            color=_image(7.0, 3).requires_grad_(),
            alpha=_image(0.25, 1).requires_grad_(),
            inverse_depth=_image(0.0, 1).requires_grad_(),
            inverse_depth_squared=_image(0.0, 1).requires_grad_(),
        )
        result = _evaluate(target, render, surface, attribution)
        self.assertEqual(0, result.diagnostic(TERM_RGB_L1).support_count)
        self.assertEqual(0, result.diagnostic(TERM_RGB_DSSIM).support_count)
        self.assertEqual(0.0, result.diagnostic(TERM_RGB_L1).value.item())
        self.assertAlmostEqual(
            0.375, result.diagnostic(TERM_FREE_SPACE).value.item(), places=6
        )
        result.total_loss.backward()
        self.assertGreater(render.alpha.grad.mean().item(), 0.0)
        self.assertTrue(torch.equal(render.color.grad, torch.zeros_like(render.color)))

    def test_black_surface_geometry_signals_have_nonzero_gradients(self):
        target, render, surface, attribution = _fixture()
        render = replace(
            render,
            alpha=_image(0.6, 1).requires_grad_(),
            inverse_depth=_image(0.2, 1).requires_grad_(),
            normal=torch.cat((_image(0.2, 1), _image(0.0, 1), _image(0.3, 1)))
            .clone()
            .requires_grad_(),
            inverse_depth_squared=_image(0.2, 1).requires_grad_(),
        )
        result = _evaluate(target, render, surface, attribution)
        self.assertEqual(0.0, result.diagnostic(TERM_RGB_L1).value.item())
        self.assertGreater(result.diagnostic(TERM_COVERAGE).value.item(), 0.0)
        self.assertGreater(result.diagnostic(TERM_DEPTH_MOMENT).value.item(), 0.0)
        self.assertGreater(result.diagnostic(TERM_NORMAL_MOMENT).value.item(), 0.0)
        result.total_loss.backward()
        self.assertNotEqual(0.0, render.alpha.grad.abs().sum().item())
        self.assertNotEqual(0.0, render.inverse_depth.grad.abs().sum().item())
        self.assertNotEqual(0.0, render.normal.grad.abs().sum().item())

    def test_concentration_distinguishes_equal_expected_depth_and_respects_masks(self):
        target, render, surface, attribution = _fixture()
        compact = _evaluate(target, render, surface, attribution)
        spread_render = replace(
            render, inverse_depth_squared=_image(0.5, 1).requires_grad_()
        )
        spread = _evaluate(target, spread_render, surface, attribution)
        self.assertEqual(0.0, compact.diagnostic(TERM_RAY_CONCENTRATION).value.item())
        self.assertGreater(spread.diagnostic(TERM_RAY_CONCENTRATION).value.item(), 0.0)
        self.assertEqual(
            compact.diagnostic(TERM_DEPTH_CONDITIONAL).value.item(),
            spread.diagnostic(TERM_DEPTH_CONDITIONAL).value.item(),
        )
        spread.total_loss.backward()
        self.assertGreater(spread_render.inverse_depth_squared.grad.mean().item(), 0.0)

        excluded_target = replace(
            target, boundary_mask=torch.ones((1, 3, 3), dtype=torch.bool)
        )
        excluded = _evaluate(excluded_target, spread_render, surface, attribution)
        self.assertEqual(0, excluded.diagnostic(TERM_RAY_CONCENTRATION).support_count)
        self.assertEqual(0.0, excluded.diagnostic(TERM_RAY_CONCENTRATION).value.item())

    def test_moment_and_direction_normal_losses_remain_separate(self):
        target, render, surface, attribution = _fixture()
        render = replace(
            render,
            normal=torch.cat((_image(0.0, 2), _image(0.25, 1)))
            .clone()
            .requires_grad_(),
        )
        result = _evaluate(target, render, surface, attribution)
        self.assertGreater(result.diagnostic(TERM_NORMAL_MOMENT).value.item(), 0.0)
        self.assertAlmostEqual(
            0.0, result.diagnostic(TERM_NORMAL_DIRECTION).value.item(), places=6
        )
        result.total_loss.backward()
        self.assertLess(render.normal.grad[2].mean().item(), 0.0)

    def test_shell_is_soft_dual_band_scale_independent_and_non_binding(self):
        target, render, surface, attribution = _fixture(point_count=1)
        bands = load_supervision_profile(SUPERVISION_PROFILE).shell_bands(1.0)
        original = _tensor([[0.0, 0.0, 0.005]], requires_grad=True)
        surface = replace(surface, centers=original)
        result = _evaluate(target, render, surface, attribution)

        self.assertGreater(result.diagnostic(TERM_SURFACE_SHELL).value.item(), 0.0)
        self.assertTrue(result.evidence.gaussian.hard_shell_eligible.item())
        self.assertTrue(torch.equal(original.detach(), _tensor([[0.0, 0.0, 0.005]])))
        result.total_loss.backward()
        self.assertGreater(original.grad[0, 2].item(), 0.0)

        enlarged_scale = replace(
            surface,
            centers=_tensor([[0.0, 0.0, 0.008]], requires_grad=True),
            scales=_tensor([[1.0, 1.0, 1.0]], requires_grad=True),
        )
        outside = _evaluate(target, render, enlarged_scale, attribution)
        self.assertFalse(outside.evidence.gaussian.hard_shell_eligible.item())
        self.assertEqual(bands, outside.shell_bands)
        self.assertGreater(bands.hard_meters, bands.soft_meters)

    def test_axis_is_sign_invariant_and_thickness_has_expected_gradient(self):
        target, render, surface, attribution = _fixture(point_count=2)
        surface = replace(
            surface,
            rotations=_tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                requires_grad=True,
            ),
        )
        sign_invariant = _evaluate(target, render, surface, attribution)
        self.assertAlmostEqual(
            0.0, sign_invariant.diagnostic(TERM_AXIS_ALIGNMENT).value.item(), places=6
        )

        half_angle = math.pi / 8.0
        rotation = _tensor(
            [[math.cos(half_angle), 0.0, math.sin(half_angle), 0.0]],
            requires_grad=True,
        )
        scales = _tensor([[0.0005, 0.0005, 0.002]], requires_grad=True)
        tilted = replace(
            surface,
            centers=surface.centers[:1],
            scales=scales,
            rotations=rotation,
            closest_points=surface.closest_points[:1],
            reference_normals=surface.reference_normals[:1],
            valid=surface.valid[:1],
        )
        one_attribution = RasterAttribution(
            visibility=attribution.visibility[:1],
            contribution=attribution.contribution[:1],
            projected_footprint=attribution.projected_footprint[:1],
            means2d=attribution.means2d[:1],
        )
        result = _evaluate(target, render, tilted, one_attribution)
        self.assertGreater(result.diagnostic(TERM_AXIS_ALIGNMENT).value.item(), 0.0)
        self.assertGreater(result.diagnostic(TERM_NORMAL_THICKNESS).value.item(), 0.0)
        result.total_loss.backward()
        self.assertNotEqual(0.0, rotation.grad.abs().sum().item())
        self.assertGreater(scales.grad[0, 2].item(), 0.0)

    def test_depth_and_shell_losses_use_canonical_scale_normalization(self):
        target, render, surface, attribution = _fixture()
        render = replace(
            render,
            inverse_depth=_image(0.6, 1).requires_grad_(),
            inverse_depth_squared=_image(0.36, 1).requires_grad_(),
        )
        base = _evaluate(target, render, surface, attribution)
        scaled_target = replace(target, inverse_depth=target.inverse_depth * 2.0)
        scaled_render = replace(
            render,
            inverse_depth=render.inverse_depth.detach() * 2.0,
            inverse_depth_squared=render.inverse_depth_squared.detach() * 4.0,
        )
        scaled = _evaluate(scaled_target, scaled_render, surface, attribution)
        for term in (
            TERM_DEPTH_MOMENT,
            TERM_DEPTH_CONDITIONAL,
            TERM_RAY_CONCENTRATION,
        ):
            self.assertAlmostEqual(
                base.diagnostic(term).value.item(),
                scaled.diagnostic(term).value.item(),
                places=5,
            )

        base_surface = replace(
            surface,
            centers=_tensor([[0.0, 0.0, 0.002]] * 2, requires_grad=True),
            scales=_tensor([[0.0002, 0.0002, 0.0002]] * 2, requires_grad=True),
        )
        metric_base = _evaluate(target, render, base_surface, attribution, extent=0.4)
        metric_scaled = _evaluate(
            target,
            render,
            replace(
                base_surface,
                centers=base_surface.centers.detach() * 2.0,
                scales=base_surface.scales.detach() * 2.0,
                closest_points=base_surface.closest_points * 2.0,
            ),
            attribution,
            extent=0.8,
        )
        self.assertAlmostEqual(
            metric_base.diagnostic(TERM_SURFACE_SHELL).value.item(),
            metric_scaled.diagnostic(TERM_SURFACE_SHELL).value.item(),
            places=6,
        )

    def test_color_perturbation_is_isolated_to_typed_rgb_channels(self):
        target, render, surface, attribution = _fixture()
        changed = replace(render, color=_image(0.2, 3).requires_grad_())
        result = _evaluate(target, changed, surface, attribution)
        changed_terms = {
            item.name for item in result.diagnostics if item.value.item() > 1.0e-7
        }
        self.assertEqual({TERM_RGB_L1, TERM_RGB_DSSIM}, changed_terms)
        self.assertEqual(TERM_COVERAGE, result.evidence.pixel(TERM_COVERAGE).name)

    def test_invalid_surface_support_is_excluded(self):
        target, render, surface, attribution = _fixture(point_count=1)
        surface = replace(
            surface,
            centers=_tensor([[10.0, 10.0, 10.0]], requires_grad=True),
            scales=_tensor([[1.0, 1.0, 1.0]], requires_grad=True),
            reference_normals=_tensor([[0.0, 0.0, 0.0]]),
            valid=torch.zeros(1, dtype=torch.bool),
        )
        result = _evaluate(target, render, surface, attribution)
        for term in (
            TERM_AXIS_ALIGNMENT,
            TERM_NORMAL_THICKNESS,
            TERM_SURFACE_SHELL,
        ):
            self.assertEqual(0, result.diagnostic(term).support_count)
            self.assertEqual(0.0, result.diagnostic(term).value.item())

    def test_density_evidence_exposes_native_attribution_and_gradient_pressure(self):
        target, render, surface, attribution = _fixture(point_count=1)
        linked_alpha = render.alpha + attribution.means2d[0, 0] * 0.01 + 0.1
        result = _evaluate(
            target, replace(render, alpha=linked_alpha), surface, attribution
        )
        result.total_loss.backward()
        pressure = result.evidence.gaussian.optimization_pressure()
        self.assertEqual((1,), pressure.shape)
        self.assertGreater(pressure.item(), 0.0)
        self.assertTrue(
            torch.equal(result.evidence.gaussian.visibility, attribution.visibility)
        )

    def test_tensor_domain_mismatch_fails_with_typed_contract_error(self):
        target, render, surface, attribution = _fixture()
        target = replace(target, coverage=target.coverage.double())
        with self.assertRaisesRegex(SupervisionContractError, "dtype") as raised:
            _evaluate(target, render, surface, attribution)
        self.assertEqual("invalid_tensor", raised.exception.code)


if __name__ == "__main__":
    unittest.main()
