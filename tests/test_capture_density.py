import unittest
from types import SimpleNamespace

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the real Gaussian model")
class CaptureDensityTests(unittest.TestCase):
    def make_model(self):
        from gosmos_trainer.training import _training_arguments
        from scene.gaussian_model import GaussianModel
        from utils.graphics_utils import BasicPointCloud

        positions = np.array([[x * 0.05, y * 0.05, 0.0] for y in range(4) for x in range(8)], dtype=np.float32)
        colors = np.full_like(positions, 0.25)
        normals = np.tile([0.0, 0.0, 1.0], (len(positions), 1))
        model = GaussianModel(0)
        model.create_from_pcd(BasicPointCloud(positions, colors, normals), [SimpleNamespace(image_name="view")], 1.0)
        model.training_setup(_training_arguments(1000))
        model.xyz_gradient_accum.fill_(0.002)
        model.denom.fill_(1.0)
        return model

    def test_capture_can_grow_after_initialization(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        added, peak = _densify_capture(model, 64, 80, torch)
        self.assertGreater(added, 0)
        self.assertEqual(len(model.get_xyz), 32 + added)
        self.assertLessEqual(peak, 80)
        self.assertLessEqual(len(model.get_xyz), 64)
        self.assertTrue(torch.isfinite(model.get_xyz).all().item())
        for group in model.optimizer.param_groups:
            self.assertEqual(len(group["params"][0]), len(model.get_xyz))
        self.assertTrue(torch.allclose(model.get_features_dc, torch.full_like(model.get_features_dc, (0.25 - 0.5) / 0.28209479177387814)))

    def test_growth_obeys_both_final_and_transient_budgets(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        added, peak = _densify_capture(model, 34, 35, torch)
        self.assertEqual(added, 1)
        self.assertEqual(peak, 34)
        self.assertEqual(len(model.get_xyz), 33)

    def test_no_error_pressure_does_not_fill_the_budget(self):
        from gosmos_trainer.scene_training import _densify_capture

        model = self.make_model()
        model.xyz_gradient_accum.zero_()
        added, peak = _densify_capture(model, 64, 80, torch)
        self.assertEqual(added, 0)
        self.assertEqual(peak, 32)
        self.assertEqual(len(model.get_xyz), 32)

    def test_surface_split_does_not_add_normal_direction_drift(self):
        from gosmos_trainer.scene_training import _densify_capture

        torch.manual_seed(104729)
        model = self.make_model()
        with torch.no_grad():
            model._rotation.zero_()
            model._rotation[:, 0] = 1.0
            model._scaling[:] = torch.tensor([0.1, 0.1, 0.01], device='cuda').log()
        added, _ = _densify_capture(model, 64, 80, torch)
        self.assertGreater(added, 0)
        self.assertTrue(torch.all(model.get_xyz[:, 2] == 0),
            'Capture children must stay in the supported tangent plane')

    def test_repeated_surface_refinement_keeps_a_thin_plane_thin(self):
        from gosmos_trainer.capture_density import tangent_split

        model = self.make_model()
        with torch.no_grad():
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._scaling[:] = torch.tensor([.08, .08, .002], device='cuda').log()
        for generation in range(10):
            tangent_split(model, torch.arange(len(model.get_xyz), device='cuda'))
        sigma = model.get_scaling
        self.assertTrue(torch.all(sigma[:, 2] < sigma[:, :2].amin(1)*.05),
            'Refining a supported thin plane must not turn its descendants into normal-axis needles')
        self.assertTrue(torch.all(model.get_xyz[:, 2] == 0))

    def test_corrupt_nonfinite_checkpoint_metadata_is_rejected(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        allocation = CaptureAllocation(self.make_model())
        value = allocation.state_dict()
        value['birth'] = torch.full((32,), float('nan'), device='cuda')
        with self.assertRaises(ValueError):
            allocation.load_state_dict(value)

    def test_replayed_support_after_conflicting_pose_is_still_only_one_geometry_view(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments
        model = self.make_model()
        with torch.no_grad():
            model._xyz[:, :2] -= .1
            model._xyz[:, 2] = 2
            model._scaling[:] = torch.tensor([.08, .04, .001], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._opacity.fill_(3)
        descriptor = SimpleNamespace(index=0, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
            rotation_rows=np.eye(3), translation=np.zeros(3), center_training_meters=np.zeros(3))
        camera = _build_render_cameras(SimpleNamespace(cameras=[descriptor]), 2., torch)[0]
        reference = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True)
        target = SimpleNamespace(color=reference['render'].detach(), coverage=reference['alpha'].detach(),
            inverse_depth=reference['inverse_depth_moment'].detach(), normal=reference['normal_moment'].detach())
        empty = SimpleNamespace(**{name: torch.zeros_like(getattr(target, name))
            for name in ('color', 'coverage', 'inverse_depth', 'normal')})
        with torch.no_grad():
            model._opacity.fill_(1)
        allocation = CaptureAllocation(model)
        for pose, supervision in ((0, target), (1, empty), (0, target)):
            predicted = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True,
                attribution_mask=(supervision.coverage == 0).float())
            allocation.observe(model, predicted, supervision, camera, pose)
            if pose == 1:
                restored = CaptureAllocation(model)
                restored.load_state_dict(allocation.state_dict())
                allocation = restored
        plan = allocation.plan(model, 1000, 'allocation', 64, 80)
        self.assertEqual(0, len(plan.split), 'Replayed pose A cannot supply a second geometry view after conflict B')

    def test_forward_attribution_retains_dark_foreground_despite_opacity_saturation_behind_it(self):
        from gaussian_renderer import render
        from scene.gaussian_model import GaussianModel
        from utils.graphics_utils import BasicPointCloud
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments, _training_arguments
        positions = np.array([[2., 0., 2.]] + [[x, y, 2.1]
            for y in np.arange(-1.6, 1.7, .08) for x in np.arange(.08, 1.7, .08)], dtype=np.float32)
        model = GaussianModel(0)
        model.create_from_pcd(BasicPointCloud(positions, np.full_like(positions, .8),
            np.tile([0., 0., 1.], (len(positions), 1))), [SimpleNamespace(image_name='view')], 3.)
        model.training_setup(_training_arguments(1000))
        with torch.no_grad():
            model._scaling[:] = torch.tensor([.09, .09, .001], device='cuda').log()
            model._scaling[0] = torch.tensor([1., 1., .001], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._opacity.fill_(10)
            model._opacity[0] = 2
            model._features_dc[0].fill_((.05 - .5) / .28209479177387814)
        allocation = CaptureAllocation(model)
        coverage = torch.zeros((1, 48, 64), device='cuda')
        coverage[:, :, 34:] = 1
        for pose_id, offset in enumerate((0., .02, -.02)):
            camera = SimpleNamespace(index=0, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
                rotation_rows=np.eye(3), translation=np.array([-offset, 0., 0.]),
                center_training_meters=np.array([offset, 0., 0.]))
            camera = _build_render_cameras(SimpleNamespace(cameras=[camera]), 3., torch)[0]
            predicted = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True,
                attribution_mask=(coverage == 0).float())
            target = SimpleNamespace(coverage=coverage, color=predicted['render'].detach() * coverage,
                inverse_depth=.5 * coverage, normal=torch.cat((torch.zeros_like(coverage), torch.zeros_like(coverage), -coverage)))
            code = torch.zeros((len(positions), 3), device='cuda')
            code[0] = 1
            diagnostic = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), override_color=code)['render'][0]
            independent = diagnostic[coverage[0] == 0].sum() / diagnostic.sum()
            measured = predicted['attribution']['free_space_fraction'][0]
            self.assertLess(float(measured), .2, 'Foreground occlusion must not turn real foreground contribution into a donor')
            self.assertAlmostEqual(float(independent), float(measured), places=5)
            allocation.observe(model, predicted, target, camera, pose_id)
        plan = allocation.plan(model, 1000, 'allocation', len(positions), len(positions) + 10)
        self.assertNotIn(0, plan.prune.tolist())

    def test_geometry_supported_covariance_growth_with_spill_has_a_soft_corrective_gradient(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.scene_training import capture_scale_prior
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments
        model = self.make_model()
        with torch.no_grad():
            model._xyz[:, :2] -= .1
            model._xyz[:, 2] = 2
            model._scaling[:] = torch.tensor([.03, .03, .003], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._opacity.fill_(3)
        allocation = CaptureAllocation(model)
        for pose, offset in enumerate((0., .02, -.02)):
            camera = SimpleNamespace(index=0, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
                rotation_rows=np.eye(3), translation=np.array([-offset, 0., 0.]),
                center_training_meters=np.array([offset, 0., 0.]))
            camera = _build_render_cameras(SimpleNamespace(cameras=[camera]), 3., torch)[0]
            with torch.no_grad():
                model._scaling[0] = allocation.reference_log_scales[0]
            reference = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True)
            target = SimpleNamespace(color=reference['render'].detach(), coverage=reference['alpha'].detach(),
                inverse_depth=reference['inverse_depth_moment'].detach(), normal=reference['normal_moment'].detach())
            with torch.no_grad():
                model._scaling[0] += np.log(8)
            predicted = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True,
                attribution_mask=(target.coverage == 0).float())
            allocation.observe(model, predicted, target, camera, pose)
        penalty = capture_scale_prior(model, allocation.scale_evidence(), torch)
        self.assertGreater(float(penalty), 0)
        penalty.backward()
        self.assertGreater(float(model._scaling.grad[0].sum()), 0,
            'Persistent spill must oppose covariance growth even when projected centers fit the surface')
        with torch.no_grad():
            model._scaling[0] = allocation.reference_log_scales[0]
        self.assertEqual(0, float(capture_scale_prior(model, allocation.scale_evidence(), torch)))

    def test_two_tangent_split_generations_do_not_invent_optimizer_scale_growth(self):
        from gosmos_trainer.capture_density import CaptureAllocation, CaptureMutationPlan, CaptureScaleEvidence
        from gosmos_trainer.scene_training import capture_scale_prior
        model = self.make_model()
        allocation = CaptureAllocation(model)
        for update in (400, 800):
            split = torch.tensor([len(model.get_xyz) - 1], device='cuda')
            plan = CaptureMutationPlan(split, split[:0], 0, {})
            allocation.apply(model, plan, update, 64, 80)
        evidence = CaptureScaleEvidence(allocation.state_dict()['reference_log_scales'],
            torch.ones(len(model.get_xyz), device='cuda'))
        self.assertEqual(0, float(capture_scale_prior(model, evidence, torch)),
            'Unchanged axes must retain their captured reference after tangent splits')

    def test_occluded_center_does_not_hide_actual_spill_of_a_supported_surface(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.scene_training import capture_scale_prior
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments
        model = self.make_model()
        with torch.no_grad():
            model._xyz[:, :2] -= .1
            model._xyz[:, 2] = 2
            model._scaling[:] = torch.tensor([.03, .03, .003], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._opacity.fill_(3)
        allocation = CaptureAllocation(model)
        for pose, offset in enumerate((0., .02, -.02)):
            descriptor = SimpleNamespace(index=0, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
                rotation_rows=np.eye(3), translation=np.array([-offset, 0., 0.]),
                center_training_meters=np.array([offset, 0., 0.]))
            camera = _build_render_cameras(SimpleNamespace(cameras=[descriptor]), 2., torch)[0]
            reference = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True)
            target = SimpleNamespace(color=reference['render'].detach(), coverage=reference['alpha'].detach(),
                inverse_depth=reference['inverse_depth_moment'].detach(), normal=reference['normal_moment'].detach())
            if pose == 2:
                target.inverse_depth = target.inverse_depth * 2
                with torch.no_grad():
                    model._scaling[0] += np.log(8)
            predicted = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'),
                geometry_moments=True, attribution_mask=(target.coverage == 0).float())
            allocation.observe(model, predicted, target, camera, pose)
        self.assertGreater(float(capture_scale_prior(model, allocation.scale_evidence(), torch)), 0,
            'A center hidden behind another surface must not suppress its real forward free-space footprint')
        self.assertEqual(0, float(allocation.state['conflict'][0]),
            'Occlusion remains distinct from a front-of-surface depth contradiction')
        restored = CaptureAllocation(model)
        restored.load_state_dict(allocation.state_dict())
        self.assertTrue(torch.equal(allocation.scale_evidence().spill_weights, restored.scale_evidence().spill_weights),
            'Independent spill evidence must survive checkpoint serialization')

    def test_raster_evidence_reallocates_free_space_at_saturation_and_retains_black_thin_surface(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments

        model = self.make_model()
        with torch.no_grad():
            model._xyz[:, :2] -= .1
            model._xyz[:, 2] = 2
            model._xyz[-1, 0] = 2.
            model._xyz[-2, 2] = 3.
            model._scaling[:] = torch.tensor([.025, .015, .001], device='cuda').log()
            model._scaling[0] = torch.tensor([.15, .015, .001], device='cuda').log()
            model._scaling[-1] = torch.tensor([1., 1., .01], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
            model._opacity.fill_(2)
            model._features_dc[:8].fill_(-.5 / .28209479177387814)
        allocation = CaptureAllocation(model)
        for index, offset in enumerate((0., .02, -.02)):
            camera = SimpleNamespace(index=0, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
                rotation_rows=np.eye(3), translation=np.array([-offset, 0., 0.]),
                center_training_meters=np.array([offset, 0., 0.]))
            camera = _build_render_cameras(SimpleNamespace(cameras=[camera]), 2., torch)[0]
            with torch.no_grad():
                model._opacity.fill_(3)
                model._opacity[-1] = -30
                model._opacity[-2] = -30
                with torch.enable_grad():
                    reference = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True)
                model._opacity.fill_(2)
                target = SimpleNamespace(color=reference['render'].clone(), coverage=reference['alpha'].clone(),
                    inverse_depth=reference['inverse_depth_moment'].clone(), normal=reference['normal_moment'].clone())
                with torch.enable_grad():
                    predicted = render(camera, model, _pipeline_arguments(), torch.zeros(3, device='cuda'), geometry_moments=True,
                        attribution_mask=(target.coverage == 0).float())
                allocation.observe(model, predicted, target, camera, index)
            if index == 0:
                initial = allocation.plan(model, 1000, 'allocation', 32, 36)
                self.assertEqual(0, len(initial.split) + len(initial.prune), 'One view cannot authorize topology mutations')
        self.assertEqual(0, float(allocation.state['conflict'][-2]),
            'A Gaussian behind an observed surface is occluded, not a free-space contradiction')
        grace = allocation.plan(model, 100, 'allocation', 32, 36)
        self.assertEqual(0, len(grace.split) + len(grace.prune))
        plan = allocation.plan(model, 1000, 'allocation', 32, 36)
        self.assertIn(31, plan.prune.tolist(), 'Persistent free-space contributor must yield its slot')
        self.assertGreater(len(plan.split), 0, 'A saturated budget must still correct allocation')
        self.assertNotIn(31, plan.split.tolist(), 'Geometric conflict is not demand for more Gaussians')
        self.assertTrue(all(index == 31 for index in plan.prune.tolist()),
            'Black, thin and weak-texture surfaces remain supported regardless of RGB gradient')
        refinement = allocation.plan(model, 1000, 'refinement', 32, 36)
        self.assertEqual(0, len(refinement.split), 'Refinement must give existing children optimization time without creating new ones')
        self.assertIn(31, refinement.prune.tolist(), 'Refinement still corrects persistent free-space conflicts')
        sum(group['params'][0].square().sum() for group in model.optimizer.param_groups).backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        before = model._features_dc.detach().clone()
        moments = model.optimizer.state[model._features_dc]['exp_avg'].clone()
        keep = [index for index in range(32) if index not in plan.prune.tolist() + plan.split.tolist()]
        peak = allocation.apply(model, plan, 1000, 32, 36)
        self.assertEqual(32, len(model.get_xyz))
        self.assertLessEqual(peak, 36)
        self.assertTrue(torch.equal(model._features_dc[:len(keep)], before[keep]))
        migrated = model.optimizer.state[model._features_dc]['exp_avg']
        self.assertTrue(torch.equal(migrated[:len(keep)], moments[keep]))
        self.assertTrue(torch.all(migrated[len(keep):] == 0))
        self.assertEqual(len(model.get_xyz), len(allocation.ids))
        import tempfile
        from pathlib import Path
        from gosmos_trainer.scene_training import _save, _restore
        from gosmos_trainer.training import _training_arguments
        compatibility = dict(fixed_updates=1000, budget=dict(target=32, peak=36))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'mutated.pt'
            _save(path, model, 1000, compatibility, .1, torch, dict(allocation=allocation.state_dict()))
            restored = self.make_model()
            runtime = {}
            _restore(path, restored, _training_arguments(1000), compatibility, torch, runtime)
            self.assertTrue(torch.equal(model.get_xyz, restored.get_xyz))
            self.assertTrue(torch.equal(migrated, restored.optimizer.state[restored._features_dc]['exp_avg']))
            recovered = CaptureAllocation(restored)
            recovered.load_state_dict(runtime['allocation'])
            self.assertTrue(torch.equal(allocation.ids, recovered.ids))
