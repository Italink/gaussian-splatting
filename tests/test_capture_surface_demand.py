import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import test_capture_density as density_fixture


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for surface demand integration')
class CaptureSurfaceDemandTests(unittest.TestCase):
    def test_quantized_far_plane_is_supported_through_every_target_cache_path(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.dataset import ViewRecord, _decode_view, _decode_packed_view
        from gosmos_trainer.training import _TrainingTargetCache, _move_target, _build_render_cameras
        from test_capture_camera_sampling import write_png
        model,_,_=self.fixture()
        with torch.no_grad():
            model._xyz[:,2]=312.5
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            coverage=np.full((48,64,1),65535,dtype=np.uint16)
            color=np.zeros((48,64,4),dtype=np.uint16)
            color[:,:,3]=65535
            geometry=np.zeros((48,64,4),dtype=np.uint16)
            geometry[:,:,:2]=32768
            geometry[:,:,3]=419
            for name,pixels in (('coverage',coverage),('color',color),('geometry',geometry)):
                write_png(root/(name+'.png'),pixels)
            descriptors=tuple(SimpleNamespace(index=index,width=64,height=48,fx=48.,fy=48.,cx=32.,cy=24.,
                rotation_rows=np.eye(3),translation=np.array([-index*.02,0.,0.]),
                center_training_meters=np.array([index*.02,0.,0.])) for index in range(2))
            class QuantizedDataset:
                cameras=descriptors
                def load_view(self,index):
                    record=ViewRecord(index,'color.png','coverage.png','geometry.png',.5,'train')
                    return _decode_view(root,record,descriptors[index],64,48)
                def load_packed_view(self,index):
                    record=ViewRecord(index,'color.png','coverage.png','geometry.png',.5,'train')
                    return _decode_packed_view(root,record,descriptors[index],64,48,validate=True)
            dataset=QuantizedDataset()
            cameras=_build_render_cameras(dataset,500.,torch)
            for label,device,budget in (('packed','cuda',0),('cpu','cpu',0),('gpu','cuda',1024**3)):
                with self.subTest(cache=label):
                    cache=_TrainingTargetCache(dataset,(0,1),torch,device,gpu_budget_bytes=budget)
                    targets=SimpleNamespace(get=lambda index: _move_target(cache.get(index),'cuda'))
                    allocation=CaptureAllocation(model)
                    self.observe_fixture(allocation,model,cameras,targets)
                    self.assertEqual(int(allocation.state['geometry_support'].sum()),64,
                        'PNG16 code 419 with scale .5 must retain the exact z312.5m plane')
                    plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
                    self.assertEqual(len(plan.prune),0)

    def test_fully_covered_strokes_request_subtile_surface_detail(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model, cameras, _ = self.fixture(offsets=(0., 4 * 2 / 48))
        model.xyz_gradient_accum.zero_()
        targets_by_view = []
        for i, camera in enumerate(cameras):
            coverage = torch.ones((1, 48, 64), device='cuda')
            column = torch.arange(64, device='cuda') + 4 * i
            color = (.5 + .06 * torch.where((column % 4) < 2, -1., 1.)).view(1, 1, 64).expand(3, 48, 64)
            targets_by_view.append(SimpleNamespace(color=color, coverage=coverage,
                inverse_depth=coverage*.5, normal=torch.cat((coverage*0, coverage*0, -coverage))))
        targets = SimpleNamespace(get=targets_by_view.__getitem__)
        allocation = CaptureAllocation(model, dict(maximum_round_growth_fraction=1.),
                                       cameras=cameras, targets=targets, pose_ids={0: 0, 1: 1})
        prediction = dict(alpha=torch.ones_like(targets.get(0).coverage),
                          render=torch.full_like(targets.get(0).color, .5))
        one_pose = CaptureAllocation(model, cameras=cameras, targets=targets, pose_ids={0: 0})
        one_pose.surface.observe(prediction, targets.get(0), cameras[0])
        self.assertIsNone(one_pose.plan(model, 1000, 'allocation', float('inf'), float('inf')).surface,
            'A stroke alone cannot bypass two distinct captured poses')
        for index, camera in enumerate(cameras):
            allocation.surface.observe(prediction, targets.get(index), camera)
        plan = allocation.plan(model, 1000, 'allocation', float('inf'), float('inf'))
        self.assertIsNotNone(plan.surface, 'An opaque, low-RGB-error stroke still needs fine surface capacity')
        self.assertGreater(len(plan.surface['xyz']), 16,
            'A billboard can require multiple independent placements within a coarse Coverage tile')
        self.assertTrue(torch.allclose(plan.surface['xyz'][:, 2], torch.full_like(plan.surface['xyz'][:, 2], 2.)))
        self.assertLessEqual(float(plan.surface['scale'].max()), 2 / 48 + 1e-6,
            'Texture detail must not inherit the broad planar Coverage footprint')

    def test_fine_strokes_use_an_overlapping_capture_not_an_unrelated_recent_view(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model, cameras, _ = self.fixture(offsets=(0., 4 * 2 / 48, 2.))
        model.xyz_gradient_accum.zero_()
        views = []
        for i in range(3):
            coverage = torch.full((1, 48, 64), float(i < 2), device='cuda')
            column = torch.arange(64, device='cuda') + 4 * i
            color = (.5 + .06 * torch.where((column % 4) < 2, -1., 1.)).view(1, 1, 64).expand(3, 48, 64)
            views.append(SimpleNamespace(color=color*coverage, coverage=coverage,
                inverse_depth=coverage*.5, normal=torch.cat((coverage*0, coverage*0, -coverage))))
        targets = SimpleNamespace(get=views.__getitem__)
        allocation = CaptureAllocation(model, cameras=cameras, targets=targets, pose_ids={0: 0, 1: 1, 2: 2})
        for i in (0, 2):
            allocation.surface.observe(dict(alpha=views[i].coverage, render=torch.full_like(views[i].color, .5)),
                                       views[i], cameras[i])
        plan = allocation.plan(model, 1000, 'allocation', float('inf'), float('inf'))
        self.assertIsNotNone(plan.surface,
            'Capture depth already available in an overlap witness remains valid even if not recently sampled by SGD')
        self.assertGreater(len(plan.surface['xyz']), 0)

    def test_detail_can_use_a_witness_beyond_four_nearby_nonoverlapping_captures(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        from gosmos_trainer.training import _build_render_cameras

        offsets = (0., .08, .10, .12, .14, -.55)
        cameras = _build_render_cameras(SimpleNamespace(cameras=tuple(
            SimpleNamespace(index=i, width=64, height=48, fx=focal, fy=focal, cx=32., cy=24.,
                            rotation_rows=np.eye(3), translation=np.array([-x, 0., 0.]),
                            center_training_meters=np.array([x, 0., 0.]))
            for i, (x, focal) in enumerate(zip(offsets, (48., 800., 800., 800., 800., 48.)))
        )), 2., torch)
        coverage = torch.ones((1, 48, 64), device='cuda')
        strokes = torch.full((3, 48, 64), .5, device='cuda')
        strokes[:, :, 8:24:2] = .35
        captured = tuple(SimpleNamespace(
            color=strokes, coverage=coverage, inverse_depth=coverage*.5,
            normal=torch.cat((coverage*0, coverage*0, -coverage))
        ) for _ in cameras)
        targets = SimpleNamespace(get=captured.__getitem__)
        pose_ids = {i: i for i in range(len(cameras))}
        demand = CaptureSurfaceDemand(cameras, targets, pose_ids, CAPTURE_DENSITY_CONFIG)
        demand.observe(dict(alpha=coverage, render=torch.full_like(strokes, .5)), captured[0], cameras[0])

        proposal = demand.propose(64)
        self.assertIsNotNone(proposal, 'Nearby cameras looking elsewhere must not use up the witness budget')
        self.assertTrue((proposal['detail_residual'] > 0).all())
        self.assertTrue((proposal['xyz'][:, 0] < -.25).all(), 'Only the captured left-hand strokes request detail')
        captured[-1].inverse_depth = coverage
        self.assertIsNone(demand.propose(64), 'Projecting onto an occluder cannot establish geometry support')

    def test_broad_frusta_behind_occluders_do_not_displace_a_valid_detail_witness(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        from gosmos_trainer.training import _build_render_cameras

        offsets = (0., -.42, .55, .57, .59, .61)
        cameras = _build_render_cameras(SimpleNamespace(cameras=tuple(
            SimpleNamespace(index=i, width=64, height=48, fx=focal, fy=focal, cx=32., cy=24.,
                            rotation_rows=np.eye(3), translation=np.array([-x, 0., 0.]),
                            center_training_meters=np.array([x, 0., 0.]))
            for i, (x, focal) in enumerate(zip(offsets, (48., 250., 22., 22., 22., 22.)))
        )), 2., torch)
        coverage = torch.ones((1, 48, 64), device='cuda')
        strokes = torch.full((3, 48, 64), .5, device='cuda')
        strokes[:, :, 8:24:2] = .35
        frames = tuple(SimpleNamespace(color=strokes, coverage=coverage, inverse_depth=coverage*(.5 if i<2 else 1.),
                                       normal=torch.cat((coverage*0, coverage*0, -coverage)))
                       for i in range(len(cameras)))
        demand = CaptureSurfaceDemand(cameras, SimpleNamespace(get=frames.__getitem__),
                                      {i:i for i in range(len(cameras))}, CAPTURE_DENSITY_CONFIG)
        demand.observe(dict(alpha=coverage, render=torch.full_like(strokes, .5)), frames[0], cameras[0])

        proposal = demand.propose(64)
        self.assertIsNotNone(proposal, 'A narrower valid witness is not replaceable by broad occluded projections')
        self.assertTrue((proposal['xyz'][:, 0] < -.25).all())

    def test_depth_bounds_include_coverage_and_inverse_depth_quantization(self):
        from gosmos_trainer.capture_surface_demand import depth_support_bounds
        target=SimpleNamespace(coverage=torch.ones((1,3,3),device='cuda'),
            inverse_depth=torch.full((1,3,3),65534*.5/65535,device='cuda'),
            coverage_quantum=1/65535,inverse_depth_quantum=.5/65535)
        lower,upper=depth_support_bounds(target,0)
        self.assertLessEqual(float(lower.max()),.4999998)
        self.assertGreaterEqual(float(upper.min()),.4999998,
            'Both rounded moments bound the conditional inverse depth')

    def test_distant_coarse_detail_does_not_merge_independent_near_coverage_cells(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        _,cameras,targets=self.fixture()
        target=targets.get(0)
        target.coverage.fill_(1)
        target.inverse_depth.fill_(.5)
        target.inverse_depth[:,:,16:]=.05
        target.normal.copy_(torch.cat((target.coverage*0,target.coverage*0,-target.coverage)))
        target.color.fill_(.8)
        target.color[:,:,:16]=0
        alpha=torch.ones_like(target.coverage)
        alpha[:,:,:16]=0
        demand=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},dict(CAPTURE_DENSITY_CONFIG,surface_tile_pixels=8))
        for camera in cameras:
            demand.observe(dict(alpha=alpha,render=torch.zeros_like(target.color)),target,camera)
        proposal=demand.propose(8192)
        self.assertIsNotNone(proposal)
        self.assertGreaterEqual(int((proposal['xyz'][:,2]<3).sum()),6,
            'Large distant footprints cannot erase independent nearby coverage demands')

    def test_close_occluded_layer_does_not_become_front_surface_support(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        with torch.no_grad():
            model._xyz[:,2]=2.1
        allocation=CaptureAllocation(model)
        self.observe_fixture(allocation,model,cameras,targets)
        self.assertEqual(int(allocation.state['geometry_support'].sum()),0,
            'A nearby layer behind an opaque captured surface is occluded evidence')
        plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertEqual(len(plan.prune),0,'Occlusion must not turn a valid hidden layer into a donor')

    def test_close_front_depth_conflict_requires_two_poses_before_reallocation(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        from gaussian_renderer import render
        from gosmos_trainer.training import _pipeline_arguments
        model,cameras,targets=self.fixture()
        with torch.no_grad():
            model._xyz[:,2]=1.9
        allocation=CaptureAllocation(model)
        for index,camera in enumerate(cameras):
            target=targets.get(index)
            predicted=render(camera,model,_pipeline_arguments(),torch.zeros(3,device='cuda'),geometry_moments=True,
                attribution_mask=(target.coverage==0).float())
            allocation.observe(model,predicted,target,camera,index)
            plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
            if index==0:
                self.assertEqual(len(plan.prune),0)
        self.assertGreater(len(plan.prune),0,
            'Persistent front-of-surface geometry error must not be mistaken for valid support')

    def test_missing_black_coverage_survives_a_per_camera_candidate_limit(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        _,cameras,targets=self.fixture()
        target=targets.get(0)
        target.coverage.fill_(1)
        target.inverse_depth.fill_(.5)
        target.normal.copy_(torch.cat((target.coverage*0,target.coverage*0,-target.coverage)))
        target.color.fill_(.8)
        target.color[:,24:32,40:48]=0
        alpha=torch.ones_like(target.coverage)
        alpha[:,24:32,40:48]=0
        prediction=dict(alpha=alpha,render=torch.zeros_like(target.color))
        demand=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},
            dict(CAPTURE_DENSITY_CONFIG,surface_samples_per_view=1))
        for camera in cameras:
            demand.observe(prediction,target,camera)
        proposal=demand.propose(8)
        self.assertIsNotNone(proposal)
        self.assertTrue((proposal['color'].norm(dim=1)==0).any(),
            'Covered bright residuals must not consume the only source slot ahead of a black coverage hole')

    def test_scene_extent_learning_rate_does_not_amplify_a_small_surface_depth_error(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.scene_training import capture_optimizer_step
        from gosmos_trainer.training import _pipeline_arguments, _training_arguments
        model,cameras,targets=self.fixture()
        model.spatial_lr_scale=313.744995117188
        model.training_setup(_training_arguments(7000))
        model.update_learning_rate(1)
        allocation=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        with torch.no_grad():
            model._xyz[:,2]+=.001
        before=float((model.get_xyz[:,2]-2).abs().mean())
        predicted=render(cameras[0],model,_pipeline_arguments(),torch.zeros(3,device='cuda'),geometry_moments=True)
        valid=predicted['alpha'].detach()>.01
        conditional=predicted['inverse_depth_moment']/predicted['alpha'].clamp_min(1e-8)
        (conditional[valid]-.5).abs().mean().backward()
        capture_optimizer_step(model,allocation.scale_evidence(),torch)
        after=float((model.get_xyz[:,2]-2).abs().mean())
        self.assertLess(after,before,'A depth correction must not turn a 1mm error into a scene-scale Adam jump')
        self.assertGreater(float(model.optimizer.state[model._xyz]['step']),0)

    def test_surface_only_demand_reports_a_saturated_finite_budget(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        model.xyz_gradient_accum.zero_()
        allocation=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        self.assertIsNotNone(allocation.surface.propose(64))
        plan=allocation.plan(model,1000,'allocation',32,36)
        self.assertIsNone(plan.surface)
        self.assertGreater(plan.unmet,0,'A missing surface remains demand even without an existing Gaussian gradient')
        self.assertGreater(plan.reason_counts['budget_limited_demand'],0)

    def test_unbounded_refinement_demand_is_phase_limited_not_budget_saturation(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        allocation=CaptureAllocation(model,dict(surface_coverage_deficit=2.,surface_rgb_residual=2.),
            cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        plan=allocation.plan(model,1000,'refinement',float('inf'),float('inf'))
        self.assertGreater(plan.unmet,0)
        self.assertEqual(0,plan.reason_counts['budget_limited_demand'])
        self.assertEqual(plan.unmet,plan.reason_counts['phase_limited_demand'])

    def test_recent_black_coverage_demand_is_not_locked_out_by_stale_bright_residuals(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        _,cameras,base_targets=self.fixture(offsets=(0.,1.))
        target=base_targets.get(0)
        bright=SimpleNamespace(**vars(target),)
        black=SimpleNamespace(**vars(target),)
        bright.color=torch.ones_like(target.color)*target.coverage
        black.color=torch.zeros_like(target.color)
        targets=SimpleNamespace(get=lambda index: bright if index==0 else black)
        config=dict(CAPTURE_DENSITY_CONFIG,maximum_surface_candidates=2)
        demand=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},config)
        for index,camera in enumerate(cameras):
            prediction=dict(alpha=torch.zeros_like(target.coverage),render=torch.zeros_like(target.color))
            demand.observe(prediction,targets.get(index),camera)
        proposal=demand.propose(2)
        self.assertIsNotNone(proposal,'Old high residuals cannot permanently occupy the bounded demand window')
        self.assertTrue((proposal['color'].norm(dim=1)==0).any(),
            'A new black surface must retain its coverage allocation opportunity')

    def test_surface_seed_footprint_matches_valid_patch_and_stays_small_on_thin_content(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        _,cameras,targets=self.fixture()
        target=targets.get(0)
        target.coverage.fill_(1)
        target.inverse_depth.fill_(.5)
        target.normal.copy_(torch.cat((target.coverage*0,target.coverage*0,-target.coverage)))
        demand=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},dict(CAPTURE_DENSITY_CONFIG))
        prediction=dict(alpha=torch.zeros_like(target.coverage),render=target.color)
        for camera in cameras:
            demand.observe(prediction,target,camera)
        proposal=demand.propose(64)
        self.assertIsNotNone(proposal)
        self.assertGreater(float(proposal['scale'].max()),.125,
            'A broad, verified plane needs a footprint consistent with a 16-pixel candidate stratum')
        self.assertLess(float(proposal['normal_scale'].max()),.01,
            'Surface-normal thickness must not grow with the tangent footprint')
        target.coverage.zero_()
        target.coverage[:,8:40,31:34]=1
        target.inverse_depth.copy_(target.coverage*.5)
        target.normal.copy_(torch.cat((target.coverage*0,target.coverage*0,-target.coverage)))
        thin=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},dict(CAPTURE_DENSITY_CONFIG))
        for camera in cameras:
            thin.observe(prediction,target,camera)
        proposal=thin.propose(64)
        self.assertIsNotNone(proposal)
        self.assertLessEqual(float(proposal['scale'].max()),2/48,
            'A thin source strip must not inherit the broad-plane footprint')

    def test_surface_sampling_cadence_cannot_starve_alternating_cameras(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand
        _,cameras,targets=self.fixture()
        demand=CaptureSurfaceDemand(cameras,targets,{0:0,1:1},dict(CAPTURE_DENSITY_CONFIG))
        target=targets.get(0)
        for step in range(20):
            index=step%2
            prediction=dict(alpha=target.coverage if index==0 else torch.zeros_like(target.coverage),
                render=target.color)
            demand.observe(prediction,target,cameras[index])
        proposal=demand.propose(64)
        self.assertIsNotNone(proposal,
            'A camera with missing surface cannot be skipped by a global periodic evidence cadence')
        self.assertGreater(len(proposal['xyz']),0)

    def test_detail_waits_for_allocation_across_unrelated_empty_observations(self):
        from gosmos_trainer.capture_density import CAPTURE_DENSITY_CONFIG
        from gosmos_trainer.capture_surface_demand import CaptureSurfaceDemand

        _, cameras, _ = self.fixture(offsets=tuple(i*.02 for i in range(10)))
        coverage = torch.ones((1, 48, 64), device='cuda')
        strokes = torch.full((3, 48, 64), .5, device='cuda')
        strokes[:, :, 8:24:2] = .35
        target = SimpleNamespace(color=strokes, coverage=coverage, inverse_depth=coverage*.5,
                                 normal=torch.cat((coverage*0, coverage*0, -coverage)))
        demand = CaptureSurfaceDemand(cameras, SimpleNamespace(get=lambda _:target),
                                      {i:i for i in range(len(cameras))}, CAPTURE_DENSITY_CONFIG)
        demand.observe(dict(alpha=coverage, render=torch.full_like(strokes, .5)), target, cameras[0])
        for camera in cameras[1:]:
            demand.observe(dict(alpha=coverage, render=strokes), target, camera)

        proposal = demand.propose(64)
        self.assertIsNotNone(proposal, 'Other views without Surface Demand cannot evict pending detail')
        self.assertTrue((proposal['origin_view'] == cameras[0].uid).all())
        demand.consume()
        self.assertIsNone(demand.propose(64), 'A completed allocation must not replay the same pending detail')

    def test_bounded_pending_owners_keep_a_review_slot_until_allocation_even_at_finite_budget(self):
        from gosmos_trainer.capture_density import CaptureAllocation

        model, cameras, _ = self.fixture(offsets=(0., .02, .04, .06))
        coverage = torch.ones((1, 48, 64), device='cuda')
        frames = []
        for index in range(len(cameras)):
            color = torch.full((3, 48, 64), .5, device='cuda')
            column = 8 + 12*index
            color[:, :, column:column+3] = .35
            frames.append(SimpleNamespace(color=color, coverage=coverage, inverse_depth=coverage*.5,
                                          normal=torch.cat((coverage*0, coverage*0, -coverage))))
        allocation = CaptureAllocation(model, dict(maximum_surface_candidates=3), cameras=cameras,
                                       targets=SimpleNamespace(get=frames.__getitem__),
                                       pose_ids={i:i for i in range(len(cameras))})
        for index, camera in enumerate(cameras):
            allocation.surface.observe(dict(alpha=coverage, render=torch.full_like(frames[index].color, .5)),
                                       frames[index], camera)
        accepted = allocation.surface.propose(16)
        self.assertIsNotNone(accepted)
        self.assertCountEqual(accepted['origin_view'].tolist(), [0, 1, 2])

        count = len(model.get_xyz)
        plan = allocation.plan(model, 1000, 'allocation', count, count)
        self.assertIsNone(plan.surface)
        self.assertEqual(plan.reason_counts['surface_admission_limited_observations'], 1)
        self.assertEqual(plan.reason_counts['budget_limited_demand'], 3)
        allocation.apply(model, plan, 1000, count, count)
        self.assertEqual(len(model.get_xyz), count)
        self.assertIsNone(allocation.surface.propose(16), 'Reviewed demands must not replay a saturated cycle')

    def test_partial_coverage_does_not_turn_a_close_layer_into_an_occlusion_donor(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        target=targets.get(0)
        target.coverage*=.75
        target.inverse_depth*=.75
        target.normal*=.75
        with torch.no_grad():
            model._xyz[:,2]=2.1
        mixture=CaptureAllocation(model)
        self.observe_fixture(mixture,model,cameras,targets)
        self.assertTrue(torch.all(mixture.state['support']>=2))
        plan=mixture.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertEqual(len(plan.prune),0,'Partial coverage remains uncertainty rather than an opaque occluder')

    def observe_fixture(self, allocation, model, cameras, targets):
        from gaussian_renderer import render
        from gosmos_trainer.training import _pipeline_arguments
        for index,camera in enumerate(cameras):
            rendered=render(camera,model,_pipeline_arguments(),torch.zeros(3,device='cuda'),geometry_moments=True,
                attribution_mask=(targets.get(index).coverage==0).float())
            allocation.observe(model,rendered,targets.get(index),camera,index)

    def test_surface_reseed_reuses_a_conflicting_slot_at_a_finite_budget(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        with torch.no_grad():
            model._xyz[-1,0]=1.2
            model._opacity[-1]=3
        allocation=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        plan=allocation.plan(model,1000,'allocation',32,36)
        self.assertIn(31,plan.prune.tolist())
        self.assertIsNotNone(plan.surface)
        self.assertEqual(1,len(plan.surface['xyz']))
        allocation.apply(model,plan,1000,32,36)
        self.assertEqual(32,len(model.get_xyz))

    def test_missing_depth_cannot_create_surface_seeds(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        targets.get(0).inverse_depth.zero_()
        allocation=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        self.assertIsNone(allocation.plan(model,1000,'allocation',float('inf'),float('inf')).surface)

    def test_pending_surface_demand_survives_checkpoint_and_rejects_invalid_history(self):
        import io
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        allocation=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        self.observe_fixture(allocation,model,cameras,targets)
        stream=io.BytesIO()
        torch.save(allocation.state_dict(),stream)
        stream.seek(0)
        value=torch.load(stream,weights_only=False)
        restored=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        restored.load_state_dict(value)
        left=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
        right=restored.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertTrue(torch.equal(left.surface['xyz'],right.surface['xyz']))
        self.assertTrue(torch.equal(left.clone,right.clone))
        value['surface']['recent_views']=[0,0]
        with self.assertRaises(ValueError):
            restored.load_state_dict(value)

    def test_tiny_absolute_spill_does_not_have_the_same_scale_pressure_as_large_spill(self):
        from gosmos_trainer.capture_density import CaptureScaleEvidence
        from gosmos_trainer.scene_training import capture_scale_prior
        model,_,_ = self.fixture()
        reference = model._scaling.detach().clone()
        with torch.no_grad():
            model._scaling += np.log(4)
        tiny = capture_scale_prior(model,CaptureScaleEvidence(reference,torch.full((32,),1e-6,device='cuda')),torch)
        large = capture_scale_prior(model,CaptureScaleEvidence(reference,torch.full((32,),.1,device='cuda')),torch)
        self.assertLess(float(tiny),float(large)*.1)

    def test_small_supported_gaussians_clone_without_removing_the_parent(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _pipeline_arguments
        model,cameras,targets = self.fixture()
        allocation = CaptureAllocation(model,dict(surface_coverage_deficit=2.,surface_rgb_residual=2.),
            cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        for index,camera in enumerate(cameras):
            rendered=render(camera,model,_pipeline_arguments(),torch.zeros(3,device='cuda'),geometry_moments=True,
                attribution_mask=(targets.get(index).coverage==0).float())
            allocation.observe(model,rendered,targets.get(index),camera,index)
        plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertGreater(len(plan.clone),0)
        self.assertEqual(len(plan.split),0)
        cloned_parent_ids=set(allocation.ids[plan.clone].tolist())
        before=model.get_xyz.detach().clone()
        allocation.apply(model,plan,1000,float('inf'),float('inf'))
        self.assertTrue(torch.equal(model.get_xyz[:len(before)],before))
        self.assertEqual(len(model.get_xyz),len(before)+len(plan.clone))
        model.xyz_gradient_accum.fill_(.002)
        model.denom.fill_(1)
        self.observe_fixture(allocation,model,cameras,targets)
        cooldown=allocation.plan(model,1100,'allocation',float('inf'),float('inf'))
        self.assertTrue(cloned_parent_ids.isdisjoint(allocation.ids[cooldown.clone].tolist()),
            'A preserved parent must respect mutation cooldown')

    def test_mutation_revalidates_the_parent_witnesses_after_unrelated_draws(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _pipeline_arguments
        from gaussian_renderer import render

        offsets = (0., .02, *[float(n) for n in range(5, 13)])
        pose_ids = {i: i for i in range(len(offsets))}
        for kind, split_radius in (('split', 2.), ('clone', 100.)):
            with self.subTest(kind=kind):
                model, cameras, common = self.fixture(offsets=offsets)
                captures = [SimpleNamespace(**vars(common.get(i))) for i in range(len(cameras))]
                targets = SimpleNamespace(get=captures.__getitem__)
                config = dict(minimum_split_radius=split_radius, surface_coverage_deficit=2.,
                              surface_rgb_residual=2., surface_edge_deficit=2.)
                allocation = CaptureAllocation(model, config, cameras=cameras, targets=targets, pose_ids=pose_ids)
                pipe, background = _pipeline_arguments(), torch.zeros(3, device='cuda')

                def observe(i):
                    target = targets.get(i)
                    prediction = render(cameras[i], model, pipe, background, geometry_moments=True,
                                        attribution_mask=(target.coverage == 0).float())
                    allocation.observe(model, prediction, target, cameras[i], pose_ids[i])

                observe(0)
                observe(1)
                baseline = allocation.plan(model, 1000, 'allocation', float('inf'), float('inf'))
                self.assertGreater(len(getattr(baseline, kind)), 0, 'Both early captures support the new positions')
                for i in range(2, len(cameras)):
                    observe(i)
                restored = CaptureAllocation(model, config, cameras=cameras, targets=targets, pose_ids=pose_ids)
                restored.load_state_dict(allocation.state_dict())
                after = restored.plan(model, 1000, 'allocation', float('inf'), float('inf'))
                self.assertEqual(getattr(baseline, kind).tolist(), getattr(after, kind).tolist(),
                    'Unrelated draws must not hide independently captured child geometry')
                captures[1].inverse_depth = captures[1].coverage
                occluded = restored.plan(model, 1000, 'allocation', float('inf'), float('inf'))
                self.assertEqual(0, len(occluded.split) + len(occluded.clone),
                    'Historical support for the parent does not certify a child behind the first hit')

    def test_same_capture_center_does_not_count_twice_when_orientation_changes(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _build_render_cameras, _pipeline_arguments

        model, _, targets = self.fixture()
        origin = np.array([100.123456, 33.123456, 45.123456])
        with torch.no_grad():
            model._xyz.add_(torch.as_tensor(origin,dtype=torch.float32,device='cuda'))
        descriptors = []
        for i, (angle, offset) in enumerate(((0., 0.), (.21, 0.), (0., .02))):
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            center = origin + np.array([offset,0.,0.])
            descriptors.append(SimpleNamespace(index=i,width=64,height=48,fx=48.,fy=48.,cx=32.,cy=24.,
                rotation_rows=rotation,translation=-rotation@center,center_training_meters=center))
        cameras = _build_render_cameras(SimpleNamespace(cameras=descriptors), 2., torch)
        allocation = CaptureAllocation(model,dict(minimum_split_radius=2., surface_coverage_deficit=2.,
            surface_rgb_residual=2., surface_edge_deficit=2.),cameras=cameras,targets=targets,pose_ids={i:i for i in range(3)})
        pipe, background = _pipeline_arguments(), torch.zeros(3, device='cuda')

        def observe(index):
            target = targets.get(index)
            frame = render(cameras[index],model,pipe,background,geometry_moments=True,
                           attribution_mask=(target.coverage == 0).float())
            allocation.observe(model,frame,target,cameras[index],index)

        observe(0)
        observe(1)
        self.assertGreater(int((allocation.state['geometry_support'] >= 2).sum()),0,'The rolled views both saw the plane')
        same_center = allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertEqual(len(same_center.split),0,'Float32 inverse drift cannot create a second physical witness center')
        observe(2)
        distinct_centers = allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
        self.assertGreater(len(distinct_centers.split),0,'A second native capture center may certify the child geometry')

    def test_clone_cannot_step_from_a_supported_center_into_background(self):
        from gosmos_trainer.capture_density import CaptureAllocation
        model,cameras,targets=self.fixture()
        target=targets.get(0)
        target.coverage[:,:,32:]=0
        target.inverse_depth.copy_(target.coverage*.5)
        target.normal.copy_(torch.cat((target.coverage*0,target.coverage*0,-target.coverage)))
        with torch.no_grad():
            model._xyz[:,0]=-.02
            model._scaling[:]=torch.tensor([.03,.015,.002],device='cuda').log()
        for minimum_split_radius in (6.,2.):
            with self.subTest(minimum_split_radius=minimum_split_radius):
                allocation=CaptureAllocation(model,dict(surface_coverage_deficit=2.,surface_rgb_residual=2.,
                    minimum_split_radius=minimum_split_radius),cameras=cameras,targets=targets,pose_ids={0:0,1:1})
                self.observe_fixture(allocation,model,cameras,targets)
                self.assertGreater(int((allocation.state['geometry_support']>=2).sum()),0)
                plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
                self.assertEqual(0,len(plan.clone)+len(plan.split),
                    'New tangent positions need their own independent depth/coverage validation')

    def fixture(self,offsets=(0.,.02)):
        from gosmos_trainer.training import _build_render_cameras
        model = density_fixture.CaptureDensityTests().make_model()
        with torch.no_grad():
            model._xyz[:, 0] -= .65
            model._xyz[:, 1] -= .1
            model._xyz[:, 2] = 2
            model._scaling[:] = torch.tensor([.025, .025, .002], device='cuda').log()
            model._rotation.zero_()
            model._rotation[:, 0] = 1
        descriptors = [SimpleNamespace(index=index, width=64, height=48, fx=48., fy=48., cx=32., cy=24.,
            rotation_rows=np.eye(3), translation=np.array([-offset, 0., 0.]),
            center_training_meters=np.array([offset, 0., 0.])) for index,offset in enumerate(offsets)]
        cameras = _build_render_cameras(SimpleNamespace(cameras=descriptors), 2., torch)
        coverage = torch.zeros((1,48,64), device='cuda')
        coverage[:,8:40,12:52] = 1
        target = SimpleNamespace(color=torch.zeros((3,48,64), device='cuda'), coverage=coverage,
            inverse_depth=coverage*.5, normal=torch.cat((coverage*0,coverage*0,-coverage)))
        targets = SimpleNamespace(get=lambda index: target)
        return model,cameras,targets

    def test_uncovered_black_surface_can_reseed_without_a_gaussian_center(self):
        from gaussian_renderer import render
        from gosmos_trainer.capture_density import CaptureAllocation
        from gosmos_trainer.training import _pipeline_arguments
        model,cameras,targets = self.fixture()
        allocation = CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        for index,camera in enumerate(cameras):
            rendered=render(camera,model,_pipeline_arguments(),torch.zeros(3,device='cuda'),geometry_moments=True,
                attribution_mask=(targets.get(index).coverage==0).float())
            allocation.observe(model,rendered,targets.get(index),camera,index)
            plan=allocation.plan(model,1000,'allocation',float('inf'),float('inf'))
            if index==0:
                self.assertIsNone(plan.surface, 'A single pose cannot authorize surface reseeding')
        self.assertIsNotNone(plan.surface)
        self.assertGreater(len(plan.surface['xyz']),0)
        self.assertTrue((plan.surface['xyz'][:,0]>.3).any(), 'Missing surface must be discovered beyond existing centers')
        self.assertTrue(torch.allclose(plan.surface['xyz'][:,2],torch.full_like(plan.surface['xyz'][:,2],2),atol=1e-5))
        before=len(model.get_xyz)
        allocation.apply(model,plan,1000,float('inf'),float('inf'))
        self.assertGreater(len(model.get_xyz),before)
        self.assertEqual(len(model.get_xyz),len(allocation.ids))
        self.assertTrue(torch.isfinite(model.get_xyz).all())
        restored=CaptureAllocation(model,cameras=cameras,targets=targets,pose_ids={0:0,1:1})
        restored.load_state_dict(allocation.state_dict())
        self.assertEqual(allocation.next_id,restored.next_id)
