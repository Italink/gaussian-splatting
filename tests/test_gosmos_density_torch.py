import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gosmos_trainer.contract import DENSITY_POLICY
from gosmos_trainer.dataset import CandidatePool
from gosmos_trainer.density import (
    CHANNEL_COVERAGE,
    CHANNEL_DEPTH,
    CHANNEL_FREE_SPACE,
    CHANNEL_NORMAL,
    CHANNEL_PRESSURE,
    CHANNEL_RGB,
    CHANNEL_SHELL,
    PRUNE,
    RESEED,
    SURFACE_REFINEMENT,
    JOINT_ALLOCATION,
    BudgetEnvelope,
    CandidateSource,
    DensityPhase,
    GaussianObservation,
    SignalSample,
    SurfaceDemand,
    load_density_policy,
)
from gosmos_trainer.surface import SurfaceMesh, SurfaceQuery

try:
    import torch
    from plyfile import PlyData

    import gosmos_trainer.density_torch as density_torch_module
    from gosmos_trainer.density_torch import (
        apply_plan_to_gaussian_model,
        install_initial_snapshot,
        snapshot_from_gaussian_model,
    )
    from scene.gaussian_model import GaussianModel
except (ImportError, OSError):
    torch = None


def _channels(**values):
    return tuple(
        (name, SignalSample(float(values.get(name, 0.0)), 16))
        for name in (
            CHANNEL_RGB,
            CHANNEL_COVERAGE,
            CHANNEL_DEPTH,
            CHANNEL_NORMAL,
            CHANNEL_SHELL,
            CHANNEL_FREE_SPACE,
            CHANNEL_PRESSURE,
        )
    )


def _training_args():
    return SimpleNamespace(
        percent_dense=0.01,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=30_000,
        feature_lr=0.0025,
        opacity_lr=0.025,
        scaling_lr=0.005,
        rotation_lr=0.001,
        exposure_lr_init=0.01,
        exposure_lr_final=0.001,
        exposure_lr_delay_steps=0,
        exposure_lr_delay_mult=1.0,
        iterations=30_000,
    )


def _snapshot_and_plan():
    policy = load_density_policy(DENSITY_POLICY)
    pool = CandidatePool(
        positions=np.asarray(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]],
            dtype=np.float64,
        ),
        normals=np.asarray([[0.0, 0.0, 1.0]] * 3, dtype=np.float64),
        colors=np.asarray([[0, 0, 0], [128, 64, 32], [255, 255, 255]], dtype=np.float32) / 255.0,
        material_indices=np.zeros(3, dtype=np.int64),
        priorities=np.asarray([0.1, 0.5, 0.9], dtype=np.float64),
    )
    snapshot = replace(policy.initialize(pool, BudgetEnvelope(2, 3)), cycle=3)
    observations = []
    for gaussian in snapshot.gaussians:
        for view_id, stratum in (
            ("view-a", "global"),
            ("view-b", "silhouette"),
            ("view-c", "global"),
        ):
            observations.append(
                GaussianObservation(
                    view_id=view_id,
                    stratum=stratum,
                    stable_id=gaussian.metadata.stable_id,
                    visible=True,
                    contribution=1.0,
                    projected_footprint=1.0,
                    hard_shell_eligible=True,
                    invalid=False,
                    redundant=False,
                    free_space_cycles=0,
                    hard_shell_cycles=0,
                    low_utility_cycles=0,
                    channels=_channels(),
                )
            )
    demand = SurfaceDemand(
        CandidateSource(
            source_id="near-demand",
            position=(0.005, 0.0, 0.0),
            normal=(0.0, 0.0, 1.0),
            tangent=(1.0, 0.0, 0.0),
            base_color=(0.0, 0.0, 0.0),
            material_index=0,
            priority=0.75,
            valid=True,
            local_spacing_meters=0.01,
        ),
        persistence_cycles=3,
        channels=_channels(**{CHANNEL_DEPTH: 1.0}),
    )
    window = policy.evidence_window(snapshot, tuple(observations), (demand,))
    plan = policy.plan(
        snapshot,
        window,
        DensityPhase(JOINT_ALLOCATION, True, True),
        BudgetEnvelope(3, 4),
    )
    return snapshot, plan


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available(), "CUDA is required"
)
class DensityTorchIntegrationTests(unittest.TestCase):
    def test_training_checkpoint_preserves_pending_safety_and_demand_history(self):
        from gosmos_trainer.training import (
            _DensityEvidenceAccumulator, _SurfaceDemandAccumulator,
            _save_checkpoint, _load_checkpoint,
        )
        snapshot, _ = _snapshot_and_plan()
        model, metadata = self._model(snapshot)
        evidence = _DensityEvidenceAccumulator(torch)
        demands = _SurfaceDemandAccumulator(torch)
        evidence.load_state_dict({"history": {metadata[0].stable_id: (1, 1)}, "records": []}, device="cuda")
        demands.load_state_dict({"cycle": 1, "history": {"surface-demand": (0, 1)}, "pending": {}})
        count = len(metadata)
        gaussian = SimpleNamespace(
            visibility=torch.ones(count, dtype=torch.bool, device="cuda"),
            contribution=torch.ones(count, device="cuda"), projected_footprint=torch.ones(count, device="cuda"),
            hard_shell_eligible=torch.tensor([False, True], device="cuda"),
            surface_distance_meters=torch.tensor([0.1, 0.], device="cuda"),
            optimization_pressure=lambda: torch.zeros(count, device="cuda"),
        )
        result = SimpleNamespace(evidence=SimpleNamespace(gaussian=gaussian, pixel_channels=()),
                                 diagnostic=lambda term: None)
        evidence.add(result, 0, free_space=torch.tensor([0.2, 0.], device="cuda"))
        compatibility = {"budget": {"target": 2, "peak": 2}}
        restored_evidence = _DensityEvidenceAccumulator(torch)
        restored_demands = _SurfaceDemandAccumulator(torch)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            _save_checkpoint(path, model, metadata, 2, compatibility, 2, 0.1,
                             torch.zeros((count, 3), device="cuda"), torch,
                             evidence_accumulator=evidence, demand_accumulator=demands)
            restored_model = GaussianModel(3)
            restored_metadata, update, *_ = _load_checkpoint(
                path, restored_model, (SimpleNamespace(image_name="camera"),), _training_args(),
                compatibility, 4, torch, evidence_accumulator=restored_evidence,
                demand_accumulator=restored_demands,
            )
        self.assertEqual(2, update)
        self.assertEqual(metadata, restored_metadata)
        self.assertEqual(demands.state_dict(), restored_demands.state_dict())
        original = evidence.aggregate_compact(metadata)
        resumed = restored_evidence.aggregate_compact(restored_metadata)
        np.testing.assert_array_equal([2, 0], resumed.hard_shell_cycles)
        policy = load_density_policy(DENSITY_POLICY)
        def plan(rows, observations):
            return policy.plan_compact_growth(rows, observations, (), DensityPhase(JOINT_ALLOCATION, True, True),
                                               BudgetEnvelope(2, 2), cycle=3)
        self.assertEqual(plan(metadata, original).plan_sha256, plan(restored_metadata, resumed).plan_sha256)
        for source_group, restored_group in zip(model.optimizer.param_groups, restored_model.optimizer.param_groups):
            torch.testing.assert_close(source_group["params"][0], restored_group["params"][0])
            torch.testing.assert_close(model.optimizer.state[source_group["params"][0]]["exp_avg"],
                                       restored_model.optimizer.state[restored_group["params"][0]]["exp_avg"])

    def test_compact_safety_apply_preserves_survivors_and_resets_reseed_moments(self):
        snapshot, _ = _snapshot_and_plan()
        policy = load_density_policy(DENSITY_POLICY)
        victim = snapshot.gaussians[0].metadata.stable_id
        for reseed in (False, True):
            with self.subTest(reseed=reseed):
                model, metadata = self._model(snapshot)
                observations = tuple(GaussianObservation(
                    view_id=f"view-{index}", stratum="silhouette" if index % 2 else "global",
                    stable_id=item.stable_id, visible=True, contribution=1., projected_footprint=1.,
                    hard_shell_eligible=item.stable_id != victim, invalid=False, redundant=False,
                    free_space_cycles=0, hard_shell_cycles=2 if item.stable_id == victim else 0,
                    low_utility_cycles=0, channels=_channels(),
                ) for item in metadata for index in range(3))
                demand = SurfaceDemand(CandidateSource(
                    "reseed-detail", (0.005, 0., 0.), (0., 0., 1.), None, (3.5, 0.2, 0.4), 0, 1., True, 0.01,
                ), 3, _channels(**{CHANNEL_RGB: 1.}))
                demands = (demand,) if reseed else ()
                aggregated = policy.aggregate_evidence(snapshot, policy.evidence_window(snapshot, observations, demands))
                plan = policy.plan_compact_growth(metadata, aggregated, demands,
                                                  DensityPhase(SURFACE_REFINEMENT, False, True),
                                                  BudgetEnvelope(2, 2), cycle=3)
                survivor = next(index for index, item in enumerate(metadata) if item.stable_id != victim)
                old_xyz = model._xyz[survivor].detach().clone()
                old_moment = model.optimizer.state[model._xyz]["exp_avg"][survivor].clone()
                final = density_torch_module.apply_compact_plan_to_gaussian_model(model, metadata, plan)
                self.assertEqual(RESEED if reseed else PRUNE, plan.mutations[0].kind)
                self.assertEqual(2 if reseed else 1, len(final))
                torch.testing.assert_close(model._xyz[0], old_xyz)
                torch.testing.assert_close(model.optimizer.state[model._xyz]["exp_avg"][0], old_moment)
                if reseed:
                    torch.testing.assert_close(model.optimizer.state[model._xyz]["exp_avg"][1], torch.zeros(3, device="cuda"))
                    torch.testing.assert_close(model._features_dc[1, 0] * 0.28209479177387814 + 0.5,
                                               torch.tensor(demand.source.base_color, device="cuda"))

    def test_compact_new_children_project_to_surface_without_binding_survivors(self):
        snapshot, _ = _snapshot_and_plan()
        parent = snapshot.gaussians[0]
        model, metadata = self._model(snapshot)
        parent_index = next(index for index, item in enumerate(metadata) if item.stable_id == parent.metadata.stable_id)
        with torch.no_grad():
            model._xyz[parent_index, 2] = 0.004
        old_xyz = model._xyz.detach().clone()
        vertices = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        query = SurfaceQuery(SurfaceMesh(vertices, np.tile([0., 0., 1.], (4, 1)), np.zeros((4, 4)),
                                         np.array([[0, 1, 2], [0, 2, 3]]), np.array([0, 0])))
        plan = self._compact_gradient_plan(snapshot, parent, 32.)
        final = density_torch_module.apply_compact_plan_to_gaussian_model(model, metadata, plan, surface_query=query)
        for index, item in enumerate(final):
            if item.stable_id in {row.stable_id for row in metadata}:
                previous = next(offset for offset, row in enumerate(metadata) if row.stable_id == item.stable_id)
                torch.testing.assert_close(model._xyz[index], old_xyz[previous])
            else:
                self.assertEqual(0., float(model._xyz[index, 2]))
                np.testing.assert_allclose(item.anchor.position, model._xyz[index].detach().cpu().numpy(), atol=1.0e-7)

    def _model(self, snapshot, max_sh_degree=3):
        model = GaussianModel(max_sh_degree)
        metadata = install_initial_snapshot(
            model,
            snapshot,
            (SimpleNamespace(image_name="camera"),),
        )
        model.training_setup(_training_args())
        loss = sum(
            parameter.sum()
            for group in model.optimizer.param_groups
            for parameter in group["params"]
        )
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        return model, metadata

    def _compact_gradient_plan(
        self, snapshot, parent, footprint, *, max_sh_degree=3
    ):
        policy = load_density_policy(DENSITY_POLICY)
        observations = []
        for gaussian in snapshot.gaussians:
            pressure = (
                0.001
                if gaussian.metadata.stable_id == parent.metadata.stable_id
                else 0.0
            )
            for view_id, stratum in (
                ("view-a", "global"),
                ("view-b", "silhouette"),
                ("view-c", "global"),
            ):
                observations.append(
                    GaussianObservation(
                        view_id=view_id,
                        stratum=stratum,
                        stable_id=gaussian.metadata.stable_id,
                        visible=True,
                        contribution=1.0,
                        projected_footprint=footprint,
                        hard_shell_eligible=True,
                        invalid=False,
                        redundant=False,
                        free_space_cycles=0,
                        hard_shell_cycles=0,
                        low_utility_cycles=0,
                        channels=_channels(**{CHANNEL_PRESSURE: pressure}),
                    )
                )
        window = policy.evidence_window(snapshot, tuple(observations), ())
        return policy.plan_compact_growth(
            tuple(item.metadata for item in snapshot.gaussians),
            policy.aggregate_evidence(snapshot, window),
            (),
            DensityPhase(JOINT_ALLOCATION, True, True),
            BudgetEnvelope(3, 4),
            cycle=snapshot.cycle,
            max_sh_degree=max_sh_degree,
        )

    def test_compact_gradient_growth_supports_basecolor_sh0(self):
        policy = load_density_policy(DENSITY_POLICY)
        pool = CandidatePool(
            positions=np.asarray(
                [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=np.float64
            ),
            normals=np.asarray([[0.0, 0.0, 1.0]] * 2, dtype=np.float64),
            colors=np.asarray([[0, 0, 0], [1, 1, 1]], dtype=np.float32),
            material_indices=np.zeros(2, dtype=np.int64),
            priorities=np.asarray([0.5, 0.5], dtype=np.float64),
        )
        snapshot = replace(
            policy.initialize(pool, BudgetEnvelope(2, 3), max_sh_degree=0), cycle=3
        )
        parent = snapshot.gaussians[0]
        compact = self._compact_gradient_plan(
            snapshot, parent, 32.0, max_sh_degree=0
        )
        model, metadata = self._model(snapshot, max_sh_degree=0)

        final_metadata = density_torch_module.apply_compact_plan_to_gaussian_model(
            model, metadata, compact
        )

        self.assertEqual(compact.active_after, len(final_metadata))
        self.assertEqual((compact.active_after, 0, 3), model._features_rest.shape)

    def test_real_model_apply_migrates_optimizer_rows_and_round_trips_snapshot(self):
        snapshot, plan = _snapshot_and_plan()
        model, metadata = self._model(snapshot)
        old_ids = {item.stable_id for item in metadata}
        old_xyz = model._xyz.detach().clone()
        old_exp_avg = model.optimizer.state[model._xyz]["exp_avg"].clone()

        final_metadata = apply_plan_to_gaussian_model(model, metadata, plan)

        self.assertEqual(plan.active_after, model.get_xyz.shape[0])
        self.assertEqual(plan.active_after, len(final_metadata))
        final_ids = [item.stable_id for item in final_metadata]
        xyz_state = model.optimizer.state[model._xyz]["exp_avg"]
        for row, stable_id in enumerate(final_ids):
            if stable_id in old_ids:
                previous = [item.stable_id for item in metadata].index(stable_id)
                torch.testing.assert_close(model._xyz[row], old_xyz[previous])
                torch.testing.assert_close(xyz_state[row], old_exp_avg[previous])
            else:
                torch.testing.assert_close(
                    xyz_state[row], torch.zeros_like(xyz_state[row])
                )
        restored = snapshot_from_gaussian_model(model, final_metadata, cycle=4)
        self.assertEqual(
            final_ids, [item.metadata.stable_id for item in restored.gaussians]
        )

    def test_compact_growth_apply_uses_source_color_and_inherits_other_appearance(self):
        snapshot, _ = _snapshot_and_plan()
        policy = load_density_policy(DENSITY_POLICY)
        observations = []
        for gaussian in snapshot.gaussians:
            for view_id, stratum in (
                ("view-a", "global"),
                ("view-b", "silhouette"),
                ("view-c", "global"),
            ):
                observations.append(
                    GaussianObservation(
                        view_id=view_id,
                        stratum=stratum,
                        stable_id=gaussian.metadata.stable_id,
                        visible=True,
                        contribution=1.0,
                        projected_footprint=1.0,
                        hard_shell_eligible=True,
                        invalid=False,
                        redundant=False,
                        free_space_cycles=0,
                        hard_shell_cycles=0,
                        low_utility_cycles=0,
                        channels=_channels(),
                    )
                )
        demand = SurfaceDemand(
            CandidateSource(
                source_id="compact-demand",
                position=(0.005, 0.0, 0.0),
                normal=(0.0, 0.0, 1.0),
                tangent=(1.0, 0.0, 0.0),
                base_color=(1.0, 0.0, 0.0),
                material_index=0,
                priority=1.0,
                valid=True,
                local_spacing_meters=0.005,
            ),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_RGB: 1.0}),
        )
        window = policy.evidence_window(snapshot, tuple(observations), (demand,))
        aggregated = policy.aggregate_evidence(snapshot, window)
        compact = policy.plan_compact_growth(
            tuple(item.metadata for item in snapshot.gaussians),
            aggregated,
            (demand,),
            DensityPhase(JOINT_ALLOCATION, True, True),
            BudgetEnvelope(3, 4),
            cycle=snapshot.cycle,
        )
        model, metadata = self._model(snapshot)
        parent_id = compact.mutations[0].parent_id
        parent_index = next(
            index for index, item in enumerate(metadata) if item.stable_id == parent_id
        )
        parent_dc = model._features_dc[parent_index].detach().clone()
        parent_rest = model._features_rest[parent_index].detach().clone()
        parent_opacity = model._opacity[parent_index].detach().clone()
        source_dc = torch.tensor(
            compact.mutations[0].outputs[0].state.trainable.sh_dc,
            device="cuda",
        ).reshape_as(parent_dc)

        final_metadata = density_torch_module.apply_compact_plan_to_gaussian_model(
            model, metadata, compact
        )

        output_id = compact.mutations[0].outputs[0].state.metadata.stable_id
        output_index = next(
            index
            for index, item in enumerate(final_metadata)
            if item.stable_id == output_id
        )
        torch.testing.assert_close(model._features_dc[output_index], source_dc)
        self.assertFalse(torch.equal(model._features_dc[output_index], parent_dc))
        torch.testing.assert_close(model._features_rest[output_index], parent_rest)
        torch.testing.assert_close(model._opacity[output_index], parent_opacity)
        torch.testing.assert_close(
            model._xyz[output_index], torch.tensor([0.005, 0.0, 0.0], device="cuda")
        )
        torch.testing.assert_close(
            model.optimizer.state[model._xyz]["exp_avg"][output_index],
            torch.zeros(3, device="cuda"),
        )

    def test_compact_gradient_split_replaces_parent_with_offset_children(self):
        snapshot, _ = _snapshot_and_plan()
        parent = snapshot.gaussians[0]
        compact = self._compact_gradient_plan(snapshot, parent, 32.0)
        model, metadata = self._model(snapshot)
        parent_index = next(
            index
            for index, item in enumerate(metadata)
            if item.stable_id == parent.metadata.stable_id
        )
        parent_xyz = model._xyz[parent_index].detach().clone()
        parent_scaling = model._scaling[parent_index].detach().clone()
        parent_rotation = model._rotation[parent_index].detach().clone()

        final_metadata = density_torch_module.apply_compact_plan_to_gaussian_model(
            model, metadata, compact
        )

        self.assertNotIn(
            parent.metadata.stable_id,
            {item.stable_id for item in final_metadata},
        )
        output_indices = [
            next(
                index
                for index, item in enumerate(final_metadata)
                if item.stable_id == output.state.metadata.stable_id
            )
            for output in compact.mutations[0].outputs
        ]
        child_xyz = model._xyz.detach().index_select(
            0, torch.tensor(output_indices, device="cuda")
        )
        torch.testing.assert_close(child_xyz.mean(dim=0), parent_xyz)
        torch.testing.assert_close(
            child_xyz[0] - parent_xyz,
            -(child_xyz[1] - parent_xyz),
        )
        self.assertGreater(
            float(torch.linalg.vector_norm(child_xyz[0] - parent_xyz)),
            0.0,
        )
        for output_index in output_indices:
            torch.testing.assert_close(model._rotation[output_index], parent_rotation)
            torch.testing.assert_close(
                model._scaling[output_index],
                parent_scaling - np.log(1.6),
            )
            torch.testing.assert_close(
                model.optimizer.state[model._scaling]["exp_avg"][output_index],
                torch.zeros(3, device="cuda"),
            )

    def test_compact_gradient_clone_retains_parent_scale_and_position(self):
        snapshot, _ = _snapshot_and_plan()
        parent = snapshot.gaussians[0]
        compact = self._compact_gradient_plan(snapshot, parent, 1.0)
        model, metadata = self._model(snapshot)
        parent_index = next(
            index
            for index, item in enumerate(metadata)
            if item.stable_id == parent.metadata.stable_id
        )
        parent_xyz = model._xyz[parent_index].detach().clone()
        parent_scaling = model._scaling[parent_index].detach().clone()

        final_metadata = density_torch_module.apply_compact_plan_to_gaussian_model(
            model, metadata, compact
        )

        self.assertIn(
            parent.metadata.stable_id,
            {item.stable_id for item in final_metadata},
        )
        output_id = compact.mutations[0].outputs[0].state.metadata.stable_id
        output_index = next(
            index for index, item in enumerate(final_metadata) if item.stable_id == output_id
        )
        torch.testing.assert_close(model._xyz[output_index], parent_xyz)
        torch.testing.assert_close(model._scaling[output_index], parent_scaling)

    def test_commit_failure_restores_parameters_optimizer_and_auxiliary_state(self):
        snapshot, plan = _snapshot_and_plan()
        model, metadata = self._model(snapshot)
        old_parameters = {
            group["name"]: group["params"][0] for group in model.optimizer.param_groups
        }
        old_state = dict(model.optimizer.state)
        old_auxiliary = model.xyz_gradient_accum

        def fail(index, _name):
            if index == 2:
                raise RuntimeError("injected commit failure")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            apply_plan_to_gaussian_model(model, metadata, plan, commit_hook=fail)

        for group in model.optimizer.param_groups:
            self.assertIs(old_parameters[group["name"]], group["params"][0])
            self.assertIs(old_parameters[group["name"]], getattr(model, {
                "xyz": "_xyz",
                "f_dc": "_features_dc",
                "f_rest": "_features_rest",
                "opacity": "_opacity",
                "scaling": "_scaling",
                "rotation": "_rotation",
            }[group["name"]]))
        self.assertEqual(set(old_state), set(model.optimizer.state))
        self.assertIs(old_auxiliary, model.xyz_gradient_accum)

    def test_final_ply_contains_only_standard_gaussian_attributes(self):
        snapshot, plan = _snapshot_and_plan()
        model, metadata = self._model(snapshot)
        apply_plan_to_gaussian_model(model, metadata, plan)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point_cloud.ply"
            model.save_ply(str(path))
            names = set(PlyData.read(path)["vertex"].data.dtype.names)
        forbidden = {
            "stable_id",
            "lineage",
            "anchor",
            "priority",
            "cooldown_until_cycle",
            "grace_until_cycle",
            "evidence",
        }
        self.assertTrue({"x", "y", "z", "f_dc_0", "opacity"} <= names)
        self.assertTrue(names.isdisjoint(forbidden))


if __name__ == "__main__":
    unittest.main()
