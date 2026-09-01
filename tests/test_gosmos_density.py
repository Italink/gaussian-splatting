import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from gosmos_trainer.contract import (
    DENSITY_POLICY,
    LEGACY_DENSITY_POLICY,
    SUPERVISION_PROFILE,
)
from gosmos_trainer.dataset import CandidatePool
from gosmos_trainer.density import (
    ACCELERATED_NEAREST_CANDIDATE_COUNT,
    ACCELERATED_NEAREST_MAX_DEMANDS,
    CHANNEL_COVERAGE,
    CHANNEL_DEPTH,
    CHANNEL_FREE_SPACE,
    CHANNEL_NORMAL,
    CHANNEL_PRESSURE,
    CHANNEL_RGB,
    CHANNEL_SHELL,
    CLONE,
    GEOMETRY_BOOTSTRAP,
    JOINT_ALLOCATION,
    PRUNE,
    RESEED,
    SPLIT,
    SURFACE_REFINEMENT,
    AtomicTrainingState,
    BudgetEnvelope,
    CandidateSource,
    DensityContractError,
    DensityPhase,
    GaussianObservation,
    OptimizerMoments,
    SignalSample,
    SurfaceAnchor,
    SurfaceDemand,
    apply_mutation_plan,
    atomic_state_from_snapshot,
    candidate_sources_from_pool,
    checkpoint_bytes,
    load_density_policy,
    refresh_surface_anchors,
    restore_checkpoint,
    validate_mutation_plan,
    verify_checkpoint,
)


def _candidate_pool(order=(0, 1, 2), colors=None, priorities=None):
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]],
        dtype=np.float64,
    )
    normals = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float64)
    color_values = np.array(
        colors or [[0, 0, 0], [128, 64, 32], [255, 255, 255]], dtype=np.uint8
    )
    material = np.array([0, 0, 0], dtype=np.int64)
    priority_values = np.array(priorities or [0.1, 0.5, 0.9], dtype=np.float64)
    indices = np.array(order, dtype=np.int64)
    return CandidatePool(
        positions[indices],
        normals[indices],
        color_values[indices],
        material[indices],
        priority_values[indices],
    )


def _source(
    source_id,
    position,
    *,
    priority=0.5,
    valid=True,
    tangent=None,
    color=(0.25, 0.25, 0.25),
):
    return CandidateSource(
        source_id=source_id,
        position=position,
        normal=(0.0, 0.0, 1.0),
        tangent=tangent,
        base_color=color,
        material_index=0,
        priority=priority,
        valid=valid,
        local_spacing_meters=0.01,
    )


def _channels(**values):
    return tuple(
        (
            name,
            SignalSample(float(values.get(name, 0.0)), 16),
        )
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


def _observation(
    stable_id,
    view_id,
    *,
    stratum="global",
    footprint=1.0,
    hard_shell=True,
    invalid=False,
    redundant=False,
    free_cycles=0,
    hard_cycles=0,
    low_cycles=0,
    **channels,
):
    return GaussianObservation(
        view_id=view_id,
        stratum=stratum,
        stable_id=stable_id,
        visible=True,
        contribution=1.0,
        projected_footprint=footprint,
        hard_shell_eligible=hard_shell,
        invalid=invalid,
        redundant=redundant,
        free_space_cycles=free_cycles,
        hard_shell_cycles=hard_cycles,
        low_utility_cycles=low_cycles,
        channels=_channels(**channels),
    )


def _window(policy, snapshot, overrides=None, demands=(), reverse=False):
    overrides = overrides or {}
    observations = []
    for gaussian in snapshot.gaussians:
        stable_id = gaussian.metadata.stable_id
        values = overrides.get(stable_id, {})
        observations.extend(
            (
                _observation(stable_id, "view-a", stratum="global", **values),
                _observation(stable_id, "view-b", stratum="silhouette", **values),
                _observation(stable_id, "view-c", stratum="global", **values),
            )
        )
    if reverse:
        observations.reverse()
        demands = tuple(reversed(demands))
    return policy.evidence_window(snapshot, tuple(observations), tuple(demands))


def _joint():
    return DensityPhase(JOINT_ALLOCATION, True, True)


def _bootstrap():
    return DensityPhase(GEOMETRY_BOOTSTRAP, False, False)


def _refinement():
    return DensityPhase(SURFACE_REFINEMENT, False, True)


def _mature(snapshot, cycle=3):
    return replace(snapshot, cycle=cycle)


def _local_z(quaternion):
    w, x, y, z = quaternion
    return np.array(
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ]
    )


class DensityInitializationTests(unittest.TestCase):
    def test_topology_order_does_not_change_initial_admission_or_stable_ids(self):
        policy = load_density_policy(DENSITY_POLICY)
        budget = BudgetEnvelope(2, 3)
        first = policy.initialize(_candidate_pool((0, 1, 2)), budget)
        second = policy.initialize(_candidate_pool((2, 0, 1)), budget)
        self.assertEqual(first, second)
        self.assertEqual(2, len(first.gaussians))
        self.assertEqual(
            [0.9, 0.5],
            sorted((item.metadata.priority for item in first.gaussians), reverse=True),
        )
        for gaussian in first.gaussians:
            self.assertEqual(
                gaussian.trainable.position, gaussian.metadata.anchor.position
            )
            np.testing.assert_allclose(
                _local_z(gaussian.trainable.rotation_wxyz),
                gaussian.metadata.anchor.normal,
                atol=1.0e-12,
            )
            self.assertLess(gaussian.trainable.scale[2], gaussian.trainable.scale[0])
            self.assertTrue(all(value == 0.0 for value in gaussian.trainable.sh_rest))

    def test_black_base_color_is_initialized_without_changing_neutral_opacity(self):
        policy = load_density_policy(DENSITY_POLICY)
        snapshot = policy.initialize(
            _candidate_pool(colors=[[0, 0, 0]] * 3), BudgetEnvelope(3, 4)
        )
        opacities = {
            round(1.0 / (1.0 + np.exp(-item.trainable.opacity_logit)), 7)
            for item in snapshot.gaussians
        }
        self.assertEqual({0.1}, opacities)
        self.assertTrue(
            all(item.trainable.sh_dc[0] < 0.0 for item in snapshot.gaussians)
        )

    def test_candidate_pool_adapter_normalizes_rgb_and_deduplicates_identity(self):
        sources = candidate_sources_from_pool(_candidate_pool())
        self.assertEqual(3, len(sources))
        self.assertEqual(1.0, max(max(source.base_color) for source in sources))
        self.assertEqual(
            tuple(sorted(source.source_id for source in sources)),
            tuple(source.source_id for source in sources),
        )

    def test_candidate_pool_adapter_accepts_precomputed_scalable_spacing(self):
        sources = candidate_sources_from_pool(
            _candidate_pool(), np.asarray([0.125, 0.25, 0.5], dtype=np.float64)
        )
        spacing_by_position = {
            source.position: source.local_spacing_meters for source in sources
        }
        self.assertEqual(0.125, spacing_by_position[(0.0, 0.0, 0.0)])
        self.assertEqual(0.25, spacing_by_position[(0.01, 0.0, 0.0)])
        self.assertEqual(0.5, spacing_by_position[(0.02, 0.0, 0.0)])
        with self.assertRaises(DensityContractError):
            candidate_sources_from_pool(
                _candidate_pool(), np.asarray([0.125, 0.0, 0.5])
            )


class DensityPolicyTests(unittest.TestCase):
    def test_accelerated_parent_matching_uses_bounded_candidate_rows(self):
        self.assertEqual(16, ACCELERATED_NEAREST_CANDIDATE_COUNT)
        self.assertEqual(8192, ACCELERATED_NEAREST_MAX_DEMANDS)

    def setUp(self):
        self.policy = load_density_policy(DENSITY_POLICY)
        self.snapshot = _mature(
            self.policy.initialize(_candidate_pool(), BudgetEnvelope(3, 4))
        )

    def test_policy_contract_and_phase_permissions_are_strict(self):
        self.assertEqual(DENSITY_POLICY, self.policy.policy_id)
        self.assertEqual(64, len(self.policy.fingerprint))
        with self.assertRaises(DensityContractError):
            load_density_policy("unknown")
        window = _window(self.policy, self.snapshot)
        with self.assertRaises(DensityContractError) as raised:
            self.policy.plan(
                self.snapshot,
                window,
                DensityPhase(GEOMETRY_BOOTSTRAP, True, True),
                BudgetEnvelope(3, 4),
            )
        self.assertEqual("phase_invalid", raised.exception.code)
        with self.assertRaises(DensityContractError) as target:
            self.policy.plan(
                self.snapshot,
                window,
                _joint(),
                BudgetEnvelope(2, 3),
            )
        self.assertEqual("target_budget_violation", target.exception.code)

    def test_typed_channels_are_support_normalized_without_collapsing(self):
        stable_id = self.snapshot.gaussians[0].metadata.stable_id
        first = _observation(
            stable_id,
            "a",
            stratum="global",
            **{CHANNEL_DEPTH: 1.0, CHANNEL_RGB: 9.0},
        )
        second = replace(
            _observation(
                stable_id,
                "b",
                stratum="silhouette",
                **{CHANNEL_DEPTH: 3.0, CHANNEL_RGB: 1.0},
            ),
            channels=tuple(
                (name, SignalSample(sample.value, 48))
                for name, sample in _channels(**{CHANNEL_DEPTH: 3.0, CHANNEL_RGB: 1.0})
            ),
        )
        window = self.policy.evidence_window(self.snapshot, (first, second), ())
        aggregate = next(
            item
            for item in self.policy.aggregate_evidence(self.snapshot, window)
            if item.stable_id == stable_id
        )
        self.assertAlmostEqual(2.5, aggregate.channel(CHANNEL_DEPTH).value)
        self.assertAlmostEqual(3.0, aggregate.channel(CHANNEL_RGB).value)
        self.assertEqual(64, aggregate.channel(CHANNEL_DEPTH).support_count)

    def test_prepared_evidence_preserves_policy_decisions_deterministically(self):
        window = _window(self.policy, self.snapshot)
        aggregated = self.policy.aggregate_evidence(self.snapshot, window)
        first_window = self.policy.prepared_evidence_window(
            self.snapshot, aggregated, ()
        )
        second_window = self.policy.prepared_evidence_window(
            self.snapshot, tuple(reversed(aggregated)), ()
        )

        self.assertEqual(first_window.fingerprint, second_window.fingerprint)
        standard = self.policy.plan(
            self.snapshot, window, _joint(), BudgetEnvelope(3, 4)
        )
        prepared = self.policy.plan(
            self.snapshot, first_window, _joint(), BudgetEnvelope(3, 4)
        )
        self.assertEqual(standard.operations, prepared.operations)
        self.assertEqual(standard.final_gaussians, prepared.final_gaussians)
        self.assertEqual(standard.diagnostics, prepared.diagnostics)

        with self.assertRaises(DensityContractError):
            self.policy.prepared_evidence_window(
                self.snapshot, aggregated[:-1], ()
            )

    def test_compact_growth_plan_contains_only_selected_surface_mutations(self):
        demand = SurfaceDemand(
            _source("detail-demand", (0.005, 0.0, 0.0), priority=1.0),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_RGB: 1.0}),
        )
        aggregated = self.policy.aggregate_evidence(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
        )
        metadata = tuple(item.metadata for item in self.snapshot.gaussians)

        first = self.policy.plan_compact_growth(
            metadata,
            aggregated,
            (demand,),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )
        second = self.policy.plan_compact_growth(
            metadata,
            tuple(reversed(aggregated)),
            (demand,),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )

        self.assertEqual(3, first.active_before)
        self.assertEqual(4, first.active_after)
        self.assertEqual(1, len(first.mutations))
        self.assertEqual(CLONE, first.mutations[0].kind)
        self.assertEqual(1, len(first.mutations[0].outputs))
        self.assertTrue(
            first.mutations[0].outputs[0].initialize_base_color_from_source
        )
        self.assertFalse(hasattr(first, "final_gaussians"))
        self.assertEqual(first, second)

        import torch

        if torch.cuda.is_available():
            accelerated = self.policy.plan_compact_growth(
                metadata,
                aggregated,
                (demand,),
                _joint(),
                BudgetEnvelope(4, 5),
                cycle=self.snapshot.cycle,
                torch=torch,
            )
            self.assertEqual(first, accelerated)

    def test_compact_growth_fingerprint_covers_all_surface_demand_fields(self):
        demand = SurfaceDemand(
            _source("detail-demand", (0.005, 0.0, 0.0), priority=1.0),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_RGB: 1.0}),
        )
        aggregated = self.policy.aggregate_evidence(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
        )
        metadata = tuple(item.metadata for item in self.snapshot.gaussians)

        baseline = self.policy.plan_compact_growth(
            metadata,
            aggregated,
            (demand,),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )
        changed = self.policy.plan_compact_growth(
            metadata,
            aggregated,
            (
                replace(
                    demand,
                    source=replace(demand.source, tangent=(1.0, 0.0, 0.0)),
                ),
            ),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )

        self.assertNotEqual(baseline.input_fingerprint, changed.input_fingerprint)

    def test_compact_growth_trusted_fast_path_is_plan_identical(self):
        demand = SurfaceDemand(
            _source("detail-demand", (0.005, 0.0, 0.0), priority=1.0),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_RGB: 1.0}),
        )
        aggregated = self.policy.aggregate_evidence(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
        )
        metadata = tuple(item.metadata for item in self.snapshot.gaussians)

        strict = self.policy.plan_compact_growth(
            metadata,
            aggregated,
            (demand,),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )
        trusted = self.policy.plan_compact_growth(
            metadata,
            aggregated,
            (demand,),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
            trusted_inputs=True,
        )

        self.assertEqual(strict, trusted)

    def test_compact_growth_skips_parent_search_when_target_is_saturated(self):
        demand = SurfaceDemand(
            _source("detail-demand", (0.005, 0.0, 0.0), priority=1.0),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_RGB: 1.0}),
        )
        aggregated = self.policy.aggregate_evidence(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
        )
        metadata = tuple(item.metadata for item in self.snapshot.gaussians)

        with patch("gosmos_trainer.density._AnchorSpatialIndex") as spatial_index:
            plan = self.policy.plan_compact_growth(
                metadata,
                aggregated,
                (demand,),
                _joint(),
                BudgetEnvelope(3, 4),
                cycle=self.snapshot.cycle,
            )

        spatial_index.assert_not_called()
        self.assertEqual(3, plan.active_after)
        self.assertEqual((), plan.mutations)
        self.assertTrue(plan.diagnostics.saturation)
        self.assertEqual(("detail-demand",), plan.diagnostics.unmet_demand_ids)

    def test_compact_growth_clones_small_gradient_footprints(self):
        parent = self.snapshot.gaussians[0]
        overrides = {
            item.metadata.stable_id: {
                CHANNEL_PRESSURE: (
                    0.001 if item.metadata.stable_id == parent.metadata.stable_id else 0.0
                )
            }
            for item in self.snapshot.gaussians
        }
        aggregated = self.policy.aggregate_evidence(
            self.snapshot, _window(self.policy, self.snapshot, overrides)
        )

        plan = self.policy.plan_compact_growth(
            tuple(item.metadata for item in self.snapshot.gaussians),
            aggregated,
            (),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )

        self.assertEqual(4, plan.active_after)
        self.assertEqual(1, len(plan.mutations))
        mutation = plan.mutations[0]
        self.assertEqual(CLONE, mutation.kind)
        self.assertEqual("screen_gradient:surface_anchored_clone", mutation.reason)
        self.assertEqual(parent.metadata.stable_id, mutation.parent_id)
        output = mutation.outputs[0]
        self.assertEqual(parent.metadata.stable_id, output.inherit_geometry_from)
        self.assertEqual(1.0, output.geometry_scale_divisor)
        self.assertEqual(0.0, output.geometry_tangent_offset_ratio)
        self.assertEqual(parent.metadata.anchor, output.state.metadata.anchor)

    def test_compact_growth_splits_large_gradient_footprints(self):
        parent = self.snapshot.gaussians[0]
        overrides = {
            item.metadata.stable_id: {
                CHANNEL_PRESSURE: (
                    0.001 if item.metadata.stable_id == parent.metadata.stable_id else 0.0
                ),
                "footprint": 32.0,
            }
            for item in self.snapshot.gaussians
        }
        aggregated = self.policy.aggregate_evidence(
            self.snapshot, _window(self.policy, self.snapshot, overrides)
        )

        plan = self.policy.plan_compact_growth(
            tuple(item.metadata for item in self.snapshot.gaussians),
            aggregated,
            (),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )

        self.assertEqual(4, plan.active_after)
        self.assertEqual(1, len(plan.mutations))
        mutation = plan.mutations[0]
        self.assertEqual(SPLIT, mutation.kind)
        self.assertEqual("screen_gradient:surface_anchored_split", mutation.reason)
        self.assertEqual(parent.metadata.stable_id, mutation.parent_id)
        self.assertEqual(2, len(mutation.outputs))
        self.assertEqual(
            [-0.5, 0.5],
            [output.geometry_tangent_offset_ratio for output in mutation.outputs],
        )
        for output in mutation.outputs:
            self.assertEqual(parent.metadata.stable_id, output.inherit_geometry_from)
            self.assertEqual(1.6, output.geometry_scale_divisor)
            self.assertEqual(parent.metadata.anchor, output.state.metadata.anchor)

    def test_compact_growth_ignores_subthreshold_gradient_pressure(self):
        overrides = {
            item.metadata.stable_id: {CHANNEL_PRESSURE: 0.0004}
            for item in self.snapshot.gaussians
        }
        aggregated = self.policy.aggregate_evidence(
            self.snapshot, _window(self.policy, self.snapshot, overrides)
        )

        plan = self.policy.plan_compact_growth(
            tuple(item.metadata for item in self.snapshot.gaussians),
            aggregated,
            (),
            _joint(),
            BudgetEnvelope(4, 5),
            cycle=self.snapshot.cycle,
        )

        self.assertEqual(3, plan.active_after)
        self.assertEqual((), plan.mutations)

    def test_black_and_weak_texture_are_not_pruned_by_rgb_or_opacity(self):
        overrides = {
            item.metadata.stable_id: {CHANNEL_RGB: 0.0, CHANNEL_PRESSURE: 0.0}
            for item in self.snapshot.gaussians
        }
        plan = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, overrides),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        self.assertEqual(3, plan.active_after)
        self.assertFalse(any(item.kind == PRUNE for item in plan.operations))

    def test_cooldown_blocks_ordinary_free_space_prune(self):
        young = self.policy.initialize(_candidate_pool(), BudgetEnvelope(3, 4))
        donor = young.gaussians[0]
        observations = []
        for gaussian in young.gaussians:
            for view, stratum in (
                ("a", "global"),
                ("b", "silhouette"),
                ("c", "global"),
            ):
                is_donor = gaussian.metadata.stable_id == donor.metadata.stable_id
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        free_cycles=5 if is_donor else 0,
                        **({CHANNEL_FREE_SPACE: 1.0} if is_donor else {}),
                    )
                )
        window = self.policy.evidence_window(young, tuple(observations), ())
        plan = self.policy.plan(young, window, _joint(), BudgetEnvelope(3, 4))
        self.assertEqual(3, plan.active_after)

    def test_anchor_refresh_does_not_project_trainable_position(self):
        gaussian = self.snapshot.gaussians[0]
        original_position = gaussian.trainable.position
        anchor = SurfaceAnchor(
            source_id="refreshed-source",
            position=(0.25, 0.0, 0.0),
            normal=(0.0, 1.0, 0.0),
            material_index=0,
        )
        refreshed = refresh_surface_anchors(
            self.snapshot, {gaussian.metadata.stable_id: anchor}
        )
        changed = refreshed.by_id()[gaussian.metadata.stable_id]
        self.assertEqual(anchor, changed.metadata.anchor)
        self.assertEqual(original_position, changed.trainable.position)

    def test_masked_hole_demand_is_invalid_and_never_allocated(self):
        demand = SurfaceDemand(
            _source("masked-hole", (0.005, 0.005, 0.0), valid=False),
            persistence_cycles=4,
            channels=_channels(**{CHANNEL_COVERAGE: 1.0}),
        )
        plan = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
            _joint(),
            BudgetEnvelope(4, 5),
        )
        self.assertFalse(plan.diagnostics.saturation)
        self.assertFalse(
            any(item.kind in {CLONE, SPLIT, RESEED} for item in plan.operations)
        )

    def test_missing_surface_reseeds_a_persistent_free_space_donor(self):
        donor = self.snapshot.gaussians[0]
        overrides = {
            donor.metadata.stable_id: {
                CHANNEL_FREE_SPACE: 1.0,
                "free_cycles": 3,
            }
        }
        values = overrides[donor.metadata.stable_id]
        free_cycles = values.pop("free_cycles")
        observations = []
        for gaussian in self.snapshot.gaussians:
            for view, stratum in (
                ("view-a", "global"),
                ("view-b", "silhouette"),
                ("view-c", "global"),
            ):
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        free_cycles=(
                            free_cycles
                            if gaussian.metadata.stable_id == donor.metadata.stable_id
                            else 0
                        ),
                        **(
                            values
                            if gaussian.metadata.stable_id == donor.metadata.stable_id
                            else {}
                        ),
                    )
                )
        demand = SurfaceDemand(
            _source("missing", (0.5, 0.0, 0.0), priority=0.77),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_DEPTH: 1.0}),
        )
        window = self.policy.evidence_window(
            self.snapshot, tuple(observations), (demand,)
        )
        plan = self.policy.plan(self.snapshot, window, _joint(), BudgetEnvelope(3, 4))
        operation = next(item for item in plan.operations if item.kind == RESEED)
        output = next(
            item
            for item in plan.final_gaussians
            if item.metadata.stable_id == operation.output_ids[0]
        )
        self.assertEqual(demand.source.position, output.trainable.position)
        self.assertEqual(0.77, output.metadata.priority)
        self.assertEqual((donor.metadata.stable_id,), output.metadata.lineage)
        self.assertEqual(3, plan.active_after)

    def test_free_space_floater_is_removed_after_persistence_not_single_view(self):
        donor = self.snapshot.gaussians[0]
        observations = []
        for gaussian in self.snapshot.gaussians:
            for index, (view, stratum) in enumerate(
                (("a", "global"), ("b", "silhouette"), ("c", "global"))
            ):
                is_donor = gaussian.metadata.stable_id == donor.metadata.stable_id
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        free_cycles=3 if is_donor else 0,
                        **({CHANNEL_FREE_SPACE: 1.0} if is_donor else {}),
                    )
                )
        window = self.policy.evidence_window(self.snapshot, tuple(observations), ())
        plan = self.policy.plan(self.snapshot, window, _joint(), BudgetEnvelope(3, 4))
        self.assertEqual(2, plan.active_after)
        self.assertIn(
            "persistent_free_space",
            {item.reason for item in plan.operations if item.kind == PRUNE},
        )

    def test_tangent_split_replaces_parent_with_surface_projected_children(self):
        parent_snapshot = replace(
            self.snapshot, gaussians=(self.snapshot.gaussians[0],)
        )
        parent = parent_snapshot.gaussians[0]
        overrides = {parent.metadata.stable_id: {"footprint": 20.0}}
        observations = []
        for view, stratum in (
            ("a", "global"),
            ("b", "silhouette"),
            ("c", "global"),
        ):
            observations.append(
                _observation(
                    parent.metadata.stable_id,
                    view,
                    stratum=stratum,
                    footprint=overrides[parent.metadata.stable_id]["footprint"],
                )
            )
        demand = SurfaceDemand(
            _source(
                "nearby",
                (0.005, 0.0, 0.0),
                tangent=(1.0, 0.0, 0.0),
            ),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_NORMAL: 1.0}),
        )
        window = self.policy.evidence_window(
            parent_snapshot, tuple(observations), (demand,)
        )
        plan = self.policy.plan(parent_snapshot, window, _joint(), BudgetEnvelope(2, 3))
        split = next(item for item in plan.operations if item.kind == SPLIT)
        self.assertEqual((parent.metadata.stable_id,), split.source_ids)
        self.assertEqual(2, len(split.output_ids))
        self.assertEqual(2, plan.active_after)
        for child in plan.final_gaussians:
            np.testing.assert_allclose(
                _local_z(child.trainable.rotation_wxyz), (0.0, 0.0, 1.0), atol=1e-12
            )
            self.assertEqual(parent.metadata.priority, child.metadata.priority)

    def test_hard_shell_and_invalid_state_override_high_priority_and_grace(self):
        high = max(self.snapshot.gaussians, key=lambda item: item.metadata.priority)
        observations = []
        for gaussian in self.snapshot.gaussians:
            for view, stratum in (
                ("a", "global"),
                ("b", "silhouette"),
                ("c", "global"),
            ):
                is_high = gaussian.metadata.stable_id == high.metadata.stable_id
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        hard_shell=not is_high,
                        hard_cycles=3 if is_high else 0,
                    )
                )
        window = self.policy.evidence_window(self.snapshot, tuple(observations), ())
        plan = self.policy.plan(self.snapshot, window, _joint(), BudgetEnvelope(3, 4))
        self.assertNotIn(
            high.metadata.stable_id,
            {item.metadata.stable_id for item in plan.final_gaussians},
        )
        self.assertIn(
            "persistent_hard_shell", {item.reason for item in plan.operations}
        )

    def test_invalid_source_is_removed_immediately_inside_grace(self):
        young = self.policy.initialize(_candidate_pool(), BudgetEnvelope(3, 4))
        invalid_id = max(
            young.gaussians, key=lambda item: item.metadata.priority
        ).metadata.stable_id
        observations = []
        for gaussian in young.gaussians:
            for view, stratum in (
                ("a", "global"),
                ("b", "silhouette"),
                ("c", "global"),
            ):
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        invalid=gaussian.metadata.stable_id == invalid_id,
                    )
                )
        window = self.policy.evidence_window(young, tuple(observations), ())
        plan = self.policy.plan(young, window, _bootstrap(), BudgetEnvelope(3, 4))
        self.assertNotIn(
            invalid_id,
            {item.metadata.stable_id for item in plan.final_gaussians},
        )
        self.assertEqual(1, plan.diagnostics.mandatory_mutations)

    def test_mutation_rate_cap_limits_ordinary_prunes(self):
        sources = tuple(
            _source(f"source-{index:02d}", (index * 0.001, 0.0, 0.0))
            for index in range(20)
        )
        snapshot = _mature(self.policy.initialize(sources, BudgetEnvelope(20, 22)))
        observations = []
        for gaussian in snapshot.gaussians:
            for view, stratum in (
                ("a", "global"),
                ("b", "silhouette"),
                ("c", "global"),
            ):
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        free_cycles=3,
                        **{CHANNEL_FREE_SPACE: 1.0},
                    )
                )
        window = self.policy.evidence_window(snapshot, tuple(observations), ())
        plan = self.policy.plan(snapshot, window, _joint(), BudgetEnvelope(20, 22))
        self.assertEqual(2, plan.diagnostics.mutation_cap)
        self.assertEqual(2, plan.diagnostics.ordinary_mutations)
        self.assertEqual(18, plan.active_after)

    def test_priority_only_breaks_same_tier_retention_ties(self):
        sources = (
            _source("low", (0.0, 0.0, 0.0), priority=0.1),
            _source("high", (0.01, 0.0, 0.0), priority=0.9),
        )
        snapshot = _mature(self.policy.initialize(sources, BudgetEnvelope(2, 3)))
        observations = []
        for gaussian in snapshot.gaussians:
            for view, stratum in (
                ("a", "global"),
                ("b", "silhouette"),
                ("c", "global"),
            ):
                observations.append(
                    _observation(
                        gaussian.metadata.stable_id,
                        view,
                        stratum=stratum,
                        free_cycles=3,
                        **{CHANNEL_FREE_SPACE: 1.0},
                    )
                )
        plan = self.policy.plan(
            snapshot,
            self.policy.evidence_window(snapshot, tuple(observations), ()),
            _joint(),
            BudgetEnvelope(2, 3),
        )
        retained_priorities = {item.metadata.priority for item in plan.final_gaussians}
        self.assertEqual({0.9}, retained_priorities)

    def test_no_donor_at_target_reports_saturation_without_budget_growth(self):
        demand = SurfaceDemand(
            _source("far-demand", (1.0, 0.0, 0.0)),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_COVERAGE: 1.0}),
        )
        plan = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand,)),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        self.assertEqual(3, plan.active_after)
        self.assertTrue(plan.diagnostics.saturation)
        self.assertEqual(("far-demand",), plan.diagnostics.unmet_demand_ids)

    def test_refinement_is_budget_neutral_and_bootstrap_never_grows(self):
        demand = SurfaceDemand(
            _source("near", (0.005, 0.0, 0.0)),
            persistence_cycles=3,
            channels=_channels(**{CHANNEL_DEPTH: 1.0}),
        )
        for phase in (_bootstrap(), _refinement()):
            with self.subTest(phase=phase.name):
                plan = self.policy.plan(
                    self.snapshot,
                    _window(self.policy, self.snapshot, demands=(demand,)),
                    phase,
                    BudgetEnvelope(4, 5),
                )
                self.assertLessEqual(plan.active_after, plan.active_before)
                self.assertFalse(
                    any(item.kind in {CLONE, SPLIT} for item in plan.operations)
                )

    def test_insufficient_stratified_window_cannot_trigger_ordinary_mutation(self):
        gaussian = self.snapshot.gaussians[0]
        observations = (
            _observation(
                gaussian.metadata.stable_id,
                "only-view",
                free_cycles=5,
                **{CHANNEL_FREE_SPACE: 1.0},
            ),
        )
        window = self.policy.evidence_window(self.snapshot, observations, ())
        plan = self.policy.plan(self.snapshot, window, _joint(), BudgetEnvelope(3, 4))
        self.assertEqual(3, plan.active_after)

    def test_plan_is_byte_equivalent_under_evidence_input_reordering(self):
        demand_a = SurfaceDemand(
            _source("a", (0.005, 0.0, 0.0)),
            3,
            _channels(**{CHANNEL_DEPTH: 0.8}),
        )
        demand_b = SurfaceDemand(
            _source("b", (0.006, 0.0, 0.0)),
            3,
            _channels(**{CHANNEL_COVERAGE: 0.9}),
        )
        budget = BudgetEnvelope(4, 5)
        first = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand_a, demand_b)),
            _joint(),
            budget,
        )
        second = self.policy.plan(
            self.snapshot,
            _window(
                self.policy,
                self.snapshot,
                demands=(demand_a, demand_b),
                reverse=True,
            ),
            _joint(),
            budget,
        )
        self.assertEqual(first.to_bytes(), second.to_bytes())
        different_environment = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, demands=(demand_a, demand_b)),
            _joint(),
            budget,
            environment_fingerprint="1" * 64,
        )
        self.assertNotEqual(first.to_bytes(), different_environment.to_bytes())


class ControlledLegacyDensityTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_density_policy(LEGACY_DENSITY_POLICY)
        self.snapshot = _mature(
            self.policy.initialize(_candidate_pool(), BudgetEnvelope(3, 4))
        )

    def test_initial_candidate_admission_matches_source_aware_policy(self):
        source_aware = load_density_policy(DENSITY_POLICY).initialize(
            _candidate_pool(), BudgetEnvelope(3, 4)
        )
        source_trainables = {
            item.metadata.anchor.source_id: item.trainable
            for item in source_aware.gaussians
        }
        legacy_trainables = {
            item.metadata.anchor.source_id: item.trainable
            for item in self.snapshot.gaussians
        }
        self.assertEqual(source_trainables, legacy_trainables)
        self.assertNotEqual(DENSITY_POLICY, self.policy.policy_id)
        self.assertEqual(64, len(self.policy.fingerprint))

    def test_gradient_only_reallocation_is_deterministic_and_budget_bounded(self):
        highest = self.snapshot.gaussians[0].metadata.stable_id
        overrides = {
            item.metadata.stable_id: {
                CHANNEL_PRESSURE: 1.0 if item.metadata.stable_id == highest else 0.0
            }
            for item in self.snapshot.gaussians
        }
        first = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, overrides),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        second = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, overrides, reverse=True),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        self.assertEqual(first.to_bytes(), second.to_bytes())
        self.assertEqual((3, 3), (first.active_after, first.peak_during_apply))
        self.assertEqual(1, first.diagnostics.ordinary_mutations)
        self.assertTrue(any(item.kind == CLONE for item in first.operations))
        self.assertTrue(any(item.kind == PRUNE for item in first.operations))

    def test_bootstrap_and_subthreshold_pressure_do_not_mutate(self):
        overrides = {
            item.metadata.stable_id: {CHANNEL_PRESSURE: 0.0001}
            for item in self.snapshot.gaussians
        }
        window = _window(self.policy, self.snapshot, overrides)
        for phase in (_bootstrap(), _joint()):
            plan = self.policy.plan(
                self.snapshot, window, phase, BudgetEnvelope(3, 4)
            )
            self.assertEqual(0, plan.diagnostics.ordinary_mutations)
            self.assertEqual((), plan.operations)

    def test_large_footprint_uses_legacy_split_without_exceeding_budget(self):
        highest = self.snapshot.gaussians[0].metadata.stable_id
        overrides = {
            highest: {CHANNEL_PRESSURE: 1.0, "footprint": 20.0},
        }
        plan = self.policy.plan(
            self.snapshot,
            _window(self.policy, self.snapshot, overrides),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        split = next(item for item in plan.operations if item.kind == SPLIT)
        self.assertEqual((highest,), split.source_ids)
        self.assertEqual(2, len(split.output_ids))
        self.assertEqual((3, 3), (plan.active_after, plan.peak_during_apply))

    def test_multiple_mutations_produce_atomically_valid_plan(self):
        count = 20
        candidates = CandidatePool(
            np.array([[index * 0.01, 0.0, 0.0] for index in range(count)]),
            np.array([[0.0, 0.0, 1.0]] * count),
            np.array([[64, 64, 64]] * count, dtype=np.uint8),
            np.zeros(count, dtype=np.int64),
            np.full(count, 0.5),
        )
        snapshot = _mature(
            self.policy.initialize(candidates, BudgetEnvelope(count, count + 2))
        )
        overrides = {
            item.metadata.stable_id: {CHANNEL_PRESSURE: 1.0}
            for item in snapshot.gaussians
        }
        plan = self.policy.plan(
            snapshot,
            _window(self.policy, snapshot, overrides),
            _joint(),
            BudgetEnvelope(count, count + 2),
        )

        final = validate_mutation_plan(
            plan,
            tuple(item.metadata.stable_id for item in snapshot.gaussians),
        )

        self.assertEqual(count, len(final))
        self.assertEqual(2, plan.diagnostics.ordinary_mutations)

    def test_donor_ranking_is_computed_once_per_candidate(self):
        count = 100
        candidates = CandidatePool(
            np.array([[index * 0.01, 0.0, 0.0] for index in range(count)]),
            np.array([[0.0, 0.0, 1.0]] * count),
            np.array([[64, 64, 64]] * count, dtype=np.uint8),
            np.zeros(count, dtype=np.int64),
            np.full(count, 0.5),
        )
        snapshot = _mature(
            self.policy.initialize(candidates, BudgetEnvelope(count, count + 10))
        )
        overrides = {
            item.metadata.stable_id: {CHANNEL_PRESSURE: 1.0}
            for item in snapshot.gaussians
        }

        with patch.object(
            self.policy,
            "_legacy_donor_key",
            wraps=self.policy._legacy_donor_key,
        ) as donor_key:
            plan = self.policy.plan(
                snapshot,
                _window(self.policy, snapshot, overrides),
                _joint(),
                BudgetEnvelope(count, count + 10),
            )

        self.assertEqual(10, plan.diagnostics.ordinary_mutations)
        self.assertEqual(count - 10, donor_key.call_count)


class DensityCheckpointAndAtomicApplyTests(unittest.TestCase):
    def test_checkpoint_preserves_metadata_evidence_budget_and_rng(self):
        policy = load_density_policy(DENSITY_POLICY)
        snapshot = _mature(policy.initialize(_candidate_pool(), BudgetEnvelope(3, 4)))
        window = _window(policy, snapshot)
        content = checkpoint_bytes(
            snapshot, window, BudgetEnvelope(3, 4), policy, "rng-state-v1"
        )
        document = verify_checkpoint(content, policy)
        self.assertEqual(DENSITY_POLICY, document["policy_id"])
        self.assertEqual("rng-state-v1", document["rng_state"])
        self.assertEqual(3, len(document["snapshot"]))
        self.assertEqual(window.fingerprint, document["evidence"]["fingerprint"])
        restored = restore_checkpoint(content, policy)
        self.assertEqual(snapshot, restored.snapshot)
        self.assertEqual(window, restored.evidence)
        self.assertEqual(BudgetEnvelope(3, 4), restored.budget)
        self.assertEqual("rng-state-v1", restored.rng_state)
        self.assertEqual("0" * 64, restored.environment_fingerprint)
        self.assertEqual(
            content,
            checkpoint_bytes(
                restored.snapshot,
                restored.evidence,
                restored.budget,
                policy,
                restored.rng_state,
            ),
        )
        tampered = json.loads(content)
        tampered["budget"]["target"] = 99
        with self.assertRaises(DensityContractError):
            verify_checkpoint(json.dumps(tampered).encode(), policy)

    def test_atomic_apply_migrates_kept_optimizer_rows_and_zeros_new_rows(self):
        policy = load_density_policy(DENSITY_POLICY)
        snapshot = _mature(policy.initialize(_candidate_pool(), BudgetEnvelope(2, 3)))
        demand = SurfaceDemand(
            _source("near", (0.005, 0.0, 0.0)),
            3,
            _channels(**{CHANNEL_DEPTH: 1.0}),
        )
        plan = policy.plan(
            snapshot,
            _window(policy, snapshot, demands=(demand,)),
            _joint(),
            BudgetEnvelope(3, 4),
        )
        self.assertTrue(any(item.kind in {CLONE, SPLIT} for item in plan.operations))
        growth = next(item for item in plan.operations if item.kind in {CLONE, SPLIT})
        parent = snapshot.by_id()[growth.source_ids[0]]
        for output_id in growth.output_ids:
            child = next(
                item
                for item in plan.final_gaussians
                if item.metadata.stable_id == output_id
            )
            self.assertEqual(parent.metadata.priority, child.metadata.priority)
        base = atomic_state_from_snapshot(snapshot)
        optimizer = {
            name: OptimizerMoments(np.full_like(value, 7.0), np.full_like(value, 11.0))
            for name, value in base.parameters.items()
        }
        state = AtomicTrainingState(base.parameters, optimizer, base.metadata)
        applied = apply_mutation_plan(state, plan)
        old_ids = {item.stable_id for item in state.metadata}
        for index, metadata in enumerate(applied.metadata):
            expected = 7.0 if metadata.stable_id in old_ids else 0.0
            self.assertTrue(np.all(applied.optimizer["xyz"].exp_avg[index] == expected))
        self.assertEqual(
            {"xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"},
            set(applied.parameters),
        )

    def test_apply_failure_never_partially_mutates_original_state(self):
        policy = load_density_policy(DENSITY_POLICY)
        snapshot = _mature(policy.initialize(_candidate_pool(), BudgetEnvelope(2, 3)))
        plan = policy.plan(
            snapshot,
            _window(policy, snapshot),
            _joint(),
            BudgetEnvelope(2, 3),
        )
        state = atomic_state_from_snapshot(snapshot)
        before = {name: value.copy() for name, value in state.parameters.items()}

        def fail(_candidate):
            raise RuntimeError("injected commit failure")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            apply_mutation_plan(state, plan, before_commit=fail)
        for name, value in before.items():
            np.testing.assert_array_equal(value, state.parameters[name])


class DensityCapabilityTests(unittest.TestCase):
    def test_policy_uses_exact_supervision_profile_contract(self):
        self.assertEqual("gosmos-exact-geometry/draft-1", SUPERVISION_PROFILE)


if __name__ == "__main__":
    unittest.main()
