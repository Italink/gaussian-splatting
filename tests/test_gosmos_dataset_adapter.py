import binascii
import io
import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gosmos_trainer.cli import run_request
from gosmos_trainer.contract import (
    CAPABILITIES_SCHEMA,
    CHECKPOINT_SCHEMA,
    DATASET_SCHEMA,
    SCENE_DATASET_SCHEMA,
    OUTPUT_PROFILE,
    RASTERIZER_CONTRACT,
    REQUEST_SCHEMA,
    ContractError,
    request_sha256,
)
from gosmos_trainer.dataset import (
    ViewRecord,
    _decode_png16,
    _decode_view,
    _dataset_hash_surface,
    _load_materials,
    derive_view_split,
    load_dataset,
)
from gosmos_trainer.events import EventWriter
from gosmos_trainer.probe import build_capabilities, collect_environment

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"
DATASET_FIXTURE = FIXTURE_ROOT / "gosmos_model_to_gs_v2"
PNG_FIXTURE = FIXTURE_ROOT / "png_moments_v1"


def make_capabilities() -> dict:
    return {
        "schema": CAPABILITIES_SCHEMA,
        "capability_sha256": "A" * 64,
        "source": {
            "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
            "content_sha256": "C" * 64,
        },
        "license": {"sha256": "B" * 64},
        "contracts": {
            "requests": [REQUEST_SCHEMA],
            "datasets": [DATASET_SCHEMA],
            "supervision_profiles": ["gosmos-exact-geometry/draft-1"],
            "density_policies": ["gosmos-source-aware-density/draft-1", "gosmos-capture-density/v2"],
            "output_profiles": [OUTPUT_PROFILE],
            "checkpoints": [CHECKPOINT_SCHEMA],
        },
    }


def make_request(dataset_path: Path) -> dict:
    document = {
        "schema": REQUEST_SCHEMA,
        "job_id": "00000000-0000-0000-0000-000000000001",
        "trainer_fingerprint": {
            "schema": "gosmos-trainer-fingerprint/v1",
            "source_id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
            "content_sha256": "C" * 64,
            "capability_sha256": "A" * 64,
            "license_sha256": "B" * 64,
        },
        "dataset": {"schema": DATASET_SCHEMA, "path": str(dataset_path)},
        "output": {
            "path": str(dataset_path.parent / "output"),
            "profile": OUTPUT_PROFILE,
        },
        "training": {
            "supervision_profile": "gosmos-exact-geometry/draft-1",
            "density_policy": "gosmos-source-aware-density/draft-1",
            "seed": 7,
            "fixed_updates": 10,
            "surface_shell_tolerance_multiplier": "1.000000",
            "budget": {"target": 100, "peak": 110},
        },
        "resume": {"checkpoint": None, "compatibility": CHECKPOINT_SCHEMA},
        "extensions": {},
    }
    document["request_sha256"] = request_sha256(document)
    return document


class DatasetAdapterTests(unittest.TestCase):
    def test_hdr_color_decode_preserves_highlights_and_free_space(self) -> None:
        dataset = load_dataset(DATASET_FIXTURE)
        record = ViewRecord(
            0, "color.png", "coverage.png", "geometry.png", 0.375, "train",
            color_decode_scale=8.0,
        )
        targets = _decode_view(PNG_FIXTURE.resolve(), record, dataset.cameras[0], 2, 1)
        np.testing.assert_allclose(
            targets.premultiplied_color[0, 0], [2.0, 0.0, 0.0], atol=8.0 / 65535.0
        )
        self.assertAlmostEqual(0.5, float(targets.coverage[0, 0]), delta=1.0 / 65535.0)
        np.testing.assert_array_equal(targets.premultiplied_color[0, 1], np.zeros(3))

    def test_translucent_surface_approximation_is_an_explicit_material_semantic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "materials.json").write_text(
                json.dumps(
                    {
                        "schema": "gosmos-material-semantics/v1",
                        "materials": [
                            {
                                "index": 0,
                                "slot": "Lens",
                                "asset": "/Game/Camera/Camera_Lens",
                                "classification": "translucent-approximation",
                                "mask_clip_value": 0.0,
                                "fingerprint": "A" * 64,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            materials = _load_materials(root)

        self.assertEqual(1, len(materials))
        self.assertEqual("translucent-approximation", materials[0].classification)

    def test_real_ue_fixture_decodes_bit_exact_targets(self) -> None:
        first = load_dataset(DATASET_FIXTURE)
        second = load_dataset(DATASET_FIXTURE)
        self.assertEqual(
            "BFEF0F9C7F55B28BE0B8B168424CE36975220FEF987042E0B7A115C4D964B1B2",
            first.dataset_sha256,
        )
        self.assertEqual(first.dataset_sha256, second.dataset_sha256)
        self.assertEqual((0,), tuple(view.camera_index for view in first.views))
        self.assertEqual(("train",), tuple(view.split for view in first.views))
        self.assertEqual((1, 3), first.candidates.positions.shape)
        self.assertEqual((1, 3), first.surface.triangles.shape)

        targets = first.load_view(0)
        np.testing.assert_array_equal(
            targets.coverage, np.ones((2, 2), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            targets.premultiplied_color, np.zeros((2, 2, 3), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            targets.premultiplied_inverse_depth, np.ones((2, 2), dtype=np.float32)
        )
        np.testing.assert_allclose(
            targets.premultiplied_normal,
            np.broadcast_to(np.array([0.0, 0.0, -1.0]), (2, 2, 3)),
            atol=2.0 / 65535.0,
            rtol=0.0,
        )
        packed = first.load_packed_view(0)
        self.assertEqual(np.uint16, packed.color.dtype)
        self.assertEqual((2, 2, 3), packed.color.shape)
        self.assertEqual((2, 2), packed.coverage.shape)
        self.assertEqual((2, 2, 4), packed.geometry.shape)
        self.assertTrue((packed.coverage == 65535).all())
        repeated = second.load_view(0)
        np.testing.assert_array_equal(targets.coverage, repeated.coverage)
        np.testing.assert_array_equal(
            targets.premultiplied_normal, repeated.premultiplied_normal
        )
        np.testing.assert_array_equal(
            first.candidates.positions, second.candidates.positions
        )
        query_point = np.array([0.1, -0.2, -0.2])
        first_query = first.surface_query.nearest(query_point)
        second_query = second.surface_query.nearest(query_point)
        self.assertEqual(first_query.triangle_index, second_query.triangle_index)
        np.testing.assert_array_equal(
            first_query.closest_point, second_query.closest_point
        )

    def test_all_captured_views_are_training_views_by_default(self) -> None:
        first = tuple(derive_view_split(index, 16) for index in range(16))
        second = tuple(derive_view_split(index, 16) for index in range(16))
        self.assertEqual(first, second)
        self.assertEqual(("train",) * 16, first)

    def test_benchmark_holdout_policy_keeps_evaluation_views_out_of_training(self) -> None:
        splits = tuple(
            derive_view_split(index, 16, policy="benchmark_holdout")
            for index in range(16)
        )

        self.assertEqual(
            (0, 8),
            tuple(index for index, split in enumerate(splits) if split == "acceptance"),
        )
        self.assertEqual(
            (4, 12),
            tuple(index for index, split in enumerate(splits) if split == "calibration"),
        )
        self.assertEqual(12, sum(split == "train" for split in splits))

    def test_dataset_adapter_accepts_an_explicit_benchmark_holdout_policy(self) -> None:
        dataset = load_dataset(
            DATASET_FIXTURE,
            view_split_policy="benchmark_holdout",
        )

        self.assertEqual((0,), tuple(view.camera_index for view in dataset.views))
        self.assertEqual(("train",), tuple(view.split for view in dataset.views))

    def test_dataset_adapter_rejects_an_unknown_view_split_policy(self) -> None:
        with self.assertRaises(ContractError) as raised:
            load_dataset(DATASET_FIXTURE, view_split_policy="implicit_magic")

        self.assertEqual("dataset_invalid", raised.exception.code)

    def test_validated_packed_train_view_is_consumed_before_redecode(self) -> None:
        dataset = load_dataset(
            DATASET_FIXTURE,
            cache_packed_splits=frozenset({"train"}),
        )

        self.assertEqual({0}, set(dataset._packed_view_cache or {}))
        cached = dataset.load_packed_view(0)
        self.assertEqual({}, dataset._packed_view_cache)
        decoded = dataset.load_packed_view(0)
        np.testing.assert_array_equal(cached.color, decoded.color)
        np.testing.assert_array_equal(cached.coverage, decoded.coverage)
        np.testing.assert_array_equal(cached.geometry, decoded.geometry)

    def test_unknown_packed_cache_split_is_rejected(self) -> None:
        with self.assertRaises(ContractError) as raised:
            load_dataset(
                DATASET_FIXTURE,
                cache_packed_splits=frozenset({"unknown"}),
            )

        self.assertEqual("dataset_invalid", raised.exception.code)

    def test_png_moment_fixture_preserves_free_space_bias_and_inverse_z(self) -> None:
        dataset = load_dataset(DATASET_FIXTURE)
        record = ViewRecord(
            0, "color.png", "coverage.png", "geometry.png", 0.375, "train"
        )
        targets = _decode_view(PNG_FIXTURE.resolve(), record, dataset.cameras[0], 2, 1)
        np.testing.assert_allclose(
            targets.premultiplied_color[0, 0], [0.25, 0.0, 0.0], atol=1.0 / 65535.0
        )
        self.assertAlmostEqual(0.5, float(targets.coverage[0, 0]), delta=1.0 / 65535.0)
        self.assertAlmostEqual(
            0.375, float(targets.premultiplied_inverse_depth[0, 0]), delta=1.0 / 65535.0
        )
        np.testing.assert_allclose(
            targets.premultiplied_normal[0, 0], [0.0, 0.25, 0.25], atol=2.0 / 65535.0
        )
        np.testing.assert_array_equal(
            targets.premultiplied_color[0, 1], np.zeros(3, dtype=np.float32)
        )
        self.assertEqual(0.0, float(targets.coverage[0, 1]))
        self.assertEqual(0.0, float(targets.premultiplied_inverse_depth[0, 1]))
        np.testing.assert_array_equal(
            targets.premultiplied_normal[0, 1], np.zeros(3, dtype=np.float32)
        )

    def test_camera_rays_and_coordinate_round_trip_are_exact(self) -> None:
        dataset = load_dataset(DATASET_FIXTURE)
        unreal = np.array([[100.0, 200.0, 300.0], [-25.0, 50.0, 75.0]])
        training = dataset.transform.unreal_centimeters_to_training_meters(unreal)
        np.testing.assert_array_equal(training[0], [1.0, -3.0, -2.0])
        np.testing.assert_allclose(
            dataset.transform.training_meters_to_unreal_centimeters(training),
            unreal,
            atol=1.0e-12,
            rtol=0.0,
        )
        camera = dataset.cameras[0]
        origin, direction = camera.ray(1, 1)
        x, y, depth = camera.project(origin + direction * 2.0)
        self.assertAlmostEqual(1.5, x, places=12)
        self.assertAlmostEqual(1.5, y, places=12)
        self.assertGreater(depth, 0.0)

    def test_png_crc_and_color_transform_metadata_are_rejected(self) -> None:
        source = (PNG_FIXTURE / "color.png").read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            corrupted_path = Path(temporary) / "corrupted.png"
            corrupted = bytearray(source)
            corrupted[-1] ^= 1
            corrupted_path.write_bytes(corrupted)
            with self.assertRaises(ContractError) as raised:
                _decode_png16(corrupted_path, 4, 2, 1)
            self.assertEqual("dataset_png_invalid", raised.exception.code)

            color_managed_path = Path(temporary) / "color-managed.png"
            chunk_type = b"sRGB"
            chunk_data = b"\x00"
            chunk = (
                struct.pack(">I", len(chunk_data))
                + chunk_type
                + chunk_data
                + struct.pack(
                    ">I", binascii.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
                )
            )
            iend_start = source.rfind(b"IEND") - 4
            color_managed_path.write_bytes(
                source[:iend_start] + chunk + source[iend_start:]
            )
            with self.assertRaises(ContractError) as raised:
                _decode_png16(color_managed_path, 4, 2, 1)
            self.assertEqual("dataset_png_invalid", raised.exception.code)

    def test_all_hash_version_and_manifest_failures_are_typed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            shutil.copytree(DATASET_FIXTURE, root)
            geometry = root / "views" / "000000" / "geometry.png"
            geometry.write_bytes(geometry.read_bytes() + b"tamper")
            with self.assertRaises(ContractError) as raised:
                load_dataset(root)
            self.assertEqual("dataset_hash_mismatch", raised.exception.code)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            shutil.copytree(DATASET_FIXTURE, root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["views"][0]["inverse_depth_scale"] = 0.5
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ContractError) as raised:
                load_dataset(root)
            self.assertEqual("dataset_hash_mismatch", raised.exception.code)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            shutil.copytree(DATASET_FIXTURE, root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema"] = "gosmos-model-to-gs/v1"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ContractError) as raised:
                load_dataset(root)
            self.assertEqual("dataset_unsupported_version", raised.exception.code)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "colmap-only"
            (root / "sparse" / "0").mkdir(parents=True)
            with self.assertRaises(ContractError) as raised:
                load_dataset(root)
            self.assertEqual("dataset_missing", raised.exception.code)

    def test_probe_advertises_only_the_implemented_dataset_contract(self) -> None:
        repository = Path(__file__).resolve().parent.parent
        capabilities = build_capabilities(
            repository,
            source={
                "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
                "content_sha256": "C" * 64,
            },
            environment={
                "imports_ok": True,
                "cuda_available": True,
                "smoke_ok": True,
                "rasterizer_contract": RASTERIZER_CONTRACT,
                "rasterizer_contract_ok": True,
                "masked_contribution_contract_ok": True,
            },
        )
        incomplete_environment = build_capabilities(
            repository,
            source={
                "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
                "content_sha256": "C" * 64,
            },
            environment={"imports_ok": True, "cuda_available": True, "smoke_ok": True},
        )
        self.assertTrue(capabilities["ready"])
        self.assertFalse(incomplete_environment["ready"])
        self.assertEqual([DATASET_SCHEMA, SCENE_DATASET_SCHEMA], capabilities["contracts"]["datasets"])
        self.assertEqual(
            [
                "gosmos-exact-geometry/draft-1",
                "gosmos-rgb-only-controlled/draft-1",
                "gosmos-capture-supervision/v2",
            ],
            capabilities["contracts"]["supervision_profiles"],
        )
        self.assertEqual(
            ["gosmos-source-aware-density/draft-1", "gosmos-capture-density/v2"],
            capabilities["contracts"]["density_policies"],
        )
        self.assertEqual(
            [RASTERIZER_CONTRACT], capabilities["contracts"]["rasterizers"]
        )
        self.assertIn("deterministic_surface_queries", capabilities["features"])
        self.assertIn("native_raster_geometry_moments", capabilities["features"])
        self.assertIn("exact_geometry_supervision_draft", capabilities["features"])
        self.assertIn("typed_density_evidence", capabilities["features"])
        self.assertIn("source_aware_density_draft", capabilities["features"])
        self.assertIn(
            "visible_multiview_appearance_initialization", capabilities["features"]
        )
        self.assertIn("atomic_mutation_plan_v1", capabilities["features"])
        self.assertIn("controlled_benchmark_variants_v1", capabilities["features"])
        self.assertIn("scale_aware_projection_frustum_v1", capabilities["features"])

    def test_cli_validates_native_dataset_and_never_falls_back_to_colmap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            request_path = Path(temporary) / "request.json"
            request_path.write_text(
                json.dumps(make_request(DATASET_FIXTURE.resolve())), encoding="utf-8"
            )
            stream = io.StringIO()
            summary = SimpleNamespace(
                ply_path=Path(temporary) / "point_cloud.ply",
                result_path=Path(temporary) / "trainer-result.json",
            )
            with (
                patch(
                    "gosmos_trainer.cli.build_capabilities",
                    return_value=make_capabilities(),
                ),
                patch("gosmos_trainer.training.execute_training", return_value=summary),
            ):
                exit_code = run_request(request_path, EventWriter(stream))
            events = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(0, exit_code)
            dataset_event = next(
                event["payload"]
                for event in events
                if event["payload"].get("state") == "dataset_validated"
            )
            self.assertEqual(1, dataset_event["views"])
            self.assertEqual(1, dataset_event["training_views"])
            self.assertEqual("all_train", dataset_event["view_split_policy"])
            self.assertEqual("succeeded", events[-1]["payload"]["status"])

            colmap_root = Path(temporary) / "colmap"
            (colmap_root / "sparse" / "0").mkdir(parents=True)
            request_path.write_text(
                json.dumps(make_request(colmap_root)), encoding="utf-8"
            )
            stream = io.StringIO()
            with patch(
                "gosmos_trainer.cli.build_capabilities",
                return_value=make_capabilities(),
            ):
                exit_code = run_request(request_path, EventWriter(stream))
            events = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(2, exit_code)
            self.assertEqual("dataset_missing", events[-2]["payload"]["code"])

    def test_exact_training_smoke_writes_and_validates_standard_ply(self) -> None:
        repository = Path(__file__).resolve().parent.parent
        environment = collect_environment()
        if not (
            environment.get("cuda_available")
            and environment.get("imports_ok")
            and environment.get("smoke_ok")
        ):
            self.skipTest("CUDA Trainer environment is unavailable")
        capabilities = build_capabilities(
            repository,
            source={
                "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
                "content_sha256": "C" * 64,
            },
            environment=environment,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_path = root / "dataset"
            shutil.copytree(DATASET_FIXTURE, dataset_path)
            original_dataset = load_dataset(dataset_path)
            initial_path = dataset_path / "initial_points.ply"
            initial_path.write_text(initial_path.read_text().replace(
                "0.10000000000000001 -0.29999999999999999", "0.10000000000000001 0"
            ), encoding="ascii")
            manifest = json.loads((dataset_path / "manifest.json").read_text())
            for item in manifest["files"]:
                content = (dataset_path / item["path"]).read_bytes()
                item.update(sha256=hashlib.sha256(content).hexdigest().upper(), bytes=len(content))
            surface = _dataset_hash_surface(manifest, original_dataset.views,
                                           {item["path"]: item["sha256"] for item in manifest["files"]})
            manifest["dataset_sha256"] = hashlib.sha256(surface.encode()).hexdigest().upper()
            (dataset_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            document = make_request(dataset_path.resolve())
            document["output"]["path"] = str(root / "output")
            document["training"]["fixed_updates"] = 3
            document["training"]["budget"] = {"target": 1, "peak": 1}
            document["trainer_fingerprint"] = {
                "schema": "gosmos-trainer-fingerprint/v1",
                "source_id": capabilities["source"]["id"],
                "content_sha256": capabilities["source"]["content_sha256"],
                "capability_sha256": capabilities["capability_sha256"],
                "license_sha256": capabilities["license"]["sha256"],
            }
            document["request_sha256"] = request_sha256(document)
            request_path = root / "request.json"
            request_path.write_text(json.dumps(document), encoding="utf-8")
            stream = io.StringIO()
            with patch(
                "gosmos_trainer.cli.build_capabilities", return_value=capabilities
            ):
                exit_code = run_request(request_path, EventWriter(stream))
            events = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(
                0,
                exit_code,
                next(
                    (
                        event["payload"]
                        for event in events
                        if event["type"] == "failure"
                    ),
                    None,
                ),
            )
            self.assertEqual("succeeded", events[-1]["payload"]["status"])
            ply_path = (
                root / "output" / "point_cloud" / "iteration_3" / "point_cloud.ply"
            )
            self.assertTrue(ply_path.is_file())
            from gosmos_trainer.training import validate_standard_ply

            self.assertEqual(1, validate_standard_ply(ply_path, 1, 1))
            self.assertTrue((root / "output" / "trainer-result.json").is_file())
            self.assertTrue(
                (root / "output" / "checkpoints" / "iteration_3.pt").is_file()
            )
            checkpoint = root / "output" / "checkpoints" / "iteration_3.pt"
            document["resume"]["checkpoint"] = str(checkpoint)
            document["request_sha256"] = request_sha256(document)
            request_path.write_text(json.dumps(document), encoding="utf-8")
            resumed_stream = io.StringIO()
            with patch(
                "gosmos_trainer.cli.build_capabilities", return_value=capabilities
            ):
                resumed_code = run_request(request_path, EventWriter(resumed_stream))
            resumed_events = [
                json.loads(line) for line in resumed_stream.getvalue().splitlines()
            ]
            self.assertEqual(
                0,
                resumed_code,
                next(
                    (
                        event["payload"]
                        for event in resumed_events
                        if event["type"] == "failure"
                    ),
                    None,
                ),
            )
            self.assertTrue(
                any(
                    event["payload"].get("state") == "resumed"
                    for event in resumed_events
                )
            )

            import torch

            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual("gosmos-training-checkpoint-payload/v2", payload["schema"])
            self.assertIn("history", payload["density_evidence_state"])
            self.assertEqual(2, payload["surface_demand_state"]["cycle"])

            for mutation_name, mutate in (
                ("missing-density-state", lambda payload: payload.pop("density_evidence_state")),
                ("missing-demand-state", lambda payload: payload.pop("surface_demand_state")),
                ("invalid-safety-history", lambda payload: payload["density_evidence_state"].__setitem__("history", {"bad": (-1, 0)})),
                (
                    "missing-appearance",
                    lambda payload: payload.pop("appearance_reference_colors"),
                ),
                (
                    "unknown-root",
                    lambda payload: payload.__setitem__("legacy_backend", "graphdeco"),
                ),
            ):
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                mutate(payload)
                invalid_checkpoint = root / f"{mutation_name}.pt"
                torch.save(payload, invalid_checkpoint)
                document["resume"]["checkpoint"] = str(invalid_checkpoint)
                document["request_sha256"] = request_sha256(document)
                request_path.write_text(json.dumps(document), encoding="utf-8")
                invalid_stream = io.StringIO()
                with patch(
                    "gosmos_trainer.cli.build_capabilities", return_value=capabilities
                ):
                    invalid_code = run_request(
                        request_path, EventWriter(invalid_stream)
                    )
                invalid_events = [
                    json.loads(line) for line in invalid_stream.getvalue().splitlines()
                ]
                self.assertEqual(4, invalid_code)
                self.assertEqual(
                    "checkpoint_invalid", invalid_events[-2]["payload"]["code"]
                )

            document["resume"]["checkpoint"] = str(checkpoint)
            document["training"]["seed"] += 1
            document["request_sha256"] = request_sha256(document)
            request_path.write_text(json.dumps(document), encoding="utf-8")
            incompatible_stream = io.StringIO()
            with patch(
                "gosmos_trainer.cli.build_capabilities", return_value=capabilities
            ):
                incompatible_code = run_request(
                    request_path, EventWriter(incompatible_stream)
                )
            incompatible_events = [
                json.loads(line) for line in incompatible_stream.getvalue().splitlines()
            ]
            self.assertEqual(4, incompatible_code)
            self.assertEqual(
                "checkpoint_incompatible", incompatible_events[-2]["payload"]["code"]
            )


if __name__ == "__main__":
    unittest.main()
