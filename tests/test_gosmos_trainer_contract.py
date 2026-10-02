import io
import json
import unittest
from pathlib import Path

from gosmos_trainer.contract import (
    CAPABILITIES_SCHEMA,
    CHECKPOINT_SCHEMA,
    DATASET_SCHEMA,
    DENSITY_POLICIES,
    DENSITY_POLICY,
    OUTPUT_PROFILE,
    RGB_ONLY_SUPERVISION_PROFILE,
    SCENE_DENSITY_POLICY,
    SCENE_SUPERVISION_PROFILE,
    REQUEST_SCHEMA,
    SEED_SET_REFERENCE_SCHEMA,
    SUPERVISION_PROFILE,
    SUPPORTED_TRAINING_VARIANTS,
    ContractError,
    request_sha256,
    validate_request,
)
from gosmos_trainer.events import EventProtocolError, EventWriter


def make_request() -> dict:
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
        "dataset": {"schema": DATASET_SCHEMA, "path": "C:/Dataset Path"},
        "output": {"path": "C:/Output Path", "profile": OUTPUT_PROFILE},
        "training": {
            "supervision_profile": "gosmos-exact-geometry/draft-1",
            "density_policy": "gosmos-source-aware-density/draft-1",
            "seed": 7,
            "fixed_updates": 30000,
            "surface_shell_tolerance_multiplier": "1.000000",
            "budget": {"target": 100000, "peak": 110000},
        },
        "resume": {"checkpoint": None, "compatibility": CHECKPOINT_SCHEMA},
        "extensions": {},
    }
    document["request_sha256"] = request_sha256(document)
    return document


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
            "density_policies": ["gosmos-source-aware-density/draft-1"],
            "output_profiles": [OUTPUT_PROFILE],
            "checkpoints": [CHECKPOINT_SCHEMA],
            "initializations": [SEED_SET_REFERENCE_SCHEMA],
        },
    }


class TrainerRequestTests(unittest.TestCase):
    def test_valid_request_has_stable_hash(self) -> None:
        document = make_request()
        validate_request(document, make_capabilities())
        self.assertEqual(
            "2D6809C818C504EA5953A9321D96A5809E30B82864DEA7CE82E3BF44AC48A424",
            document["request_sha256"],
        )
        self.assertEqual(
            document["request_sha256"], request_sha256(json.loads(json.dumps(document)))
        )

    def test_unknown_field_is_rejected(self) -> None:
        document = make_request()
        document["raw_train_argument"] = "--lambda_dssim"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaisesRegex(ContractError, "unknown fields") as raised:
            validate_request(document)
        self.assertEqual("unknown_field", raised.exception.code)

        document = make_request()
        document["extensions"]["legacy_backend"] = "graphdeco"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaisesRegex(ContractError, "unknown fields") as raised:
            validate_request(document)
        self.assertEqual("unknown_field", raised.exception.code)

    def test_version_and_hash_shape_are_required(self) -> None:
        document = make_request()
        document["schema"] = "gosmos-trainer-request/v2"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("unsupported_version", raised.exception.code)

        document = make_request()
        document["license"] = {"acknowledged": True}
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("unknown_field", raised.exception.code)

        document = make_request()
        document["training"]["fixed_updates"] += 1
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("hash_mismatch", raised.exception.code)

    def test_missing_capability_is_rejected(self) -> None:
        capabilities = make_capabilities()
        capabilities["contracts"]["density_policies"] = []
        with self.assertRaises(ContractError) as raised:
            validate_request(make_request(), capabilities)
        self.assertEqual("unsupported_capability", raised.exception.code)

    def test_supported_training_variants_are_the_exact_current_matrix(self) -> None:
        self.assertEqual((DENSITY_POLICY, SCENE_DENSITY_POLICY), DENSITY_POLICIES)
        self.assertEqual(
            (
                (SUPERVISION_PROFILE, DENSITY_POLICY),
                (RGB_ONLY_SUPERVISION_PROFILE, DENSITY_POLICY),
                (SCENE_SUPERVISION_PROFILE, SCENE_DENSITY_POLICY),
            ),
            SUPPORTED_TRAINING_VARIANTS,
        )
        for supervision_profile in (
            SUPERVISION_PROFILE,
            RGB_ONLY_SUPERVISION_PROFILE,
        ):
            document = make_request()
            document["training"]["supervision_profile"] = supervision_profile
            document["request_sha256"] = request_sha256(document)
            validate_request(document)

    def test_versioned_seed_set_reference_is_validated(self) -> None:
        document = make_request()
        document["extensions"]["initialization"] = {
            "schema": SEED_SET_REFERENCE_SCHEMA,
            "path": "C:/Benchmark/SeedSet.json",
            "sha256": "C" * 64,
        }
        document["request_sha256"] = request_sha256(document)
        validate_request(document, make_capabilities())

        document["extensions"]["initialization"]["raw_flag"] = "--densify"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document, make_capabilities())
        self.assertEqual("unknown_field", raised.exception.code)

    def test_benchmark_view_holdout_is_an_explicit_request_policy(self) -> None:
        document = make_request()
        document["extensions"]["view_split_policy"] = "benchmark_holdout"
        document["request_sha256"] = request_sha256(document)
        validate_request(document, make_capabilities())

        document["extensions"]["view_split_policy"] = "implicit_magic"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document, make_capabilities())
        self.assertEqual("invalid_field", raised.exception.code)

        document["extensions"]["view_split_policy"] = {"mode": "benchmark_holdout"}
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document, make_capabilities())
        self.assertEqual("invalid_field", raised.exception.code)


class EventWriterTests(unittest.TestCase):
    def test_event_stream_is_ndjson_and_terminal_is_unique(self) -> None:
        stream = io.StringIO()
        writer = EventWriter(stream)
        writer.emit("progress", {"completed": 1, "total": 10})
        writer.emit(
            "terminal",
            {
                "status": "succeeded",
                "exit_code": 0,
                "ply": "out/point_cloud.ply",
                "result": "out/trainer-result.json",
            },
        )
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([1, 2], [event["sequence"] for event in events])
        self.assertEqual("terminal", events[-1]["type"])
        with self.assertRaises(EventProtocolError):
            writer.emit("terminal", {"status": "failed", "exit_code": 2})

    def test_event_payload_requires_the_exact_current_shape(self) -> None:
        invalid_events = (
            ("progress", {"phase": "bootstrap", "completed": 1, "total": 10}),
            ("metric", {"update": 1, "loss": 0.25}),
            ("failure", {"code": "failed", "message": "failure"}),
            ("terminal", {"status": "succeeded", "exit_code": 0}),
        )
        for event_type, payload in invalid_events:
            with self.subTest(event_type=event_type):
                with self.assertRaises(EventProtocolError):
                    EventWriter(io.StringIO()).emit(event_type, payload)


if __name__ == "__main__":
    unittest.main()
