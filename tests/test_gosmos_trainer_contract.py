import io
import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from gosmos_trainer.contract import (
    CAPABILITIES_SCHEMA,
    CHECKPOINT_SCHEMA,
    DATASET_SCHEMA,
    OUTPUT_PROFILE,
    LEGACY_DENSITY_POLICY,
    RGB_ONLY_SUPERVISION_PROFILE,
    REQUEST_SCHEMA,
    ContractError,
    request_sha256,
    validate_request,
)
from gosmos_trainer.events import EventProtocolError, EventWriter
from gosmos_trainer.probe import _run, parse_nested_revisions


def make_request() -> dict:
    document = {
        "schema": REQUEST_SCHEMA,
        "job_id": "00000000-0000-0000-0000-000000000001",
        "trainer_fingerprint": {
            "schema": "gosmos-trainer-fingerprint/v1",
            "commit": "0123456789abcdef",
            "capability_sha256": "A" * 64,
            "license_sha256": "B" * 64,
            "nested_revisions": [],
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
        "license": {"acknowledged": True},
        "extensions": {},
    }
    document["request_sha256"] = request_sha256(document)
    return document


def make_capabilities() -> dict:
    return {
        "schema": CAPABILITIES_SCHEMA,
        "capability_sha256": "A" * 64,
        "source": {"commit": "0123456789abcdef", "nested_revisions": []},
        "license": {"sha256": "B" * 64},
        "contracts": {
            "requests": [REQUEST_SCHEMA],
            "datasets": [DATASET_SCHEMA],
            "supervision_profiles": ["gosmos-exact-geometry/draft-1"],
            "density_policies": ["gosmos-source-aware-density/draft-1"],
            "output_profiles": [OUTPUT_PROFILE],
            "checkpoints": [CHECKPOINT_SCHEMA],
        },
    }


class TrainerRequestTests(unittest.TestCase):
    def test_valid_request_has_stable_hash(self) -> None:
        document = make_request()
        validate_request(document, make_capabilities())
        self.assertEqual(
            "D208E0453AEA43E4E10EA3DCBCF417F4CE55A090F0C2D555562E409DD4886C68",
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

    def test_version_hash_and_license_are_required(self) -> None:
        document = make_request()
        document["schema"] = "gosmos-trainer-request/v2"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("unsupported_version", raised.exception.code)

        document = make_request()
        document["license"]["acknowledged"] = False
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("license_not_acknowledged", raised.exception.code)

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

    def test_only_sealed_benchmark_variant_combinations_are_accepted(self) -> None:
        document = make_request()
        document["training"]["supervision_profile"] = RGB_ONLY_SUPERVISION_PROFILE
        document["training"]["density_policy"] = LEGACY_DENSITY_POLICY
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError) as raised:
            validate_request(document)
        self.assertEqual("unsupported_variant", raised.exception.code)


class EventWriterTests(unittest.TestCase):
    def test_event_stream_is_ndjson_and_terminal_is_unique(self) -> None:
        stream = io.StringIO()
        writer = EventWriter(stream)
        writer.emit("progress", {"phase": "bootstrap", "completed": 1, "total": 10})
        writer.emit("terminal", {"status": "succeeded", "exit_code": 0})
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([1, 2], [event["sequence"] for event in events])
        self.assertEqual("terminal", events[-1]["type"])
        with self.assertRaises(EventProtocolError):
            writer.emit("terminal", {"status": "failed", "exit_code": 2})


class ProbeTests(unittest.TestCase):
    def test_git_probe_does_not_inherit_host_stdin_handle(self) -> None:
        completed = subprocess.CompletedProcess(["git", "status"], 0, "", "")
        with mock.patch(
            "gosmos_trainer.probe.subprocess.run", return_value=completed
        ) as run:
            self.assertIs(completed, _run(["git", "status"], Path("C:/Trainer")))
        self.assertIs(subprocess.DEVNULL, run.call_args.kwargs["stdin"])

    def test_nested_revision_parser_preserves_git_state(self) -> None:
        revisions = parse_nested_revisions(
            " 0123456789abcdef submodules/clean (heads/main)\n"
            "+abcdef0123456789 submodules/mismatch (heads/main)\n"
            "-fedcba9876543210 submodules/missing\n"
        )
        self.assertEqual(
            ["clean", "mismatch", "uninitialized"],
            [revision["status"] for revision in revisions],
        )


if __name__ == "__main__":
    unittest.main()
