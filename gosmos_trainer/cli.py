import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .contract import ContractError, validate_request
from .events import EventWriter
from .probe import build_capabilities


def _repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_request(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(
            "invalid_document", f"Unable to read Trainer request: {error}"
        ) from error
    if not isinstance(document, dict):
        raise ContractError(
            "invalid_document", "Trainer request root must be an object"
        )
    return document


def run_request(path: Path, writer: EventWriter | None = None) -> int:
    event_writer = writer or EventWriter()
    event_writer.emit("lifecycle", {"state": "validating"})
    try:
        capabilities = build_capabilities(_repository_root())
        document = _load_request(path)
        validate_request(document, capabilities)
        from .contract import ALL_TRAIN_VIEW_SPLIT_POLICY
        from .dataset import load_dataset

        view_split_policy = document["extensions"].get(
            "view_split_policy", ALL_TRAIN_VIEW_SPLIT_POLICY
        )
        dataset = load_dataset(
            Path(document["dataset"]["path"]),
            expected_schema=document["dataset"]["schema"],
            view_split_policy=view_split_policy,
            cache_packed_splits=frozenset({"train"}),
        )
        if dataset.capture_plan_identity and document["dataset"].get("capture_plan_identity") != dataset.capture_plan_identity:
            raise ContractError("capture_plan_mismatch", "Request and Dataset Capture Plan identities differ")

    except ContractError as error:
        event_writer.emit(
            "failure",
            {"code": error.code, "message": str(error), "retryable": False},
        )
        event_writer.emit("terminal", {"status": "failed", "exit_code": 2})
        return 2
    except Exception as error:  # noqa: BLE001
        event_writer.emit(
            "failure",
            {"code": "probe_failed", "message": str(error), "retryable": True},
        )
        event_writer.emit("terminal", {"status": "failed", "exit_code": 3})
        return 3

    event_writer.emit(
        "lifecycle",
        {
            "state": "dataset_validated",
            "dataset_sha256": dataset.dataset_sha256,
            "views": len(dataset.views),
            "training_views": len(dataset.views_for_split("train")),
            "view_split_policy": view_split_policy,
            "surface_triangles": len(dataset.surface.triangles) if dataset.surface is not None else 0,
            "candidates": len(dataset.candidates.positions),
        },
    )
    try:
        if dataset.surface is None:
            from .scene_training import execute_scene_training as execute_training
        else:
            from .training import execute_training

        summary = execute_training(document, dataset, capabilities, event_writer)
    except Exception as error:  # noqa: BLE001
        code = getattr(error, "code", "training_failed")
        retryable = bool(getattr(error, "retryable", False))
        event_writer.emit(
            "failure",
            {"code": code, "message": str(error), "retryable": retryable},
        )
        event_writer.emit("terminal", {"status": "failed", "exit_code": 4})
        return 4
    event_writer.emit(
        "terminal",
        {
            "status": "succeeded",
            "exit_code": 0,
            "ply": str(summary.ply_path),
            "result": str(summary.result_path),
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gosmos Trainer Contract entry point")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("probe", help="Print side-effect-free Trainer capabilities")
    run_parser = subparsers.add_parser("run", help="Run a versioned Trainer request")
    run_parser.add_argument("--request", required=True, type=Path)
    return parser


def main(arguments: list[str] | None = None) -> int:
    options = build_parser().parse_args(arguments)
    if options.command == "probe":
        try:
            print(
                json.dumps(
                    build_capabilities(_repository_root()),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            return 0
        except Exception as error:  # noqa: BLE001
            print(
                json.dumps(
                    {"error": str(error)}, ensure_ascii=False, separators=(",", ":")
                )
            )
            return 3

    writer = EventWriter()
    try:
        return run_request(options.request, writer)
    except KeyboardInterrupt:
        if not writer.terminal_written:
            writer.emit("terminal", {"status": "cancelled", "exit_code": 130})
        return 130


if __name__ == "__main__":
    sys.exit(main())
