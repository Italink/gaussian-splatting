import hashlib
import importlib
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .contract import (
    CAPABILITIES_SCHEMA,
    CHECKPOINT_SCHEMA,
    DATASET_SCHEMA,
    DENSITY_POLICIES,
    OUTPUT_PROFILE,
    RASTERIZER_CONTRACT,
    REQUEST_SCHEMA,
    SUPERVISION_PROFILES,
    sha256_json,
)

CommandRunner = Callable[[list[str], Path], subprocess.CompletedProcess[str]]


def _run(command: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )


def _git(command_runner: CommandRunner, root: Path, *arguments: str) -> str:
    result = command_runner(["git", *arguments], root)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(arguments)} failed")
    return result.stdout.rstrip()


def parse_nested_revisions(status: str) -> list[dict[str, str]]:
    revisions: list[dict[str, str]] = []
    status_names = {
        " ": "clean",
        "-": "uninitialized",
        "+": "mismatch",
        "U": "conflict",
    }
    for raw_line in status.splitlines():
        if not raw_line:
            continue
        marker = raw_line[0]
        parts = raw_line[1:].strip().split()
        if len(parts) < 2:
            raise RuntimeError(f"Invalid git submodule status line: {raw_line}")
        revisions.append(
            {
                "path": parts[1].replace("\\", "/"),
                "commit": parts[0],
                "status": status_names.get(marker, "unknown"),
            }
        )
    return sorted(revisions, key=lambda item: item["path"])


def collect_source(root: Path, command_runner: CommandRunner = _run) -> dict[str, Any]:
    return {
        "remote_url": _git(command_runner, root, "remote", "get-url", "origin"),
        "commit": _git(command_runner, root, "rev-parse", "HEAD"),
        "dirty": bool(_git(command_runner, root, "status", "--porcelain")),
        "nested_revisions": parse_nested_revisions(
            _git(command_runner, root, "submodule", "status", "--recursive")
        ),
    }


def collect_environment() -> dict[str, Any]:
    environment: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": "",
        "cuda_version": "",
        "gpu_name": "",
        "imports_ok": False,
        "cuda_available": False,
        "smoke_ok": False,
        "rasterizer_contract": "",
        "rasterizer_contract_ok": False,
    }
    try:
        import torch

        environment["torch_version"] = torch.__version__
        environment["cuda_version"] = torch.version.cuda or ""
        environment["cuda_available"] = torch.cuda.is_available()
        if environment["cuda_available"]:
            environment["gpu_name"] = torch.cuda.get_device_name(0)
        from simple_knn._C import distCUDA2

        rasterizer = importlib.import_module("diff_gaussian_rasterization")
        environment["rasterizer_contract"] = rasterizer.rasterizer_contract()
        environment["rasterizer_contract_ok"] = (
            environment["rasterizer_contract"] == RASTERIZER_CONTRACT
        )
        importlib.import_module("gaussian_renderer")
        importlib.import_module("gosmos_trainer.density")
        importlib.import_module("gosmos_trainer.density_torch")
        importlib.import_module("gosmos_trainer.supervision")
        importlib.import_module("scene")

        environment["imports_ok"] = True
        if environment["cuda_available"]:
            points = torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                device="cuda",
            )
            distances = distCUDA2(points)
            torch.cuda.synchronize()
            environment["smoke_ok"] = bool(distances.is_cuda and distances.numel() == 3)
    except Exception as error:  # noqa: BLE001
        environment["error"] = repr(error)
    return environment


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_capabilities(
    root: Path,
    source: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_value = source if source is not None else collect_source(root)
    environment_value = (
        environment if environment is not None else collect_environment()
    )
    license_value = {
        "file": "LICENSE.md",
        "sha256": _sha256_file(root / "LICENSE.md"),
        "acknowledgement_required": True,
        "commercial_use_requires_explicit_permission": True,
    }
    contracts = {
        "requests": [REQUEST_SCHEMA],
        "datasets": [DATASET_SCHEMA],
        "rasterizers": [RASTERIZER_CONTRACT],
        "supervision_profiles": list(SUPERVISION_PROFILES),
        "density_policies": list(DENSITY_POLICIES),
        "output_profiles": [OUTPUT_PROFILE],
        "checkpoints": [CHECKPOINT_SCHEMA],
    }
    features = [
        "canonical_request_hash",
        "checkpoint_compatibility",
        "structured_events",
        "typed_failures",
        "native_dataset_adapter",
        "raw_png16_moments",
        "deterministic_surface_queries",
        "native_raster_geometry_moments",
        "raster_attribution_v1",
        "exact_geometry_supervision_draft",
        "typed_density_evidence",
        "dual_band_surface_shell",
        "source_aware_density_draft",
        "geometry_aware_initialization",
        "visible_multiview_appearance_initialization",
        "atomic_mutation_plan_v1",
        "process_resource_collector_v1",
        "controlled_benchmark_variants_v1",
        "bounded_training_hot_path_v1",
        "prepared_density_evidence_v1",
        "process_resource_collector_v2",
    ]
    surface = {
        "schema": CAPABILITIES_SCHEMA,
        "contracts": contracts,
        "features": features,
        "license": license_value,
    }
    return {
        **surface,
        "capability_sha256": sha256_json(surface),
        "source": source_value,
        "environment": environment_value,
        "ready": bool(
            environment_value.get("imports_ok")
            and environment_value.get("cuda_available")
            and environment_value.get("smoke_ok")
            and environment_value.get("rasterizer_contract_ok", True)
        ),
    }
