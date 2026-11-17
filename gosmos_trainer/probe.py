import hashlib
import importlib
import platform
import sys
from pathlib import Path
from typing import Any

from .contract import (
    CAPABILITIES_SCHEMA,
    CAPTURE_DISPLAY_ADAPTER,
    CHECKPOINT_SCHEMA,
    DATASET_SCHEMA,
    DENSITY_POLICIES,
    OUTPUT_PROFILE,
    RASTERIZER_CONTRACT,
    REQUEST_SCHEMA,
    SEED_SET_REFERENCE_SCHEMA,
    SEED_SET_SCHEMA,
    SUPERVISION_PROFILES,
    sha256_json,
)

def collect_source(root: Path) -> dict[str, Any]:
    return {
        "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
        "content_sha256": _source_content_sha256(root),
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
        "masked_contribution_contract_ok": False,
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
        masked_contract = getattr(rasterizer, 'masked_contribution_contract', lambda: 'unsupported')()
        environment['masked_contribution_contract'] = masked_contract
        environment['masked_contribution_contract_ok'] = masked_contract == 'gosmos-raster-masked-contribution/v1'
        importlib.import_module("gaussian_renderer")
        importlib.import_module("fused_ssim")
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


def _source_content_sha256(root: Path) -> str:
    source_roots = (
        root / "gosmos_trainer.py",
        root / "train.py",
        root / "render.py",
        root / "gosmos_trainer",
        root / "arguments",
        root / "gaussian_renderer",
        root / "scene",
        root / "utils",
        root / "lpipsPyTorch",
        root / "submodules" / "diff-gaussian-rasterization",
        root / "submodules" / "simple-knn",
        root / "submodules" / "fused-ssim",
    )
    suffixes = {".py", ".json", ".cu", ".cpp", ".h", ".hpp"}
    files: set[Path] = set()
    for source_root in source_roots:
        if source_root.is_file():
            files.add(source_root)
        elif source_root.is_dir():
            files.update(
                path
                for path in source_root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in suffixes
                and "__pycache__" not in path.parts
            )
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256_file(path)))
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
        "commercial_use_requires_explicit_permission": True,
    }
    contracts = {
        "requests": [REQUEST_SCHEMA],
        "datasets": [DATASET_SCHEMA, "gosmos-scene-capture/v2"],
        "rasterizers": [RASTERIZER_CONTRACT],
        "supervision_profiles": list(SUPERVISION_PROFILES),
        "density_policies": list(DENSITY_POLICIES),
        "output_profiles": [OUTPUT_PROFILE],
        "checkpoints": [CHECKPOINT_SCHEMA],
        "initializations": [SEED_SET_REFERENCE_SCHEMA],
        "seed_sets": [SEED_SET_SCHEMA],
    }
    features = [
        "per_view_centered_pinhole_v1",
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
        "versioned_seed_set_initialization_v1",
        "fixed_capacity_initialization_benchmark_v1",
        "packed_uint16_target_cache_v1",
        "packed_mixed_precision_target_cache_v1",
        "fused_masked_ssim_v1",
        "batched_cuda_surface_queries_v1",
        "batched_cuda_density_parent_matching_v1",
        "batched_initial_tensor_materialization_v1",
        "sparse_exact_supervision_v1",
        "basecolor_sh0_v1",
        "free_space_tail_regularization_v1",
        "parallel_validated_packed_cache_v1",
        "texture_gradient_seed_candidates_v1",
        "scale_aware_projection_frustum_v1",
        "capture_multiview_initialization_v1",
        "capture_evidence_reallocation_v2",
        "capture_pixel_surface_demand_v1",
        "capture_parent_preserving_clone_v1",
        "capture_optional_count_budget_v1",
        "capture_per_camera_surface_sampling_v1",
        "capture_typed_surface_demand_window_v1",
        "capture_footprint_position_step_v1",
        "capture_aspect_preserving_tangent_split_v1",
        "capture_coverage_first_surface_sampling_v1",
        "capture_scale_aware_surface_cells_v1",
        "capture_local_depth_interval_support_v1",
        "capture_sampler_checkpoint_v2",
        "target_masked_forward_contribution_v1",
        CAPTURE_DISPLAY_ADAPTER,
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
            and environment_value.get("rasterizer_contract_ok")
            and environment_value.get("masked_contribution_contract_ok")
        ),
    }
