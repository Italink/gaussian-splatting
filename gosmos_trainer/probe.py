import hashlib
import importlib
import platform
import sys
from pathlib import Path
from typing import Any

from .contract import (
    ASSET_DATASET_SCHEMA,
    ASSET_REQUEST_SCHEMA,
    CAPABILITIES_SCHEMA,
    DATASET_SCHEMA,
    OUTPUT_PROFILE,
    RASTERIZER_CONTRACT,
    REQUEST_SCHEMA,
    sha256_json,
)


def _ensure_local_rasterizer(root: Path) -> None:
    raster_root = root / "submodules" / "diff-gaussian-rasterization"
    if str(raster_root) not in sys.path:
        sys.path.insert(0, str(raster_root))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _source_content_sha256(root: Path) -> str:
    source_roots = (
        root / "gosmos_trainer",
        root / "submodules" / "diff-gaussian-rasterization",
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


def collect_source(root: Path) -> dict[str, Any]:
    return {
        "id": "embedded://Gosmos/Source/ThirdParty/GaussianSplatting",
        "content_sha256": _source_content_sha256(root),
    }


def collect_environment(root: Path | None = None) -> dict[str, Any]:
    if root is not None:
        _ensure_local_rasterizer(root)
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

        rasterizer = importlib.import_module("diff_gaussian_rasterization")
        environment["rasterizer_contract"] = rasterizer.rasterizer_contract()
        environment["rasterizer_contract_ok"] = (
            environment["rasterizer_contract"] == RASTERIZER_CONTRACT
        )
        importlib.import_module("fused_ssim")
        importlib.import_module("OpenEXR")
        importlib.import_module("gosmos_trainer.urban_v3")
        importlib.import_module("gosmos_trainer.asset_v1")
        environment["imports_ok"] = True
        if environment["cuda_available"]:
            x = torch.zeros((4, 2), dtype=torch.float32, device="cuda")
            g = torch.ones_like(x)
            m = torch.zeros_like(x)
            v = torch.zeros_like(x)
            s = torch.zeros((4,), dtype=torch.int32, device="cuda")
            c = torch.tensor([1, 0, 2, 0], dtype=torch.int32, device="cuda")
            rasterizer.sparse_gaussian_adam_step(x, g, m, v, s, c, None, 0.01)
            torch.cuda.synchronize()
            environment["smoke_ok"] = bool(s[0].item() == 1 and s[1].item() == 0)
    except Exception as error:  # noqa: BLE001
        environment["error"] = repr(error)
    return environment


def build_capabilities(
    root: Path,
    source: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_value = source if source is not None else collect_source(root)
    environment_value = (
        environment if environment is not None else collect_environment(root)
    )
    license_path = root / "LICENSE.md"
    license_value = {
        "file": "LICENSE.md",
        "sha256": _sha256_file(license_path) if license_path.is_file() else "",
        "commercial_use_requires_explicit_permission": True,
    }
    contracts = {
        "requests": [REQUEST_SCHEMA, ASSET_REQUEST_SCHEMA],
        "datasets": [DATASET_SCHEMA, ASSET_DATASET_SCHEMA],
        "rasterizers": [RASTERIZER_CONTRACT],
        "output_profiles": [OUTPUT_PROFILE],
    }
    features = [
        "urban_v3_linear_sh0",
        "urban_v3_antialiasing_exact_grad",
        "urban_v3_sparse_gaussian_adam",
        "urban_v3_pixel_gs_absgrad",
        "urban_v3_2x2_tangent_split",
        "urban_v3_replace_in_place_residual_seed",
        "urban_v3_half_open_tile_clip",
        "adr_0020_extended_srgb_ply",
        "train_asset",
        "asset_compact_capture_v1",
        "asset_native_sh0_sh3",
        "asset_bounding_sphere_normalization",
        "asset_continuous_coverage_alpha",
        "asset_zero_depth_translucent",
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
        ),
    }
