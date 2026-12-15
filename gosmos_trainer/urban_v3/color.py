import numpy as np
import torch

SH_C0: float = 0.28209479177387814
_OETF_BREAK: float = 0.0031308
_EOTF_BREAK: float = 0.04045


def extended_srgb_oetf(linear: torch.Tensor) -> torch.Tensor:
    """Exact ADR-0020 Extended sRGB OETF matching GosmosPlyCanonicalSemantics.cpp."""
    clamped_for_pow = torch.clamp(linear, min=_OETF_BREAK)
    high = 1.055 * torch.pow(clamped_for_pow, 1.0 / 2.4) - 0.055
    low = 12.92 * linear
    return torch.where(linear <= _OETF_BREAK, low, high)


def extended_srgb_eotf(encoded: torch.Tensor) -> torch.Tensor:
    """Exact ADR-0020 Extended sRGB EOTF matching GosmosPlyCanonicalSemantics.cpp."""
    clamped_for_pow = torch.clamp(encoded, min=_EOTF_BREAK)
    high = torch.pow((clamped_for_pow + 0.055) / 1.055, 2.4)
    low = encoded / 12.92
    return torch.where(encoded <= _EOTF_BREAK, low, high)


def extended_srgb_oetf_np(linear: np.ndarray) -> np.ndarray:
    arr = np.asarray(linear, dtype=np.float64)
    safe = np.maximum(arr, _OETF_BREAK)
    out = np.where(arr <= _OETF_BREAK, 12.92 * arr, 1.055 * np.power(safe, 1.0 / 2.4) - 0.055)
    return out.astype(np.float32)


def extended_srgb_eotf_np(encoded: np.ndarray) -> np.ndarray:
    arr = np.asarray(encoded, dtype=np.float64)
    safe = np.maximum(arr, _EOTF_BREAK)
    out = np.where(arr <= _EOTF_BREAK, arr / 12.92, np.power((safe + 0.055) / 1.055, 2.4))
    return out.astype(np.float32)


def linear_to_f_dc_np(linear_rgb: np.ndarray) -> np.ndarray:
    encoded = extended_srgb_oetf_np(linear_rgb)
    return ((encoded.astype(np.float64) - 0.5) / SH_C0).astype(np.float32)


def f_dc_to_linear_np(f_dc: np.ndarray) -> np.ndarray:
    encoded = SH_C0 * np.asarray(f_dc, dtype=np.float64) + 0.5
    return extended_srgb_eotf_np(encoded)
