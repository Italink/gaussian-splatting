"""Explicit, fixed Capture display adapter; native HDR remains the default."""
from dataclasses import replace

from .contract import CAPTURE_DISPLAY_ADAPTER
from .training import _TrainingTargetCache, _write_ply


def capture_color_target(target, adapter, torch):
    if adapter is None:
        return target
    if adapter != CAPTURE_DISPLAY_ADAPTER:
        raise ValueError('Unsupported Capture color adapter')
    straight = target.color / 64 / target.coverage.clamp_min(1e-8)
    encoded = torch.where(straight <= .0031308, straight * 12.92,
        1.055 * straight.clamp_min(0).pow(1 / 2.4) - .055)
    return replace(target, color=encoded * target.coverage)


class _DisplayTargets(_TrainingTargetCache):
    def get(self, index):
        return capture_color_target(super().get(index), CAPTURE_DISPLAY_ADAPTER, self._torch)


def capture_target_cache(dataset, indices, torch, device, adapter=None):
    if adapter not in (None, CAPTURE_DISPLAY_ADAPTER):
        raise ValueError('Unsupported Capture color adapter')
    cache = _DisplayTargets if adapter is not None else _TrainingTargetCache
    return cache(dataset, indices, torch, device)


def write_capture_ply(model, path, adapter=None):
    if adapter is None:
        _write_ply(model, path)
    elif adapter == CAPTURE_DISPLAY_ADAPTER:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_ply(str(path))
    else:
        raise ValueError('Unsupported Capture color adapter')
