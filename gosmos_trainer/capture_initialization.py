"""Depth-validated Capture initialization, including optional denser candidates."""
from types import SimpleNamespace

import numpy as np
import torch


@torch.no_grad()
def initialize_capture(dataset, targets, maximum_points=65536, dense_candidates=False, recolor=True):
    pool = dataset.candidates
    positions = torch.as_tensor(pool.positions.copy(), device='cuda', dtype=torch.float32)
    colors = torch.as_tensor(pool.colors.copy(), device='cuda', dtype=torch.float32)
    normals = torch.as_tensor(pool.normals.copy(), device='cuda', dtype=torch.float32)
    train_indices = [view.camera_index for view in dataset.views_for_split('train')]
    if dense_candidates:
        additional_positions, additional_normals = [], []
        for index in train_indices:
            target, camera = targets.get(index), dataset.cameras[index]
            coverage, depth = target.coverage[0], target.inverse_depth[0]
            valid = (coverage > .999) & (depth > 0) & (target.normal.norm(dim=0) > .5)
            rows = torch.nonzero(valid.flatten()).flatten()
            if not len(rows):
                continue
            rows = rows[torch.linspace(0, len(rows) - 1, min(2048, len(rows)), device='cuda').long()]
            z = coverage.flatten()[rows] / depth.flatten()[rows]
            x = (rows % camera.width + .5 - camera.cx) / camera.fx * z
            y = (rows // camera.width + .5 - camera.cy) / camera.fy * z
            rotation = torch.as_tensor(camera.rotation_rows.copy(), dtype=torch.float32, device='cuda')
            translation = torch.as_tensor(camera.translation.copy(), dtype=torch.float32, device='cuda')
            additional_positions.append((torch.stack((x, y, z), 1) - translation) @ rotation)
            additional_normals.append(target.normal.reshape(3, -1)[:, rows].T @ rotation)
        if additional_positions:
            positions = torch.cat((positions, *additional_positions))
            normals = torch.cat((normals, *additional_normals))
            colors = torch.cat((colors, torch.full((len(positions) - len(colors), 3), .5, device='cuda')))
    total_color = torch.zeros_like(positions)
    observations = torch.zeros(len(positions), device='cuda')
    # Two rotations about one optical center do not supply geometric parallax.
    first_station = torch.full((len(positions),), -1, device=positions.device, dtype=torch.long)
    supported = torch.zeros(len(positions), device=positions.device, dtype=torch.bool)
    stations = {}
    for index in train_indices:
        target, camera = targets.get(index), dataset.cameras[index]
        station_key = tuple(float(value) for value in camera.center_training_meters)
        station = stations.setdefault(station_key, len(stations))
        rotation = torch.as_tensor(camera.rotation_rows.copy(), dtype=torch.float32, device='cuda')
        translation = torch.as_tensor(camera.translation.copy(), dtype=torch.float32, device='cuda')
        projected = positions @ rotation.T + translation
        z = projected[:, 2]
        x = torch.floor(camera.fx * projected[:, 0] / z.clamp_min(1e-8) + camera.cx).long()
        y = torch.floor(camera.fy * projected[:, 1] / z.clamp_min(1e-8) + camera.cy).long()
        inside = (z > 0) & (x >= 0) & (x < camera.width) & (y >= 0) & (y < camera.height)
        rows = torch.nonzero(inside).flatten()
        x, y = x[rows], y[rows]
        coverage = target.coverage[0, y, x]
        depth = target.inverse_depth[0, y, x]
        relative = (z[rows].reciprocal() - depth / coverage.clamp_min(1e-8)).abs() / (depth / coverage.clamp_min(1e-8)).clamp_min(1e-8)
        valid = (coverage > .99) & (depth > 0) & (relative < .03)
        rows, x, y, coverage = rows[valid], x[valid], y[valid], coverage[valid]
        total_color[rows] += target.color[:, y, x].T / coverage[:, None]
        observations[rows] += 1
        first = first_station[rows]
        supported[rows] |= (first >= 0) & (first != station)
        first_station[rows] = torch.where(first < 0, station, first)
    if recolor:
        colors[supported] = total_color[supported] / observations[supported, None]
    if dense_candidates:
        retain = supported | (torch.arange(len(positions), device='cuda') < len(pool.positions))
        positions, colors, normals = positions[retain], colors[retain], normals[retain]
        original_count = len(pool.positions)
        if len(positions) > original_count:
            values = positions[original_count:].cpu().numpy()
            cell = max(float(np.linalg.norm(np.ptp(pool.positions, axis=0))) * 1e-5, 1e-5)
            _, unique = np.unique(np.floor(values / cell).astype(np.int64), axis=0, return_index=True)
            retain = torch.cat((torch.arange(original_count, device='cuda'),
                torch.as_tensor(np.sort(unique) + original_count, device='cuda')))
            positions, colors, normals = positions[retain], colors[retain], normals[retain]
    count = min(maximum_points, len(positions))
    if dense_candidates and count >= len(pool.positions) and len(positions) > len(pool.positions):
        original_count = len(pool.positions)
        indices = torch.cat((torch.arange(original_count, device='cuda'), torch.linspace(original_count,
            len(positions) - 1, count - original_count, device='cuda').long()))
    else:
        indices = torch.linspace(0, len(positions) - 1, count, device='cuda').long()
    return SimpleNamespace(positions=positions[indices].cpu().numpy(), colors=colors[indices].cpu().numpy(),
        normals=normals[indices].cpu().numpy()), dict(strategy='DistinctStationDepthValidatedCapture/v2',
        dense_candidates=dense_candidates, recolor=recolor, supported_candidates=int(supported.sum()), gaussians=count)
