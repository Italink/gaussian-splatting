"""Scene-only evidence and budgeted mutations; no source-mesh authority."""
from __future__ import annotations

import torch
import math
from dataclasses import dataclass
from utils.general_utils import build_rotation

CAPTURE_DENSITY_CONFIG = dict(gradient_threshold=.0002, minimum_support=2, grace_updates=200,
    maximum_prune_fraction=.05, maximum_round_growth_fraction=.25,
    minimum_split_radius=3., minimum_coverage_demand=.002, minimum_rgb_demand=.01, free_space_fraction=.9)


def contracted_tangent_scales(log_scales, axes):
    result = log_scales.clone()
    result.scatter_add_(1, axes[:, None], torch.full_like(axes[:, None], -math.log(1.6), dtype=log_scales.dtype))
    return result


@dataclass(frozen=True)
class CaptureMutationPlan:
    split: torch.Tensor
    prune: torch.Tensor
    unmet: int
    reason_counts: dict


@dataclass(frozen=True)
class CaptureScaleEvidence:
    reference_log_scales: torch.Tensor
    spill_weights: torch.Tensor


class CaptureAllocation:
    def __init__(self, model, config=None):
        self.config = dict(CAPTURE_DENSITY_CONFIG)
        if config is not None:
            self.config.update({key: config[key] for key in self.config})
        count = len(model.get_xyz)
        self.state = {name: torch.zeros(count, device=model.get_xyz.device) for name in
            ('observations', 'support', 'geometry_support', 'conflict', 'utility', 'spill', 'spill_observations', 'rgb', 'coverage', 'depth', 'normal', 'radius')}
        self.last_pose = torch.full((count,), -1, device=model.get_xyz.device, dtype=torch.long)
        self.last_geometry_support_pose = self.last_pose.clone()
        self.last_spill_pose = self.last_pose.clone()
        self.birth = torch.zeros(count, device=model.get_xyz.device, dtype=torch.long)
        self.ids = torch.arange(count, device=model.get_xyz.device)
        self.parent_ids = self.ids.clone()
        self.next_id = count
        self.minimum_log_scale = math.log(max(float(model.spatial_lr_scale), .01) * 1e-5)
        self.reference_log_scales = model._scaling.detach().clone().clamp_min(self.minimum_log_scale)

    @torch.no_grad()
    def observe(self, model, rendered, target, camera, pose_id):
        xyz = model.get_xyz.detach()
        points = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1)
        projected = points @ camera.full_proj_transform
        grid = (projected[:, :2] / projected[:, 3:].clamp_min(1e-8)).reshape(1, 1, -1, 2)
        def sample(image):
            return torch.nn.functional.grid_sample(image[None], grid, align_corners=False,
                padding_mode='zeros')[0, :, 0].T
        coverage = sample(target.coverage)[:, 0]
        inverse_depth = sample(target.inverse_depth)[:, 0]
        z = (points @ camera.world_view_transform)[:, 2]
        relative_depth = (z.reciprocal() - inverse_depth / coverage.clamp_min(1e-8)).abs() / (
            inverse_depth / coverage.clamp_min(1e-8)).clamp_min(1e-8)
        inside = (grid.reshape(-1, 2).abs() < 1).all(1)
        contribution = rendered['attribution']['contribution'].detach().reshape(-1) / target.coverage.numel()
        visible = (rendered['radii'] > 0) & (z > 0) & (contribution > 1e-12)
        valid_depth = inverse_depth > 0
        target_q = inverse_depth / coverage.clamp_min(1e-8)
        free_dominated = rendered['attribution']['free_space_fraction'] > self.config['free_space_fraction']
        occluded = inside & (coverage > .5) & valid_depth & (z.reciprocal() < target_q * .8) & ~free_dominated
        fresh = visible & ~occluded & (self.last_pose != pose_id)
        supported = inside & (coverage > 1 / 65535) & ((coverage < .99) | ~valid_depth | (relative_depth < .1))
        conflicting = (free_dominated | (inside & (coverage > .99) & valid_depth & (z.reciprocal() > target_q * 1.2)))
        conflicting &= contribution > 1e-12
        normal = sample(target.normal)
        valid_normal = normal.norm(dim=1) > 1e-4
        normal = torch.nn.functional.normalize(normal, dim=1) @ camera.world_view_transform[:3, :3].T
        axis = build_rotation(model.get_rotation)[:, :, 2]
        aligned = (axis * normal).sum(1).abs() > .8
        self.state['observations'] += fresh
        self.state['support'] += fresh & supported
        geometry_support = fresh & inside & (coverage > .5) & valid_depth & (relative_depth < .1) & valid_normal & aligned
        geometry_support &= self.last_geometry_support_pose != pose_id
        self.state['geometry_support'] += geometry_support
        self.last_geometry_support_pose[geometry_support] = pose_id
        self.state['conflict'] += fresh & conflicting
        self.state['utility'] += torch.where(fresh, contribution, 0)
        free_pixels = (target.coverage == 0).sum().clamp_min(1)
        spill_fresh = visible & (self.last_spill_pose != pose_id)
        self.state['spill'] += spill_fresh * rendered['attribution']['free_space_contribution'] / free_pixels
        self.state['spill_observations'] += spill_fresh
        self.last_spill_pose[spill_fresh] = pose_id
        self.state['radius'] = torch.maximum(self.state['radius'], rendered['radii'].float())
        self.state['rgb'] += fresh * sample((rendered['render'] - target.color).abs().mean(0, keepdim=True))[:, 0]
        self.state['coverage'] += fresh * sample((target.coverage - rendered['alpha']).clamp_min(0))[:, 0]
        self.state['depth'] += fresh * torch.where(valid_depth, relative_depth.clamp_max(10), 0)
        self.state['normal'] += fresh * sample((rendered['normal_moment'] - target.normal).abs().mean(0, keepdim=True))[:, 0]
        self.last_pose[fresh] = pose_id

    def scale_evidence(self):
        observations = self.state['spill_observations'].clamp_min(1)
        weights = self.state['spill'] / observations
        weights = weights * (self.state['geometry_support'] >= self.config['minimum_support'])
        return CaptureScaleEvidence(self.reference_log_scales.detach(), weights.detach())

    @torch.no_grad()
    def plan(self, model, update, phase, target, peak):
        count = len(model.get_xyz)
        pressure = torch.nan_to_num((model.xyz_gradient_accum / model.denom.clamp_min(1)).flatten())
        observed = self.state['observations'].clamp_min(1)
        mature = update - self.birth >= self.config['grace_updates']
        conflict = mature & (self.state['conflict'] >= self.config['minimum_support']) & (self.state['conflict'] / observed > .75)
        conflict &= self.state['support'] / observed < .25
        donors = torch.nonzero(conflict).flatten()
        donors = donors[torch.argsort(self.state['conflict'][donors] / observed[donors],
            descending=True, stable=True)[:min(count - 1, max(1, int(count * self.config['maximum_prune_fraction'])))]]
        coverage_demand = self.state['coverage'] / observed >= self.config['minimum_coverage_demand']
        detail_demand = self.state['rgb'] / observed >= self.config['minimum_rgb_demand']
        demand = (pressure >= self.config['gradient_threshold']) & mature & (self.state['geometry_support'] >= self.config['minimum_support'])
        demand &= (coverage_demand | detail_demand) & (self.state['utility'] > 1e-12)
        demand &= (self.state['support'] / observed > .5) & (self.state['radius'] >= self.config['minimum_split_radius'])
        demand &= self.state['depth'] / observed < .1
        eligible = torch.nonzero(demand).flatten()
        net_capacity = target - count + len(donors) if phase == 'allocation' else 0
        capacity = max(0, min(net_capacity, (peak - count + len(donors)) // 2,
            max(1, int(count * self.config['maximum_round_growth_fraction']))))
        score = self.state['coverage'] / observed + .25 * self.state['rgb'] / observed
        selected = eligible[torch.argsort(score[eligible], descending=True, stable=True)[:capacity]]
        if phase == 'bootstrap':
            selected, donors = selected[:0], donors[:0]
        return CaptureMutationPlan(selected, donors, max(0, len(eligible) - len(selected)),
            dict(persistent_geometry_conflict=len(donors), supported_tangent_split=len(selected)))

    @torch.no_grad()
    def apply(self, model, plan, update, target, peak):
        count = len(model.get_xyz)
        split, donors = plan.split, plan.prune
        after = count - len(donors) + len(split)
        transient = count - len(donors) + 2 * len(split)
        if not 1 <= after <= target or max(count, transient) > peak:
            raise ValueError('Capture mutation exceeds the frozen Budget Envelope')
        if len(torch.unique(torch.cat((split, donors)))) != len(split) + len(donors):
            raise ValueError('Capture mutation rows overlap')
        if not len(split) and not len(donors):
            return count
        axes = model.get_scaling[split, :2].argmax(1)
        child_references = contracted_tangent_scales(self.reference_log_scales[split], axes).repeat(2, 1).clamp_min(self.minimum_log_scale)
        keep = torch.ones(count, device=model.get_xyz.device, dtype=torch.bool)
        keep[donors] = False
        remapped = keep.long().cumsum(0)[split] - 1
        model.tmp_radii = model.max_radii2D.clone()
        if len(donors):
            model.prune_points(~keep)
        if len(split):
            tangent_split(model, remapped)
        else:
            model.tmp_radii = None
        keep[split] = False
        self.reference_log_scales = torch.cat((self.reference_log_scales[keep], child_references))
        for name in self.state:
            self.state[name] = torch.cat((self.state[name][keep] * .5,
                torch.zeros(2 * len(split), device=keep.device)))
        old_ids = self.ids[split].repeat(2)
        self.parent_ids = torch.cat((self.parent_ids[keep], old_ids))
        self.ids = torch.cat((self.ids[keep], torch.arange(self.next_id, self.next_id + 2 * len(split), device=keep.device)))
        self.next_id += 2 * len(split)
        self.birth = torch.cat((self.birth[keep], torch.full((2 * len(split),), update, device=keep.device)))
        for name in ('last_pose', 'last_geometry_support_pose', 'last_spill_pose'):
            setattr(self, name, torch.cat((getattr(self, name)[keep],
                torch.full((2 * len(split),), -1, device=keep.device))))
        model.xyz_gradient_accum.zero_()
        model.denom.zero_()
        return max(count, transient)

    def state_dict(self):
        return dict(state=self.state, last_pose=self.last_pose, birth=self.birth,
            last_geometry_support_pose=self.last_geometry_support_pose, last_spill_pose=self.last_spill_pose, ids=self.ids,
            parent_ids=self.parent_ids, next_id=self.next_id, reference_log_scales=self.reference_log_scales)

    def load_state_dict(self, value):
        count = len(value['ids'])
        references = value['reference_log_scales']
        if references.shape != (count, 3) or references.dtype != torch.float32 or not torch.isfinite(references).all():
            raise ValueError('Invalid Capture reference scale metadata')
        for name, minimum in (('ids', 0), ('parent_ids', 0), ('birth', 0), ('last_pose', -1),
                ('last_geometry_support_pose', -1), ('last_spill_pose', -1)):
            tensor = value[name]
            if (not torch.is_tensor(tensor) or tensor.dtype != torch.int64 or tensor.shape != (count,)
                    or (tensor < minimum).any()):
                raise ValueError('Invalid Capture checkpoint integer metadata')
        if (set(value['state']) != set(self.state) or count < 1 or
                any(tensor.shape != (count,) or not torch.isfinite(tensor).all() or (tensor < 0).any()
                    for tensor in value['state'].values()) or len(torch.unique(value['ids'])) != count or
                isinstance(value['next_id'], bool) or not isinstance(value['next_id'], int) or
                value['next_id'] <= int(value['ids'].max()) or (value['parent_ids'] >= value['next_id']).any()):
            raise ValueError('Invalid Capture allocation checkpoint state')
        self.state = value['state']
        self.last_pose, self.birth = value['last_pose'], value['birth']
        self.last_geometry_support_pose = value['last_geometry_support_pose']
        self.last_spill_pose = value['last_spill_pose']
        self.ids, self.parent_ids, self.next_id = value['ids'], value['parent_ids'], value['next_id']
        self.reference_log_scales = references


@torch.no_grad()
def tangent_split(model, selected):
    count = len(model.get_xyz)
    scales = model.get_scaling[selected]
    axis = scales[:, :2].argmax(1)
    local = torch.zeros_like(scales)
    local.scatter_(1, axis[:, None], scales.gather(1, axis[:, None]) * 0.5)
    offset = torch.bmm(build_rotation(model.get_rotation[selected]), local[..., None]).squeeze(-1)
    positions = torch.cat((model.get_xyz[selected] - offset, model.get_xyz[selected] + offset))
    child_scale = contracted_tangent_scales(model._scaling[selected], axis)
    model.tmp_radii = model.max_radii2D.clone()
    model.densification_postfix(positions, model._features_dc[selected].repeat(2, 1, 1),
        model._features_rest[selected].repeat(2, 1, 1), model._opacity[selected].repeat(2, 1),
        child_scale.repeat(2, 1), model._rotation[selected].repeat(2, 1), model.tmp_radii[selected].repeat(2))
    remove = torch.zeros(len(model.get_xyz), device=selected.device, dtype=torch.bool)
    remove[selected] = True
    model.prune_points(remove)
    model.tmp_radii = None
    return count + 2 * len(selected)
