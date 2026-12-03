"""Scene-only evidence and budgeted mutations; no source-mesh authority."""
from __future__ import annotations

import torch
import math
from dataclasses import dataclass
from utils.general_utils import build_rotation
from .capture_surface_demand import CaptureSurfaceDemand, SURFACE_DEMAND_CONFIG, depth_support_bounds, surface_parameters

CAPTURE_DENSITY_CONFIG = dict(gradient_threshold=.0002, minimum_support=2, grace_updates=200,
    mutation_child_witnesses='bounded-native-center-parent-history-depth-normal/v2', maximum_mutation_history_views=8,
    split_normal_scaling='preserve-normal-to-minimum-tangent-ratio/v1',
    maximum_prune_fraction=.05, maximum_round_growth_fraction=.25,
    minimum_split_radius=6., minimum_coverage_demand=.002, minimum_rgb_demand=.01, free_space_fraction=.9,
    **SURFACE_DEMAND_CONFIG)


def contracted_tangent_scales(log_scales, axes):
    result = log_scales.clone()
    result.scatter_add_(1, axes[:, None], torch.full_like(axes[:, None], -math.log(1.6), dtype=log_scales.dtype))
    normal_contraction = (result[:, :2].amin(1)-log_scales[:, :2].amin(1)).clamp_max(0)
    result[:, 2] += normal_contraction
    return result


@dataclass(frozen=True)
class CaptureMutationPlan:
    split: torch.Tensor
    prune: torch.Tensor
    unmet: int
    reason_counts: dict
    surface: dict | None = None
    clone: torch.Tensor | None = None
    surface_reviewed: bool = False


@dataclass(frozen=True)
class CaptureScaleEvidence:
    reference_log_scales: torch.Tensor
    spill_weights: torch.Tensor


class CaptureAllocation:
    def __init__(self, model, config=None, *, cameras=None, targets=None, pose_ids=None):
        self.config = dict(CAPTURE_DENSITY_CONFIG)
        if config is not None:
            self.config.update({key:value for key,value in config.items() if key in self.config})
        count = len(model.get_xyz)
        self.state = {name: torch.zeros(count, device=model.get_xyz.device) for name in
            ('observations','support','geometry_support','conflict','utility','spill','spill_observations','rgb','coverage','depth','normal','radius')}
        self.last_pose = torch.full((count,), -1, device=model.get_xyz.device, dtype=torch.long)
        self.last_geometry_support_pose = self.last_pose.clone()
        self.last_spill_pose = self.last_pose.clone()
        self.birth = torch.zeros(count, device=model.get_xyz.device, dtype=torch.long)
        self.last_mutation = self.birth.clone()
        self.ids = torch.arange(count, device=model.get_xyz.device)
        self.parent_ids = self.ids.clone()
        self.next_id = count
        self.minimum_log_scale = math.log(max(float(model.spatial_lr_scale), .01) * 1e-5)
        self.reference_log_scales = model._scaling.detach().clone().clamp_min(self.minimum_log_scale)
        self.surface = CaptureSurfaceDemand(cameras,targets,pose_ids,self.config) if cameras is not None else None
        self.mutation_witness_views = torch.full((count, 2), -1, device=model.get_xyz.device, dtype=torch.int32)
        if self.surface is not None:
            self._mutation_center_ids = torch.tensor(self.surface.mutation_camera_center_ids(), dtype=torch.long,
                                                      device=model.get_xyz.device)

    @torch.no_grad()
    def observe(self, model, rendered, target, camera, pose_id):
        if self.surface is not None:
            self.surface.observe(rendered,target,camera)
        xyz = model.get_xyz.detach()
        points = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1)
        projected = points @ camera.full_proj_transform
        grid = (projected[:, :2] / projected[:, 3:].clamp_min(1e-8)).reshape(1, 1, -1, 2)
        def sample(image):
            return torch.nn.functional.grid_sample(image[None], grid, align_corners=False,
                padding_mode='zeros')[0, :, 0].T
        coverage = sample(target.coverage)[:, 0]
        inverse_depth = sample(target.inverse_depth)[:, 0]
        camera_points = points @ camera.world_view_transform
        z = camera_points[:,2]
        relative_depth = (z.reciprocal() - inverse_depth / coverage.clamp_min(1e-8)).abs() / (
            inverse_depth / coverage.clamp_min(1e-8)).clamp_min(1e-8)
        inside = (grid.reshape(-1, 2).abs() < 1).all(1)
        contribution = rendered['attribution']['contribution'].detach().reshape(-1) / target.coverage.numel()
        visible = (rendered['radii'] > 0) & (z > 0) & (contribution > 1e-12)
        valid_depth = inverse_depth > 0
        free_dominated = rendered['attribution']['free_space_fraction'] > self.config['free_space_fraction']
        lower,upper = depth_support_bounds(target,self.config['surface_depth_tolerance'])
        lower,upper = sample(lower)[:,0],sample(upper)[:,0]
        depth_matched = (z.reciprocal()>=lower)&(z.reciprocal()<=upper)
        occluded = inside & (coverage > .99) & valid_depth & (z.reciprocal() < lower) & ~free_dominated
        fresh = visible & ~occluded & (self.last_pose != pose_id)
        supported = inside & (coverage > 1 / 65535) & ((coverage < .99) | ~valid_depth | depth_matched)
        conflicting = (free_dominated | (inside & (coverage > .99) & valid_depth & (z.reciprocal() > upper)))
        conflicting &= contribution > 1e-12
        normal = sample(target.normal)
        valid_normal = normal.norm(dim=1) > 1e-4
        normal = torch.nn.functional.normalize(normal, dim=1) @ camera.world_view_transform[:3, :3].T
        axis = build_rotation(model.get_rotation)[:, :, 2]
        aligned = (axis * normal).sum(1).abs() > .8
        self.state['observations'] += fresh
        self.state['support'] += fresh & supported
        geometry_support = fresh & inside & (coverage > .5) & valid_depth & depth_matched & valid_normal & aligned
        geometry_support &= self.last_geometry_support_pose != pose_id
        self.state['geometry_support'] += geometry_support
        self.last_geometry_support_pose[geometry_support] = pose_id
        if self.surface is not None:
            # Keep two independently positioned captures which actually saw this parent on its first surface.
            history = self.mutation_witness_views[geometry_support]
            previous = history[:, 0].long()
            center = self._mutation_center_ids[camera.uid]
            independent = (previous >= 0) & (self._mutation_center_ids[previous.clamp_min(0)] != center)
            history[:, 1] = torch.where(independent, history[:, 0], history[:, 1])
            history[:, 0] = camera.uid
            self.mutation_witness_views[geometry_support] = history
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
        return CaptureScaleEvidence(self.reference_log_scales.detach(),weights.detach())

    @torch.no_grad()
    def plan(self, model, update, phase, target, peak):
        count = len(model.get_xyz)
        pressure = torch.nan_to_num((model.xyz_gradient_accum / model.denom.clamp_min(1)).flatten())
        observed = self.state['observations'].clamp_min(1)
        mature = update-torch.maximum(self.birth,self.last_mutation)>=self.config['grace_updates']
        conflict = mature & (self.state['conflict'] >= self.config['minimum_support']) & (self.state['conflict'] / observed > .75)
        conflict &= self.state['support'] / observed < .25
        donors = torch.nonzero(conflict).flatten()
        donors = donors[torch.argsort(self.state['conflict'][donors] / observed[donors],
            descending=True, stable=True)[:min(count - 1, max(1, int(count * self.config['maximum_prune_fraction'])))]]
        coverage_demand = self.state['coverage'] / observed >= self.config['minimum_coverage_demand']
        detail_demand = self.state['rgb'] / observed >= self.config['minimum_rgb_demand']
        demand = (pressure >= self.config['gradient_threshold']) & mature & (self.state['geometry_support'] >= self.config['minimum_support'])
        demand &= (coverage_demand | detail_demand) & (self.state['utility'] > 1e-12)
        demand &= self.state['support'] / observed > .5
        demand &= self.state['depth'] / observed < .1
        small = self.state['radius']<self.config['minimum_split_radius']
        clone_rows = torch.nonzero(demand & small).flatten()
        split_rows = torch.nonzero(demand & ~small).flatten()
        history_validated = torch.zeros_like(demand)
        if self.surface is None:
            demand[clone_rows] = False
        elif len(clone_rows) or len(split_rows):
            clone_count, split_count = len(clone_rows), len(split_rows)
            parents = torch.cat((clone_rows, split_rows, split_rows))
            offset = tangent_offset(model,parents)
            offset[clone_count:clone_count+split_count].neg_()
            proposed = model.get_xyz[parents] + offset
            normals = build_rotation(model.get_rotation[parents])[:,:,2]
            if phase == 'allocation':
                supported, recovered = self.surface.supported_mutation_positions(
                    proposed,normals,self.mutation_witness_views[parents])
                history_validated[clone_rows] = recovered[:clone_count]
                history_validated[split_rows] = recovered[clone_count:].reshape(2,split_count).any(0)
            else:
                supported = self.surface.supported_positions(proposed,normals)
            demand[clone_rows] &= supported[:clone_count]
            demand[split_rows] &= supported[clone_count:].reshape(2,split_count).all(0)
        eligible = torch.nonzero(demand).flatten()
        net_capacity = target - count + len(donors) if phase == 'allocation' else len(donors)
        round_capacity = max(1,int(count*self.config['maximum_round_growth_fraction']))
        surface_capacity = max(0,int(min(net_capacity,peak-count+len(donors),round_capacity)))
        surface_reviewed = self.surface is not None and phase != 'bootstrap'
        all_surface = self.surface.propose(self.config['maximum_surface_candidates']) if surface_reviewed else None
        surface_demand = len(all_surface['xyz']) if all_surface is not None else 0
        if phase=='bootstrap':
            surface_capacity = 0
        surface = ({key:value[:surface_capacity] for key,value in all_surface.items()}
            if all_surface is not None and surface_capacity>0 else None)
        surface_count = len(surface['xyz']) if surface is not None else 0
        net_capacity -= surface_count
        capacity = max(0,int(min(net_capacity,round_capacity-surface_count))) if phase=='allocation' else 0
        score = self.state['coverage'] / observed + .25 * self.state['rgb'] / observed
        selected = eligible[torch.argsort(score[eligible], descending=True, stable=True)[:capacity]]
        is_split = self.state['radius'][selected]>=self.config['minimum_split_radius']
        transient_cost = (1+is_split.long()).cumsum(0)
        allowed = transient_cost<=peak-count+len(donors)-surface_count
        selected,is_split = selected[allowed],is_split[allowed]
        split,clone = selected[is_split],selected[~is_split]
        if phase == 'bootstrap':
            split,clone,donors = split[:0],clone[:0],donors[:0]
        allowed_growth = max(0,min(len(eligible),round_capacity-surface_count)) if phase=='allocation' else 0
        budget_limited = max(0,allowed_growth-len(split)-len(clone))
        phase_limited = len(eligible) if phase!='allocation' else 0
        rate_limited = max(0,len(eligible)-allowed_growth) if phase=='allocation' else 0
        if phase=='allocation':
            surface_allowed = min(surface_demand,round_capacity)
            budget_limited += surface_allowed-surface_count
            rate_limited += surface_demand-surface_allowed
        else:
            phase_limited += surface_demand-surface_count
        unmet = max(0,len(eligible)-len(split)-len(clone))+surface_demand-surface_count
        return CaptureMutationPlan(split,donors,unmet,
            dict(persistent_geometry_conflict=len(donors),supported_tangent_split=len(split),
                supported_tangent_clone=len(clone),validated_surface_reseed=surface_count,
                parent_witness_tangent_split=int(history_validated[split].sum()),
                parent_witness_tangent_clone=int(history_validated[clone].sum()),
                validated_detail_reseed=int((surface['detail_residual'] > 0).sum()) if surface_count else 0,
                surface_demand=surface_demand,budget_limited_demand=budget_limited,
                phase_limited_demand=phase_limited,rate_limited_demand=rate_limited,
                surface_admission_limited_observations=self.surface.pending_overflow_observations
                    if surface_reviewed else 0),surface,clone,surface_reviewed)

    @torch.no_grad()
    def apply(self, model, plan, update, target, peak):
        count = len(model.get_xyz)
        split, donors = plan.split, plan.prune
        clone = plan.clone if plan.clone is not None else split[:0]
        surface_count = len(plan.surface['xyz']) if plan.surface is not None else 0
        after = count-len(donors)+len(split)+len(clone)+surface_count
        transient = count-len(donors)+2*len(split)+len(clone)+surface_count
        if not 1 <= after <= target or max(count, transient) > peak:
            raise ValueError('Capture mutation exceeds the frozen Budget Envelope')
        if len(torch.unique(torch.cat((split,clone,donors)))) != len(split)+len(clone)+len(donors):
            raise ValueError('Capture mutation rows overlap')
        if not len(split) and not len(clone) and not len(donors) and not surface_count:
            if plan.surface_reviewed:
                self.surface.consume()
            return count
        axes = model.get_scaling[split, :2].argmax(1)
        child_references = contracted_tangent_scales(self.reference_log_scales[split], axes).repeat(2, 1).clamp_min(self.minimum_log_scale)
        clone_references = self.reference_log_scales[clone].clone()
        clone_parents = self.ids[clone].clone()
        parameters = [tangent_children(model,split)] if len(split) else []
        if len(clone):
            parameters.append((model.get_xyz[clone]+tangent_offset(model,clone),model._features_dc[clone],model._features_rest[clone],
                model._opacity[clone],model._scaling[clone],model._rotation[clone]))
        surface_scales = self.reference_log_scales[:0]
        if surface_count:
            seeded = surface_parameters(plan.surface,model)
            surface_scales = seeded[4].clamp_min(self.minimum_log_scale)
            parameters.append(seeded)
        keep = torch.ones(count, device=model.get_xyz.device, dtype=torch.bool)
        keep[donors] = False
        remapped = keep.long().cumsum(0)[split] - 1
        model.tmp_radii = model.max_radii2D.clone()
        if len(donors):
            model.prune_points(~keep)
        new_count = 2*len(split)+len(clone)+surface_count
        if parameters:
            merged = tuple(torch.cat([rows[field] for rows in parameters]) for field in range(6))
            model.densification_postfix(*merged,torch.zeros(new_count,device=keep.device))
        if len(split):
            remove = torch.zeros(len(model.get_xyz),device=keep.device,dtype=torch.bool)
            remove[remapped] = True
            model.prune_points(remove)
        model.tmp_radii = None
        keep[split] = False
        self.reference_log_scales = torch.cat((self.reference_log_scales[keep],child_references,clone_references,surface_scales))
        self.last_mutation[clone] = update
        for name in self.state:
            self.state[name] = torch.cat((self.state[name][keep] * .5,
                torch.zeros(new_count, device=keep.device)))
        old_ids = torch.cat((self.ids[split].repeat(2),clone_parents,
            torch.arange(self.next_id+2*len(split)+len(clone),self.next_id+new_count,device=keep.device)))
        self.parent_ids = torch.cat((self.parent_ids[keep], old_ids))
        self.ids = torch.cat((self.ids[keep], torch.arange(self.next_id, self.next_id+new_count, device=keep.device)))
        self.next_id += new_count
        self.birth = torch.cat((self.birth[keep], torch.full((new_count,), update, device=keep.device)))
        self.last_mutation = torch.cat((self.last_mutation[keep],torch.full((new_count,),update,device=keep.device)))
        for name in ('last_pose','last_geometry_support_pose','last_spill_pose'):
            setattr(self, name, torch.cat((getattr(self, name)[keep],
                torch.full((new_count,), -1, device=keep.device))))
        self.mutation_witness_views = torch.cat((self.mutation_witness_views[keep],
            self.mutation_witness_views.new_full((new_count, 2), -1)))
        model.xyz_gradient_accum.zero_()
        model.denom.zero_()
        if plan.surface_reviewed or surface_count:
            self.surface.consume()
        return max(count, transient)

    def state_dict(self):
        return dict(state=self.state, last_pose=self.last_pose, birth=self.birth,
            last_geometry_support_pose=self.last_geometry_support_pose, last_spill_pose=self.last_spill_pose, ids=self.ids,
            parent_ids=self.parent_ids, next_id=self.next_id, reference_log_scales=self.reference_log_scales,
            last_mutation=self.last_mutation,mutation_witness_views=self.mutation_witness_views,
            surface=self.surface.state_dict() if self.surface is not None else None)

    def load_state_dict(self, value):
        count = len(value['ids'])
        references = value['reference_log_scales']
        if references.shape != (count, 3) or references.dtype != torch.float32 or not torch.isfinite(references).all():
            raise ValueError('Invalid Capture reference scale metadata')
        for name, minimum in (('ids', 0), ('parent_ids', 0), ('birth', 0), ('last_mutation',0),('last_pose', -1),
                ('last_geometry_support_pose',-1),('last_spill_pose',-1)):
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
        witnessed = value.get('mutation_witness_views')
        if (not torch.is_tensor(witnessed) or witnessed.dtype != torch.int32 or witnessed.shape != (count, 2)
                or (witnessed < -1).any() or ((witnessed[:, 0] < 0) & (witnessed[:, 1] >= 0)).any()):
            raise ValueError('Invalid Capture mutation witness metadata')
        if self.surface is None:
            if (witnessed >= 0).any():
                raise ValueError('Capture mutation witnesses require training captures')
        else:
            if (witnessed >= len(self._mutation_center_ids)).any():
                raise ValueError('Capture mutation witness outside the training view table')
            centers = self._mutation_center_ids[witnessed.long().clamp_min(0)]
            if (((witnessed >= 0) & (centers < 0)).any()
                    or ((witnessed[:, 1] >= 0) & (centers[:, 0] == centers[:, 1])).any()):
                raise ValueError('Capture mutation witnesses are not from independent training centers')
        self.mutation_witness_views = witnessed
        self.state = value['state']
        self.last_pose, self.birth = value['last_pose'], value['birth']
        self.last_mutation = value['last_mutation']
        self.last_geometry_support_pose = value['last_geometry_support_pose']
        self.last_spill_pose = value['last_spill_pose']
        self.ids, self.parent_ids, self.next_id = value['ids'], value['parent_ids'], value['next_id']
        self.reference_log_scales = references
        if self.surface is not None:
            self.surface.load_state_dict(value['surface'])


@torch.no_grad()
def tangent_offset(model,selected):
    scales = model.get_scaling[selected]
    axis = scales[:, :2].argmax(1)
    local = torch.zeros_like(scales)
    local.scatter_(1, axis[:, None], scales.gather(1, axis[:, None]) * 0.5)
    return torch.bmm(build_rotation(model.get_rotation[selected]),local[...,None]).squeeze(-1)


@torch.no_grad()
def tangent_children(model,selected):
    offset = tangent_offset(model,selected)
    positions = torch.cat((model.get_xyz[selected] - offset, model.get_xyz[selected] + offset))
    axis = model.get_scaling[selected,:2].argmax(1)
    child_scale = contracted_tangent_scales(model._scaling[selected], axis)
    return (positions,model._features_dc[selected].repeat(2,1,1),model._features_rest[selected].repeat(2,1,1),
        model._opacity[selected].repeat(2,1),child_scale.repeat(2,1),model._rotation[selected].repeat(2,1))


@torch.no_grad()
def tangent_split(model, selected):
    count = len(model.get_xyz)
    model.tmp_radii = model.max_radii2D.clone()
    model.densification_postfix(*tangent_children(model,selected),model.tmp_radii[selected].repeat(2))
    remove = torch.zeros(len(model.get_xyz), device=selected.device, dtype=torch.bool)
    remove[selected] = True
    model.prune_points(remove)
    model.tmp_radii = None
    return count + 2 * len(selected)
