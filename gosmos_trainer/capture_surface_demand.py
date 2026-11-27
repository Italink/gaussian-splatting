"""Pixel-domain Capture demand with independent multi-pose depth validation."""
import math

import torch
from utils.sh_utils import RGB2SH


SURFACE_DEMAND_CONFIG = dict(surface_tile_pixels=16, surface_detail_tile_pixels=4,
    surface_samples_per_view=2048, surface_edge_deficit=.045,
    surface_sampling_policy='coverage-first-signed-detail-window/v5',
    surface_seed_footprint='independent-coverage-and-detail-footprints/v3',
    surface_detail_validation='nearby-captured-pose/v1', surface_detail_validation_views=4,
    surface_normal_scale_pixels=.05,
    surface_candidate_cells='footprint-level-voxel/v1',
    surface_depth_support='local-inverse-depth-interval-with-codec-quantum/v2',
    surface_observe_interval=10, maximum_surface_candidates=16384, surface_validation_views=8,
    surface_depth_tolerance=.001, surface_coverage_deficit=.05, surface_rgb_residual=.08)


def depth_support_bounds(target, relative_precision):
    valid = (target.coverage>1e-6)&(target.inverse_depth>0)
    coverage_error = getattr(target,'coverage_quantum',0.0)*.5
    depth_error = getattr(target,'inverse_depth_quantum',0.0)*.5
    lower = (target.inverse_depth-depth_error).clamp_min(0)/(target.coverage+coverage_error).clamp(1e-8,1)
    upper = (target.inverse_depth+depth_error)/(target.coverage-coverage_error).clamp_min(1e-8)
    upper = torch.where(valid,upper,0)
    pool = torch.nn.functional.max_pool2d
    minimum = -pool(-torch.where(valid,lower,upper.amax()),3,1,1)
    maximum = pool(upper,3,1,1)
    return minimum*(1-relative_precision),maximum*(1+relative_precision)


def _missing_contrast(target, predicted, valid, inverse_depth):
    """Only same-surface, directionally missing reference gradients request detail."""
    score = torch.zeros_like(inverse_depth)
    for axis in (1, 2):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        delta = target[second] - target[first]
        recovered = (predicted[second] - predicted[first]) * delta.sign()
        deficit = (delta.abs() - recovered.clamp_min_(0)).clamp_min_(0).mean(0, keepdim=True)
        a, b = inverse_depth[first], inverse_depth[second]
        same_surface = valid[first] & valid[second] & ((a - b).abs() <= torch.minimum(a, b) * .02)
        deficit.mul_(same_surface)
        score[first] = torch.maximum(score[first], deficit)
        score[second] = torch.maximum(score[second], deficit)
    return score


def _tile_peak_pixels(score, tile):
    _, height, width = score.shape
    padded = torch.nn.functional.pad(score, (0, (-width) % tile, 0, (-height) % tile))
    blocks = padded.unfold(1, tile, tile).unfold(2, tile, tile).reshape(-1, tile * tile)
    values = blocks.amax(1)
    axis = torch.arange(tile, device=score.device, dtype=score.dtype) - (tile - 1) * .5
    distance = (axis[:, None].square() + axis[None, :].square()).flatten()
    offsets = torch.where(blocks == values[:, None], distance[None], torch.inf).argmin(1)
    cells = torch.nonzero(values > 0).flatten()
    offsets = offsets[cells]
    columns = (width + tile - 1) // tile
    return ((cells // columns) * tile + offsets // tile) * width + (cells % columns) * tile + offsets % tile


def _stratified_pixels(pixels, slots):
    if slots <= 0:
        return pixels[:0]
    if len(pixels) <= slots:
        return pixels
    return pixels[torch.linspace(0, len(pixels) - 1, slots, device=pixels.device).long()]


class CaptureSurfaceDemand:
    def __init__(self, cameras, targets, pose_ids, config):
        self.cameras, self.targets, self.pose_ids = cameras, targets, pose_ids
        self.config = config
        self.recent_views = []
        self.observations = 0
        self.view_observations = {}
        self.sampled_views = []
        self.candidates = None
        self._detail_witness_cache = {}

    @torch.no_grad()
    def observe(self, rendered, target, camera):
        index = camera.uid
        self.recent_views = [other for other in self.recent_views if self.pose_ids[other] != self.pose_ids[index]]
        self.recent_views.append(index)
        self.recent_views = self.recent_views[-self.config['surface_validation_views']:]
        self.observations += 1
        visits = self.view_observations.get(index,0)+1
        self.view_observations[index] = visits
        if (visits-1)%self.config['surface_observe_interval']:
            return
        coverage = target.coverage
        q = target.inverse_depth / coverage.clamp_min(1e-8)
        normal_length = target.normal.norm(dim=0, keepdim=True)
        deficit = (coverage-rendered['alpha']).clamp_min(0)
        residual = (target.color-rendered['render']).abs().mean(0, keepdim=True)
        pool = torch.nn.functional.max_pool2d
        low_coverage = -pool(-coverage, 3, 1, 1)
        high_q, low_q = pool(q,3,1,1), -pool(-q,3,1,1)
        valid = (low_coverage>.99) & (q>0) & (normal_length>.5) & ((high_q-low_q)<q*.05)
        missing = deficit > self.config['surface_coverage_deficit']
        coverage_score = torch.where(valid & missing, deficit, 0)
        tile = self.config['surface_tile_pixels']
        maximum = self.config['surface_samples_per_view']
        covered = _stratified_pixels(_tile_peak_pixels(coverage_score, tile), maximum)
        edge_score = _missing_contrast(target.color, rendered['render'], valid & ~missing, q)
        edge_score = torch.where(edge_score >= self.config['surface_edge_deficit'], edge_score, 0)
        fine = _stratified_pixels(_tile_peak_pixels(edge_score, self.config['surface_detail_tile_pixels']),
                                  maximum - len(covered))
        coarse_score = torch.where(valid & ~missing & (edge_score == 0) &
                                   (residual > self.config['surface_rgb_residual']), residual, 0)
        coarse = _stratified_pixels(_tile_peak_pixels(coarse_score, tile), maximum - len(covered) - len(fine))
        pixels = torch.cat((covered, fine, coarse))
        detail = torch.zeros_like(pixels, dtype=torch.bool)
        detail[len(covered):len(covered) + len(fine)] = True
        if not len(pixels):
            self._merge(None,index)
            return
        height, width = camera.image_height, camera.image_width
        depth = q.flatten()[pixels].reciprocal()
        x = ((pixels%width+.5)*2/width-1)*math.tan(camera.FoVx/2)*depth
        y = ((pixels//width+.5)*2/height-1)*math.tan(camera.FoVy/2)*depth
        points = torch.stack((x,y,depth,torch.ones_like(depth)),1) @ camera.world_view_transform.inverse()
        normals = torch.nn.functional.normalize(target.normal.reshape(3,-1)[:,pixels].T,dim=1)
        normals = normals @ camera.world_view_transform[:3,:3].T
        scale = 2*math.sqrt(math.tan(camera.FoVx/2)*math.tan(camera.FoVy/2)/(width*height))*depth
        normal_scale = scale*self.config['surface_normal_scale_pixels']
        footprint = torch.full_like(depth,.5)
        center_normal = torch.nn.functional.normalize(target.normal.reshape(3,-1)[:,pixels],dim=0)
        for radius,sigma_pixels in ((3,1.),(7,2.),(15,4.)):
            axis = torch.arange(-radius,radius+1,device=pixels.device)
            dy,dx = torch.meshgrid(axis,axis,indexing='ij')
            xs,ys = pixels[:,None]%width+dx.flatten(),pixels[:,None]//width+dy.flatten()
            inside = (xs>=0).all(1)&(xs<width).all(1)&(ys>=0).all(1)&(ys<height).all(1)
            neighbors = ys.clamp(0,height-1)*width+xs.clamp(0,width-1)
            patch_q = q.flatten()[neighbors]
            supported = inside & (coverage.flatten()[neighbors].amin(1)>.99)
            supported &= (patch_q.amin(1)>0)&((patch_q.amax(1)-patch_q.amin(1))<q.flatten()[pixels]*.05)
            patch_normal = torch.nn.functional.normalize(target.normal.reshape(3,-1)[:,neighbors],dim=0)
            supported &= (patch_normal*center_normal[:,:,None]).sum(0).amin(1)>.8
            # A flat surface can still carry texture that is smaller than its geometric patch.
            if sigma_pixels > 1.:
                supported &= ~detail
            footprint[supported] = sigma_pixels
        scale *= footprint
        incoming = dict(xyz=points[:,:3], normal=normals,
            color=(target.color.reshape(3,-1)[:,pixels].T/coverage.flatten()[pixels,None]),
            scale=scale[:,None],normal_scale=normal_scale[:,None],coverage_deficit=deficit.flatten()[pixels],
            rgb_residual=residual.flatten()[pixels],
            detail_residual=torch.where(detail, edge_score.flatten()[pixels], 0),
            origin_view=torch.full_like(pixels,index))
        self._merge(incoming,index)

    def _priority_order(self,candidates,rows):
        rows = rows[torch.argsort(candidates['rgb_residual'][rows],descending=True,stable=True)]
        details = candidates['detail_residual'][rows]
        rows = rows[torch.argsort(details, descending=True, stable=True)]
        deficit = candidates['coverage_deficit'][rows]
        priority = torch.where(deficit>self.config['surface_coverage_deficit'],deficit,0)
        return rows[torch.argsort(priority,descending=True,stable=True)]

    def _merge(self,incoming,index):
        maximum = self.config['maximum_surface_candidates']
        history = min(self.config['surface_validation_views'],maximum)
        self.sampled_views = [view for view in self.sampled_views if self.pose_ids[view]!=self.pose_ids[index]]
        self.sampled_views.append(index)
        self.sampled_views = self.sampled_views[-history:]
        previous = self.candidates
        if previous is not None:
            origins = previous['origin_view']
            allowed = torch.tensor(self.sampled_views,device=origins.device)
            keep = (origins[:,None]==allowed[None]).any(1)
            keep &= origins!=index
            previous = {key:value[keep] for key,value in previous.items()}
        if incoming is None:
            merged = previous
        elif previous is None:
            merged = incoming
        else:
            merged = {key:torch.cat((previous[key],value)) for key,value in incoming.items()}
        if merged is None or not len(merged['xyz']):
            self.candidates = None
            return
        quota = max(1,maximum//len(self.sampled_views))
        retained = []
        for view in self.sampled_views:
            rows = torch.nonzero(merged['origin_view']==view).flatten()
            retained.append(self._priority_order(merged,rows)[:quota])
        rows = torch.cat(retained)
        self.candidates = {key:value[rows] for key,value in merged.items()}

    def _view_support(self, points, normals, index):
        camera, target = self.cameras[index], self.targets.get(index)
        projected = points @ camera.full_proj_transform
        grid = (projected[:, :2] / projected[:, 3:].clamp_min(1e-8)).reshape(1, 1, -1, 2)

        def sample(image):
            return torch.nn.functional.grid_sample(image[None], grid, align_corners=False,
                padding_mode='zeros')[0, :, 0].T

        coverage = sample(target.coverage)[:, 0]
        q = sample(target.inverse_depth)[:, 0] / coverage.clamp_min(1e-8)
        lower, upper = depth_support_bounds(target, self.config['surface_depth_tolerance'])
        lower, upper = sample(lower)[:, 0], sample(upper)[:, 0]
        z = (points @ camera.world_view_transform)[:, 2]
        normal = torch.nn.functional.normalize(sample(target.normal), dim=1) @ camera.world_view_transform[:3, :3].T
        valid = (coverage > .99) & (q > 0) & (z > 0) & (grid.reshape(-1, 2).abs() < 1).all(1)
        valid &= (z.reciprocal() >= lower) & (z.reciprocal() <= upper)
        valid &= (normal * normals).sum(1).abs() > .8
        return valid

    @torch.no_grad()
    def supported_positions(self, xyz, normals):
        support = torch.zeros(len(xyz), device=xyz.device, dtype=torch.long)
        points = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1)
        for index in self.recent_views:
            support += self._view_support(points, normals, index)
        return support >= 2

    def _detail_witnesses(self, origin):
        if origin not in self._detail_witness_cache:
            indices = sorted(self.pose_ids)
            cameras = [self.cameras[i] for i in indices]
            centers = torch.stack([c.camera_center for c in cameras])
            directions = torch.stack([c.world_view_transform[:3, 2] for c in cameras])
            source = indices.index(origin)
            distance = (centers - centers[source]).norm(dim=1)
            angles = 1. - directions @ directions[source]
            cost = angles + .12 * distance / distance.median().clamp_min(1.)
            ordered = cost.argsort(stable=True).tolist()
            witnesses, seen = [], {self.pose_ids[origin]}
            for rank in ordered:
                i = indices[rank]
                pose = self.pose_ids[i]
                if pose in seen:
                    continue
                witnesses.append(i)
                seen.add(pose)
                if len(witnesses) >= self.config['surface_detail_validation_views']:
                    break
            self._detail_witness_cache[origin] = tuple(witnesses)
        return self._detail_witness_cache[origin]

    def _supported_detail(self, xyz, normals, origins):
        accepted = torch.zeros(len(xyz), device=xyz.device, dtype=torch.bool)
        points = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1)
        for origin in torch.unique(origins).tolist():
            rows = torch.nonzero(origins == origin).flatten()
            rows = rows[self._view_support(points[rows], normals[rows], origin)]
            for witness in self._detail_witnesses(origin):
                if not len(rows):
                    break
                supported = self._view_support(points[rows], normals[rows], witness)
                accepted[rows[supported]] = True
                rows = rows[~supported]
        return accepted

    @torch.no_grad()
    def propose(self, maximum):
        if self.candidates is None or maximum < 1:
            return None
        candidate = self.candidates
        xyz, normals = candidate['xyz'], candidate['normal']
        detail = candidate['detail_residual'] > 0
        supported = torch.zeros_like(detail)
        if detail.any():
            supported[detail] = self._supported_detail(xyz[detail], normals[detail], candidate['origin_view'][detail])
        coarse = ~detail
        if len(self.recent_views) >= 2 and coarse.any():
            supported[coarse] = self.supported_positions(xyz[coarse], normals[coarse])
        rows = torch.nonzero(supported).flatten()
        if not len(rows):
            return None
        rows = self._priority_order(candidate,rows)
        # Keep one proposal per local surface cell, independently of image sampling density.
        cell = (candidate['scale'][rows,0]*2).clamp_min(1e-5)
        levels = torch.floor(torch.log2(cell)).long()
        widths = torch.exp2(levels.to(xyz.dtype))
        keys = torch.cat((levels[:,None],torch.floor(xyz[rows]/widths[:,None]).long()),1)
        _,inverse = torch.unique(keys,dim=0,return_inverse=True)
        first = torch.full((int(inverse.max())+1,),len(rows),device=rows.device,dtype=torch.long)
        first.scatter_reduce_(0,inverse,torch.arange(len(rows),device=rows.device),reduce='amin',include_self=True)
        rows = rows[first.sort().values[:maximum]]
        return dict(rows=rows,**{key:value[rows] for key,value in candidate.items()})

    def consume(self):
        self.candidates = None

    def state_dict(self):
        return dict(candidates=self.candidates,recent_views=self.recent_views,observations=self.observations,
            view_observations=self.view_observations.copy(),sampled_views=self.sampled_views.copy())

    def load_state_dict(self,value):
        views,observations,candidates = value['recent_views'],value['observations'],value['candidates']
        visits = value['view_observations']
        sampled = value['sampled_views']
        if (not isinstance(observations,int) or isinstance(observations,bool) or observations<0
                or not isinstance(views,list) or len(views)>self.config['surface_validation_views']
                or any(index not in self.pose_ids for index in views)
                or len({self.pose_ids[index] for index in views})!=len(views)):
            raise ValueError('Invalid Capture surface demand history')
        if (not isinstance(visits,dict) or any(isinstance(index,bool) or index not in self.pose_ids
                or isinstance(count,bool) or not isinstance(count,int) or count<1 for index,count in visits.items())
                or sum(visits.values())!=observations):
            raise ValueError('Invalid Capture per-camera surface evidence cadence')
        if (not isinstance(sampled,list) or len(sampled)>min(self.config['surface_validation_views'],self.config['maximum_surface_candidates'])
                or any(isinstance(index,bool) or index not in visits for index in sampled)
                or len({self.pose_ids[index] for index in sampled})!=len(sampled)):
            raise ValueError('Invalid Capture sampled-view demand window')
        if candidates is not None:
            fields = dict(xyz=3,normal=3,color=3,scale=1,normal_scale=1,coverage_deficit=None,rgb_residual=None,
                          detail_residual=None,origin_view=None)
            count = len(candidates['xyz'])
            if (set(candidates)!=set(fields) or not 0<count<=self.config['maximum_surface_candidates']
                    or any(value.dtype!=(torch.int64 if key=='origin_view' else torch.float32) or not torch.isfinite(value).all()
                        or value.shape!=((count,) if fields[key] is None else (count,fields[key]))
                        for key,value in candidates.items()) or (candidates['scale']<=0).any()
                    or (candidates['normal_scale']<=0).any()):
                raise ValueError('Invalid Capture surface demand candidates')
            if any(index not in sampled for index in candidates['origin_view'].tolist()):
                raise ValueError('Capture candidate origin is outside the bounded sampled-view window')
        self.candidates,self.recent_views,self.observations = candidates,views,observations
        self.view_observations = visits.copy()
        self.sampled_views = sampled.copy()


def surface_parameters(proposal,model):
    normals = proposal['normal']
    rotation = torch.stack((1+normals[:,2],-normals[:,1],normals[:,0],torch.zeros_like(normals[:,0])),1)
    rotation[rotation.square().sum(1)<1e-12] = torch.tensor([0.,1.,0.,0.],device=normals.device)
    scales = proposal['scale'].expand(-1,3).clone()
    scales[:,2] = proposal['normal_scale'][:,0]
    dc = RGB2SH(proposal['color']).unsqueeze(1)
    return (proposal['xyz'],dc,torch.zeros((len(dc),*model._features_rest.shape[1:]),device=dc.device),
        torch.zeros((len(dc),1),device=dc.device),scales.log(),torch.nn.functional.normalize(rotation,dim=1))
