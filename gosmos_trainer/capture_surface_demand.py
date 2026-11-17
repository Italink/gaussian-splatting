"""Pixel-domain Capture demand with independent multi-pose depth validation."""
import math

import torch
from utils.sh_utils import RGB2SH


SURFACE_DEMAND_CONFIG = dict(surface_tile_pixels=16, surface_samples_per_view=1024,
    surface_sampling_policy='per-camera-coverage-first-bounded-source-window/v4',
    surface_seed_footprint='locally-validated-patch-footprint/v2',
    surface_normal_scale_pixels=.05,
    surface_candidate_cells='footprint-level-voxel/v1',
    surface_depth_support='local-inverse-depth-interval-with-codec-quantum/v2',
    surface_observe_interval=10, maximum_surface_candidates=8192, surface_validation_views=8,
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


class CaptureSurfaceDemand:
    def __init__(self, cameras, targets, pose_ids, config):
        self.cameras, self.targets, self.pose_ids = cameras, targets, pose_ids
        self.config = config
        self.recent_views = []
        self.observations = 0
        self.view_observations = {}
        self.sampled_views = []
        self.candidates = None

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
        coverage_score = torch.where(valid&(deficit>self.config['surface_coverage_deficit']),deficit,0)
        detail_score = torch.where(valid&(residual>self.config['surface_rgb_residual']),residual,0)
        tile = self.config['surface_tile_pixels']
        height,width = camera.image_height,camera.image_width
        def tiles(image):
            padded = torch.nn.functional.pad(image,(0,(-width)%tile,0,(-height)%tile))
            return padded.unfold(1,tile,tile).unfold(2,tile,tile).reshape(-1,tile*tile)
        coverage_blocks,detail_blocks = tiles(coverage_score),tiles(detail_score)
        blocks = torch.where((coverage_blocks.amax(1)>0)[:,None],coverage_blocks,detail_blocks)
        values = blocks.amax(1)
        axis = torch.arange(tile,device=coverage.device,dtype=coverage.dtype)-(tile-1)*.5
        center_distance = (axis[:,None].square()+axis[None,:].square()).flatten()
        costs = torch.where(blocks==values[:,None],center_distance[None],torch.inf)
        offsets = costs.argmin(1)
        cells = torch.arange(len(values),device=coverage.device)
        columns = (width+tile-1)//tile
        pixels = ((cells//columns)*tile+offsets//tile)*width+(cells%columns)*tile+offsets%tile
        keep = values>0
        values, pixels = values[keep],pixels[keep]
        maximum = self.config['surface_samples_per_view']
        if len(pixels)>maximum:
            missing = coverage_score.flatten()[pixels]>0
            coverage_rows = torch.nonzero(missing).flatten()
            detail_rows = torch.nonzero(~missing).flatten()
            def stratified(rows, slots):
                if len(rows)<=slots:
                    return rows
                return rows[torch.linspace(0,len(rows)-1,slots,device=rows.device).long()]
            coverage_rows = stratified(coverage_rows,maximum)
            keep = torch.cat((coverage_rows,stratified(detail_rows,maximum-len(coverage_rows))))
            values,pixels = values[keep],pixels[keep]
        if not len(pixels):
            self._merge(None,index)
            return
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
            footprint[supported] = sigma_pixels
        scale *= footprint
        incoming = dict(xyz=points[:,:3], normal=normals,
            color=(target.color.reshape(3,-1)[:,pixels].T/coverage.flatten()[pixels,None]),
            scale=scale[:,None],normal_scale=normal_scale[:,None],coverage_deficit=deficit.flatten()[pixels],
            rgb_residual=residual.flatten()[pixels],origin_view=torch.full_like(pixels,index))
        self._merge(incoming,index)

    def _priority_order(self,candidates,rows):
        rows = rows[torch.argsort(candidates['rgb_residual'][rows],descending=True,stable=True)]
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

    @torch.no_grad()
    def supported_positions(self,xyz,normals):
        support = torch.zeros(len(xyz),device=xyz.device,dtype=torch.long)
        points = torch.cat((xyz,torch.ones_like(xyz[:,:1])),1)
        for index in self.recent_views:
            camera,target = self.cameras[index],self.targets.get(index)
            projected = points @ camera.full_proj_transform
            grid = (projected[:,:2]/projected[:,3:].clamp_min(1e-8)).reshape(1,1,-1,2)
            def sample(image):
                return torch.nn.functional.grid_sample(image[None],grid,align_corners=False)[0,:,0].T
            coverage = sample(target.coverage)[:,0]
            q = sample(target.inverse_depth)[:,0]/coverage.clamp_min(1e-8)
            lower,upper = depth_support_bounds(target,self.config['surface_depth_tolerance'])
            lower,upper = sample(lower)[:,0],sample(upper)[:,0]
            z = (points @ camera.world_view_transform)[:,2]
            normal = sample(target.normal)
            normal = torch.nn.functional.normalize(normal,dim=1) @ camera.world_view_transform[:3,:3].T
            valid = (coverage>.99) & (q>0) & (z>0) & (grid.reshape(-1,2).abs()<1).all(1)
            valid &= (z.reciprocal()>=lower)&(z.reciprocal()<=upper)
            valid &= (normal*normals).sum(1).abs()>.8
            support += valid
        return support>=2

    @torch.no_grad()
    def propose(self, maximum):
        if self.candidates is None or len(self.recent_views)<2 or maximum<1:
            return None
        candidate = self.candidates
        xyz = candidate['xyz']
        rows = torch.nonzero(self.supported_positions(xyz,candidate['normal'])).flatten()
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
            fields = dict(xyz=3,normal=3,color=3,scale=1,normal_scale=1,coverage_deficit=None,rgb_residual=None,origin_view=None)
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
