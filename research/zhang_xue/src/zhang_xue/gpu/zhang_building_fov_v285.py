"""V285: Zhang Eq.(26)-style *local* no-fly/building information.

The V284 urban scenario has 20 rectangular buildings and no separate NFZ.
A building is observed only when its 2-D footprint intersects the UAV's
circular sensor FOV. Five features per fixed building slot are emitted:
    (center_dx/1000, center_dy/1000, half_width/1000, half_length/1000, seen).
Unobserved slots are EXACTLY (1,1,0,0,0), Zhang's fixed-maximum placeholder.
No future truth/map cells/GCS observations are exposed, and existing DS/PHY
and mission physics are entirely unchanged. Detection assumes perfect local
recognition of the footprint/size when any part of a building is in FOV.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

MAX_BUILDINGS_V285 = 20
BUILDING_FEATURES_V285 = 5
BUILDING_OBS_DIM_V285 = MAX_BUILDINGS_V285 * BUILDING_FEATURES_V285

if HAS_WARP:
    @wp.kernel
    def _building_fov_v285(
        pos: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        output: wp.array3d(dtype=wp.float32),
        n_buildings: int,
        building_stride: int,
        radius_m: float,
        map_m: float,
    ):
        e,u,k=wp.tid()
        off = k * BUILDING_FEATURES_V285
        # Invalid/no-detection slots are completely independent of map truth.
        output[e,u,off+0]=1.0
        output[e,u,off+1]=1.0
        output[e,u,off+2]=0.0
        output[e,u,off+3]=0.0
        output[e,u,off+4]=0.0
        if k>=n_buildings or battery[e,u]<=0.0:
            return
        j=e*building_stride+k
        bx=buildings[j,0]
        by=buildings[j,1]
        hx=buildings[j,2]
        hy=-buildings[j,3] # V284 rectangle uses negative half-length in column 4
        x=pos[e,u,0]
        y=pos[e,u,1]
        # Distance to the closest point of the rectangular footprint, not
        # to its center: a wide building can enter the FOV before its center.
        qx=wp.clamp(x,bx-hx,bx+hx)
        qy=wp.clamp(y,by-hy,by+hy)
        dx=qx-x
        dy=qy-y
        if dx*dx+dy*dy <= radius_m*radius_m:
            output[e,u,off+0]=(x-bx)/map_m
            output[e,u,off+1]=(y-by)/map_m
            output[e,u,off+2]=hx/map_m
            output[e,u,off+3]=hy/map_m
            output[e,u,off+4]=1.0


def building_fov_from_world_v285(world, *, learner_device: str):
    """Read ONLY current locally visible buildings as (env,6,100) FP32.

    The geometry stays inside the simulator; this sensor gates all features
    on range to its footprint. No global building coordinates leave the gate.
    """
    import torch
    if not HAS_WARP:
        raise RuntimeError('NVIDIA Warp required for V285 building sensing')
    p=world.params
    n=int(p.num_buildings)
    if not p.rectangular_buildings or n<0 or n>MAX_BUILDINGS_V285:
        raise ValueError('V285 requires rectangular buildings and at most 20 buildings')
    if int(world.buffers['positions'].shape[1]) < 6:
        raise ValueError('V285 requires 6 UAVs')
    if not 0.0<float(p.fov_radius_m)<=250.0:
        raise ValueError('Invalid physical building sensing radius')
    cache=getattr(world,'_zhang_building_scratch_v285',None)
    if cache is None:
        cache=wp.empty((world.envs,6,BUILDING_OBS_DIM_V285),dtype=wp.float32,device=world.device)
        world._zhang_building_scratch_v285=cache
    world._launch(_building_fov_v285,(world.envs,6,MAX_BUILDINGS_V285),[
        world.buffers['positions'],world.buffers['battery'],world.build_wp,cache,n,int(world.b_stride),
        float(p.fov_radius_m),1000.0,
    ])
    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=True)
