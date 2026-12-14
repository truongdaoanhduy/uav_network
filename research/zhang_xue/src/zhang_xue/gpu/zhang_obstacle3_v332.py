"""V332 abstract circular-FOV recognition with 3 features per urban rectangle.

Inspired by Zhang et al., Drones 2024, Sec. 4.2: (distance, relative x, relative y).
Here distance means minimum XY distance to the *rectangle boundary* (rather
than a circular NFZ center), an explicitly declared urban transfer. Coordinates
are UAV minus rectangle center, as in the older T-IV Eq. (26) adapter.

Ten slots, closest-center first, zero padding as specified by Drones (2024).
Recognition occurs if a rectangle intersects the height-derived circular FoV
(50m in V332-V334; 100m in V336 at flight altitude 100m). Once
recognized its true center is assumed known (ideal semantic recognition).
No occlusion, size retrieval, LiDAR, memory, or actor oracle is claimed.
The 10 rectangles and collision physics are unchanged from V331.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp

MAX_RECT_V332=10
RECT_OBS_DIM_V332=3*MAX_RECT_V332

if HAS_WARP:
    @wp.kernel
    def _obstacle3_v332(
        positions: wp.array3d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        output: wp.array3d(dtype=wp.float32),
        count: int,
        stride: int,
        radius: float,
        map_size: float,
    ):
        e,u=wp.tid()
        x=positions[e,u,0]
        y=positions[e,u,1]
        radius2=radius*radius
        for k in range(MAX_RECT_V332):
            output[e,u,3*k]=0.0
            output[e,u,3*k+1]=0.0
            output[e,u,3*k+2]=0.0
        last_d2=float(-1.0)
        last_j=int(-1)
        for k in range(MAX_RECT_V332):
            best_d2=float(1.0e20)
            best_j=int(-1)
            best_edge2=float(0.0)
            best_x=float(0.0)
            best_y=float(0.0)
            for j in range(count):
                idx=e*stride+j if stride>0 else j
                cx=buildings[idx,0]
                cy=buildings[idx,1]
                hx=buildings[idx,2]
                fourth=buildings[idx,3]
                if fourth<0.0:
                    hy=-fourth
                    nearest_x=wp.clamp(x,cx-hx,cx+hx)
                    nearest_y=wp.clamp(y,cy-hy,cy+hy)
                    edx=x-nearest_x
                    edy=y-nearest_y
                    edge2=edx*edx+edy*edy
                else:
                    dcx=x-cx
                    dcy=y-cy
                    edge=wp.max(0.0,wp.sqrt(dcx*dcx+dcy*dcy)-hx)
                    edge2=edge*edge
                if edge2<=radius2:
                    dx=x-cx
                    dy=y-cy
                    d2=dx*dx+dy*dy
                    eligible=d2>last_d2 or (d2==last_d2 and j>last_j)
                    if eligible and (d2<best_d2 or (d2==best_d2 and (best_j<0 or j<best_j))):
                        best_d2=d2
                        best_j=j
                        best_edge2=edge2
                        best_x=dx
                        best_y=dy
            if best_j<0:
                break
            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
            output[e,u,3*k+1]=best_x/map_size
            output[e,u,3*k+2]=best_y/map_size
            last_d2=best_d2
            last_j=best_j

    # V385 Neighbor82 observation semantics only. The original _v332 is
    # preserved byte-for-byte for all DSDV paper ablations and tests.
    @wp.func
    def _obstacle3_lane_v385(
        e: int, u: int,
        positions: wp.array3d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        output: wp.array3d(dtype=wp.float32),
        count: int,
        stride: int,
        radius: float,
        map_size: float,
    ):
        x=positions[e,u,0]
        y=positions[e,u,1]
        radius2=radius*radius
        for k in range(MAX_RECT_V332):
            # 1,1,1 is never a real observed rectangle triple within a
            # footprint <=250m over 1000m map, unlike legacy zero padding.
            output[e,u,3*k]=1.0
            output[e,u,3*k+1]=1.0
            output[e,u,3*k+2]=1.0
        last_d2=float(-1.0)
        last_j=int(-1)
        for k in range(MAX_RECT_V332):
            best_d2=float(1.0e20)
            best_j=int(-1)
            best_edge2=float(0.0)
            best_x=float(0.0)
            best_y=float(0.0)
            for j in range(count):
                idx=e*stride+j if stride>0 else j
                cx=buildings[idx,0]
                cy=buildings[idx,1]
                hx=buildings[idx,2]
                fourth=buildings[idx,3]
                if fourth<0.0:
                    hy=-fourth
                    nearest_x=wp.clamp(x,cx-hx,cx+hx)
                    nearest_y=wp.clamp(y,cy-hy,cy+hy)
                    edx=x-nearest_x
                    edy=y-nearest_y
                    edge2=edx*edx+edy*edy
                else:
                    dcx=x-cx
                    dcy=y-cy
                    edge=wp.max(0.0,wp.sqrt(dcx*dcx+dcy*dcy)-hx)
                    edge2=edge*edge
                if edge2<=radius2:
                    dx=x-cx
                    dy=y-cy
                    eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
                    if eligible and (edge2<best_d2 or (edge2==best_d2 and (best_j<0 or j<best_j))):
                        best_d2=edge2
                        best_j=j
                        best_edge2=edge2
                        best_x=dx
                        best_y=dy
            if best_j<0:
                break
            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
            output[e,u,3*k+1]=best_x/map_size
            output[e,u,3*k+2]=best_y/map_size
            last_d2=best_d2
            last_j=best_j

    @wp.kernel
    def _obstacle3_v385(positions:wp.array3d(dtype=wp.float32),
        buildings:wp.array2d(dtype=wp.float32),output:wp.array3d(dtype=wp.float32),
        count:int,stride:int,radius:float,map_size:float):
        e,u=wp.tid()
        _obstacle3_lane_v385(e,u,positions,buildings,output,count,stride,radius,map_size)

    @wp.kernel
    def _obstacle3_alive_v399(positions:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),buildings:wp.array2d(dtype=wp.float32),
        output:wp.array3d(dtype=wp.float32),count:int,stride:int,radius:float,map_size:float):
        e,u=wp.tid()
        if battery[e,u]<=0.0:
            for k in range(RECT_OBS_DIM_V332):output[e,u,k]=1.0
            return
        _obstacle3_lane_v385(e,u,positions,buildings,output,count,stride,radius,map_size)


    @wp.kernel
    def _obstacle3_alive_masked_v409(positions:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),buildings:wp.array2d(dtype=wp.float32),
        output:wp.array3d(dtype=wp.float32),count:int,stride:int,radius:float,map_size:float,
        only_mask:wp.array(dtype=wp.uint8)):
        e,u=wp.tid()
        if only_mask[e]==wp.uint8(0):return
        if battery[e,u]<=0.0:
            for k in range(RECT_OBS_DIM_V332):output[e,u,k]=1.0
            return
        _obstacle3_lane_v385(e,u,positions,buildings,output,count,stride,radius,map_size)


def obstacle3_from_world_v332(world, *, learner_device: str, only_mask_u8=None):
    """Emit (env, 6, 30) local obstacle features.

    Masked internal refreshes borrow scratch until the next call; the compact
    packer consumes them immediately. Unmasked calls return owned snapshots.
    """
    import torch
    if not HAS_WARP:
        raise RuntimeError('V332 obstacle sensing requires NVIDIA Warp')
    p=world.params
    n=int(p.num_buildings)
    if not bool(p.rectangular_buildings) or n<1:
        raise ValueError('V332 production requires at least 1 rectangular building')
    if int(world.buffers['positions'].shape[1])<6:
        raise ValueError('V332 requires six UAV slots')
    if not 0.<float(p.fov_radius_m)<=250.:
        raise ValueError('Invalid circular FoV sensing radius')
    key='_zhang_obstacle3_v332_scratch'
    cache=getattr(world,key,None)
    if cache is None:
        # V412 P2: a first masked launch leaves unselected env lanes untouched.
        # Initialize the cache for that first launch; retain the fast fully-
        # overwritten allocation for the unmasked path.
        shape=(world.envs,6,RECT_OBS_DIM_V332)
        if only_mask_u8 is not None:
            sentinel=1.0 if bool(getattr(p,'neighbor82_v377',False)) else 0.0
            cache=wp.full(shape,sentinel,dtype=wp.float32,device=world.device)
        else:
            cache=wp.empty(shape,dtype=wp.float32,device=world.device)
        setattr(world,key,cache)
    # D2-11: v332 legacy has zero padding and center-distance ordering.
    # The retirement-hiding v399 edge-distance/1-padding variant is ONLY
    # the versioned Neighbor82 production schema, not a legacy migration.
    production=bool(getattr(p,'neighbor82_v377',False))
    kernel=(_obstacle3_alive_masked_v409 if only_mask_u8 is not None and production
            else (_obstacle3_alive_v399 if production else _obstacle3_v332))
    inputs=([world.buffers['positions'],world.buffers['battery']]
            if production else [world.buffers['positions']])
    if only_mask_u8 is not None and not production:
        raise ValueError('Masked V409 obstacle path requires Neighbor82')
    world._launch(kernel,(world.envs,6),inputs+[
        world.build_wp,cache,
        n,int(world.b_stride),float(p.fov_radius_m),1000.0,
        *([only_mask_u8] if only_mask_u8 is not None else []),
    ])
    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=(only_mask_u8 is None))
