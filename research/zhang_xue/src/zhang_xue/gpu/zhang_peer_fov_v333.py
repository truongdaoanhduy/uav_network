"""Zhang (Drones 2024 Sec.4.2) local 3D inter-UAV observation (5 peers).

One circular 200m peer-sensing radius, independent of target/building FoV.
Physical XY positions are only used to emulate an idealized local sensor;
no HELLO telemetry, GCS oracle, all-peer access outside FoV, or temporal memory.
Fixed peer ID order excludes self; invisible peer slots receive (1.0, 1.0, 1.0).
For same-altitude UAV, distance is planar Euclidean distance.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

PEER_SENSOR_RADIUS_M_V333 = 200.0
PEER_FEATURES_V333 = 15

if HAS_WARP:
    @wp.kernel
    def _peer_fov_v333(positions:wp.array3d(dtype=wp.float32),
                       battery:wp.array2d(dtype=wp.float32),
                       output:wp.array3d(dtype=wp.float32),
                       n_uav:int,radius_m:float, map_m:float):
        e,u=wp.tid()
        px=positions[e,u,0];py=positions[e,u,1]
        for slot in range(n_uav-1):
            j=slot
            if slot>=u:
                j=slot+1
            rx=px-positions[e,j,0]
            ry=py-positions[e,j,1]
            d=wp.sqrt(rx*rx+ry*ry)
            if battery[e,u]>0.0 and battery[e,j]>0.0 and d<=radius_m:
                output[e,u,slot*3]=d/map_m
                output[e,u,slot*3+1]=rx/map_m
                output[e,u,slot*3+2]=ry/map_m
            else:
                output[e,u,slot*3]=1.
                output[e,u,slot*3+1]=1.
                output[e,u,slot*3+2]=1.


def peer_fov_from_world_v333(world,*,learner_device:str):
    """Return (envs,6,15) FoV-limited peer triples with no network dependency."""
    import torch
    if not HAS_WARP:
        raise RuntimeError('V333 local peer perception requires Warp')
    if int(world.buffers['positions'].shape[1])<6:
        raise ValueError('V333 requires exactly six UAVs')
    key='_zhang_peer_fov_v333_scratch'
    output=getattr(world,key,None)
    if output is None:
        output=wp.empty((world.envs,6,PEER_FEATURES_V333),dtype=wp.float32,device=world.device)
        setattr(world,key,output)
    world._launch(_peer_fov_v333,(world.envs,6),[world.buffers['positions'],world.buffers['battery'],output,
                  6,PEER_SENSOR_RADIUS_M_V333,1000.0])
    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32,copy=True)
