"""V336 altitude-derived single abstract local sensing radius for all three types.

Use one source: world.params.fov_radius_m = h*tan(sensor_half_angle).
This is an *abstract planar detection footprint* for peer positions, NOT a
claim that the same nadir-facing camera physically sees co-altitude UAVs.

V333/V334 peer range=200 m remain frozen in the distinct v333 helper.
"""
from __future__ import annotations

import math

from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.zhang_peer_fov_v333 import _peer_fov_v333, PEER_FEATURES_V333


def peer_fov_from_world_v336(world, *, learner_device: str):
    """Return (envs, 6, 15) local peer triples with **the same FoV** as target/building."""
    import torch

    if not HAS_WARP:
        raise RuntimeError('V336 peer sensing requires Warp')
    if int(world.buffers['positions'].shape[1]) < 6:
        raise ValueError('V336 requires exactly six UAV slots')
    radius = float(world.params.fov_radius_m)
    if not (math.isfinite(radius) and 0.0 < radius <= 250.0):
        raise ValueError('V336 peer radius must be derived from valid ground FoV')
    key = '_zhang_peer_fov_v336_scratch'
    output = getattr(world, key, None)
    if output is None:
        output = wp.empty((world.envs, 6, PEER_FEATURES_V333),dtype=wp.float32,device=world.device)
        setattr(world,key,output)
    world._launch(_peer_fov_v333,(world.envs,6),[
        world.buffers['positions'],world.buffers['battery'],output,6,radius,1000.0,
    ])
    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32,copy=True)
