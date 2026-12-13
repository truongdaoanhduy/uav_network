"""V347 recipient-ID-indexed observation derived only from decoded HELLO110.

V339 used nearest-first 5x7 positions, but hybrid DATA recipient actions are
absolute UAV IDs, making decoded pose impossible to associate with an action.
This opt-in adaptor sorts *by sender ID*, not nearest-first. Slot k represents
the k-th UAV ID other than the observing agent. It never uses peer truth.
Existing V339 experiments remain unchanged; V347 runners use this explicitly.
"""
from __future__ import annotations

import torch
from zhang_xue.gpu.state_v67 import wp

from scripts.gpu.network_peer_observation_v339 import network_actor85_from_world_v339
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, ROUTE_TTL_US

if HAS_WARP:
    @wp.kernel
    def _peer_slots_by_sender_id_v347(
        state:NetworkBuffersV67,
        pos:wp.array3d(dtype=wp.float32),
        vel:wp.array3d(dtype=wp.float32),
        out:wp.array3d(dtype=wp.float32),
        vmax:float,
    ):
        e,u=wp.tid()
        x=pos[e,u,0]
        y=pos[e,u,1]
        vx=vel[e,u,0]
        vy=vel[e,u,1]
        now=int(state.now[e])
        idx=int(0)
        for peer in range(6):
            if peer==u:
                continue
            offset=idx*7
            for k in range(5):
                out[e,u,offset+k]=0.0
            out[e,u,offset+5]=1.0
            out[e,u,offset+6]=1.0
            stamp=int(state.hello_rx_at_us[e,u,peer])
            if (state.radio_alive[e,u]!=wp.uint8(0)
                    and stamp>=0 and now>=stamp and now-stamp<ROUTE_TTL_US):
                dx=state.hello_rx_pose[e,u,peer,0]-x
                dy=state.hello_rx_pose[e,u,peer,1]-y
                out[e,u,offset+0]=dx/1000.0
                out[e,u,offset+1]=dy/1000.0
                out[e,u,offset+2]=(state.hello_rx_pose[e,u,peer,2]-vx)/vmax
                out[e,u,offset+3]=(state.hello_rx_pose[e,u,peer,3]-vy)/vmax
                out[e,u,offset+4]=1.0
                out[e,u,offset+5]=wp.clamp(float(now-stamp)/float(ROUTE_TTL_US),0.,1.)
                out[e,u,offset+6]=wp.sqrt(dx*dx+dy*dy)/1000.0
            idx+=1


def network_actor85_by_recipient_id_v347(world,*,learner_device='cpu',strict_host_checks:bool=True):
    if not HAS_WARP:
        raise ValueError('V347 requires Warp')
    if getattr(world,'_v369_hello90_baseline',False):
        if int(world.network.dims.enable_peer_telemetry)!=0:
            raise RuntimeError('V369 HELLO90 must disable peer telemetry at PHY')
        # All peer slots are UNKNOWN, so no sender-ID sorting is needed.
        return network_actor85_from_world_v339(
            world,learner_device=learner_device,allow_hello90_no_peer=True,
            strict_host_checks=strict_host_checks)
    if int(world.network.dims.enable_peer_telemetry)!=1:
        raise ValueError('V347 requires successfully decoded HELLO82/110 telemetry')
    if not world.params.hello_power_control_v337 or not world.params.obs_schema_v2:
        raise ValueError('V347 requires network actor decoded-HELLO opt-in')
    # Existing V339 helper validates local Zhang DS, obstacle, 85D schema.
    prior=network_actor85_from_world_v339(world,learner_device=learner_device,strict_host_checks=strict_host_checks)
    buf=getattr(world,'_v347_sender_id_peer_scratch',None)
    if buf is None:
        buf=wp.zeros((world.envs,6,35),dtype=wp.float32,device=world.device)
        world._v347_sender_id_peer_scratch=buf
    world._launch(_peer_slots_by_sender_id_v347,(world.envs,6),[
        world.network.state,world.buffers['positions'],world.buffers['velocities'],
        buf,float(world.params.v_max_mps),
    ])
    peers=wp.to_torch(buf).to(device=learner_device,dtype=torch.float32)
    if strict_host_checks and not bool(torch.isfinite(peers).all()):
        raise ValueError('Nonfinite decoded HELLO peer telemetry')
    result=prior.clone()
    result[...,-38:-3]=peers
    return result
