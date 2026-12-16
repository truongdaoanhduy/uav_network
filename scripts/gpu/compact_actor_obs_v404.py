"""V404 compact 91D Actor hotpath: direct sender-ID 5x6; no discarded sqrt.

Preserves the old V395 91D ABI and per-feature values bit-for-bit:
[base47, 5*peer6, base3, HELLO/DATA/ACK 3, onehop_mask8].
Uses only receiver-local decoded HELLO, native DS, FoV obstacles, no truth.
Legacy V339/V347 and full 95/96D production ablations remain callable.
"""
from __future__ import annotations
import torch
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,ROUTE_TTL_US
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
from scripts.gpu.train_joint_radio_v345 import _normalize_prior_power_v385

if HAS_WARP:
    @wp.kernel
    def _peer_slots6_sender_v404(state:NetworkBuffersV67,
            pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
            out:wp.array3d(dtype=wp.float32),vmax:float):
        e,u=wp.tid()
        x=pos[e,u,0];y=pos[e,u,1]
        vx=vel[e,u,0];vy=vel[e,u,1]
        now=int(state.now[e])
        idx=int(0)
        for peer in range(6):
            if peer==u:continue
            off=idx*6
            for k in range(5):
                out[e,u,off+k]=0.0
            out[e,u,off+5]=1.0
            stamp=int(state.hello_rx_at_us[e,u,peer])
            if (state.radio_alive[e,u]!=wp.uint8(0) and
                    stamp>=0 and now>=stamp and now-stamp<ROUTE_TTL_US):
                out[e,u,off+0]=(state.hello_rx_pose[e,u,peer,0]-x)/1000.0
                out[e,u,off+1]=(state.hello_rx_pose[e,u,peer,1]-y)/1000.0
                out[e,u,off+2]=(state.hello_rx_pose[e,u,peer,2]-vx)/vmax
                out[e,u,off+3]=(state.hello_rx_pose[e,u,peer,3]-vy)/vmax
                out[e,u,off+4]=1.0
                out[e,u,off+5]=wp.clamp(float(now-stamp)/float(ROUTE_TTL_US),0.,1.)
            idx+=1
    @wp.kernel
    def _peer_slots6_sender_masked_v409(state:NetworkBuffersV67,
            pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
            out:wp.array3d(dtype=wp.float32),vmax:float,
            only_mask:wp.array(dtype=wp.uint8)):
        e,u=wp.tid()
        if only_mask[e]==wp.uint8(0):return
        x=pos[e,u,0];y=pos[e,u,1]
        vx=vel[e,u,0];vy=vel[e,u,1]
        now=int(state.now[e])
        idx=int(0)
        for peer in range(6):
            if peer==u:continue
            off=idx*6
            for k in range(5):
                out[e,u,off+k]=0.0
            out[e,u,off+5]=1.0
            stamp=int(state.hello_rx_at_us[e,u,peer])
            if (state.radio_alive[e,u]!=wp.uint8(0) and
                    stamp>=0 and now>=stamp and now-stamp<ROUTE_TTL_US):
                out[e,u,off+0]=(state.hello_rx_pose[e,u,peer,0]-x)/1000.0
                out[e,u,off+1]=(state.hello_rx_pose[e,u,peer,1]-y)/1000.0
                out[e,u,off+2]=(state.hello_rx_pose[e,u,peer,2]-vx)/vmax
                out[e,u,off+3]=(state.hello_rx_pose[e,u,peer,3]-vy)/vmax
                out[e,u,off+4]=1.0
                out[e,u,off+5]=wp.clamp(float(now-stamp)/float(ROUTE_TTL_US),0.,1.)
            idx+=1

def network_actor80_compact_v404(world,*,learner_device='cpu',strict_host_checks=False,only_mask_u8=None):
    if int(world.network.dims.enable_peer_telemetry)!=1:
        raise ValueError('V404 peer6 requires decoded 82B/110B HELLO telemetry')
    if not world.params.obs_schema_v2 or not world.params.hello_power_control_v337:
        raise ValueError('V404 peer6 requires one-hop source Actor world')
    raw=wp.to_torch(world.buffers['obs']).to(device=learner_device,dtype=torch.float32)
    mask=wp.to_torch(world.buffers['mask']).to(device=learner_device,dtype=torch.float32)
    local=local_ds_from_world_v280(world,learner_device=learner_device,only_mask_u8=only_mask_u8)
    buildings=obstacle3_from_world_v332(world,learner_device=learner_device,only_mask_u8=only_mask_u8)
    base=encode_actor_observation_v277(raw[...,:514],mask,'zhang_obstacle3_50',
            local_ds=local,building_fov=buildings,
            strict_host_checks=strict_host_checks)
    buf=getattr(world,'_v404_sender_compact6_scratch',None)
    if buf is None:
        buf=wp.zeros((world.envs,6,30),dtype=wp.float32,device=world.device)
        if only_mask_u8 is not None:
            from zhang_xue.gpu.masked_scratch_v420 import initialize_masked_scratch_v420
            world._launch(initialize_masked_scratch_v420,tuple(buf.shape),[buf,6,5])
        world._v404_sender_compact6_scratch=buf
    world._launch((_peer_slots6_sender_masked_v409 if only_mask_u8 is not None
                   else _peer_slots6_sender_v404),(world.envs,6),[
        world.network.state,world.buffers['positions'],world.buffers['velocities'],
        buf,float(world.params.v_max_mps),
        *([only_mask_u8] if only_mask_u8 is not None else [])])
    peers=wp.to_torch(buf).to(device=learner_device,dtype=torch.float32)
    if strict_host_checks and not bool(torch.isfinite(peers).all()):
        raise ValueError('Non-finite decoded HELLO sender features')
    out=torch.cat((base[...,:-3],peers,base[...,-3:]),dim=-1)
    if out.shape!=(world.envs,6,80):
        raise RuntimeError('V404 compact peer representation must be 80D')
    return out.contiguous()

def hop_observation91_compact_v404(world,last_hello,last_data,*,prior_ack,
    learner_device='cpu',max_power_w=.1,strict_host_checks=False,only_mask_u8=None):
    from scripts.gpu.one_hop_world_v365 import hop_mask_v365
    if prior_ack is None:
        raise ValueError('V404 91D 3RF requires learned ACK prior')
    device=str(learner_device)
    o=network_actor80_compact_v404(world,learner_device=device,
        strict_host_checks=strict_host_checks,only_mask_u8=only_mask_u8)
    radio=wp.to_torch(world.network.data['radio_alive'])[:,:6].to(device=device)
    alive=(radio!=0).unsqueeze(-1)
    prior=[]
    for x in (last_hello,last_data,prior_ack):
        x=x.to(device=device,dtype=torch.float32)
        normalized=_normalize_prior_power_v385(x,max_power_w,
            strict_host_checks=strict_host_checks).unsqueeze(-1)
        prior.append(torch.where(alive,normalized,0.))
    mask=hop_mask_v365(world,learner_device=device,only_mask_u8=only_mask_u8).to(dtype=torch.float32)
    out=torch.cat((o,*prior,mask),dim=-1).contiguous()
    if out.shape!=(world.envs,6,91):
        raise RuntimeError('V404 direct compact Actor ABI must be 91D')
    return out
