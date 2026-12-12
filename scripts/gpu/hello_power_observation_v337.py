"""V337 HELLO-power Actor sees ONLY receiver-local DSDV & local battery/queue.

Never consult simulator peer positions, target truth or global channel gain.
The centralized Q can see the concatenation of six local observations.
"""
from __future__ import annotations
import torch
import warp as wp

N=6
LIFETIME_US=2_000_000


def local_hello_obs_v337(world,previous_power=None):
    n=world.network
    s=n.data
    now=wp.to_torch(s['now']).reshape(world.envs,1,1)
    hop=wp.to_torch(s['route_hop'])[:,:N,:N]
    dist=wp.to_torch(s['route_dist'])[:,:N,:N]
    expiry=wp.to_torch(s['route_expiry'])[:,:N,:N]
    own_ids=torch.arange(N,device=hop.device)
    peer_ids=torch.arange(N,device=hop.device)
    is_peer=own_ids.view(1,N,1)!=peer_ids.view(1,1,N)
    direct=(hop==peer_ids.view(1,1,N))&(dist==1)&(expiry>now)&is_peer
    remain=((expiry.float()-now.float())/float(LIFETIME_US)).clamp(0.,1.) * direct.float()
    index=torch.tensor([[j for j in range(N) if j!=i] for i in range(N)],device=hop.device).view(1,N,N-1).expand(world.envs,-1,-1)
    own_direct=torch.gather(direct.float(),2,index)
    own_age=torch.gather(remain,2,index)
    r_gcs=(wp.to_torch(s['route_hop'])[:,:N,N]>=0)&(wp.to_torch(s['route_expiry'])[:,:N,N]>now[:,:,0])
    battery=(wp.to_torch(world.buffers['battery'])/float(world.params.e_max_j)).clamp(0.,1.)
    queue=(wp.to_torch(s['q_count'])[:,:N].float()/float(world.params.queue_capacity)).clamp(0.,1.)
    elapsed=(now[:,:,0].float()/1_000_000./float(world.params.horizon)).expand(-1,N).clamp(0.,1.)
    txair=(wp.to_torch(s['hello_tx_airtime_us'])[:,:N].float()/1_000_000.).clamp(0.,1.)
    if previous_power is None:
        previous_power=torch.full_like(battery,.1)
    power=((previous_power-.025)/(.5-.025)).clamp(0.,1.)
    result=torch.cat((battery.unsqueeze(-1),queue.unsqueeze(-1),elapsed.unsqueeze(-1),
           own_direct,own_age,r_gcs.float().unsqueeze(-1),txair.unsqueeze(-1),power.unsqueeze(-1)),dim=-1)
    assert result.shape==(world.envs,6,16)
    return result.contiguous(),direct
