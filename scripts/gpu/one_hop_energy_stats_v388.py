"""Training energy/time statistics, counted after preflight retirement."""
import torch
from zhang_xue.gpu.state_v67 import wp

def post_preflight_active_v388(world,active):
    retired=world.buffers.get('preflight_retire_v383')
    if retired is None or not world.params.energy_full_step_preflight:
        return active.bool()
    nu=int(world.network.dims.n_uav)
    return active.bool() & (wp.to_torch(retired)[:,:nu].to(active.device)==0)

def accumulate_energy_stats_v388(world,sum_fields,battery_pre,pos_pre,ledger,active):
    hello_j,data_j,ack_j,listen_j,propulsion_j=(ledger[k] for k in
        ('hello_j','data_j','ack_j','listen_j','flight_physical_j'))
    drain,retired_j=ledger['drain_j'],ledger['retired_j']
    # Real Warp Worlds remain device-resident; the pure-CPU legacy statistic
    # unit fixture supplies only NumPy positions and an active mask.
    real_world=hasattr(world,'network')
    nu=int(world.network.dims.n_uav) if real_world else int(active.shape[-1])
    curr=(wp.to_torch(world.buffers['positions']) if real_world
          else torch.as_tensor(world.buffers['positions'].numpy()))[:,:nu,:2].to(torch.float32)
    old=torch.as_tensor(pos_pre,device=curr.device,dtype=torch.float32)[:,:nu,:2]
    blocked=(wp.to_torch(world.buffers['step_blocked'])[:,None]!=0) if real_world else torch.zeros((active.shape[0],1),dtype=torch.bool,device=curr.device)
    valid=active.to(device=curr.device,dtype=torch.bool) & ~blocked
    distance=float(torch.where(valid,torch.linalg.norm(curr-old,dim=-1),torch.zeros_like(valid,dtype=torch.float32)).sum().item())
    sum_fields['energy_hello_tx_j']+=hello_j
    sum_fields['energy_data_tx_j']+=data_j
    if 'energy_other_tx_j' in sum_fields:
        sum_fields['energy_other_tx_j']+=ack_j  # deprecated checkpoint alias
    sum_fields['energy_ack_tx_j']+=ack_j
    sum_fields['energy_rx_idle_j']+=listen_j
    sum_fields['energy_radio_unattributed_j']=sum_fields.get('energy_radio_unattributed_j',0.)+ledger.get('unattributed_radio_j',0.)
    sum_fields['energy_flight_j']+=propulsion_j
    sum_fields['energy_total_battery_drain_j']+=drain
    sum_fields['energy_retired_reserve_j']+=retired_j
    sum_fields['energy_total_consumed_j']+=drain-retired_j-ledger['rounding_j']
    sum_fields['energy_battery_rounding_j']+=ledger['rounding_j']
    sum_fields['total_uav_distance_m']+=distance
    sum_fields['active_uav_seconds']+=int(valid.sum().item())*float(world.params.dt_s)
