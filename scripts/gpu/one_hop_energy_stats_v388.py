"""Training energy/time statistics, counted after preflight retirement."""
import numpy as np
import torch

def post_preflight_active_v388(world,active):
    retired=world.buffers.get('preflight_retire_v383')
    if retired is None or not world.params.energy_full_step_preflight:
        return active.bool()
    return active.bool() & ~torch.as_tensor(retired.numpy(),device=active.device,dtype=torch.bool)

def accumulate_energy_stats_v388(world,sum_fields,battery_pre,pos_pre,ledger,active):
    hello_j,data_j,ack_j,listen_j,propulsion_j=(ledger[k] for k in
        ('hello_j','data_j','ack_j','listen_j','flight_physical_j'))
    other_j=ack_j
    drain,retired_j=ledger['drain_j'],ledger['retired_j']
    distance=float(np.linalg.norm(
        world.buffers['positions'].numpy()[:,:,:2].astype(np.float64)-pos_pre,
        axis=-1).sum())
    sum_fields['energy_hello_tx_j']+=hello_j
    sum_fields['energy_data_tx_j']+=data_j
    sum_fields['energy_other_tx_j']+=other_j
    sum_fields['energy_ack_tx_j']+=ack_j
    sum_fields['energy_rx_idle_j']+=listen_j
    sum_fields['energy_flight_j']+=propulsion_j
    sum_fields['energy_total_battery_drain_j']+=drain
    sum_fields['energy_retired_reserve_j']+=retired_j
    sum_fields['energy_total_consumed_j']+=drain-retired_j-ledger['rounding_j']
    sum_fields['energy_battery_rounding_j']+=ledger['rounding_j']
    sum_fields['total_uav_distance_m']+=distance
    sum_fields['active_uav_seconds']+=int(active.sum())*float(world.params.dt_s)
