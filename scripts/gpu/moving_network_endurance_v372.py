#!/usr/bin/env python3
"""V372 controlled moving UAVs + genuine DSDV 802.11 HELLO/DATA MAC until battery exhausted.

Paired RF 0.1W/0.5W on BOTH HELLO and DATA. Same target velocity
orbit command for all six UAVs; choose GCS if legitimate one-hop DSDV
route and dirty DATA exist, else another observed valid recipient.
This controlled traffic is not an RL learned policy. It isolates
power-on-airtime and flight battery accounting; actual link dynamics
can vary with power even under identical commanded motion.
"""
from __future__ import annotations
import argparse,json,math
from dataclasses import replace
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import numpy as np
import torch,warp as wp
from scripts.gpu.one_hop_world_v365 import (
    make_one_hop_world_v365,OneHopWorldV365,hop_mask_v365
)

def orbit_until_empty_v372(*,power_w:float,frame_bytes:int=90,
                           seed:int=44,extended_horizon:int=1800,
                           step_limit:int=1800,speed_mps:float=3.0,
                           ack_power_w:float=.1,max_events_per_step:int|None=None,
                           gcs_hello_power_w:float=.1):
    if power_w not in (.1,.5) or frame_bytes not in (90,110):
        raise ValueError('Only matched paired 0.1W and 0.5W HELLO+DATA fixed trial')
    if speed_mps<=0 or speed_mps>=10 or step_limit<1:
        raise ValueError('Invalid commanded orbital speed / experiment bounds')
    if type(ack_power_w) not in (float,int) or not math.isfinite(ack_power_w) or not .025<=ack_power_w<=.5:
        raise ValueError('ACK power must lie in [0.025,0.5] W')
    initial=make_one_hop_world_v365(envs=1,seed=seed,hello_frame_bytes=frame_bytes,
        ack_power_w=ack_power_w,max_events_per_step=max_events_per_step,
        gcs_hello_power_w=gcs_hello_power_w)
    p=replace(initial.params,horizon=extended_horizon,
        energy_full_step_preflight=False)
    w=OneHopWorldV365(p)
    starting_positions=w.buffers['positions'].numpy().copy()
    radios=[torch.full((1,6),power_w,dtype=torch.float32) for _ in range(2)]
    hello_us=data_us=other_us=0
    hello_energy=data_energy=other_energy=listen_energy=0.
    flight_energy=total_battery_drain=distance_total=0.
    gcs_packets=peer_packets=hello_generated=0
    nonzero_motion_steps=nonzero_data_tx_steps=nonzero_sent_decisions=0
    invalid_or_empty=0
    battery_at_1000=None
    counter_gcs=w.network.data['pdr_gcs_received'].numpy().copy()
    counter_peer=w.network.data['stats_peer'].numpy().copy()
    counter_hello=w.network.data['stats_control_generated_v312'].numpy().copy()
    start_bat=w.buffers['battery'].numpy().copy()
    for t in range(step_limit):
        vel=w.buffers['velocities'].numpy()[0,:,:2].astype(np.float64).copy()
        target=np.asarray([speed_mps*math.cos(t*2*math.pi/40),
                           speed_mps*math.sin(t*2*math.pi/40)],dtype=np.float64)
        action=np.clip((target[None,:]-vel)/p.a_max_mps2,-1,1)
        d=torch.from_numpy(action.astype('float32')).reshape(1,6,2).contiguous()
        mask=hop_mask_v365(w).numpy()[0]
        dest=np.zeros((1,6),dtype=np.int32)
        for u in range(6):
            if mask[u,7]:
                dest[0,u]=7
            else:
                candidates=[k for k in range(1,7) if k!=u+1 and mask[u,k]]
                if candidates:
                    dest[0,u]=candidates[0]
        nonzero_sent_decisions+=int((dest!=0).sum())
        bpre=w.buffers['battery'].numpy().astype('float64').copy()
        pospre=w.buffers['positions'].numpy()[:,:,:2].astype('float64').copy()
        w.step_radio_power(wp.from_torch(d),wp.from_torch(torch.from_numpy(dest)),
                           radios[0],radios[1])
        if bool(w.network.data['overflow'].numpy().any()):
            raise RuntimeError(f'Network MAC overflow at {t=}')
        frame=w.network.data
        t_us=frame['tx_airtime'].numpy()[0,:6].astype('float64')
        h_us=frame['hello_tx_airtime_us'].numpy()[0,:6].astype('float64')
        d_us=frame['data_tx_airtime_us'].numpy()[0,:6].astype('float64')
        hx=frame['hello_extra_energy_j'].numpy()[0,:6].astype('float64')
        dx=frame['data_extra_energy_j'].numpy()[0,:6].astype('float64')
        lis=frame['radio_listen_energy_j'].numpy()[0,:6].astype('float64')
        newhello=float((h_us*1e-6+hx).sum())
        newdata=float((d_us*1e-6+dx).sum())
        # V373 actual ACK PA: source direct hop ACK + application E2E ACK.
        # The baseline charge is 1W at 0.1W RF, corrected in mission kernel.
        newother=float(((t_us-h_us-d_us)*1e-6*(.5+ack_power_w/.2)).sum())
        newlisten=float(lis.sum())
        newdrain=float((bpre-w.buffers['battery'].numpy()).sum())
        hello_energy+=newhello;data_energy+=newdata;other_energy+=newother
        listen_energy+=newlisten
        flight_energy+=newdrain-(newhello+newdata+newother+newlisten)
        total_battery_drain+=newdrain
        hello_us+=int(h_us.sum());data_us+=int(d_us.sum())
        other_us+=int((t_us-h_us-d_us).sum())
        nonzero_data_tx_steps+=int(d_us.sum()>0)
        moved=float(np.linalg.norm(
            w.buffers['positions'].numpy()[:,:,:2]-pospre,axis=-1).sum())
        distance_total+=moved
        nonzero_motion_steps+=int(moved>0)
        for key,prev in (('pdr_gcs_received',counter_gcs),
                         ('stats_peer',counter_peer),
                         ('stats_control_generated_v312',counter_hello)):
            change=int((frame[key].numpy()-prev).sum())
            if change<0:
                raise RuntimeError(f'Non-monotone {key} at step {t}')
            if key=='pdr_gcs_received':gcs_packets+=change
            elif key=='stats_peer':peer_packets+=change
            else:hello_generated+=change
        counter_gcs=frame['pdr_gcs_received'].numpy().copy()
        counter_peer=frame['stats_peer'].numpy().copy()
        counter_hello=frame['stats_control_generated_v312'].numpy().copy()
        current=w.buffers['battery'].numpy().copy()
        if t+1==1000:battery_at_1000=current[0].tolist()
        if bool((current<=0).all()):
            status='all_batteries_physically_empty'
            elapsed=t+1
            break
        if bool(w.buffers['done'].numpy()[0]):
            status='mission_ended_before_all_batteries_empty'
            elapsed=t+1
            break
    else:
        status='step_limit_before_full_depletion'
        elapsed=step_limit
    parts={
        'flight_propulsion_plus_avionics':flight_energy,
        'radio_hello_tx':hello_energy,
        'radio_data_tx':data_energy,
        'radio_other_tx_ack':other_energy,
        'radio_rx_idle':listen_energy
    }
    return {
        'schema':'V372_ACTUAL_FLIGHT_DATA_HELLO_TO_EXHAUSTION',
        'note':'Controlled identical orbital motion feedback+valid observed DSDV receiver; NOT an RL policy',
        'seed':seed,'frame_bytes':frame_bytes,'p_hello_w':power_w,'p_data_w':power_w,
        'ack_power_w':ack_power_w,'gcs_hello_power_w':gcs_hello_power_w,
        'max_events_per_step':w.params.max_events,
        'ack_phy_ok':int(w.network.data['source_direct_ack_phy_ok'].numpy()[0]),
        'ack_phy_fail':int(w.network.data['source_direct_ack_phy_fail'].numpy()[0]),
        'mac_retries':int(w.network.data['stats_retry'].numpy()[0]),
        'status':status,'elapsed_steps':elapsed,'step_seconds':p.dt_s,
        'initial_positions':starting_positions[0].tolist(),
        'end_positions':w.buffers['positions'].numpy()[0].tolist(),
        'initial_battery_j_per_uav':start_bat[0].tolist(),
        'end_battery_j_per_uav':w.buffers['battery'].numpy()[0].tolist(),
        'battery_j_at_step_1000_per_uav':battery_at_1000,
        'energy_total_battery_drain_j':total_battery_drain,
        'energy_components_j':parts,
        'energy_component_percent':{k:100*v/total_battery_drain for k,v in parts.items()},
        'distance_total_m':distance_total,
        'moving_steps':nonzero_motion_steps,
        'steps_with_actual_data_rf_transmission':nonzero_data_tx_steps,
        'non_silent_data_recipient_decisions':nonzero_sent_decisions,
        'hello_airtime_us':hello_us,'data_airtime_us':data_us,
        'other_tx_airtime_us':other_us,
        'gcs_delivered':gcs_packets,'peer_delivered':peer_packets,
        'hello_generated':hello_generated,
        'original_horizon_steps':int(initial.params.horizon),
        'test_only_extended_horizon':extended_horizon,
        'test_only_reserve_disabled':True,
        'full_training_completed':False
    }

def compare_moving_until_empty_v372(*,frame_bytes=90,seed=44,steps=1800):
    rows=[orbit_until_empty_v372(power_w=v,frame_bytes=frame_bytes,
        seed=seed,extended_horizon=steps,step_limit=steps) for v in (.1,.5)]
    return {'schema':'V372_MOVING_AND_DATA_100MW_VS500MW_BOTH_RF',
        'frame_bytes':frame_bytes,'seed':seed,
        'same_orbit_controller':True,
        'same_power_for_hello_and_data':True,
        'no_experimental_learned_policy':True,
        'runs':rows,
        'comparison':{'elapsed_steps_500mw_minus_100mw':
            rows[1]['elapsed_steps']-rows[0]['elapsed_steps'],
            'extra_rf_energy_if_same_100mw_trace_j':2*1e-6*(
                rows[0]['hello_airtime_us']+rows[0]['data_airtime_us']),
            'fraction_of_battery_capacity_percent_if_same_100mw_trace':
                100*(2*1e-6*(rows[0]['hello_airtime_us']+rows[0]['data_airtime_us']))/(220000*6)
        }
    }
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame-bytes',type=int,choices=(90,110),default=90)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    result=compare_moving_until_empty_v372(
        frame_bytes=a.frame_bytes,seed=a.seed,steps=a.steps)
    body=json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    if a.output:
        if a.output.exists():raise ValueError('Cannot overwrite evidence')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(body)
    print(body)
if __name__=='__main__':main()
