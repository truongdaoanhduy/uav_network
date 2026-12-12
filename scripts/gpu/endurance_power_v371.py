#!/usr/bin/env python3
"""V371 exact-kernel hover endurance battery test, P_HELLO=100mW or 500mW.

Simulation uses ONE real V370 Warp CPU world per trial: six UAVs, zero XY,
SILENT DATA recipient, continuously scheduled HELLO and RX/IDLE accounting.
No artificial all-time RF transmission, no auto-reset and no early battery
refill. Horizon is extended only in this diagnostic clone so UAVs can
physically deplete their 220kJ energy budget. No training is involved.
"""
from __future__ import annotations
import argparse,json,math
from dataclasses import replace
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import OneHopWorldV365,make_one_hop_world_v365

P_BLADE=79.86
P_INDUCED=88.63
P_AUX=15.
P_IDLE=.2
PA_EFFICIENCY=.20
PA_OFFSET=.5

def radio_pa_power_dc_w(rf_w:float)->float:
    if not math.isfinite(rf_w) or not .025<=rf_w<=.5:
        raise ValueError('RF power outside [.025,.5] W')
    return PA_OFFSET+rf_w/PA_EFFICIENCY

def lifetime_analytic_v371(*,battery_j:float,hover_w:float,idle_w:float,
                             hello_tx_airtime_fraction:float,
                             data_tx_airtime_fraction:float,
                             hello_power_w:float,data_power_w:float):
    fh=float(hello_tx_airtime_fraction)
    fd=float(data_tx_airtime_fraction)
    if not (battery_j>0 and hover_w>0 and idle_w>=0 and
            0<=fh<=1 and 0<=fd<=1 and fh+fd<=1):
        raise ValueError('Invalid battery/duty profile')
    pa_hello=radio_pa_power_dc_w(hello_power_w)
    pa_data=radio_pa_power_dc_w(data_power_w)
    radio_p=idle_w*(1-fh-fd)+pa_hello*fh+pa_data*fd
    avg=hover_w+radio_p
    sec=battery_j/avg
    extra_hello=(pa_hello-radio_pa_power_dc_w(.1))*fh
    extra_data=(pa_data-radio_pa_power_dc_w(.1))*fd
    return {
       'battery_j':battery_j,'hover_w':hover_w,
       'radio_avg_power_w':radio_p,'total_avg_power_w':avg,
       'seconds':sec,'hours':sec/3600.,
       'extra_hello_vs_0p1_j_to_depletion':extra_hello*sec,
       'extra_data_vs_0p1_j_to_depletion':extra_data*sec,
       'pct_battery_hello_extra_vs_0p1':100*extra_hello*sec/battery_j,
       'pct_battery_data_extra_vs_0p1':100*extra_data*sec/battery_j,
    }

def hover_to_depletion_v371(*,hello_w:float,seed:int=44,frame_bytes:int=110,
                            extended_horizon:int=1600,hard_stop_steps:int=1600,
                            enforce_full_step_reserve:bool=True):
    first=make_one_hop_world_v365(envs=1,seed=seed,hello_frame_bytes=frame_bytes)
    p=replace(first.params,horizon=extended_horizon,
        energy_full_step_preflight=(first.params.energy_full_step_preflight
                                    if enforce_full_step_reserve else False))
    # Diagnostic-only world. We alter horizon to allow depletion, not the
    # deployment baseline; everything else is identical to V370 params.
    world=OneHopWorldV365(p)
    assert world.params.e_max_j==220000.
    xy=wp.from_torch(torch.zeros((1,6,2),dtype=torch.float32))
    recipient=wp.from_torch(torch.zeros((1,6),dtype=torch.int32))
    hello=torch.full((1,6),hello_w,dtype=torch.float32)
    data=torch.full((1,6),.1,dtype=torch.float32)
    battery_init=world.buffers['battery'].numpy()[0].copy()
    assert np.allclose(battery_init,world.params.e_max_j)
    hello_us_total=np.zeros(6,dtype=np.int64)
    tx_us_total=np.zeros(6,dtype=np.int64)
    listen_j_total=np.zeros(6,dtype=np.float64)
    snap1000=None
    last_battery=battery_init
    battery_before_retirement=None
    elapsed=0
    for k in range(hard_stop_steps):
        world.step_radio_power(xy,recipient,hello,data)
        elapsed=k+1
        n=world.network.data
        hello_us_total+=n['hello_tx_airtime_us'].numpy()[0,:6].astype(np.int64)
        tx_us_total+=n['tx_airtime'].numpy()[0,:6].astype(np.int64)
        listen_j_total+=n['radio_listen_energy_j'].numpy()[0,:6].astype(np.float64)
        current=world.buffers['battery'].numpy()[0].copy()
        if np.any(current>last_battery+.1):raise RuntimeError('Energy increased unexpectedly')
        # Preserve final transition battery BEFORE applying any retirement,
        # which turns a positive sub-reserve SoC into a zero marker.
        previous_battery=last_battery.copy()
        last_battery=current
        if elapsed==1000:snap1000=current.copy().tolist()
        # If scenario ends for reasons other than exhaustion, stop with a
        # clearly labeled non-depletion result instead of resetting silently.
        if bool((current<=0).all()):
            battery_before_retirement=previous_battery.tolist()
            status=('retired_at_full_step_reserve' if p.energy_full_step_preflight
                    else 'all_six_battery_physically_depleted')
            break
        if bool(world.buffers['done'].numpy()[0]):
            status='scenario_terminated_before_battery_empty'
            break
    else:
        status='stop_before_depletion'
    final=last_battery.tolist()
    total_j=(battery_init-last_battery).tolist()
    return dict(status=status,hello_power_w=hello_w,data_power_w=.1,
        battery_init_j=battery_init.tolist(),battery_final_j=final,
        battery_remaining_j_after_1000_steps=snap1000,
        time_steps_simulated=elapsed,step_dt_s=1.0,
        first_full_depletion_step=(elapsed if status=='all_six_battery_physically_depleted' else None),
        safety_reserve_retirement_step=(elapsed if status=='retired_at_full_step_reserve' else None),
        safety_reserve_j=(float(world.full_step_reserve_j) if p.energy_full_step_preflight else None),
        remaining_j_at_start_of_retirement_step=battery_before_retirement,
        energy_full_step_preflight_enabled=bool(p.energy_full_step_preflight),
        tx_airtime_us_total_per_uav=tx_us_total.tolist(),
        hello_airtime_us_total_per_uav=hello_us_total.tolist(),
        radio_listen_energy_j_total_per_uav=listen_j_total.tolist(),
        total_battery_consumed_j_per_uav=total_j,
        total_rf_pa_hello_extra_j_vs_0p1_for_measured_airtime=(
            (hello_w-.1)/PA_EFFICIENCY*hello_us_total/1e6).tolist(),
        battery_model_e_max_j=float(p.e_max_j),
        scenario_horizon_extended_to=extended_horizon,
        original_scenario_horizon=int(first.params.horizon),
        scene_initial_positions_matched_seed=seed,
        no_data_sent_by_actor=True,xy_action_zero_hover=True,
        no_auto_reset=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--frame-bytes',type=int,choices=(90,110),default=110)
    p.add_argument('--horizon',type=int,default=1600)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    trials=[hover_to_depletion_v371(
        hello_w=watts,seed=a.seed,frame_bytes=a.frame_bytes,
        extended_horizon=a.horizon,enforce_full_step_reserve=True) for watts in (.1,.5)]
    no_reserve_trials=[hover_to_depletion_v371(
        hello_w=watts,seed=a.seed,frame_bytes=a.frame_bytes,
        extended_horizon=a.horizon,enforce_full_step_reserve=False) for watts in (.1,.5)]
    t0,t1=trials
    delta_actual=float(np.mean(np.asarray(t0['battery_final_j'])-
                               np.asarray(t1['battery_final_j'])))
    # full battery may hit zero on same 1-second integer step, so actual
    # difference at exhaustion is NOT a valid continuous-time delta;
    # include lifetime (and measured HELLO airtime) counterfactual separately.
    duty=np.mean(t0['hello_airtime_us_total_per_uav'])/(1e6*t0['time_steps_simulated'])
    battery=t0['battery_model_e_max_j']
    hover=P_BLADE+P_INDUCED+P_AUX
    base=lifetime_analytic_v371(battery_j=battery,hover_w=hover,
        idle_w=P_IDLE,hello_tx_airtime_fraction=duty,
        data_tx_airtime_fraction=0.,hello_power_w=.1,data_power_w=.1)
    high=lifetime_analytic_v371(battery_j=battery,hover_w=hover,
        idle_w=P_IDLE,hello_tx_airtime_fraction=duty,
        data_tx_airtime_fraction=0.,hello_power_w=.5,data_power_w=.1)
    result={'schema':'V371_HOVER_UNTIL_BATTERY_EMPTY',
        'battery_capacity_j':battery,'initial_hover_propulsion_plus_aux_w':hover,
        'rx_listening_idle_model_w':P_IDLE,
        'hello_frame_bytes':a.frame_bytes,
        'baseline_radio_pa_dc_at_100mw_w':radio_pa_power_dc_w(.1),
        'high_radio_pa_dc_at_500mw_w':radio_pa_power_dc_w(.5),
        'measured_hello_tx_duty_cycle_per_uav':duty,
        'trials':trials,
        'no_reserve_actual_battery_empty_trials':no_reserve_trials,
        'analytical_constant_hover_same_trace':{'p_hello_100mw':base,'p_hello_500mw':high},
        'analytical_lifetime_difference_s':base['seconds']-high['seconds'],
        'safety_retirement_steps_equal':t0['safety_reserve_retirement_step']==t1['safety_reserve_retirement_step'],
        'actual_battery_empty_steps_equal':(no_reserve_trials[0]['first_full_depletion_step']==no_reserve_trials[1]['first_full_depletion_step']),
        'comment':'These are matched hover + HELLO-only trajectories; no DATA, no learned motion, no claims for actual max-DATA traffic or battery under all policies.',
        'full_training_completed':False}
    content=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists():raise ValueError('Refuse overwrite')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(content)
    print(content)
if __name__=='__main__':
    main()
