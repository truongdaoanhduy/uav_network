#!/usr/bin/env python3
"""Controlled counterfactuals (geometry seed fixed): 180k vs 220k battery, 0/6/12/20 dB per cuboid.
Uses actual Warp V80 episode transitions on the chosen CPU/CUDA device.
This is a physics feasibility test, NOT trained-policy reward superiority.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.gpu import audit_v241_real_episode as episode
from zhang_xue.gpu.kernels.phy_v67 import G0_1M,compute_channel_gain_v67_np
from zhang_xue.mobility.flight_safety_energy import uav_step_energy_j

V241=ROOT/'research/zhang_xue/configs/scenario_v241_strict_nonoverlap.yaml'
V242=ROOT/'research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml'

def run(device='cuda:0',seed=44,envs=4):
    vals={}
    for key,file in (('180k_V241',V241),('220k_V242_candidate',V242)):
        episode.YAML=file
        r=episode.run('stationary',seed=seed,envs=envs,cap=1000,device=device)
        vals[key]={k:r[k] for k in ('mode','seed','envs','device','requested_max_steps','actual_steps','actual_env_transitions','safety_failure_any','overflow_any','terminal_count','truncated_count','elapsed_sec','initial_state','checkpoints')}
        assert not r['safety_failure_any'] and not r['overflow_any'],r
    P=uav_step_energy_j(0.0,0.0)
    vals['hover_physics']={'watts_hover_avionics':P,'battery_lifetime_s_180k':180000/P,'battery_lifetime_s_220k':220000/P,'horizon_s':1000}
    pos=np.array([[[0.,0.,50.],[300.,0.,50.]]],dtype=np.float32)
    b=np.array([[100.,0.,40.,-40.],[200.,0.,40.,-40.]],dtype=np.float32)
    radio=[]
    for loss in (0.,6.,12.,20.):
        g=compute_channel_gain_v67_np(pos,b,[],3,20,50.,obstacle_model='multi_obstacle',per_building_loss_db=loss,blackout_shape='circle_m')
        gain=float(g[0,0,1]);radio.append({'per_obstacle_db':loss,'num_3d_obstacles':2,'total_loss_db':2*loss,'channel_gain':gain,'relative_to_0db':gain/(G0_1M/(300.**2))})
    vals['rf_per_obstacle_loss_sensitivity']={'fixed_link_distance_m':300.,'altitude_m':50.,'experiment':'NumPy reference for EXACT V242 3D AABB PHY equation, NOT a measured channel','loss_sweep':radio}
    return {'scenario_seed':seed,'device':device,'num_parallel_worlds':envs,'parameters_changed_only':['e_max_j for energy sweep','rf_per_building_loss_db for separate analytical PHY sweep'],'results':vals}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--seed',type=int,default=44);parser.add_argument('--envs',type=int,default=4)
    parser.add_argument('--output',type=Path,default=ROOT/'docs/v242_evidence_driven_audit/gpu_physics_energy_ablation.json')
    args=parser.parse_args()
    report=run(args.device,args.seed,args.envs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print('AUDIT_OUTPUT',args.output,'HOVER',report['results']['hover_physics'])
    for k in ('180k_V241','220k_V242_candidate'):
        r=report['results'][k];print('ENERGY_RESULT',k,'steps',r['actual_steps'],'terminated',r['terminal_count'],'truncated',r['truncated_count'],'battery_last',r['checkpoints'][-1]['mean_battery_j'])
    print('PHY_RATIO',[tuple((x['per_obstacle_db'],round(x['relative_to_0db'],7))) for x in report['results']['rf_per_obstacle_loss_sensitivity']['loss_sweep']])
