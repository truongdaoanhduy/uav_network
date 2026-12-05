"""Non-training V275 gate: verify active scenario/launcher; optional GPU smoke.

This command NEVER starts a learner or creates a training checkpoint.
Run under pinned CPU Python on Sandbox or CUDA Python on Vast/Kaggle.
"""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
LAUNCH=ROOT/'scripts/experiments/v275_horizon1000/train_matd3_20k.sh'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'research/zhang_xue/src')]


def check_static():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    c=load_scenario(SCENARIO)
    p=GPUWorldV80Params.from_scenario(c,envs=1024,device='cpu',seed=44)
    expected={
        'num_uavs':6,'num_targets':40,'num_buildings':20,'num_blackouts':7,
        'uav_alt_m':50.,'rect_building_height_m':110.,'sensor_fov_half_angle_deg':45.,
        'fov_radius_m':50.,'safety_horizon_s':1000,'pd':.9,'pf':.1,
        'rf_obstacle_model':'rooftop_knife_edge','blackout_shape':'circle_m',
        'blackout_radius_min_m':100,'blackout_radius_max_m':140,
        'ds_fusion_mode':'sum','static_evidence_mode':'raw_u16_count','ds_aoi_eta':0.,
        'enable_peer_dissemination':False,'enable_data_mule_forwarding':False,
        'tx_power_w':.1,'uav_safe_distance_m':50.,'comm_action_mode':'compact_3',
        'obs_schema_v2':True,'energy_full_step_preflight':True,
    }
    for key,value in expected.items():
        actual=getattr(c,key)
        assert actual==value,(key,actual,value)
    assert p.static_raw_count and not p.enable_peer and not p.enable_data_mule
    assert c.enable_3d_sensing_occlusion
    assert c.rf_per_building_loss_db==12.,'This scalar is inactive for rooftop mode; do not tune it as rooftop loss'
    assert abs(c.fov_radius_m-c.uav_alt_m*math.tan(math.radians(c.sensor_fov_half_angle_deg)))<1e-5
    with tempfile.TemporaryDirectory(prefix='v275_preflight_') as temp:
        env={**os.environ,'V275_DRY_RUN':'1','V275_SEEDS':'44',
             'V275_WORLD_DEVICE':'cuda:0','V275_LEARNER_DEVICE':'cuda:1'}
        cmd=['bash',str(LAUNCH),temp]
        r=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True,check=True)
        argv=shlex.split(r.stdout)
        for flag,value in {
            '--algorithm':'matd3','--seed':'44','--envs':'1024',
            '--steps':'20000','--target-episodes':'20000','--horizon':'1000',
            '--batch-size':'2048','--learning-starts':'131072','--updates-per-step':'4',
            '--replay-capacity':'524288','--replay-backend':'cuda_compact_fp32',
            '--world-device':'cuda:0','--learner-device':'cuda:1',
            '--baseline-mode':'canonical_continuous','--replay-action-mode':'raw',
        }.items():
            assert flag in argv,('missing',flag)
            assert argv[argv.index(flag)+1]==value,(flag,argv[argv.index(flag)+1],value)
        for flag in ('--allow-experimental-physics','--matd3-actor-hidden-bn'):
            assert flag in argv,flag
        assert argv[argv.index('--scenario')+1].endswith(SCENARIO.name)
        assert argv[argv.index('--learner-config')+1].endswith('v85_canonical_matd3_masac_baseline.yaml')
        assert 20000*1024>=20000*1000, 'Run steps budget cannot complete 20K full-horizon episodes'
    print('V275_STATIC_GATE_PASS scenario_FoV_DS_PHY_MAC_launch_20K_FP32 (learner NOT launched)',flush=True)
    print('V275_SCIENCE_CAUTION: roof dominant-knife-edge approximated; rf_per_building_loss_db unused; Pd/Pf empirical calibration missing',flush=True)


def check_gpu(steps:int,envs:int):
    import numpy as np
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    assert wp.is_cuda_available(),'CUDA unavailable; cannot certify GPU gate'
    cfg=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device='cuda:0',seed=44)
    w=WarpParallelMissionV80(cfg)
    assert np.array_equal(w.buffers['truth'].numpy().sum(axis=1),np.full(envs,40))
    import warp
    ac=warp.zeros((envs,6,2),dtype=warp.float32,device='cuda:0')
    dc=warp.array(np.ones((envs,6),np.int32),dtype=warp.int32,device='cuda:0')
    for t in range(steps):
        w.step(ac,dc)
        if t in (0,steps-1):
            assert not np.count_nonzero(w.buffers['failed'].numpy())
            assert not np.count_nonzero(w.buffers['geometry_error'].numpy())
            assert not np.count_nonzero(w.network.data['overflow'].numpy())
            assert np.isfinite(w.buffers['obs'].numpy()).all()
            assert np.isfinite(w.buffers['reward'].numpy()).all()
    assert w.buffers['obs'].shape==(envs,6,549)
    print(f'V275_GPU_WORLD_GATE_PASS envs={envs} steps={steps}, raw_obs549; learner NOT launched',flush=True)


def check_two_t4():
    import torch
    assert torch.cuda.device_count()>=2,'Kaggle dual-T4 learner/world devices are not available'
    names=[torch.cuda.get_device_name(i) for i in (0,1)]
    assert all('T4' in name for name in names),('Expected two Kaggle T4 GPUs',names)
    print('V275_KAGGLE_T4_X2_DISCOVERY_PASS',names,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-smoke',action='store_true')
    parser.add_argument('--require-two-t4',action='store_true')
    parser.add_argument('--steps',type=int,default=12)
    parser.add_argument('--envs',type=int,default=1024)
    args=parser.parse_args()
    if args.steps<1 or not 1<=args.envs<=8192:parser.error('invalid steps/envs')
    check_static()
    if args.require_two_t4:check_two_t4()
    if args.gpu_smoke:check_gpu(args.steps,args.envs)
    else:print('V275_GPU_SMOKE_NOT_RUN (pass --gpu-smoke on CUDA)',flush=True)
    if not args.require_two_t4:print('V275_DUAL_T4_NOT_CHECKED (pass --require-two-t4 on Kaggle)',flush=True)


if __name__=='__main__':main()
