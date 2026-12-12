"""V267 geometry: constant-height episodes, formula-derived circular nadir FoV."""
import math
from pathlib import Path
import numpy as np
import pytest

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

ROOT=Path(__file__).resolve().parents[1]
NEW=ROOT/'research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml'
OLD=ROOT/'research/zhang_xue/configs/scenario_v266_energy220k_h1200_h50_r50_b20_t40_rooftop.yaml'


def test_v267_formula_at_fixed_height_and_override():
    old=load_scenario(OLD)
    cur=load_scenario(NEW)
    changed=load_scenario(NEW,('uav_alt_m=100.0',))
    assert (cur.uav_alt_m,cur.fov_radius_m)==(50.0,50.0)
    assert cur.sensor_fov_half_angle_deg==45.0
    assert math.isclose(changed.fov_radius_m,100.,abs_tol=1e-9)
    assert (cur.pd,cur.pf,cur.ds_fusion_mode,cur.ds_aoi_eta)==(.9,.1,'sum',0.)
    assert cur.fov_radius_m==old.fov_radius_m
    assert GPUWorldV80Params.from_scenario(changed,envs=2,device='cpu').fov_radius_m==100.


@pytest.mark.parametrize('half_angle',[0,-1,80,90,float('nan'),float('inf'),True])
def test_v267_invalid_half_angle_fails_closed(half_angle):
    with pytest.raises(ValueError):
        load_scenario(NEW,(f'sensor_fov_half_angle_deg={half_angle}',))


def test_v267_cannot_specify_two_authoritative_fov_knobs():
    with pytest.raises(ValueError,match='fov_radius_m'):
        load_scenario(NEW,('fov_radius_m=75.0',))


@pytest.mark.parametrize('altitude,dist,seen',[(50.,70.71,False),(75.,70.71,True),(100.,70.71,True)])
def test_v267_gpu_kernel_respects_computed_fov_on_cpu(altitude,dist,seen):
    import warp as wp
    from zhang_xue.gpu.kernels.sensing_v267 import _sense_visible_radius_v267
    p=GPUWorldV80Params.from_scenario(load_scenario(NEW,(f'uav_alt_m={altitude}',)),envs=1,device='cpu',seed=44)
    w=WarpParallelMissionV80(p)
    b=w.buffers
    arr=b['positions'].numpy()
    arr[0,0]=[525.,525.,altitude]
    wp.copy(b['positions'],wp.array(arr,dtype=wp.float32,device='cpu'))
    n=w.network
    wp.launch(_sense_visible_radius_v267,dim=(1,6),inputs=[
        n.state,b['positions'],b['truth'],b['episode_step'],b['episode_id'],
        b['battery'],b['unsafe_mask'],b['failed'],w.build_wp,0,int(w.b_stride),
        44,.9,.1,0.,1,0,float(p.fov_radius_m),int(p.scene_v240)],device='cpu')
    # 575,575 is 70.710678m from 525,525.
    got=int(n.data['ledger_gen'].numpy()[0,0,0,11*20+11])>=0
    assert got is seen


def test_v267_and_historical_launchers_use_separate_scenarios(tmp_path):
    import os,shlex,subprocess
    root=ROOT
    v266=root/'scripts/experiments/v266_alt50_fov50/train_20k.sh'
    v267=root/'scripts/experiments/v267_formula_fov/train_20k.sh'
    assert OLD.name in v266.read_text() and NEW.name not in v266.read_text()
    assert NEW.name in v267.read_text() and OLD.name not in v267.read_text()
    p=subprocess.run(['bash',str(v267),str(tmp_path)],cwd=root,capture_output=True,text=True,check=True,env={**os.environ,'V267_DRY_RUN':'1','V267_SEEDS':'44'})
    args=shlex.split(p.stdout)
    assert args[args.index('--scenario')+1].endswith(NEW.name)
    for flag,value in [('--target-episodes','20000'),('--replay-capacity','524288'),('--updates-per-step','4'),('--replay-backend','cuda_compact_fp32')]:
        assert args[args.index(flag)+1]==value


def test_v267_legacy_fov_source_stays_static_by_default():
    assert load_scenario(OLD).sensor_fov_half_angle_deg is None
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    with pytest.raises(ValueError,match='fov_radius_m'):
        GPUWorldV80Params.from_scenario(load_scenario(OLD,('fov_radius_m=100.0',)),envs=1,device='cpu')


def test_v267_fixed_50m_is_legacy_v266_cpu_warp_parity():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    a=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(OLD,envs=4,device='cpu',seed=44))
    b=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(NEW,envs=4,device='cpu',seed=44))
    for key in ('truth','positions','obs','reward'):
        np.testing.assert_array_equal(a.buffers[key].numpy(),b.buffers[key].numpy())
    motion=wp.zeros((4,6,2),dtype=wp.float32,device='cpu')
    radio=wp.zeros((4,6),dtype=wp.int32,device='cpu')
    for _ in range(4):
        a.step(motion,radio)
        b.step(motion,radio)
        for key in ('positions','battery','obs','reward','gcs_tp','failed'):
            np.testing.assert_array_equal(a.buffers[key].numpy(),b.buffers[key].numpy())
        for key in ('ledger_pos','ledger_neg','ledger_gen','gain','stats_gcs'):
            np.testing.assert_array_equal(a.network.data[key].numpy(),b.network.data[key].numpy())
