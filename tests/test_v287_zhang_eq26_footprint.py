"""V287: detect a rectangle on FOV/footprint intersection; encode only Zhang Eq.26 centers.

The intersection detection is explicitly an adaptation; original Zhang 2024
has circular NFZs and does not publish this particular detection predicate.
"""
import json
import subprocess
from pathlib import Path

import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277, encode_actor_observation_v277

ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
MODE='zhang_eq26_footprint95'


def _world(device: str, envs: int = 2):
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device=device,seed=44,
             zhang_force_action=True, zhang_reward_no_shield=True,
             emit_pooled_observation=False)
    return WarpParallelMissionV80(p)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_footprint_intersection_boundary_center_outside_fov_and_no_truth_leak(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
    w=_world(device)
    positions=wp.to_torch(w.buffers['positions'])
    builds=wp.to_torch(w.build_wp)
    builds[:,:2]=-1000.  # hide other buildings
    builds[0,:4]=torch.tensor([200.,200.,40.,-50.],device=device)
    builds[w.b_stride,:4]=torch.tensor([200.,200.,40.,-50.],device=device)
    positions[0,0,:2]=torch.tensor([109.,200.],device=device) # edge distance 51m: no
    positions[1,0,:2]=torch.tensor([110.,200.],device=device) # edge dist 50m, center 90m
    features=eq26_footprint_from_world_v287(w,learner_device=device)
    assert features.shape==(2,6,40)
    torch.testing.assert_close(features[0,0], torch.ones(40,device=device))
    torch.testing.assert_close(features[1,0,:2],torch.tensor([-0.09,0.],device=device),atol=1e-6,rtol=0)
    torch.testing.assert_close(features[1,0,2:],torch.ones(38,device=device))
    # V286 incorrectly hides building because center outside FOV.
    old=eq26_obstacles_from_world_v286(w,learner_device=device)
    torch.testing.assert_close(old[1,0],torch.ones(40,device=device))
    # Moving or resizing unseen building cannot reveal truth until entering FOV.
    builds[1,:4]=torch.tensor([940.,950.,10.,-10.],device=device)
    again=eq26_footprint_from_world_v287(w,learner_device=device)
    torch.testing.assert_close(again[0,0],features[0,0])
    torch.testing.assert_close(again[1,0],features[1,0])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_large_building_inside_footprint_detected_and_compacted_by_center_distance(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    w=_world(device,envs=1)
    pos=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.
    pos[0,0,:2]=torch.tensor([145.,200.],device=device)
    b[0,:4]=torch.tensor([200.,200.,60.,-60.],device=device) # UAV 5m INSIDE footprint
    b[2,:4]=torch.tensor([150.,200.,5.,-5.],device=device)
    b[3,:4]=torch.tensor([170.,200.,5.,-5.],device=device)
    got=eq26_footprint_from_world_v287(w,learner_device=device).clone()
    # Nearest center to farthest: 150, 170, 200. No widths/IDs in record.
    expected=torch.tensor([-0.005,0., -0.025,0., -0.055,0.],device=device)
    torch.testing.assert_close(got[0,0,:6],expected,atol=1e-6,rtol=0)
    torch.testing.assert_close(got[0,0,6:],torch.ones(34,device=device))
    # Changing footprint width while UAV stays at same (x,y) may affect sensing,
    # but does not directly export halfwidth or length to the actor.
    b[0,2]=1.
    again=eq26_footprint_from_world_v287(w,learner_device=device)
    assert not bool(torch.allclose(again[0,0],got[0,0]))
    assert float(again[0,0,4]) == 1.


def test_observation_schema_95d_mask_and_no_size():
    old=torch.zeros(2,6,549); mask=torch.tensor([1.,0.,1.]).expand(2,6,3).clone()
    ds=torch.tensor([0.3,0.5]).expand(2,6,2).clone()
    pairs=torch.ones(2,6,40)
    pairs[...,0:2]=torch.tensor([-0.09,0.])
    assert actor_observation_dim_v277(549,MODE,3)==95
    encoded=encode_actor_observation_v277(old,mask,MODE,local_ds=ds,building_fov=pairs)
    zhang55=encode_actor_observation_v277(old,mask,'zhang_local55',local_ds=ds)
    assert encoded.shape==(2,6,95)
    torch.testing.assert_close(encoded[...,:52],zhang55[...,:52])
    torch.testing.assert_close(encoded[...,52:92],pairs)
    torch.testing.assert_close(encoded[...,-3:],mask)


def test_v287_distinct_learner_abi_and_launcher_keeps_v286():
    from scripts.gpu.run_v287_zhang_eq26_footprint import build_command
    from scripts.gpu.run_v286_zhang_eq26_obstacles import build_command as old_build
    cmd=build_command(['--algorithm','matd3','--output','/tmp/v287.json'])
    old=old_build(['--algorithm','matd3','--output','/tmp/v286.json'])
    assert cmd[cmd.index('--actor-observation-mode')+1]==MODE
    assert old[old.index('--actor-observation-mode')+1]=='zhang_eq26_local95'
    assert '--zhang-reward-no-shield' in cmd
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV287FootprintLearnedCommMATD3
    assert 'v287_' in ZhangV287FootprintLearnedCommMATD3.checkpoint_format


def test_v287_cpu_matd3_train_and_heldout(tmp_path):
    from scripts.gpu.run_v287_zhang_eq26_footprint import build_command
    dst=tmp_path/'v287_cpu.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu',
        '--envs','2','--steps','5','--horizon','10',
        '--batch-size','4','--learning-starts','4', '--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(dst)])
    outcome=subprocess.run(cmd,cwd=ROOT,timeout=150,text=True,capture_output=True)
    assert outcome.returncode == 0, outcome.stderr[-3000:]+'\n'+outcome.stdout[-350:]
    d=json.loads(dst.read_text())
    assert d['status']=='V84_ROLLOUT_COMPLETED'
    assert d['actor_observation_mode']==MODE and d['actor_observation_dim']==95
    assert d['updates']>0 and d['heldout_evaluation']['completed_episodes']==2
    assert d['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert d['world_params']['num_buildings']==20 and d['world_params']['num_blackouts']==7
    assert d['integration_pass'] and d['learning_updates_executed']
    assert d['algorithm_variant']=='zhang95_eq26_footprint_matd3_learned_comm'


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_randomized_gpu_kernel_matches_independent_numpy_geometry_oracle(device):
    """Independently check footprint-vs-circle geometry, order, and padding.

    Cases include distant centers visible due to large rectangles, multiple
    randomized worlds, arbitrary nearest-center order and all-padding agents.
    """
    import numpy as np
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    w=_world(device,envs=4)
    rng=np.random.default_rng(3701)
    building=np.zeros((4,20,4),dtype=np.float32)
    building[...,:2]=rng.uniform(100.,900.,(4,20,2))
    building[...,2]=rng.uniform(35.,70.,(4,20))
    building[...,3]=-rng.uniform(40.,70.,(4,20))
    positions=rng.uniform(0.,1000.,(4,6,2)).astype('float32')
    wp.to_torch(w.build_wp)[:,:4].copy_(torch.as_tensor(building.reshape(-1,4),device=device))
    wp.to_torch(w.buffers['positions'])[:,:6,:2].copy_(torch.as_tensor(positions,device=device))
    observed=eq26_footprint_from_world_v287(w,learner_device=device)[:,:6].cpu().numpy()
    expected=np.ones((4,6,40),dtype=np.float32)
    for e in range(4):
        for u in range(6):
            detected=[]
            ux,uy=positions[e,u]
            for j in range(20):
                bx,by,hx,neg_hy=building[e,j]
                edge_dx=max(abs(float(ux-bx))-float(hx),0.)
                edge_dy=max(abs(float(uy-by))-float(-neg_hy),0.)
                if edge_dx**2+edge_dy**2<=50**2:
                    d2=float(ux-bx)**2+float(uy-by)**2
                    detected.append((d2,j,float((ux-bx)/1000),float((uy-by)/1000)))
            detected.sort()
            for i,(_,_,dx,dy) in enumerate(detected):
                expected[e,u,2*i:2*i+2]=[dx,dy]
    np.testing.assert_allclose(observed,expected,rtol=0.,atol=1.e-6)


def test_v287_rejects_wrong_shape_and_checkpoint_format():
    import numpy as np
    raw=np.zeros((1,6,549),dtype=np.float32)
    mask=np.zeros((1,6,3),dtype=np.float32);mask[...,0]=1.
    local=np.zeros((1,6,2),dtype=np.float32)
    pairs=np.ones((1,6,40),dtype=np.float32)
    pairs[...,0]=1.;pairs[...,1]=0.01
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw,mask,MODE,local_ds=local,building_fov=pairs)
    pairs[...,0:2]=[0.,0.01]
    pairs[...,2:4]=[1.,1.]
    got=encode_actor_observation_v277(raw,mask,MODE,local_ds=local,building_fov=pairs)
    assert got.shape==(1,6,95)
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV287FootprintLearnedCommMATD3,Zhang55LearnedCommMATD3
    assert ZhangV287FootprintLearnedCommMATD3.checkpoint_format != Zhang55LearnedCommMATD3.checkpoint_format
