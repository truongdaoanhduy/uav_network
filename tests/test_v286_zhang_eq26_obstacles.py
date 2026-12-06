"""Regression: Zhang (2024) Eq.26 only provides locally sensed relative NFZ centers."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277, encode_actor_observation_v277

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / 'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
MODE = 'zhang_eq26_local95'


def test_eq26_95d_encoding_preserves_55d_and_mask():
    raw = torch.zeros((2, 6, 549), dtype=torch.float32)
    raw[..., 9] = 1.0
    masks = torch.tensor([1.0, 0.0, 1.0]).expand(2, 6, 3).clone()
    ds = torch.tensor([0.3, 0.5]).expand(2, 6, 2).clone()
    centers = torch.ones(2, 6, 40)
    centers[..., :2] = torch.tensor([-0.05, 0.0])
    centers[..., 2:4] = torch.tensor([0.0, 0.03])
    got = encode_actor_observation_v277(raw, masks, MODE, local_ds=ds, building_fov=centers)
    old = encode_actor_observation_v277(raw, masks, 'zhang_local55', local_ds=ds)
    assert actor_observation_dim_v277(549, MODE, 3) == 95
    assert got.shape == (2, 6, 95)
    torch.testing.assert_close(got[..., :52], old[..., :52])
    torch.testing.assert_close(got[..., 52:92], centers)
    torch.testing.assert_close(got[..., -3:], masks)
    np.testing.assert_allclose(
        got.numpy(),
        encode_actor_observation_v277(raw.numpy(), masks.numpy(), MODE,
                                      local_ds=ds.numpy(), building_fov=centers.numpy()),
    )


@pytest.mark.parametrize('broken', ['missing', 'wrong_shape', 'partial_padding', 'padding_hole', 'nan'])
def test_eq26_rejects_malformed_obstacle_observations(broken):
    raw = torch.zeros(1, 6, 549)
    mask = torch.tensor([1.,0.,0.]).expand(1, 6, 3)
    ds = torch.tensor([0.3,0.5]).expand(1, 6, 2)
    features = torch.ones(1, 6, 40)
    features[..., 0:2] = torch.tensor([-0.02, 0.02])
    if broken == 'missing':
        features = None
    elif broken == 'wrong_shape':
        features = features[..., :39]
    elif broken == 'partial_padding':
        features[..., :2] = torch.tensor([1., 0.02])
    elif broken == 'padding_hole':
        features[..., 0:2] = 1.
        features[..., 2:4] = torch.tensor([-0.02, 0.02])
    elif broken == 'nan':
        features[..., 0] = float('nan')
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw, mask, MODE, local_ds=ds, building_fov=features)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_eq26_uses_only_center_in_fov_and_compacts_visible(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
    wp.init()
    p = GPUWorldV80Params.from_yaml(SCENARIO, envs=2, device=device, seed=44,
                                      zhang_force_action=True, zhang_reward_no_shield=True,
                                      emit_pooled_observation=False)
    w = WarpParallelMissionV80(p)
    pos = wp.to_torch(w.buffers['positions'])
    builds = wp.to_torch(w.build_wp)
    builds[:, :2] = -1000.
    builds[0, :4] = torch.tensor([200., 200., 40., -50.], device=device)
    # Only edge within FOV; center is 55m away -> no detection (V285 would detect).
    pos[0, 0, :2] = torch.tensor([145.,200.], device=device)
    pos[1, 0, :2] = torch.tensor([150.,200.], device=device)
    # Different environment, also ensure geometry is not borrowed from env0.
    builds[w.b_stride, :4] = torch.tensor([200.,200.,40.,-50.], device=device)
    f = eq26_obstacles_from_world_v286(w, learner_device=device)
    assert f.shape == (2,6,40)
    torch.testing.assert_close(f[0,0,:4], torch.ones(4,device=device))
    torch.testing.assert_close(f[1,0,:2], torch.tensor([-0.05,0.],device=device), atol=1e-6,rtol=0)
    torch.testing.assert_close(f[1,0,2:4],torch.ones(2,device=device))
    # For all buildings outside FOV, neither size nor geometry leaks.
    builds[w.b_stride, 2:4] = torch.tensor([999.,-999.],device=device)
    again = eq26_obstacles_from_world_v286(w,learner_device=device)
    torch.testing.assert_close(again[1,0],f[1,0])
    # Add two more centers with randomized source slots; output contains just
    # detected centers packed together, not all building indices.
    pos[0,0,:2]=torch.tensor([200.,200.],device=device)
    builds[3,:4]=torch.tensor([180.,200.,5.,-5.],device=device)
    builds[6,:4]=torch.tensor([205.,200.,5.,-5.],device=device)
    dense=eq26_obstacles_from_world_v286(w,learner_device=device)
    # deterministic rank: center (200,200), then (205,200), then (180,200)
    expect=torch.tensor([0.,0.,-0.005,0.,0.02,0.],device=device)
    torch.testing.assert_close(dense[0,0,:6],expect,atol=1e-6,rtol=0)
    torch.testing.assert_close(dense[0,0,6:],torch.ones(34,device=device))


def test_eq26_launcher_selects_new_mode_without_changing_v285():
    from scripts.gpu.run_v286_zhang_eq26_obstacles import build_command
    from scripts.gpu.run_v285_zhang_building_fov import build_command as old_build
    cmd = build_command(['--algorithm','matd3','--output','/tmp/v286.json'])
    old = old_build(['--algorithm','matd3','--output','/tmp/v285.json'])
    assert cmd[cmd.index('--actor-observation-mode')+1] == MODE
    assert old[old.index('--actor-observation-mode')+1] == 'zhang_local55_building_fov'
    assert '--zhang-reward-no-shield' in cmd
    assert '--zhang-force-action' in cmd
    assert '--learned-communication' in cmd


def test_eq26_end_to_end_cpu_train_and_eval(tmp_path):
    from scripts.gpu.run_v286_zhang_eq26_obstacles import build_command
    output = tmp_path/'v286_training.json'
    cmd = build_command([
        '--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu',
        '--envs','2','--steps','5','--horizon','10',
        '--batch-size','4','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2',
        '--eval-seed','55','--output',str(output),
    ])
    out = subprocess.run(cmd, cwd=ROOT,capture_output=True,text=True,timeout=140)
    assert out.returncode==0, out.stderr[-2000:] + out.stdout[-300:]
    d = json.loads(output.read_text())
    assert d['status']=='V84_ROLLOUT_COMPLETED'
    assert d['actor_observation_dim']==95
    assert d['actor_observation_mode']==MODE
    assert d['updates']>0 and d['heldout_evaluation']['completed_episodes']==2
    assert d['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert d['world_params']['num_buildings']==20
    assert d['world_params']['num_blackouts']==7
    assert d['integration_pass'] and d['learning_updates_executed']


def test_eq26_large_building_center_gate_limitation_is_explicit():
    """Known gap: with an oversized footprint center-only sensing can be too late.

    This records the scientific risk rather than silently weakening Eq.26 to
    footprint intersection, which would leak a center outside the chosen FOV.
    """
    from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
    p = GPUWorldV80Params.from_yaml(SCENARIO, envs=1,device='cpu',seed=44,
                                      zhang_force_action=True,zhang_reward_no_shield=True,
                                      emit_pooled_observation=False)
    w=WarpParallelMissionV80(p)
    pos=wp.to_torch(w.buffers['positions'])
    b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.
    b[0,:4]=torch.tensor([200.,200.,60.,-60.])
    pos[0,0,:2]=torch.tensor([145.,200.])  # 55m from center, 5m *inside* footprint
    result=eq26_obstacles_from_world_v286(w,learner_device='cpu')
    torch.testing.assert_close(result[0,0], torch.ones(40))
