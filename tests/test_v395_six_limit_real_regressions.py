"""Independent same-chat CPU checks against real V394 Neighbor82 Warp + submitted V395 patch.

Not a CUDA parity or a trained-policy evaluation oracle.
"""
from __future__ import annotations
import argparse
import math
import numpy as np
import pytest
import torch

from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32
from baselines_clean.masac_benchmarl_fp32 import radial_tanh_squash_and_log_det
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, build_parser, _checkpoint_config,
    load_full_checkpoint, evaluate_vectorized,
)


def new_real(*, seed: int = 44, horizon: int = 27, strict: bool = False, device: str = 'cpu'):
    return WarpOneHopZeroSyncAdapter(
        num_envs=1, seed=seed, horizon=horizon,
        compact_obs=True, strict_host_checks=strict, device=torch.device(device),
    )


class _AlwaysGcsTxAgent:
    def act(self, obs, explore: bool = False):
        e,n,_=obs.shape
        return torch.zeros((e,n,5),dtype=torch.float32),torch.full((e,n),7,dtype=torch.uint8)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_t3_limit03_real_neighbor82_observation_cpu_bool_sync_instrument(monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('Vast GPU')
    w = new_real(horizon=5,device=device)
    counts = {'bool':0,'item':0}
    old_bool = torch.Tensor.__bool__
    old_item = torch.Tensor.item
    def bool_probe(self):
        counts['bool']+=1
        return old_bool(self)
    def item_probe(self,*a,**kw):
        counts['item']+=1
        return old_item(self,*a,**kw)
    monkeypatch.setattr(torch.Tensor,'__bool__',bool_probe)
    monkeypatch.setattr(torch.Tensor,'item',item_probe)
    w.reset(seed=44)
    w.step(torch.zeros((1,6,5),device=device),torch.zeros((1,6),dtype=torch.uint8,device=device))
    # CPU skips unnecessary reset work via done.any(); CUDA stays device-only.
    assert counts=={'bool':int(device=='cpu'),'item':0},counts
    assert w._hop_obs_accepts_strict is True


def test_t3_limit04_real_neighbor82_cutoff_pdr_and_metric_names():
    w=new_real(horizon=27)
    result=evaluate_vectorized(_AlwaysGcsTxAgent(),w,horizon=27,seed=44,eval_tail_silent_steps=0)
    assert result['eval_invalid_cohort_episodes']==0.0
    assert result['eval_policy_steps']==27. and result['eval_drain_steps']==0.
    offered=result['eval_gcs_offered'];received=result['eval_gcs_received']
    assert offered>0 and 0<=received<=offered
    assert result['eval_gcs_cutoff_pdr_pct']==pytest.approx(100.*received/offered)
    if result['eval_unmatured_packets_at_cutoff']>0:
        assert result['eval_unmatured_cohort_episodes']==1.
        assert result['eval_matured_pdr_pct'] is None
    else:
        assert result['eval_matured_pdr_pct']==result['eval_gcs_cutoff_pdr_pct']
    assert result['eval_aoi_scope']=='alive_uav_mean_blackout_age_steps_full_policy_episode_not_GCS_AoI'
    assert result['eval_coverage_scope']=='GCS_true_target_coverage'
    assert result['eval_energy_scope']=='flight_plus_radio_excluding_retirement_writeoff_j_full_policy_episode'
    assert result['eval_battery_delta_j_mean'] == pytest.approx(
        result['eval_energy_mean'] + result['eval_retirement_writeoff_j_mean'], abs=0.1)
    assert result['eval_collision_scope']=='unsafe_geometry_risk_flag_not_physical_impact'
    assert result['eval_energy_mean']>1000.0


def test_t3_limit05_replay_boundary_overflow_is_not_lossless():
    r=GpuRingReplayFP32(num_envs=8,time_capacity=12,num_agents=3,obs_dim=10,
       cont_dim=4,disc_dim=8,boundary_capacity=16,resample_passes=0,device='cpu')
    ob=torch.zeros((8,3,10)); ac=torch.zeros((8,3,4));rew=torch.ones(8)
    disc=torch.zeros((8,3),dtype=torch.uint8)
    for t in range(10):
        next_ob=torch.full_like(ob,float(t+1))
        boundary=torch.ones(8,dtype=torch.uint8) if t>=1 else torch.zeros(8,dtype=torch.uint8)
        r.add_step(ob,ac,rew,next_ob,boundary,torch.zeros_like(boundary),act_disc=disc)
        ob=next_ob
    torch.manual_seed(111)
    b=r.sample(512)
    tel=r.boundary_telemetry()
    assert tel['boundary_overflow_count']>0
    assert tel['last_valid_sample_ratio']<1
    assert not b['valid_mask'].all()
    assert tel['post_resample_invalid_rate']>0


def test_t3_limit06_real_neighbor82_resume_and_reject_incompatible():
    x=new_real(horizon=10);x.reset(seed=44)
    a=torch.zeros((1,6,5));d=torch.full((1,6),7,dtype=torch.uint8)
    for _ in range(2):x.step(a,d)
    sd=x.state_dict()
    y=new_real(horizon=10);y.reset(seed=44);y.load_state_dict(sd)
    for _ in range(3):
        r1=x.step(a,d);r2=y.step(a,d)
        assert all(torch.equal(v1,v2) for v1,v2 in zip(r1[:5],r2[:5]))
        assert torch.equal(r1[5]['gcs_received'],r2[5]['gcs_received'])
    z=new_real(seed=45,horizon=10);z.reset(seed=45)
    with pytest.raises(ValueError,match='contract mismatch.*seed'):z.load_state_dict(sd)
    z=new_real(seed=44,horizon=12);z.reset(seed=44)
    with pytest.raises(ValueError,match='contract mismatch.*horizon'):z.load_state_dict(sd)
    sd['world_state']['data']['source_digest']='tampered-source'
    z=new_real(seed=44,horizon=10);z.reset(seed=44)
    with pytest.raises(ValueError,match='source digest mismatch'):z.load_state_dict(sd)


def test_t3_limit06_unified_checkpoint_rejects_seed_and_hyperparameter_drift(tmp_path):
    from baselines_clean.unified_e2e_train_eval_2xt4 import FULL_CKPT_SCHEMA
    import pathlib
    args=build_parser().parse_args(['--self-test','--seed','7','--num-envs','8'])
    assert _checkpoint_config(args,7)['seed']==7
    payload={'schema':FULL_CKPT_SCHEMA,'algo':args.algo,
       'experiment_contract':_checkpoint_config(args,7)}
    ckpt=tmp_path/'synthetic-contract-check.pt';torch.save(payload,ckpt)
    class Sentinel:
        def load_state_dict(self,*_):raise AssertionError('loader should stop before mutation')
    args.seed=8
    with pytest.raises(ValueError,match='experiment contract mismatch'):
        load_full_checkpoint(ckpt,args=args,agent=Sentinel(),replay=Sentinel(),env=Sentinel(),device=torch.device('cpu'))
    args.seed=7;args.batch_size=256
    with pytest.raises(ValueError,match='experiment contract mismatch'):
        load_full_checkpoint(ckpt,args=args,agent=Sentinel(),replay=Sentinel(),env=Sentinel(),device=torch.device('cpu'))


@pytest.mark.parametrize('xy', [(0.0,0.0),(0.1,0.3),(1.1,-2.0),(-4.0,2.0),(0.00001,0.00002)])
def test_t3_limit07_radial_tanh_autograd_jacobian_independent(xy):
    u=torch.tensor(xy,dtype=torch.float64,requires_grad=True)
    def fn(x):return radial_tanh_squash_and_log_det(x)[0]
    action,logdet=radial_tanh_squash_and_log_det(u)
    jac=torch.autograd.functional.jacobian(fn,u)
    direct=torch.linalg.det(jac).log()
    assert action.norm()<1.0
    assert torch.allclose(logdet,direct,rtol=3e-6,atol=3e-6),(xy,logdet.item(),direct.item())
    assert torch.isfinite(logdet)



def test_t3_limit07_runner_respects_masac_xy_geometry():
    from baselines_clean.unified_e2e_train_eval_2xt4 import build_agent
    for mode in ("box", "radial_disk"):
        agent=build_agent("masac",True,6,90,4,8,torch.device("cpu"),
                          seed=44,num_envs=8,xy_geometry=mode)
        assert agent.xy_geometry==mode


def test_t3_limit07_radial_warmup_stays_inside_disk_and_power_range():
    from baselines_clean.unified_e2e_train_eval_2xt4 import (
        SyntheticNeighbor82Env, build_agent, sample_uniform_warmup_actions,
    )
    e=128
    env=SyntheticNeighbor82Env(num_envs=e,device="cpu",obs_dim=90,cont_dim=4,disc_dim=8)
    obs=env.reset(seed=44)
    agent=build_agent("masac",True,6,90,4,8,torch.device("cpu"),44,
                      num_envs=e,xy_geometry="radial_disk")
    torch.manual_seed(44)
    cont,disc=sample_uniform_warmup_actions(obs,agent.adapter,8,xy_geometry=agent.xy_geometry)
    assert (cont[...,:2].norm(dim=-1)<=1.0+1e-6).all()
    assert cont.dtype==torch.float32
    assert disc.shape==(e,6)
    assert ((cont[...,2:]>=-1.0)&(cont[...,2:]<=1.0)).all()
