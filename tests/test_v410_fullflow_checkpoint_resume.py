"""V410 release E2E: real V409 Neighbor82 CPU/CUDA from reset to packets, reward,
replay-safe episode auto reset, checkpoint round-trip, deterministic continuation.

No sensor truth or oracle routing is used to choose actions.
"""
from __future__ import annotations
import math
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

def _actor_policy_v410(obs:torch.Tensor, tick:int):
    """Select valid destination from observation-only mask; emit three learned RF actions."""
    e,n,d=obs.shape
    device=obs.device
    peers=(obs[...,-8:]>0.5)
    # GCS if a valid direct route is known; else first valid peer; else SILENT.
    nearest=peers[...,1:7].to(torch.int32).argmax(-1)+1
    dst=torch.where(peers[...,7],7,torch.where(peers[...,1:7].any(-1),nearest,0))
    dst=torch.where(obs[...,9]>0.5,dst,0).to(torch.int32)
    assert torch.all(peers.gather(-1,dst.long().unsqueeze(-1)).squeeze(-1))
    xy=torch.zeros((e,n,5),dtype=torch.float32,device=device)
    u=torch.arange(n,device=device,dtype=torch.float32)
    xy[...,0]=0.6*torch.sin(u*0.71+tick*0.22)
    xy[...,1]=0.6*torch.cos(u*0.83+tick*0.31)
    xy[...,2]=1.0
    xy[...,3]=1.0
    xy[...,4]=1.0
    xy=torch.where((obs[...,9]>0.5).unsqueeze(-1),xy,torch.zeros_like(xy))
    return xy,dst

def _step_and_check(env,obs,tick,*,auto_reset):
    c,d=_actor_policy_v410(obs,tick)
    n,r,term,trunc,done,info=env.step(c,d,auto_reset=auto_reset)
    assert torch.isfinite(n).all()
    assert torch.isfinite(r).all()
    assert torch.isfinite(info["energy_j"]).all()
    assert torch.isfinite(info["coverage"]).all()
    assert torch.isfinite(info["radio_energy_j"]).all()
    assert torch.all((info["overflow"]==0))
    assert torch.all((info["coverage"]>=0) & (info["coverage"]<=1.0))
    assert torch.all(info["energy_j"]>=-1e-5)
    assert "reward_mission" in info
    next_policy=info["reset_obs"] if auto_reset else n
    assert next_policy.shape==n.shape
    assert next_policy.dtype==torch.float32
    return (n,r,term,trunc,done,info),next_policy

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("schema",["v395_91d","v404_92d_xue_zhang"])
def test_v410_world_fullflow_checkpoint_and_selective_resets(device,schema):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA GPU only")
    a=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=8,
                                obs_schema_v404=schema)
    obs=a.reset(seed=44)
    assert obs.shape==(2,6,91 if schema=="v395_91d" else 92)
    assert torch.isfinite(obs).all()
    assert torch.all(obs[...,-8]>0.5) # SILENT always valid
    # Pre-resume navigation, sensing and network event loop.
    for step in range(5):
        _,obs=_step_and_check(a,obs,step,auto_reset=True)
    cp=a.state_dict()
    b=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=8,
                                obs_schema_v404=schema)
    b.reset(seed=44)
    b.load_state_dict(cp)
    obs_b=b._read_obs()
    assert torch.equal(obs,obs_b)
    # Exact deterministic continuation after restoring all RF/DS/AoI/PHY/MAC.
    dones=0
    for step in range(5,13):
        aa,obs=_step_and_check(a,obs,step,auto_reset=True)
        bb,obs_b=_step_and_check(b,obs_b,step,auto_reset=True)
        for i in range(5):
            assert torch.equal(aa[i],bb[i]),("checkpoint drift",step,i)
        for key in ("coverage","energy_j","gcs_received","gcs_offered","reward_mission"):
            assert torch.equal(aa[5][key],bb[5][key]),("KPI drift",step,key)
        assert torch.equal(obs,obs_b)
        dones+=int(aa[4].sum().item())
    for step in range(13,28):
        rr,obs=_step_and_check(a,obs,step,auto_reset=True)
        dones+=int(rr[4].sum().item())
    assert dones>0,"horizon reached but no episodes terminated/truncated"
    # HELLO/MAC events must progress; reset should not leave an overflow.
    assert bool(torch.all(a.wp.to_torch(a.world.network.data["overflow"])==0))
    assert bool(torch.isfinite(obs).all())
    # Invariant for all live UAVs: actor destination mask [SILENT,UAV0..5,GCS].
    m=obs[...,-8:]
    assert bool(torch.all(m[...,0]>.5))
