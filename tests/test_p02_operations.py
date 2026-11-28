"""P02: fail-closed resumable operation semantics. Baseline algorithms unchanged."""
import importlib.util
from pathlib import Path
import pytest
import torch
R=Path(__file__).resolve().parents[1]
p=R/'scripts/gpu/p02_run_state.py'
spec=importlib.util.spec_from_file_location('p02_run_state',p)
p02=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)

def test_resume_contract_rejects_configuration_drift():
    a={'algorithm':'matd3','envs':4,'seed':44,'scenario_sha256':'x','replay_capacity':1024,'uniform_warmup_transitions':0}
    p02.assert_resume_compatible(a,a.copy())
    for changed in ('envs','scenario_sha256','replay_capacity','uniform_warmup_transitions'):
        b=a.copy();b[changed]='changed'
        with pytest.raises(ValueError):p02.assert_resume_compatible(a,b)

def test_validation_lexicographic_ranking_and_tie():
    old=(0.0,30.0,27.0,-10.0)
    assert p02.validation_rank({'metrics':{'full15_success':{'mean':0},'gcs_delivery_pct':{'mean':40},'team_coverage_pct':{'mean':20},'return':{'mean':-200}}}) > old
    assert p02.validation_rank({'metrics':{'full15_success':{'mean':0},'gcs_delivery_pct':{'mean':25},'team_coverage_pct':{'mean':90},'return':{'mean':100}}}) < old

def test_replay_round_trip_exact_and_rng():
    from uav_network.algorithms.core.replay import TensorReplayBuffer
    b=TensorReplayBuffer(32,(6,5),30,seed=44,device='cpu',continuous_dim=2)
    for k,v in b.data.items():v.fill_(7 if v.dtype==torch.long else 0.125)
    b.size,b.index=18,18
    snap=p02.capture_replay(b)
    c=TensorReplayBuffer(32,(6,5),30,seed=88,device='cpu',continuous_dim=2)
    p02.restore_replay(c,snap)
    assert (c.index,c.size)==(18,18)
    for k in b.data:assert torch.equal(c.data[k][:18],b.data[k][:18])
    assert torch.equal(b.sample(4)['observation'],c.sample(4)['observation'])

def test_uniform_warmup_is_agent_masked_without_oracle():
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
    obs=torch.zeros(3,6,20)
    obs[...,9]=1
    obs[0,2,9]=0
    obs[...,10]=1
    obs[0,0,-2]=1
    act=p02.uniform_warmup_action(obs)
    assert act.continuous.shape==(3,6,2)
    assert torch.all(act.continuous.abs()<=1.)
    assert torch.equal(act.continuous[0,2],torch.zeros(2))
    assert torch.equal(act.destination,event_driven_comm_action_torch(obs))

def test_all_extended_flags_exposed_in_runner_and_launcher():
    import subprocess,sys
    for script in ('run_v81_real_rollout.py','run_v115_canonical_ds_baseline.py'):
        cmd=[sys.executable,str(R/'scripts/gpu'/script),'--help']
        res=subprocess.run(cmd,text=True,capture_output=True,timeout=20)
        assert res.returncode==0,res.stderr
        for flag in ('--eval-interval','--checkpoint-interval','--resume','--uniform-warmup'):
            assert flag in res.stdout,(script,flag)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA replay generator only available on GPU")
def test_cuda_replay_generator_state_requires_cpu_bytetensor():
    from uav_network.algorithms.core.replay import TensorReplayBuffer
    b=TensorReplayBuffer(16,(6,5),30,seed=44,device='cuda:0',continuous_dim=2)
    b.size=16
    a=p02.capture_replay(b)
    c=TensorReplayBuffer(16,(6,5),30,seed=999,device='cuda:0',continuous_dim=2)
    p02.restore_replay(c,a)
    assert torch.equal(b.sample(5)['continuous'],c.sample(5)['continuous'])
