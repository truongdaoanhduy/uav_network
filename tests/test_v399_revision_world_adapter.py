"""Behavioral verification of the CPU observation-read optimization (S2-05)."""
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


def test_cpu_observation_read_count_and_reset_values():
    env=WarpOneHopZeroSyncAdapter(num_envs=2,device='cpu',seed=44,horizon=3)
    env.reset()
    real_read=env._read_obs
    calls=[]
    def counted_read():
        calls.append(1)
        return real_read()
    env._read_obs=counted_read
    cont=torch.zeros(2,6,4)
    disc=torch.zeros(2,6,dtype=torch.int64)
    terminal_seen=False
    records=[]
    for step in range(4):
        calls.clear()
        obs,rew,terminated,truncated,done,info=env.step(cont,disc)
        any_done=bool(done.any())
        records.append(dict(step=step,read_calls=len(calls),any_done=any_done))
        assert len(calls)==1+int(any_done),records
        # An unconditional fresh read is the reference for the returned reset
        # observation. It checks values as well as the call-count optimization.
        fresh=real_read()
        assert torch.equal(info['reset_obs'],fresh)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        if not any_done:
            assert torch.equal(obs,info['reset_obs'])
        else:
            terminal_seen=True
            assert not torch.equal(obs,info['reset_obs'])
    assert terminal_seen,records
    print(records)
