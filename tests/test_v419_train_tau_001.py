"""V419 Polyak tau=0.01 trains with a strict checkpoint contract (no GPU needed)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from baselines_clean.unified_e2e_agents_v414 import build_agent
from baselines_clean.unified_e2e_cli_v414 import build_parser
from baselines_clean.unified_e2e_common_v414 import _checkpoint_config


@pytest.mark.parametrize('algo', ('matd3', 'masac'))
def test_tau_config_passed_to_canonical_agent(algo):
    model = build_agent(algo, True, 6, 91, 5, 8, torch.device('cpu'), 44,
                        num_envs=2, tau=0.01)
    assert model.cfg.tau == pytest.approx(0.01)
    old_model = build_agent(algo, True, 6, 91, 5, 8, torch.device('cpu'), 44,
                            num_envs=2)
    assert old_model.cfg.tau == pytest.approx(0.005)


def test_cli_and_checkpoint_record_tau():
    args = build_parser().parse_args(['--algo','matd3','--tau','0.01',
                                       '--eval-envs','0','--eval-interval','0'])
    assert args.tau == pytest.approx(0.01)
    assert _checkpoint_config(args, 44)['tau'] == pytest.approx(0.01)
    args2 = build_parser().parse_args(['--algo','matd3','--tau','0.005'])
    assert _checkpoint_config(args, 44) != _checkpoint_config(args2, 44)


@pytest.mark.parametrize('tau', ['0', '-0.1', 'nan', 'inf', '1.01'])
def test_cli_rejects_invalid_tau(tau):
    from baselines_clean.unified_e2e_cli_v414 import main
    with pytest.raises(SystemExit):
        main(['--tau', tau, '--outer-steps','1'])


@pytest.mark.parametrize('algo', ('matd3', 'masac'))
def test_actual_cpu_update_at_tau_001(algo):
    # Tiny model just verifies real target-network EMA source: learner cfg.tau,
    # not Gumbel temperature or an unused CLI flag.
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    cfg = dict(num_agents=2, obs_dim=16, cont_dim=4, disc_dim=8,
               hidden_dims=(32,32), share_param=True, alive_obs_idx=0,
               tau=0.01, device='cpu')
    agent = CanonicalMATD3FP32(policy_delay=2, **cfg) if algo=='matd3' else CanonicalMASACFP32(**cfg)
    b, n = 8, 2
    torch.manual_seed(17)
    obs = torch.randn((b,n,16)); obs[...,0] = 1.0; obs[...,-8:] = 1.
    next_obs = obs + 0.01
    batch = {'obs':obs,'next_obs':next_obs,
             'act_cont':torch.tanh(torch.randn((b,n,4))),
             'act_disc':torch.zeros((b,n),dtype=torch.uint8),
             'reward':torch.randn(b),
             'terminated':torch.zeros(b),
             'truncated':torch.zeros(b)}
    assert agent.cfg.tau==0.01
    before = next(agent.target_critic.parameters()).detach().clone()
    agent.update(batch)
    agent.update(batch) if algo=='matd3' else None
    after = next(agent.target_critic.parameters()).detach().clone()
    assert not torch.equal(before,after), 'target must update with configured tau'


def test_resume_rejects_tau_drift_before_touching_mutable_state(tmp_path):
    from baselines_clean.unified_e2e_common_v414 import FULL_CKPT_SCHEMA
    from baselines_clean.unified_e2e_checkpoint_v414 import load_full_checkpoint
    args = build_parser().parse_args(['--algo','matd3','--tau','0.01'])
    ckpt = tmp_path / 'tau001_checkpoint.pt'
    torch.save({'schema':FULL_CKPT_SCHEMA,'algo':'matd3',
                'experiment_contract':_checkpoint_config(args,44)}, ckpt)
    args.tau=0.005
    class NeverMutate:
        def load_state_dict(self,*args,**kwargs):
            raise AssertionError('Unexpected mutation before tau preflight')
    with pytest.raises(ValueError,match=r'experiment contract mismatch.*tau'):
        load_full_checkpoint(ckpt,args=args,agent=NeverMutate(),
                             replay=NeverMutate(),env=NeverMutate(),device=torch.device('cpu'))
