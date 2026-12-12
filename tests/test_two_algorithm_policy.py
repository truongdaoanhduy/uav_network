"""Public algorithm registry after retiring the accelerated research models."""
from __future__ import annotations

import pytest
import torch
from baselines_clean import CanonicalMATD3FP32, CanonicalMASACFP32
from baselines_clean.unified_e2e_train_eval_2xt4 import ALL_ALGOS, build_agent, build_parser


def test_only_matd3_masac_in_registry():
    assert ALL_ALGOS == ('matd3', 'masac')
    parser = build_parser()
    assert parser.parse_args([]).algo == 'matd3'
    for unwanted in ('fast_matd3_simbav2', 'flash_masac_dist'):
        with pytest.raises(SystemExit):
            parser.parse_args(['--algo', unwanted])
        with pytest.raises(ValueError, match='only MATD3/MASAC'):
            build_agent(unwanted, True, 6, 90, 4, 8, torch.device('cpu'), 44)


@pytest.mark.parametrize('algo,expected', [
    ('matd3', CanonicalMATD3FP32), ('masac', CanonicalMASACFP32),
])
@pytest.mark.parametrize('cont_dim,obs_dim', [(4, 90), (5, 91)])
def test_both_supported_action_abis(algo, expected, cont_dim, obs_dim):
    agent = build_agent(algo, True, 6, obs_dim, cont_dim, 8, torch.device('cpu'),
                        44, num_envs=2)
    assert isinstance(agent, expected)
    assert agent.cfg.cont_dim == cont_dim
    assert agent.cfg.obs_dim == obs_dim


def test_retired_distributional_loss_cannot_be_used_with_canonical_learners():
    for algo in ('matd3', 'masac'):
        with pytest.raises(ValueError, match='Distributional losses'):
            build_agent(algo, True, 6, 90, 4, 8, torch.device('cpu'), 44,
                        dist_loss='hl_gauss')
