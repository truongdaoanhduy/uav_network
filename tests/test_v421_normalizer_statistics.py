"""Statistics stay exact in count, frozen in eval, and preserve trajectory identity."""
import copy

import pytest
import torch

from baselines_clean.normalization_fp32 import EmpiricalObsNormalizerFP32, ReturnScaledRewardNormalizerFP32


@pytest.mark.parametrize('reward',[False,True])
def test_count_does_not_lose_one_sample_above_2pow24(reward):
    n=ReturnScaledRewardNormalizerFP32(1) if reward else EmpiricalObsNormalizerFP32(1)
    n.count.fill_(2**24)
    if reward:n.update(torch.ones(1),torch.zeros(1,dtype=torch.bool))
    else:n.update(torch.ones(1,1))
    assert n.count.dtype==torch.int64
    assert int(n.count)==2**24+1


@pytest.mark.parametrize('reward',[False,True])
def test_explicit_updates_in_eval_do_not_change_statistics(reward):
    n=ReturnScaledRewardNormalizerFP32(2) if reward else EmpiricalObsNormalizerFP32(2)
    n.eval();before=copy.deepcopy(n.state_dict())
    if reward:n.update(torch.ones(2),torch.zeros(2,dtype=torch.bool))
    else:n(torch.ones(3,2),update=True)
    for key,value in before.items():assert torch.equal(value,n.state_dict()[key]),key


def test_reward_shape_mismatch_does_not_erase_existing_returns():
    n=ReturnScaledRewardNormalizerFP32(2)
    n.update(torch.ones(2),torch.zeros(2,dtype=torch.bool))
    before=copy.deepcopy(n.state_dict())
    with pytest.raises(ValueError,match='shape'):
        n.update(torch.ones(3),torch.zeros(3,dtype=torch.bool))
    for key,value in before.items():assert torch.equal(value,n.state_dict()[key]),key


def test_observation_last_dimension_cannot_be_silently_reshaped():
    n=EmpiricalObsNormalizerFP32(2)
    with pytest.raises(ValueError,match='shape'):n.update(torch.ones(2,4))


def test_masked_observation_statistics_match_valid_samples():
    n=EmpiricalObsNormalizerFP32(2)
    x=torch.tensor([[1.,3.],[1000.,2000.],[3.,7.]])
    n.update(x,mask=torch.tensor([1.,0.,1.]))
    assert int(n.count)==2
    torch.testing.assert_close(n.mean,x[[0,2]].mean(0))
    torch.testing.assert_close(n.var,x[[0,2]].var(0,unbiased=False))
