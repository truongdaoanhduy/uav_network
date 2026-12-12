"""Actual CUDA contracts; skip (never silently run on CPU) without a GPU."""
import copy
import pytest
import torch
from audit.v398_method_trials.methods import TrialSpec, build_trial, map_continuous
from baselines_clean.unified_e2e_train_eval_2xt4 import configure_strict_fp32

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real CUDA')


@pytest.fixture(autouse=True)
def fp32():
    configure_strict_fp32()


def batch_cuda():
    obs=torch.rand(4,2,12,device='cuda:0');obs[...,9]=1;obs[...,-2:]=1
    return {'obs':obs,'next_obs':obs.clone(),'act_cont':torch.zeros(4,2,4,device='cuda:0'),
            'act_disc':torch.zeros(4,2,dtype=torch.long,device='cuda:0'),
            'reward':torch.ones(4,device='cuda:0'),'terminated':torch.zeros(4,device='cuda:0'),
            'valid_mask':torch.ones(4,dtype=torch.bool,device='cuda:0')}


def test_native_and_wrapped_cuda_baselines_have_same_updates():
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    kwargs=dict(num_agents=2,obs_dim=12,disc_dim=2,cont_dim=4,device='cuda:0',share_param=True,
                power_cap_w=.1,p_min_w=.025,p_max_w=.1)
    cls=CanonicalMATD3FP32;kwargs['hidden_dims']=(16,16)
    torch.manual_seed(44);native=cls(**kwargs)
    torch.manual_seed(44);trial=build_trial(TrialSpec(family="canonical"),num_agents=2,obs_dim=12,
                                         disc_dim=2,small_test=True,device='cuda:0')
    batch=batch_cuda()
    for i in range(2):
        torch.manual_seed(144+i);a=native.update(batch)
        torch.manual_seed(144+i);b=trial.update(batch)
        assert all(v.is_cuda and v.dtype==torch.float32 for v in a.values())
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
        assert all(torch.equal(x,y) for x,y in zip(native.actor.parameters(),trial.actor.parameters()))


@pytest.mark.parametrize('mapping',['sop','soft25','radial','ig'])
def test_mapping_forward_and_backward_agree_with_cpu_on_cuda(mapping):
    x=torch.tensor([[-3.,-.2,.4,2.],[0.,0.,0.,0.]],requires_grad=True)
    z=x.detach().to('cuda:0').requires_grad_()
    weights=torch.tensor([[1.,-2.,3.,-4.],[2.,1.,-1.,-2.]])
    a=map_continuous(x,mapping);b=map_continuous(z,mapping)
    (a*weights).sum().backward();(b*weights.to('cuda:0')).sum().backward()
    assert b.is_cuda and z.grad.is_cuda
    assert torch.isfinite(b).all() and torch.isfinite(z.grad).all()
    torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(x.grad,z.grad.cpu(),atol=1e-6,rtol=1e-5)


def test_invalid_cuda_batch_keeps_warmed_parameters_bitwise_unchanged():
    spec=TrialSpec(family='canonical',mapping='sop')
    agent=build_trial(spec,num_agents=2,obs_dim=12,disc_dim=2,small_test=True,device='cuda:0')
    batch=batch_cuda();agent.update(batch);agent.update(batch)
    before=copy.deepcopy(agent.state_dict());batch['valid_mask'].zero_()
    agent.update(batch);agent.update(batch)
    assert all(p.is_cuda and p.dtype==torch.float32 for p in agent.parameters())
    assert all(torch.equal(v,agent.state_dict()[k]) for k,v in before.items())
