import pytest
import torch
from uav_network.algorithms.core.optimization import gradient_norm_and_clip,step_optimizer,step_actor_optimizers

@pytest.mark.parametrize('fast',['0','1'])
@pytest.mark.parametrize('mode',['global','per_parameter','none'])
def test_zero_threshold_disables_clipping_but_reports_and_checks_norm(monkeypatch,fast,mode):
    monkeypatch.setenv('UAV_FAST_GRAD_CLIP',fast)
    p=torch.nn.Parameter(torch.ones(1));p.grad=torch.full_like(p,3.)
    norm=gradient_norm_and_clip([p],0.,mode)
    assert float(norm)==pytest.approx(3.)
    assert float(p.grad)==pytest.approx(3.)

def test_fast_empty_norm_stays_on_parameter_device_without_cuda_emulation(monkeypatch):
    monkeypatch.setenv('UAV_FAST_GRAD_CLIP','1')
    p=torch.nn.Parameter(torch.empty(2,device='meta'))
    norm=gradient_norm_and_clip([p],1.)
    assert norm.device==p.device

@pytest.mark.parametrize('group',[False,True])
def test_nonfinite_forward_loss_is_rejected_even_without_metric_collection(group):
    p=torch.nn.Parameter(torch.ones(1));opt=torch.optim.Adam([p],lr=.1)
    loss=p.sum()+torch.tensor(float('inf'))
    with pytest.raises(FloatingPointError,match='loss'):
        if group:step_actor_optimizers([loss],[opt],[[p]],1.,check_finite=False)
        else:step_optimizer(loss,opt,[p],1.,check_finite=False)
    assert float(p.detach())==1.
    assert not opt.state
