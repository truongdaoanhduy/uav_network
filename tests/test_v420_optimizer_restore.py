"""CPU-serialized custom Adam state must resume on the parameter device."""
import copy
import pytest
import torch
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
from baselines_clean.checkpoint_preflight_v416 import validate_optimizer_v416
from uav_network.algorithms.core.masked_adam_v383 import MaskedAdamV383


def make(kind, device):
    p=torch.nn.Parameter(torch.ones(3, 2, device=device))
    if kind=='independent':
        return p,ZeroDriftMaskedAdamFP32([p],num_agents=3)
    if kind=='shared':
        return p,ZeroDriftMaskedAdamFP32([p])
    return p,MaskedAdamV383([p])


def advance(p, opt, kind, enabled=True):
    p.grad=torch.ones_like(p)
    if kind=='coordinate':
        opt.set_masks([torch.full_like(p,enabled,dtype=torch.bool)])
        opt.step()
    else:
        shape=(3,) if kind=='independent' else ()
        opt.step(torch.full(shape,enabled,device=p.device,dtype=torch.bool))


@pytest.mark.parametrize('kind',['independent','shared','coordinate'])
@pytest.mark.parametrize('device',['meta','cuda'])
def test_restore_places_optimizer_clocks_on_parameter_device(kind,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    p,opt=make(kind,'cpu');advance(p,opt,kind)
    saved=copy.deepcopy(opt.state_dict())
    q,resumed=make(kind,device);resumed.load_state_dict(saved)
    assert resumed.state[q]['step'].device==q.device
    if device=='cuda':
        q.data.copy_(p.detach().to(device))
        before=q.detach().clone()
        advance(q,resumed,kind,False)
        assert torch.equal(q,before)
        advance(p,opt,kind);advance(q,resumed,kind)
        torch.testing.assert_close(q.cpu(),p,rtol=0,atol=0)


@pytest.mark.parametrize('kind',['independent','shared'])
@pytest.mark.parametrize('corruption',['shape','dtype','nan','negative','missing_moment'])
def test_preflight_rejects_invalid_clock_before_restoring(kind,corruption):
    p,opt=make(kind,'cpu')
    saved=copy.deepcopy(opt.state_dict());state=next(iter(saved['state'].values()))
    if corruption=='shape':state['step']=torch.zeros(2)
    elif corruption=='dtype':state['step']=state['step'].to(torch.int16)
    elif corruption=='nan':state['step']=torch.full_like(state['step'],float('nan'),dtype=torch.float32)
    elif corruption=='negative':state['step'].fill_(-1)
    else:state.pop('exp_avg')
    with pytest.raises(ValueError):validate_optimizer_v416(opt,saved,'critic')
