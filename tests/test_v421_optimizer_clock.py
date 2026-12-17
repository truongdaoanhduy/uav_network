"""Adam update counts must remain exact beyond FP32's consecutive integers."""
import copy
import pytest
import torch
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


def make(n=0):
    p=torch.nn.Parameter(torch.ones((n,2) if n else (2,)))
    return p,ZeroDriftMaskedAdamFP32([p],num_agents=n)


@pytest.mark.parametrize('count',[2**24,2**25,2**53+1])
def test_active_clock_increments_exactly_and_inactive_clock_does_not_move(count):
    p,opt=make(2)
    opt.state[p]['step'].fill_(count)
    p.grad=torch.ones_like(p)
    before=p.detach().clone()
    opt.step(torch.tensor([True,False]))
    assert opt.state[p]['step'].dtype==torch.int64
    assert opt.state[p]['step'].tolist()==[count+1,count]
    assert torch.equal(p[1],before[1])
    assert torch.isfinite(p).all()


def test_legacy_unsaturated_integral_float_clock_migrates_without_rounding():
    p,opt=make();state=copy.deepcopy(opt.state_dict())
    state['state'][0]['step']=torch.tensor(37.,dtype=torch.float32)
    opt.load_state_dict(state)
    assert opt.state[p]['step'].dtype==torch.int64
    assert opt.state[p]['step'].item()==37
    p.grad=torch.ones_like(p);opt.step(torch.tensor(True))
    assert opt.state[p]['step'].item()==38


@pytest.mark.parametrize('value',[float('nan'),-1.,2.5,float(2**24)])
def test_invalid_or_saturated_legacy_clock_is_rejected_before_loading(value):
    p,opt=make();state=copy.deepcopy(opt.state_dict())
    state['state'][0]['step']=torch.tensor(value,dtype=torch.float32)
    with pytest.raises(ValueError,match='clock'):
        opt.load_state_dict(state)
    assert opt.state[p]['step'].item()==0


def test_long_integer_clock_round_trips_without_float_conversion():
    p,opt=make();opt.state[p]['step'].fill_(2**53+1)
    _,other=make();other.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert next(iter(other.state.values()))['step'].item()==2**53+1
