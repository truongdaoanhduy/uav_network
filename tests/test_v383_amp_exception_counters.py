import pytest
import torch
from uav_network.algorithms.core.precision import MixedPrecision,validate_precision_state

@pytest.mark.parametrize('mode',['off','bf16','fp16'])
def test_backward_exception_does_not_corrupt_checkpoint_counters(mode):
    m=MixedPrecision(mode,'cpu',('critic',))
    p=torch.nn.Parameter(torch.ones(()));opt=torch.optim.Adam([p])
    def fail(g):raise RuntimeError('injected backward failure')
    handle=p.register_hook(fail)
    with pytest.raises(RuntimeError,match='injected backward'):
        m.step('critic',p.square(),opt,[p],1.)
    state=m.state_dict()
    validate_precision_state(state,mode,('critic',))
    assert state['counts']['critic']=={'attempted':0,'applied':0,'skipped':0}
    handle.remove()
    m.step('critic',p.square(),opt,[p],1.)
    validate_precision_state(m.state_dict(),mode,('critic',))
    assert m.state_dict()['counts']['critic']['applied']==1
