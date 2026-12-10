"""Repeated real CPU FP16 norm overflow must retain a loadable positive scale."""
import torch
from uav_network.algorithms.core.precision import MixedPrecision,validate_precision_state

def test_repeated_norm_overflow_keeps_positive_fp32_scale():
    m=MixedPrecision('fp16','cpu',('critic',))
    p=torch.nn.Parameter(torch.ones(2));opt=torch.optim.Adam([p])
    for _ in range(170):
        m.step('critic',(p*1e30).sum(),opt,[p],1.)
        validate_precision_state(m.state_dict(),'fp16',('critic',))
    assert m.scalers['critic'].get_scale()>=torch.finfo(torch.float32).tiny
    assert m.counts['critic']==dict(attempted=170,applied=0,skipped=170)
    assert not opt.state and torch.equal(p.detach(),torch.ones(2))
    # A later finite gradient can recover and actually update Adam.
    m.step('critic',p.square().sum(),opt,[p],1.)
    assert m.counts['critic']['applied']==1
    assert bool((p.detach()<1).all())
