"""D2-C20: a missing-gradient actor must produce a norm on learner device."""
import torch
from uav_network.algorithms.core.precision import _total_norm


def test_empty_norm_respects_supplied_device_even_without_cuda():
    # Meta simulates a non-CPU learner device for placement testing.
    n=_total_norm([],device=torch.device('meta'))
    assert n.device.type=='meta'
    assert n.dtype==torch.float32
    combined=torch.stack([n,torch.empty((),device='meta')])
    assert combined.device.type=='meta'


def test_nonempty_norm_is_not_changed_by_default_device():
    n=_total_norm([torch.tensor([3.,4.])],device='cpu')
    assert n.device.type=='cpu'
    torch.testing.assert_close(n,torch.tensor(5.))


def test_cpu_empty_norm_is_finite():
    n=_total_norm([],device='cpu')
    assert float(n)==0.
    assert torch.isfinite(n)
