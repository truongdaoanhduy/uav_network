"""The default three-head adapter uses the production 25--100mW range."""
import torch
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter


def test_default_rf_range_preserves_all_three_learned_heads_and_gradients():
    adapter = Neighbor82ActionAdapter(cont_dim=5)
    action = torch.tensor([[0.,0.,1.,1.,1.]],requires_grad=True)
    alive = torch.tensor([True])
    actual = adapter.apply_continuous(action,alive)
    torch.testing.assert_close(actual[...,2:],torch.ones((1,3)),rtol=0,atol=0)
    gradient, = torch.autograd.grad(actual[...,2:].sum(),action)
    torch.testing.assert_close(gradient[...,2:],torch.ones((1,3)),rtol=0,atol=0)


def test_explicit_historical_half_watt_adapter_retains_compression():
    adapter = Neighbor82ActionAdapter(cont_dim=5,p_max_w=.5,power_cap_w=.1)
    action = torch.ones((1,5))
    actual = adapter.apply_continuous(action,torch.tensor([True]))
    expected = -1.+2.*(.1-.025)/(.5-.025)
    torch.testing.assert_close(actual[...,2:],torch.full((1,3),expected))
