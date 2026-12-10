"""Dead agents' P_MIN placeholder must not bias mean real commanded power."""
import torch
import numpy as np
from scripts.gpu.one_hop_metrics_v387 import powered_sample_v387,mean_active_power_v387


def test_inactive_power_placeholder_excluded_from_mean_and_max():
    h=torch.tensor([[.1,.025,.025,.025,.025,.025]])
    d=torch.tensor([[.3,.025,.025,.025,.025,.025]])
    a=torch.tensor([[True,False,False,False,False,False]])
    out=powered_sample_v387(h,d,a)
    np.testing.assert_allclose(out,(0.1,0.3,1,0.1,0.3),atol=1e-6)
    assert mean_active_power_v387(.1,1)==.1
    assert mean_active_power_v387(0.,0) is None


def test_inactive_100_percent_no_fake_25mw_radio_power():
    h=torch.full((2,6),.025);d=h.clone();active=torch.zeros((2,6),dtype=torch.bool)
    assert powered_sample_v387(h,d,active)==(0.,0.,0,0.,0.)
