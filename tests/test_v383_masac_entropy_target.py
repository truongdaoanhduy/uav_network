import torch
import pytest
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac.learner import MASAC

@pytest.mark.parametrize('motion_only',[False,True])
def test_fixed_rf_coordinate_does_not_rescale_motion_entropy_target(motion_only):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac')
    if motion_only:c.continuous_dim=2
    m=MASAC(c,21,126)
    b=_batch()
    if motion_only:b['continuous']=b['continuous'][...,:2]
    # With log-alpha loss, dJ/dlog_alpha = observed entropy - target entropy.
    report=m.update_actor(b)
    grad=m.log_alpha_continuous.grad.detach()
    implied_target=report['continuous_entropy']-float(grad.mean())
    assert implied_target==pytest.approx(c.masac.target_continuous_entropy,abs=1e-5)
