"""Entropy and its target use the same active-sample measure."""
import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac.learner import MASAC

@pytest.mark.parametrize('live_rows',[1,2,4])
@pytest.mark.parametrize('shared',[False,True])
def test_continuous_temperature_target_is_invariant_to_dead_row_fraction(live_rows,shared):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.masac.share_actor_parameters=shared
    c.masac.grad_clip_norm=0.0
    m=MASAC(c,21,126);b=_batch()
    b['observation'][live_rows:,:,9]=0
    report=m.update_actor(b)
    # For log-alpha dual loss dJ/dlog_alpha = measured entropy - target.
    implied=report['continuous_entropy']-float(m.log_alpha_continuous.grad.mean())
    assert implied==pytest.approx(c.masac.target_continuous_entropy,abs=1e-5)
    assert report['target_continuous_entropy']==pytest.approx(c.masac.target_continuous_entropy,abs=1e-5)
