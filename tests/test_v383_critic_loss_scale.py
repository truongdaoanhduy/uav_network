import torch
import pytest
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.matd3.learner import MATD3

def test_unclipped_critic_objective_and_adam_moments_do_not_depend_on_clip_mode():
    torch.set_num_threads(1)
    outputs=[]
    for mode in ('per_parameter','global','none'):
        c=_config('matd3');c.matd3.grad_clip_mode=mode;c.matd3.grad_clip_norm=1e9
        torch.manual_seed(44);m=MATD3(c,21,126)
        torch.manual_seed(55);report=m.update_critic(_batch())
        first=next(m.critics.parameters())
        outputs.append((report['critic_loss'],m.critic_optimizer.state[first]['exp_avg'].clone()))
    for loss,moment in outputs[1:]:
        assert loss==pytest.approx(outputs[0][0],rel=1e-7)
        torch.testing.assert_close(moment,outputs[0][1],rtol=1e-6,atol=1e-8)
