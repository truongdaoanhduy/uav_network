import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.core.checkpoints import make_learner,save_policy,load_policy

@pytest.mark.parametrize('algorithm',['matd3','masac'])
@pytest.mark.parametrize('amp',['off','fp16'])
def test_saved_learner_restores_adam_scalers_and_same_next_update(tmp_path,algorithm,amp):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config(algorithm);c.runtime.amp_mode=amp
    m=make_learner(c,21,126);batch=_batch()
    # FP16 may need more than three overflow-driven scaler reductions,
    # especially after restoring the full team entropy target. Require a
    # real optimizer update before testing its state and subsequent resume.
    for _ in range(16):
        m.update(batch)
        if m.critic_optimizer.state:break
    path=tmp_path/'model.pt';save_policy(m,path)
    restored=load_policy(path)
    assert len(restored.critic_optimizer.state)==len(m.critic_optimizer.state)>0
    assert restored.precision.state_dict()==m.precision.state_dict()
    rng=torch.random.get_rng_state()
    m.update(batch)
    torch.random.set_rng_state(rng);restored.update(batch)
    for a,b in zip(m.parameters(),restored.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
