"""Shared batched-forward regression vs untouched V192 (no new algorithms)."""
from __future__ import annotations
import math
import pytest
import torch
from tests.test_v200_flex_baseline_and_eval import _config
from scripts.gpu.v192_shared_actor import SharedActorMATD3,SharedActorMASAC
from scripts.gpu.v200_shared_bmm_vanilla import SharedActorBMMVanillaMATD3,SharedActorBMMVanillaMASAC


@pytest.mark.parametrize('ref,fast',[(SharedActorMATD3,SharedActorBMMVanillaMATD3),
                                      (SharedActorMASAC,SharedActorBMMVanillaMASAC)])
@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_shared_batched_policy_output_and_noise_parity(ref,fast,device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(107)
    a=ref(_config(),21,126,device)
    b=fast(_config(),21,126,device)
    b.actors[0].load_state_dict(a.actors[0].state_dict())
    obs=torch.randn(19,6,21,device=device)*.1
    obs[:,:,9]=1.;obs[5,2,9]=0;obs[12,4,9]=0
    for deterministic in (True,False):
        torch.manual_seed(203)
        ra=a.act_batch(obs,deterministic=deterministic,return_tensors=True)
        torch.manual_seed(203)
        rb=b.act_batch(obs,deterministic=deterministic,return_tensors=True)
        torch.testing.assert_close(ra.continuous,rb.continuous,rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(ra.destination,rb.destination,rtol=0,atol=0)
        assert torch.equal(rb.continuous[5,2],torch.zeros(2,device=device))


@pytest.mark.parametrize('ref,fast',[(SharedActorMATD3,SharedActorBMMVanillaMATD3),
                                      (SharedActorMASAC,SharedActorBMMVanillaMASAC)])
def test_shared_batched_update_touches_same_loss_math(ref,fast):
    from tests.test_v192_parameter_sharing import batch
    torch.manual_seed(101)
    a=ref(_config(),553,3318,'cpu')
    b=fast(_config(),553,3318,'cpu')
    b.actors[0].load_state_dict(a.actors[0].state_dict())
    for k in ('critics_q1','critics_q2','target_q1','target_q2'):
        getattr(b,k).load_state_dict(getattr(a,k).state_dict())
    if ref is SharedActorMATD3:
        b.target_actors[0].load_state_dict(a.target_actors[0].state_dict())
    else:
        with torch.no_grad():b.log_alpha.copy_(a.log_alpha)
    tr=batch(3)
    tr['observation'][1,2,9]=0.
    tr['next_observation'][2,4,9]=0.
    for step in (1,2,3):
        torch.manual_seed(100+step)
        ra=a.update(tr)
        torch.manual_seed(100+step)
        rb=b.update(tr)
        for k in ra:
            assert math.isclose(ra[k],rb[k],rel_tol=2e-4,abs_tol=2e-5),(ref.__name__,step,k,ra,rb)
        for part in ('actors','critics_q1','critics_q2'):
            for x,y in zip(getattr(a,part).parameters(),getattr(b,part).parameters()):
                torch.testing.assert_close(x,y,rtol=3e-4,atol=3e-5)
