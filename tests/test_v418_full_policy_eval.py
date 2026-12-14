"""V418 evaluates the full policy episode and labels censored PDR honestly."""
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
from tests.test_v404_domain5_verified import _KpiTailWorld,_SyntheticAgent

def test_default_evaluation_includes_every_policy_step_and_late_geometry_risk():
    env=_KpiTailWorld()
    result=evaluate_vectorized(_SyntheticAgent(),env,5,seed=44)
    assert result['eval_policy_steps']==5.
    assert result['eval_drain_steps']==0.
    assert result['eval_return_mean']==15.
    assert result['eval_energy_mean']==15.
    assert result['eval_collision_rate']==1.
    assert result['eval_coverage_mean']==pytest.approx(.5)
    assert all(torch.any(a!=0) for a in env.actions)

def test_real_warp_rejects_a_silent_tail_before_reset():
    class NoReset(WarpOneHopZeroSyncAdapter):
        def __init__(self):self.horizon=5
        def reset(self,**kwargs):raise AssertionError('mutated before validation')
    with pytest.raises(ValueError,match='tail'):
        evaluate_vectorized(None,NoReset(),5,eval_tail_silent_steps=1)

class SilentAgent:
    def act(self,obs,**kwargs):
        return torch.zeros((*obs.shape[:2],5),device=obs.device),torch.zeros(obs.shape[:2],dtype=torch.long,device=obs.device)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_early_done_unmatured_offer_is_reported_at_cutoff_not_counted_as_mature(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires CUDA')
    class RetiredOffer(WarpOneHopZeroSyncAdapter):
        def reset(self,**kwargs):
            super().reset(**kwargs)
            w=self.world;n=w.network.data
            wp.to_torch(w.buffers['battery'])[:,:6].fill_(500.)
            wp.to_torch(w.buffers['battery_comp'])[:,:6].zero_()
            wp.to_torch(n['pdr_gcs_offered'])[0]=1
            wp.to_torch(n['pdr_seq_v308'])[0,0,0]=1
            wp.to_torch(n['pdr_expiry_v308'])[0,0,0]=int(wp.to_torch(n['now'])[0])+10_000_000
            return self._read_obs()
    env=RetiredOffer(1,device=device,seed=44,horizon=3)
    result=evaluate_vectorized(SilentAgent(),env,3,seed=44)
    assert result['eval_gcs_offered']==1.
    assert result['eval_gcs_cutoff_pdr_pct']==0.
    assert result['eval_matured_pdr_pct'] is None
    assert result['eval_unmatured_packets_at_cutoff']==1.
    assert result['eval_unmatured_cohort_episodes']==1.
    assert result['eval_ep_len_mean']==1.
