"""V385 CPU test oracles for avoidable radio work and MATD3 target-BN Polyak."""
import torch
import pytest
from tests.test_v60_algorithm_smoke import _config
from uav_network.algorithms.matd3.learner import MATD3
from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362


def test_v2_c24_target_bn_float_stats_follow_polyak_and_integer_counter_copy():
    c=_config('matd3')
    c.matd3.actor_batch_norm=True
    c.matd3.critic_batch_norm=True
    c.matd3.hidden_sizes=[16,16]
    c.matd3.tau=.25
    m=MATD3(c,21,126)
    for s,t in ((m.actors,m.target_actors),(m.critics,m.target_critics)):
        src=dict(s.named_buffers());dst=dict(t.named_buffers())
        assert any('running_mean' in k for k in src)
        with torch.no_grad():
            for name in src:
                if src[name].dtype.is_floating_point:
                    src[name].fill_(12.)
                    dst[name].fill_(4.)
                else:
                    src[name].fill_(13)
                    dst[name].fill_(3)
    m.update_targets()
    for s,t in ((m.actors,m.target_actors),(m.critics,m.target_critics)):
        src=dict(s.named_buffers());dst=dict(t.named_buffers())
        for k in src:
            if src[k].dtype.is_floating_point:
                torch.testing.assert_close(dst[k],torch.full_like(dst[k],6.0))
            else:
                torch.testing.assert_close(dst[k],src[k])


def test_v2_c15_energy_reward_ignores_unavoidable_idle_drain_but_charges_tx():
    mission=torch.tensor([0.,0.])
    idle=torch.tensor([1.2,1.2])
    actual=torch.tensor([1.2,1.7])
    zero=torch.zeros(2)
    r=_reward_from_novel_gcs_evidence_v362(mission,zero,zero,actual,zero,
                                            radio_idle_baseline_j=idle)
    torch.testing.assert_close(r,torch.tensor([0.,-5.]))
    baseline=_reward_from_novel_gcs_evidence_v362(mission,zero,zero,actual,zero)
    torch.testing.assert_close(baseline,torch.tensor([-12.,-17.]))
    # Bad actor cannot farm positive reward by sinking below idle baseline.
    clipped=_reward_from_novel_gcs_evidence_v362(mission,zero,zero,
        torch.tensor([.5,.0]),zero,radio_idle_baseline_j=idle)
    torch.testing.assert_close(clipped,zero)
    with pytest.raises(ValueError,match='baseline'):
        _reward_from_novel_gcs_evidence_v362(mission,zero,zero,actual,zero,
                    radio_idle_baseline_j=torch.tensor([-1.,1.]))
