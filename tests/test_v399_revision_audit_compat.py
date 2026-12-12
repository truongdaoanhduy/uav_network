"""V398 experimental wrappers must compose once with V399 normalizers."""
import torch
from audit.v398_method_trials.methods import TrialSpec, build_trial, fit_offline_normalizers
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from tests.test_v398_method_trials import tiny_batch


def test_trial_obs_and_reward_normalization_match_native_single_transform():
    torch.manual_seed(44)
    trial = build_trial(TrialSpec(obs_norm=True, reward_norm=True), num_agents=2,
        obs_dim=12, disc_dim=2, num_envs=4, small_test=True)
    torch.manual_seed(44)
    native = CanonicalMATD3FP32(num_agents=2, obs_dim=12, disc_dim=2, cont_dim=4,
        device='cpu', share_param=True, hidden_dims=(16,16), num_envs=4,
        power_cap_w=.1, p_min_w=.025, p_max_w=.1,
        use_obs_norm=True, use_reward_norm=True)
    batch = tiny_batch()
    batch['reward'] *= 1000
    temporal = {k: torch.stack([v, v]) for k,v in batch.items()}
    fit_offline_normalizers(trial, temporal)
    native.obs_norm.load_state_dict(trial.obs_norm.state_dict())
    native.rew_norm.load_state_dict(trial.rew_norm.state_dict())
    assert not torch.equal(trial.obs_norm.normalize(batch['obs']), batch['obs'])
    assert not torch.equal(trial.rew_norm.scale(batch['reward']), batch['reward'])
    for step in range(2):
        torch.manual_seed(400+step); expected = native.update(batch)
        torch.manual_seed(400+step); actual = trial.update(batch)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-7, msg=key)
    for left,right in zip(native.parameters(), trial.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
