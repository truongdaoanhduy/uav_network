"""Actor feature normalization must be explicit, reproducible and resume-safe."""
import copy
import os
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean import unified_e2e_train_eval_2xt4 as runner

TEST_DEVICE = os.environ.get("V396_TEST_DEVICE", "cpu")


def make(shared=True, **overrides):
    torch.manual_seed(17)
    return CanonicalMATD3FP32(
        num_agents=2, obs_dim=16, cont_dim=4, disc_dim=8,
        hidden_dims=(32, 32), share_param=shared, device=TEST_DEVICE,
        alive_obs_idx=0, power_cap_w=.1, p_min_w=.025, p_max_w=.1,
        policy_delay=1, **overrides)


def sample():
    torch.manual_seed(5)
    obs = torch.randn(12, 2, 16).clamp(-1, 1)
    obs[..., 0] = 1
    obs[..., -8:] = 1
    values = dict(obs=obs, next_obs=obs.clone(),
                act_cont=torch.rand(12, 2, 4)*2-1,
                act_disc=torch.zeros(12, 2, dtype=torch.uint8),
                reward=torch.randn(12), terminated=torch.zeros(12),
                truncated=torch.zeros(12),
                valid_mask=torch.ones(12, dtype=torch.bool))
    return {key: value.to(TEST_DEVICE) for key, value in values.items()}


@pytest.mark.parametrize("shared", [True, False])
def test_normalized_actor_and_target_resist_hidden_feature_scale_growth(shared):
    learner = make(shared, actor_feature_norm=True)
    obs = sample()["obs"]
    for actor in (learner.actor, learner.target_actor):
        before = actor(obs, return_pre_tanh=True)
        # Scale the last hidden affine layer, including its bias.
        hidden = [m for m in actor.mlp.net.children() if hasattr(m, "weight")][-2]
        with torch.no_grad():
            hidden.weight.mul_(100)
            hidden.bias.mul_(100)
        after = actor(obs, return_pre_tanh=True)
        for left, right in zip(before, after):
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    assert learner.cfg.actor_feature_norm is True


@pytest.mark.parametrize("shared", [True, False])
def test_default_false_preserves_exact_baseline_update(shared):
    baseline = make(shared)
    explicit = make(shared, actor_feature_norm=False)
    batch = sample()
    torch.manual_seed(99)
    left = baseline.update(batch)
    torch.manual_seed(99)
    right = explicit.update(batch)
    for key in left:
        assert torch.equal(left[key], right[key]), key
    for key, tensor in baseline.state_dict().items():
        assert torch.equal(tensor, explicit.state_dict()[key]), key


@pytest.mark.parametrize("shared", [True, False])
def test_normalized_dead_and_invalid_agents_remain_zero_drift_after_momentum(shared):
    learner = make(shared, actor_feature_norm=True, pre_tanh_l2_weight=.1)
    batch = sample()
    learner.update(batch)
    learner.update(batch)
    before = copy.deepcopy(learner.state_dict())
    batch["valid_mask"].zero_()
    result = learner.update(batch)
    assert result["pre_tanh_l2_penalty"].item() == 0
    for key, value in learner.state_dict().items():
        assert torch.equal(value, before[key]), key
    zero = torch.zeros_like(batch["obs"])
    with torch.no_grad():
        continuous, routes, raw = learner.actor(zero, return_pre_tanh=True)
    assert torch.isfinite(raw).all()
    assert torch.isfinite(routes).all()
    assert torch.isfinite(continuous).all()


def test_normalized_checkpoint_roundtrip_and_architecture_mismatch_are_explicit(tmp_path):
    source = make(actor_feature_norm=True)
    source.update(sample())
    path = tmp_path / "normalized.pt"
    source.save(path)
    target = make(actor_feature_norm=True)
    target.load(path)
    for key, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[key]), key
    with pytest.raises(ValueError, match="actor_feature_norm"):
        make(actor_feature_norm=False).load(path, load_optimizers=False)


def test_regularized_optimizer_resume_rejects_changed_loss_before_mutation(tmp_path):
    source = make(pre_tanh_l2_weight=.1)
    source.update(sample())
    path = tmp_path / "regularized.pt"
    source.save(path)
    target = make(pre_tanh_l2_weight=0.)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="pre_tanh_l2_weight"):
        target.load(path)
    for key, value in target.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_old_checkpoint_without_optional_keys_keeps_baseline_compatibility(tmp_path):
    source = make()
    path = tmp_path / "legacy.pt"
    source.save(path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["config"].pop("actor_feature_norm", None)
    checkpoint["config"].pop("pre_tanh_l2_weight", None)
    torch.save(checkpoint, path)
    target = make(actor_feature_norm=False)
    target.load(path)


def test_runner_cli_wires_feature_norm_and_resume_contract():
    args = runner.build_parser().parse_args(
        ["--algo", "matd3", "--matd3-actor-feature-norm"])
    learner = runner.build_agent("matd3", True, 2, 24, 4, 8,
                                 torch.device("cpu"), 44,
                                 matd3_actor_feature_norm=args.matd3_actor_feature_norm)
    assert learner.cfg.actor_feature_norm
    assert runner._checkpoint_config(args, args.seed)["matd3_actor_feature_norm"]


def test_other_algorithms_reject_matd3_feature_norm():
    with pytest.raises(ValueError, match="only.*matd3"):
        runner.build_agent("masac", True, 2, 24, 4, 8,
                           torch.device("cpu"), 44,
                           matd3_actor_feature_norm=True)


@pytest.mark.parametrize("shared", [True, False])
def test_production_feature_norm_matches_the_measured_hook_ablation(shared):
    measured = make(shared)
    production = make(shared, actor_feature_norm=True)
    def paper_normalization(module, inputs):
        return (torch.nn.functional.normalize(inputs[0], dim=-1, eps=1e-8),)
    handles = [actor.mlp.net[-1].register_forward_pre_hook(paper_normalization)
               for actor in (measured.actor, measured.target_actor)]
    batch = sample()
    try:
        for seed in (99, 100, 101):
            torch.manual_seed(seed)
            reference = measured.update(batch)
            torch.manual_seed(seed)
            result = production.update(batch)
            for key in reference:
                assert torch.equal(reference[key], result[key]), key
            for key, value in measured.state_dict().items():
                assert torch.equal(value, production.state_dict()[key]), key
    finally:
        for handle in handles:
            handle.remove()


def test_full_session_rejects_changed_feature_architecture_before_state_load(tmp_path):
    args = runner.build_parser().parse_args(["--algo", "matd3", "--device", "cpu"])
    checkpoint = {"schema": runner.FULL_CKPT_SCHEMA, "algo": "matd3",
                  "experiment_contract": runner._checkpoint_config(args, args.seed),
                  "baseline_source_sha256": runner._baseline_source_digest()}
    path = tmp_path / "session.pt"
    torch.save(checkpoint, path)
    args.matd3_actor_feature_norm = True
    with pytest.raises(ValueError, match="experiment contract mismatch"):
        runner.load_full_checkpoint(path, args=args, agent=None, replay=None,
                                    env=None, device=torch.device("cpu"))


@pytest.mark.parametrize("value", [1, "false", None])
def test_ambiguous_feature_norm_configuration_rejected(value):
    with pytest.raises((TypeError, ValueError), match="actor_feature_norm"):
        make(actor_feature_norm=value)
