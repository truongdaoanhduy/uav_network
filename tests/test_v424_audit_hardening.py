"""Regression tests for V424 audit hardening: GC/teardown, W&B retry, receipt, radial sat."""
import copy
import gc
import json
import weakref
import pytest
import torch
from tests.test_v419_wandb_three_sections import _Wandb
from tests.test_v424_radial_actor import model


def test_v424_world_teardown_and_no_strong_reference_cycle():
    from baselines_clean.runtime_v423 import make_world_v423
    from baselines_clean.runtime_v424 import close_world_v424
    from baselines_clean.scenario_rule_v424 import ScenarioRuleV424
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    env = make_world_v423(num_envs=1, horizon=4, device="cpu", seed=44)
    # Mirror real CUDA hook stack: ClosedContact -> NarrowInject -> ScenarioRuleV424.
    env.world._launch = NarrowInjectLaunchV421(env.world._launch)
    env._scenario_rule_v424 = ScenarioRuleV424(env.world)
    world_ref = weakref.ref(env.world)
    rule = env._scenario_rule_v424
    close_world_v424(env)
    assert rule.closed
    assert not rule.original and not rule.wrapped
    assert "v424_boundary_attempts" not in env.world.buffers
    assert not hasattr(env.world, "_scenario_rule_v424")
    assert not isinstance(env.world._launch, NarrowInjectLaunchV421)
    close_world_v424(env)
    del rule, env
    gc.collect()
    assert world_ref() is None


def test_wandb_retry_preserves_initial_run_id_across_consecutive_init_failures(tmp_path):
    from baselines_clean.wandb_retry_v424 import RetryingThreeSectionV424
    fake = _Wandb(); original = fake.init; attempts = [0]; clock = [0.]

    def init(**kwargs):
        attempts[0] += 1
        if attempts[0] <= 2:
            raise TimeoutError("temporary offline transport")
        return original(**kwargs)

    fake.init = init
    with pytest.warns(RuntimeWarning):
        reporter = RetryingThreeSectionV424(tmp_path, project="test", entity=None,
            algo="matd3", seed=44, wandb_module=fake, clock=lambda: clock[0])
    initial_id = reporter.data["run_id"]
    assert not reporter.emit_training({"Training/vector_step": 5, "Training/q1_mean": 3.})
    clock[0] = 31.
    with pytest.warns(RuntimeWarning):
        assert not reporter.emit_training({"Training/vector_step": 6, "Training/q1_mean": 4.})
    clock[0] = 200.
    assert reporter.emit_training({"Training/vector_step": 7, "Training/q1_mean": 5.})
    assert reporter.data["run_id"] == initial_id
    assert reporter.data["previous_runs"] == []
    assert [r["Training/vector_step"] for r in fake.runs[0].rows] == [5, 6, 7]
    reporter.close()


def test_pipeline_v424_receipt_protects_contract_and_validation_jsonl(tmp_path):
    from scripts.presets.selected_v424 import main
    training = tmp_path / "train"; output = tmp_path / "eval"
    main(["train", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
          "--outer-steps", "8", "--checkpoint-dir", str(training)])
    main(["evaluate", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
          "--bank-dir", str(training / "actor_bank"), "--output-dir", str(output)])
    receipt = json.loads((output / "complete_v424.json").read_text())
    assert "v424_runtime_contract.json" in receipt["files"]
    assert "validation_snapshots.jsonl" in receipt["files"]


def test_health_probe_detects_diagonal_pre_tanh_saturation_without_mutation():
    from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424
    from baselines_clean.v419_wandb_three_sections import TRAIN_DIAGNOSTICS
    assert "policy_probe_radial_sat_rate" in TRAIN_DIAGNOSTICS
    m = model("box_tanh")
    with torch.no_grad():
        m.actor.mlp.net[-1].weight.zero_()
        m.actor.mlp.net[-1].bias.fill_(10.)
    obs = torch.zeros(2, 2, 12)
    obs[..., 9] = torch.tensor([[1., 0.], [1., 1.]])
    health = HealthDiagnosticsV424("cpu")
    before = copy.deepcopy(m.state_dict())
    rng = torch.get_rng_state().clone()
    result = health.snapshot(m, obs)
    assert result["policy_probe_xy_projection_rate"] == 0.
    assert result["policy_probe_radial_sat_rate"] == 1.
    assert torch.equal(rng, torch.get_rng_state())
    for k, v in m.state_dict().items():
        assert torch.equal(before[k], v), k


def test_matd3_option1_pre_tanh_reg_and_reward_scale_validation():
    import pytest
    import torch
    from baselines_clean.models_v424 import build_model_v424

    with pytest.raises(ValueError):
        build_model_v424('matd3', device='cpu', num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
                         reward_scale=0.0)
    with pytest.raises(ValueError):
        build_model_v424('matd3', device='cpu', num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
                         reward_scale=float('nan'))

    m = build_model_v424('matd3', device='cpu', num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
                         xy_mapping='box_tanh', pre_tanh_reg=1e-3, reward_scale=1e-3)
    assert m.cfg.xy_mapping_v424 == 'box_tanh'
    assert m.cfg.project_xy is False
    assert m.cfg.pre_tanh_reg == 1e-3 and m.cfg.reward_scale == 1e-3
    g = torch.Generator().manual_seed(7)
    obs = torch.randn(8, 6, 91, generator=g)
    obs[..., 9] = 1.0
    nxt = torch.randn(8, 6, 91, generator=g)
    nxt[..., 9] = 1.0
    raw_reward = torch.full((8,), -1000.0)
    batch = dict(obs=obs, next_obs=nxt, act_cont=torch.zeros(8, 6, 5),
                 act_disc=torch.zeros(8, 6, dtype=torch.int64),
                 reward=raw_reward.clone(), terminated=torch.zeros(8))
    m.update(batch)
    out = m.update(batch)
    assert float(out['actor_pre_tanh_regularization']) > 0.0
    assert abs(float(out['target_q_mean'])) < 5.0
    assert torch.equal(batch['reward'], raw_reward)


def test_v424_bn_polyak_ema_drift_and_batched_actors_eval_lock():
    import math
    from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424
    from baselines_clean.models_v424 import build_model_v424
    from scripts.eval_pool4000.actors import install_batched_actors
    m = build_model_v424('matd3', device='cpu', num_agents=2, obs_dim=12, cont_dim=2, disc_dim=0, hidden_dims=(8, 8))
    g = torch.Generator().manual_seed(11)
    obs = torch.randn(8, 2, 12, generator=g); obs[..., 9] = 1.0
    batch = dict(obs=obs, next_obs=obs.clone(), act_cont=torch.zeros(8, 2, 2),
                 reward=torch.randn(8, generator=g), terminated=torch.zeros(8))
    m.update(batch); m.update(batch)
    h = HealthDiagnosticsV424('cpu')
    snap = h.snapshot(m, obs)
    assert snap['bn_running_stats_rms_drift'] > 0.0
    m_none = build_model_v424('matd3', device='cpu', hidden_norm='none', num_agents=2, obs_dim=12, cont_dim=2, disc_dim=0, hidden_dims=(8, 8))
    assert math.isnan(HealthDiagnosticsV424('cpu').snapshot(m_none, obs)['bn_running_stats_rms_drift'])
    install_batched_actors(m, [m.actor.state_dict()], episodes=2)
    m.train(True)
    assert not m.actor.template.training
