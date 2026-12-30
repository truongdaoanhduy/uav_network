"""Regression tests for V425 full-flow audit fixes (2026-12-25)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from baselines_clean.async_eval_v425 import load_verified_precomputed_val, precomputed_val_dir
from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, MATD3Config
from baselines_clean.stagger_reset_v425 import (
    apply_stagger_reset_v425,
    stagger_active_diag_mask,
)
from baselines_clean.telemetry_v424 import reporter
from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
from baselines_clean.wandb_delivery_v420 import SafeWandbDeliveryV420
from scripts.eval_pool4000.wave_process_v425 import _resolve_comm_params
from scripts.sync_hf_to_wandb_v425 import (
    WANDB_NET_KEYS,
    extract_scalar_series,
    training_point as bridge_training_point,
)


def test_hook_fp64_and_env_mask_isolation():
    args = SimpleNamespace(
        wandb_online=False, compress_logs=False, hf_log_repo=None,
        log_interval=10, num_envs=4, horizon=100, checkpoint_dir=None,
    )
    hook = V419WandbTrainingHook(args, seed=44, start_step=0, device=torch.device('cpu'))
    assert all(v.dtype == torch.float64 for v in hook.sums.values())
    assert all(v.dtype == torch.float64 for v in hook.weights.values())

    class _FakeRollout:
        terminal_mask = torch.tensor([True, True, True, True])
        def step_values(self, info):
            return {
                'env_alive_count': torch.tensor([6.0, 6.0, 0.0, 0.0], dtype=torch.float32),
                'gcs_false_positive_cells': torch.tensor([1.0, 1.0, 99.0, 99.0], dtype=torch.float32),
            }
    hook.rollout = _FakeRollout()
    mask = torch.tensor([True, True, False, False])
    hook.observe({}, env_mask=mask)
    assert abs(float(hook.sums['env_alive_count']) - 12.0) < 1e-9
    assert abs(float(hook.sums['gcs_false_positive_cells']) - 2.0) < 1e-9
    assert abs(float(hook.weights['env_alive_count']) - 2.0) < 1e-9

    # All-False mask must be a no-op
    hook.observe({}, env_mask=torch.zeros(4, dtype=torch.bool))
    assert abs(float(hook.weights['env_alive_count']) - 2.0) < 1e-9


def test_stagger_diag_mask_and_suppress_v313():
    # Step 25 with horizon=100, phases=4 -> stride=25: cohort 0 active, cohorts 1..3 still in pre-stagger warmup
    m25 = stagger_active_diag_mask(25, num_envs=4, horizon=100, phases=4, device=torch.device('cpu'))
    assert m25.tolist() == [True, False, False, False]
    m26 = stagger_active_diag_mask(26, num_envs=4, horizon=100, phases=4, device=torch.device('cpu'))
    assert m26.tolist() == [True, True, False, False]
    assert stagger_active_diag_mask(100, num_envs=4, horizon=100, phases=4, device=torch.device('cpu')) is None

    flags = {}
    class _FakeWorld:
        logmf = False
        logme = False
        def _reset_with_device_mask(self, mask_wp):
            flags['suppressed_during_reset'] = getattr(self, '_suppress_v313_record_once', False)

    class _FakeEnv:
        num_envs = 4
        device = torch.device('cpu')
        compact_obs = False
        learned_ack_power_v392 = False
        _init_power_w = 0.05
        def __init__(self):
            self.world = _FakeWorld()
            self._prev_retry = torch.ones(4)
            self.prior_hello = torch.ones((4, 3))
            self.prior_data = torch.ones((4, 3))
            self.prior_ack = torch.ones((4, 3))
        def _read_obs(self, **kwargs):
            return torch.full((4, 3, 91), 7.0)

    env = _FakeEnv()
    obs = torch.zeros((4, 3, 91))
    mask = torch.tensor([True, False, False, False])
    import baselines_clean.stagger_reset_v425 as st_mod
    orig_from_torch = st_mod.wp.from_torch
    st_mod.wp.from_torch = lambda t, dtype=None: t
    try:
        out = apply_stagger_reset_v425(env, obs, mask)
    finally:
        st_mod.wp.from_torch = orig_from_torch

    assert flags['suppressed_during_reset'] is True
    assert getattr(env.world, '_suppress_v313_record_once', False) is False
    assert torch.all(out[0] == 7.0)
    assert torch.all(out[1] == 0.0)


def test_matd3_polyak_dirty_reset_and_share_actor_active_denom():
    cfg = MATD3Config(
        obs_dim=10, cont_dim=2, disc_dim=0, num_agents=3, share_actor=True,
        hidden_dims=(16,), actor_lr=1e-3, critic_lr=1e-3,
        policy_delay=2, alive_obs_idx=9,
    )
    model = CanonicalMATD3FP32(cfg, device='cpu')
    obs = torch.randn(4, 3, 10)
    obs[:, 0, 9] = 1.0
    obs[:, 1:, 9] = 0.0  # only agent 0 active
    nobs = torch.randn(4, 3, 10)
    nobs[:, 0, 9] = 1.0
    nobs[:, 1:, 9] = 0.0
    batch = {
        'obs': obs,
        'act_cont': torch.randn(4, 3, 2).clamp(-1, 1),
        'reward': torch.randn(4),
        'next_obs': nobs,
        'terminated': torch.zeros(4, dtype=torch.bool),
    }
    # Step 1: critic only -> marks dirty
    model.update(batch)
    assert bool(model._critic_polyak_dirty.item()) is True
    # Step 2: actor + polyak -> clears dirty
    model.update(batch)
    assert bool(model._critic_polyak_dirty.item()) is False


def test_replay_debug_validate_continuity_non_contiguous_slice():
    buf = GpuRingReplayFP32(
        num_envs=4, time_capacity=4, num_agents=2, obs_dim=4, cont_dim=2,
        disc_dim=0, boundary_capacity=8, debug_validate_continuity=True, device='cpu',
    )
    obs0 = torch.randn(4, 2, 4)
    obs1 = torch.randn(4, 2, 4)
    obs2 = torch.randn(4, 2, 4)
    act = torch.randn(4, 2, 2)
    rew = torch.randn(4)
    done = torch.zeros(4, dtype=torch.bool)
    trunc = torch.zeros(4, dtype=torch.bool)
    buf.add_step(obs=obs0, act_cont=act, reward=rew, next_obs=obs1, terminated=done, truncated=trunc)
    # Second step exercises continuity check on potentially non-contiguous obs slice
    buf.add_step(obs=obs1, act_cont=act, reward=rew, next_obs=obs2, terminated=done, truncated=trunc)
    assert len(buf) == 8


def test_async_eval_scenario_contract_validation(tmp_path: Path):
    snap = {'vector_step': 100, 'sha256': 'abc123'}
    out_dir = precomputed_val_dir(tmp_path)
    out_dir.mkdir(parents=True)
    row = {
        'vector_step': 100,
        'actor_sha256': 'abc123',
        'requested_episodes': 10,
        'eval_seed_base': 44,
        'evaluation_source_digest': 'eval_dig',
        'world_contract': {'horizon': 100},
        'scenario_contract': {'lambda_b': 0.01, 'w_aoi': 0.0},
        'batchnorm_buffers_unchanged': True,
        'metrics': {'episode_return_mean': 1.0},
    }
    (out_dir / 'validation_step00000100.json').write_text(json.dumps(row))
    ok = load_verified_precomputed_val(
        tmp_path, snapshot=snap, evaluator='eval_dig',
        world_contract={'horizon': 100},
        scenario_contract={'lambda_b': 0.01, 'w_aoi': 0.0},
        episodes=10, seed=44,
    )
    assert ok is not None
    mismatch = load_verified_precomputed_val(
        tmp_path, snapshot=snap, evaluator='eval_dig',
        world_contract={'horizon': 100},
        scenario_contract={'lambda_b': 0.05, 'w_aoi': 0.0},
        episodes=10, seed=44,
    )
    assert mismatch is None


def test_wave_process_resolve_comm_params_fallbacks():
    arch = {'scenario_contract': {'battery_drain_enabled': True, 'continuous_aoi_penalty_w': 0.2, 'lambda_b': 0.02, 'w_aoi': 0.5}}
    # Explicit None should fall back to scenario_contract, not crash with float(None)
    src_none = {'battery_drain_enabled': None, 'continuous_aoi_penalty_w': None, 'lambda_b': None, 'w_aoi': None}
    assert _resolve_comm_params(src_none, arch) == (True, 0.2, 0.02, 0.5)
    # Explicit values override scenario_contract
    src_ov = {'battery_drain_enabled': False, 'continuous_aoi_penalty_w': 0.0, 'lambda_b': 0.03, 'w_aoi': 0.1}
    assert _resolve_comm_params(src_ov, arch) == (False, 0.0, 0.03, 0.1)
    # Empty architecture falls back safely without raising TypeError
    assert _resolve_comm_params(src_none, {}) == (False, 0.0, 0.0, 0.0)


def test_wandb_delivery_bool_none_and_close_failure(tmp_path: Path):
    assert SafeWandbDeliveryV420._point_step(
        {'Training/vector_step': None, 'Evaluation/vector_step': 42}
    ) == 42
    assert SafeWandbDeliveryV420._point_step({'Training/vector_step': None}, default=0) == 0

    class _DummyDelivery(SafeWandbDeliveryV420):
        def __init__(self, run_dir):
            self.run_dir = run_dir
            self.run = None
            self.path = run_dir / 'wandb_state.json'
            self.data = {'delivery_pending': False}

    d = _DummyDelivery(tmp_path)
    d.spool_scalars({'Training/vector_step': 10, 'flag': True, 'x': 1.5})
    spooled = json.loads((tmp_path / 'wandb_pending_scalars.jsonl').read_text().strip())
    assert 'flag' not in spooled
    assert spooled['x'] == 1.5

    fake_run = MagicMock()
    fake_run.finish.side_effect = RuntimeError('network down')
    d.run = fake_run
    d.close()
    assert d.run is None
    assert d.data['delivery_pending'] is True
    saved = json.loads(d.path.read_text())
    assert saved['delivery_pending'] is True


def test_telemetry_horizon_and_three_sections_safe_vram(tmp_path: Path, monkeypatch):
    import baselines_clean.telemetry_v424 as tel_mod
    import baselines_clean.v419_wandb_three_sections as wb_mod
    captured = {}
    orig_init = wb_mod.ThreeSectionWandb.__init__
    def _no_net_init(self, *a, **kw):
        captured['config'] = kw.get('config')
        kw['mode'] = 'offline'
        fake_wb = MagicMock()
        fake_wb.init.return_value = MagicMock(summary={})
        kw['wandb_module'] = fake_wb
        orig_init(self, *a, **kw)
    monkeypatch.setattr(wb_mod.ThreeSectionWandb, '__init__', _no_net_init)
    args = SimpleNamespace(
        wandb_project='p', wandb_entity='e', wandb_run_name='r', wandb_run_id=None,
        wandb_group='g', wandb_tags='', horizon=200, profile='smoke',
    )
    rep = tel_mod.reporter(args, tmp_path, algo='matd3', seed=44, train_envs=4, resume_step=0)
    assert captured['config']['horizon'] == 200

    # Ensure missing max_gpu0_vram_gb key does not raise KeyError and completed_episodes is monotonic
    rep.data['completed_episodes'] = 500
    rep.data.pop('max_gpu0_vram_gb', None)
    rep.emit_training({
        'Training/vector_step': 10, 'Training/completed_episodes_total': 100, 'Training/critic_loss': 0.5,
    })
    assert rep.data['completed_episodes'] == 500


def test_sync_hf_to_wandb_bridge_fixes(tmp_path: Path):
    assert WANDB_NET_KEYS == ('gcs_payload_pct', 'direct_ack_phy_fail_pct', 'gcs_payload_bps', 'comm_cost_kbit_per_target', 'info_bandwidth_eff', 'recon_pdr_pct')
    pt = bridge_training_point({'vector_step': 10, 'env_step': 40.0, 'episode_return_mean': 1.5, 'network_offered': 10}, step=10)
    assert pt is not None
    assert pt['Training/vector_step'] == 10
    assert all('network_' not in k for k in pt)

    # extract_scalar_series reads wandb_three_sections_run.json and preserves run_id, horizon, completed_episodes
    (tmp_path / 'wandb_three_sections_run.json').write_text(json.dumps({
        'run_id': 'custom_id_123', 'run_name': 'r', 'algo': 'matd3',
        'seed': 44, 'horizon': 100, 'completed_episodes': 250,
    }))
    series = extract_scalar_series(tmp_path)
    assert series['meta']['run_id'] == 'custom_id_123'
    assert series['meta']['horizon'] == 100
    assert series['meta']['completed_episodes'] == 250


def test_dynamic_target_count_and_num_cells(tmp_path: Path):
    rows = [{
        'episode_return': 10.0, 'episode_length': 50,
        'gcs_true_targets': 10.0, 'gcs_false_positive_cells': 0.0,
        'gcs_uncertainty_sum': 40.0, 'safety_uav_step_events': 0.0,
        'gcs_cohort_matured': True, 'gcs_cohort_valid': True,
        'gcs_data_offered': 10, 'gcs_data_received': 9,
        'gcs_data_unique_arrivals': 9, 'gcs_data_delay_sum_us': 120000,
        'gcs_pending_cohorts': 0, 'episode_energy_j': 0.0,
    }]
    summary = summarize_episode_rows(rows, target_count=10)
    assert abs(summary['full15_success_rate'] - 1.0) < 1e-9
    assert abs(summarize_episode_rows(rows, target_count=25)['full15_success_rate'] - 0.0) < 1e-9

    fig = TrainingFig10Metrics(
        envs=2, device=torch.device('cpu'), log_interval=4,
        output_dir=tmp_path, seed=44, target_count=10, num_cells=100,
    )
    assert fig.target_count == 10
    assert fig.num_cells == 100


def test_hook_weighting_parity_across_masked_and_unmasked_steps():
    args = SimpleNamespace(
        wandb_online=False, compress_logs=False, hf_log_repo=None,
        log_interval=10, num_envs=4, horizon=100, checkpoint_dir=None,
    )
    hook = V419WandbTrainingHook(args, seed=44, start_step=0, device=torch.device('cpu'))
    class _FakeRollout:
        terminal_mask = torch.tensor([False, False, False, False])
        def __init__(self, vals):
            self._vals = vals
        def step_values(self, info):
            return {'env_alive_count': torch.tensor(self._vals, dtype=torch.float32)}
    # Step 1 (em is not None): 2 active envs with value 2.0 -> sum=4.0, weight=2.0
    hook.rollout = _FakeRollout([2.0, 2.0, 99.0, 99.0])
    hook.observe({}, env_mask=torch.tensor([True, True, False, False]))
    # Step 2 (em is None): all 4 envs with value 5.0 -> sum+=20.0, weight+=4.0
    hook.rollout = _FakeRollout([5.0, 5.0, 5.0, 5.0])
    hook.observe({}, env_mask=None)
    # Exact sample-weighted mean across 2 + 4 = 6 env-steps: (4 + 20) / 6 = 4.0
    assert abs(float(hook.sums['env_alive_count']) / float(hook.weights['env_alive_count']) - 4.0) < 1e-9
def test_narrow_inject_origins_sha256_match():
    """Ensure NarrowInjectLaunchV421 ORIGINS digests stay synced with GPU state/inject sources."""
    import ast
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    src = (root / "scripts/eval_pool4000/narrow_inject_v421.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    origins = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ORIGINS":
                    origins = ast.literal_eval(node.value)
    assert isinstance(origins, dict) and origins, "ORIGINS dict missing in narrow_inject_v421.py"
    for rel_path, expected_sha in origins.items():
        actual_sha = hashlib.sha256((root / rel_path).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"ORIGINS sha256 mismatch for {rel_path}: {actual_sha} != {expected_sha}"

def test_masac_reward_scale_parity():
    """Verify MASAC validates and applies reward_scale symmetrically with MATD3."""
    import torch
    from baselines_clean.models_v424 import build_model_v424

    for bad in (0.0, -0.001, float('nan'), True):
        with pytest.raises(ValueError, match='reward_scale'):
            build_model_v424('masac', device='cpu', obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=bad)

    m_scaled = build_model_v424('masac', device='cpu', obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=0.001)
    assert float(m_scaled.cfg.reward_scale) == 0.001
    m_raw = build_model_v424('masac', device='cpu', obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=1.0)
    m_raw.load_state_dict(m_scaled.state_dict())

    torch.manual_seed(0)
    bsz, n_ag = 8, 6
    obs = torch.zeros(bsz, n_ag, 91, dtype=torch.float32)
    obs[..., 9] = 1.0  # alive flag
    batch = dict(
        obs=obs,
        next_obs=obs.clone(),
        act_cont=torch.zeros(bsz, n_ag, 5, dtype=torch.float32),
        act_disc=torch.zeros(bsz, n_ag, dtype=torch.int64),
        reward=torch.full((bsz,), 1000.0, dtype=torch.float32),
        terminated=torch.ones(bsz, dtype=torch.float32),
    )
    out_scaled = m_scaled.update(batch)
    out_raw = m_raw.update(batch)
    assert float(out_scaled['critic_loss']) < 10.0
    assert float(out_raw['critic_loss']) > 100000.0


def test_training_v424_effective_args_reward_scale_parity():
    """Verify training_v424 gives identical reward_scale from config to both MATD3 and MASAC."""
    from types import SimpleNamespace
    from pathlib import Path
    from scripts.presets.selected_v424 import SelectedBaselineV424
    from baselines_clean.training_v424 import effective_args

    cfg = SelectedBaselineV424.load(Path(__file__).resolve().parents[1] / 'configs/baselines/selected_v424.yaml')
    a_td3 = effective_args(SimpleNamespace(algo='matd3', profile='smoke', seed=44), cfg)
    a_sac = effective_args(SimpleNamespace(algo='masac', profile='smoke', seed=44), cfg)
    assert float(a_td3.reward_scale) == float(cfg.reward_scale) == 0.001
    assert float(a_sac.reward_scale) == float(cfg.reward_scale) == 0.001


def test_return_first_fair_ranking_validation_and_training():
    """Verify both Val100 and Top20 training rankers prioritize mean_episode_return."""
    from scripts.v419_deferred_val100_test1000 import rank_validation
    from baselines_clean.v419_top20_training import rank_training

    rec_high_ret = dict(vector_step=4950, metrics=dict(
        mean_episode_return=2329.29, mean_gcs_true_targets=12.68,
        mean_gcs_false_positive_cells=1.03, mean_safety_uav_step_events=120.30,
        mean_gcs_uncertainty_sum=199.70, gcs_matured_pdr_pct=92.23, gcs_e2e_delay_ms=4.62,
    ))
    rec_high_tgt = dict(vector_step=3450, metrics=dict(
        mean_episode_return=1972.72, mean_gcs_true_targets=14.23,
        mean_gcs_false_positive_cells=1.42, mean_safety_uav_step_events=161.46,
        mean_gcs_uncertainty_sum=177.27, gcs_matured_pdr_pct=94.50, gcs_e2e_delay_ms=3.55,
    ))
    assert rank_validation(rec_high_ret) > rank_validation(rec_high_tgt)

    w_high_ret = dict(
        completed_episodes=100, mean_episode_return=2329.29, mean_gcs_true_targets=12.68,
        mean_safety_uav_step_events=120.30, mean_gcs_uncertainty_sum=199.70,
        mean_gcs_matured_pdr_pct=92.23, mean_gcs_e2e_delay_ms=4.62,
    )
    w_high_tgt = dict(
        completed_episodes=100, mean_episode_return=1972.72, mean_gcs_true_targets=14.23,
        mean_safety_uav_step_events=161.46, mean_gcs_uncertainty_sum=177.27,
        mean_gcs_matured_pdr_pct=94.50, mean_gcs_e2e_delay_ms=3.55,
    )
    assert rank_training(w_high_ret, 4950) > rank_training(w_high_tgt, 3450)


def test_masac_method_a_canonical_jacobian_and_scaled_alpha():
    """Verify Method A: normalized [-1,1] TanhNormal log_pi_c, mean team entropy, and scaled alpha bounds."""
    import math
    import torch
    from baselines_clean.models_v424 import build_model_v424

    m_scaled = build_model_v424('masac', device='cpu', obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=0.001)
    assert not hasattr(m_scaled, '_rf_log_scale')
    assert float(m_scaled.target_entropy_c) == -5.0
    assert abs(float(m_scaled.cfg.init_alpha_c) - 0.005) < 1e-9
    assert abs(float(m_scaled.cfg.init_alpha_d) - 0.005) < 1e-9
    assert float(m_scaled.cfg.log_alpha_min) == -12.0
    assert float(m_scaled.cfg.log_alpha_max) == 0.0

    m_raw = build_model_v424('masac', device='cpu', obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=1.0)
    assert abs(float(m_raw.cfg.init_alpha_c) - 0.2) < 1e-9
    assert float(m_raw.cfg.log_alpha_max) == 2.0

    # At initialization (near-zero mean, log_std ~ 0), differential entropy in [-1, 1]^5
    # must be feasible (strictly above target_entropy_c = -5.0), so alpha_c decays rather than exploding.
    torch.manual_seed(44)
    bsz, n_ag = 16, 6
    obs = torch.randn(bsz, n_ag, 91, dtype=torch.float32) * 0.1
    obs[..., 9] = 1.0
    obs[..., -8:] = 1.0
    batch = dict(
        obs=obs,
        next_obs=obs.clone(),
        act_cont=torch.zeros(bsz, n_ag, 5, dtype=torch.float32),
        act_disc=torch.zeros(bsz, n_ag, dtype=torch.int64),
        reward=torch.zeros(bsz, dtype=torch.float32),
        terminated=torch.zeros(bsz, dtype=torch.float32),
    )
    alpha_before = float(torch.exp(m_scaled.log_alpha_c).item())
    out = m_scaled.update(batch)
    alpha_after = float(out['alpha_c'].item())
    ent_c = float(out['entropy_c'].item())
    assert math.isfinite(ent_c) and ent_c > -5.0, f"Unexpected infeasible entropy_c={ent_c}"
    assert alpha_after <= alpha_before + 1e-6, f"alpha_c should not explode upward on feasible entropy: {alpha_before} -> {alpha_after}"



def test_transition_invalid_tensor_and_validation():
    import pytest
    from baselines_clean.transition_validation_v415 import (
        transition_invalid_tensor,
        validate_training_transition,
    )

    obs = torch.zeros((4, 6, 8), dtype=torch.float32)
    act = torch.zeros((4, 6, 5), dtype=torch.float32)
    nxt = torch.zeros((4, 6, 8), dtype=torch.float32)
    rew = torch.zeros((4,), dtype=torch.float32)
    info = {'overflow': torch.zeros((4,), dtype=torch.int32), 'reset_obs': obs.clone()}

    flag = transition_invalid_tensor(obs, act, nxt, rew, info)
    assert isinstance(flag, torch.Tensor) and flag.dtype == torch.bool and not bool(flag)
    validate_training_transition(obs, act, nxt, rew, info)

    info_ov = {'overflow': torch.tensor([0, 1, 0, 0], dtype=torch.int32), 'reset_obs': obs.clone()}
    assert bool(transition_invalid_tensor(obs, act, nxt, rew, info_ov))
    with pytest.raises(RuntimeError, match='Invalid training transition'):
        validate_training_transition(obs, act, nxt, rew, info_ov)

    bad_rew = rew.clone()
    bad_rew[2] = float('nan')
    assert bool(transition_invalid_tensor(obs, act, nxt, bad_rew, info))
