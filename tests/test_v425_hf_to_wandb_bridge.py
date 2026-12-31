from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb
from scripts.sync_hf_to_wandb_v425 import extract_scalar_series, push_scalars_to_wandb


class _FakeRun:
    def __init__(self, run_id: str = 'fake1234'):
        self.id = run_id
        self.url = f'https://wandb.ai/test/proj/runs/{run_id}'
        self.logged: list[dict] = []
        self.summary: dict = {}
        class _Cfg(dict):
            def update(self, d, **kw): super().update(d)
        self.config = _Cfg()
        self.defined: list[tuple] = []
        self.finished = False

    def define_metric(self, name, **kwargs):
        self.defined.append((name, kwargs))

    def log(self, payload):
        self.logged.append(dict(payload))

    def finish(self):
        self.finished = True


class _FakeWandb:
    def __init__(self, fail_init: bool = False):
        self.fail_init = fail_init
        self.runs: list[_FakeRun] = []

    def Settings(self, **kwargs):
        return SimpleNamespace(**kwargs)

    def init(self, **kwargs):
        if self.fail_init:
            raise RuntimeError('403 Forbidden from GCP LB')
        r = _FakeRun(kwargs.get('id') or 'fake1234')
        r.kwargs = dict(kwargs)
        self.runs.append(r)
        return r


def test_spool_scalars_preserves_test_scalars_when_histograms_present(tmp_path: Path):
    fake_wb = _FakeWandb(fail_init=True)
    rep = ThreeSectionWandb(
        tmp_path,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        seed=44,
        mode='online',
        wandb_module=fake_wb,
    )
    rep.emit_test({
        'Test/best_actor_step': 60,
        'Test/episode_return': 450.5,
        'Test/episode_return_distribution': object(),
    })
    spool = tmp_path / 'wandb_pending_scalars.jsonl'
    assert spool.is_file()
    rows = [json.loads(line) for line in spool.read_text(encoding='utf8').splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]['Test/best_actor_step'] == 60
    assert rows[0]['Test/episode_return'] == 450.5
    assert 'Test/episode_return_distribution' not in rows[0]


def test_extract_and_push_scalar_only_bridge(tmp_path: Path):
    train_dir = tmp_path / 'train'
    eval_dir = tmp_path / 'eval'
    train_dir.mkdir()
    eval_dir.mkdir()

    (train_dir / 'v424_runtime_contract.json').write_text(
        json.dumps({'algo': 'matd3', 'num_envs': 64, 'horizon': 200}), encoding='utf8'
    )
    (train_dir / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {'Training/vector_step': 10, 'Training/critic_loss': 0.25, 'Training/actor_loss': -0.5, 'Training/note': 'ignore_str'}}) + '\n',
        encoding='utf8',
    )
    (eval_dir / 'validation_snapshots.jsonl').write_text(
        json.dumps({'vector_step': 10, 'metrics': {'mean_episode_return': 200.0, 'full15_success_rate': 0.25}}) + '\n',
        encoding='utf8',
    )
    (eval_dir / 'best_validation.json').write_text(
        json.dumps({'best_actor_step': 10, 'best_actor_sha256': 'abc'}), encoding='utf8'
    )
    (eval_dir / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': 8, 'metrics': {'mean_episode_return': 250.0, 'episode_records': []}}),
        encoding='utf8',
    )

    series = extract_scalar_series(train_dir, eval_dir)
    assert len(series['training']) == 1
    assert 'Training/note' not in series['training'][0]
    assert len(series['evaluation']) == 1
    assert series['test'] is not None
    assert series['test']['Test/episode_return'] == 250.0

    fake_wb = _FakeWandb(fail_init=False)
    state_file = tmp_path / 'bridge_state.json'
    res = push_scalars_to_wandb(
        series,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        run_name='test-bridge',
        state_file=state_file,
        wandb_module=fake_wb,
    )
    assert res['status'] == 'SYNC_DONE'
    assert res['scalar_only'] is True
    assert len(fake_wb.runs) == 1
    run = fake_wb.runs[0]
    assert run.finished is True
    assert len(run.logged) == 3
    for payload in run.logged:
        assert all(isinstance(v, float) for v in payload.values())

    # Second call with identical series must be a zero-API-call no-op (prevents duplicate zigzag points).
    res2 = push_scalars_to_wandb(
        series,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        run_name='test-bridge',
        state_file=state_file,
        wandb_module=fake_wb,
    )
    assert res2['status'] == 'NO_NEW_POINTS'
    assert len(fake_wb.runs) == 1
def test_wandb_plots_filter_out_noisy_diagnostics_while_keeping_core_kpis(tmp_path: Path):
    fake_wb = _FakeWandb(fail_init=False)
    rep = ThreeSectionWandb(
        tmp_path,
        project='uav_v425_baselines',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        seed=44,
        mode='online',
        wandb_module=fake_wb,
    )
    rep.emit_training({
        'Training/vector_step': 10,
        'Training/episode_return': 123.0,
        'Training/critic_loss': 0.5,
        'Training/q1_mean': 9.9,
        'Training/replay_boundary_ptr': 42.0,
        'Training/matured_cohort_episodes': 10.0,
    })
    rep.emit_evaluation([{
        'Evaluation/vector_step': 10,
        'Evaluation/episode_return': 200.0,
        'Evaluation/gcs_confirmed_targets': 12.0,
        'Evaluation/matured_cohort_episodes': 100.0,
        'Evaluation/sum_env_energy_j': 5000.0,
    }])
    rep.emit_test({
        'Test/best_actor_step': 10,
        'Test/heldout_episodes': 1000.0,
        'Test/episode_return': 250.0,
        'Test/episode_return_distribution': object(),
        'Test/e2e_delay_distribution': object(),
        'Test/matured_cohort_episodes': 1000.0,
    })
    rep.close()
    logged = fake_wb.runs[0].logged
    assert len(logged) == 3
    assert 'Training/critic_loss' in logged[0] and 'Training/episode_return' in logged[0]
    assert 'Training/q1_mean' not in logged[0] and 'Training/replay_boundary_ptr' not in logged[0]
    assert 'Evaluation/episode_return' in logged[1] and 'Evaluation/sum_env_energy_j' not in logged[1]
    assert logged[2]['Test/episode_return'] == 250.0
    assert 'Test/episode_return_distribution' not in logged[2] and 'Test/matured_cohort_episodes' not in fake_wb.runs[0].summary


def test_wandb_run_name_kaggle_account_and_cumulative_runtime(tmp_path: Path, monkeypatch):
    monkeypatch.delenv('WANDB_RUN_NAME', raising=False)
    monkeypatch.setenv('KAGGLE_ACCOUNT', 'acc2')
    fake_wb = _FakeWandb(fail_init=False)
    rep = ThreeSectionWandb(
        tmp_path,
        project='uav_v425_baselines',
        entity='truongdaoanhduy-uit',
        algo='masac',
        seed=44,
        mode='online',
        wandb_module=fake_wb,
    )
    assert rep.data['run_name'].startswith('MASAC-acc2-')
    assert len(rep.data['run_name']) <= 22
    assert rep.data['kaggle_account'] == 'acc2'
    assert fake_wb.runs[0].kwargs['name'] == rep.data['run_name']
    assert fake_wb.runs[0].kwargs['config']['kaggle_account'] == 'acc2'
    rep.set_num_param(11233550)
    rep.emit_training({'Training/vector_step': 5, 'Training/episode_return': 12.0})
    rep.close()
    cfg = fake_wb.runs[0].config
    assert cfg['kaggle_account'] == 'acc2' and 'kaggle_account' not in fake_wb.runs[0].summary
    assert 'runtime_s' not in cfg and 'runtime_min' not in cfg
    assert cfg['num_param'] == 11233550
    assert 'max_gpu0_vram_gb' in cfg and 'max_gpu1_vram_gb' in cfg
    defined = dict(fake_wb.runs[0].defined)
    assert defined['Training/*']['summary'] == 'none'
    assert defined['Evaluation/*']['summary'] == 'none'
    assert defined['Test/episode_return']['summary'] == 'last' and 'Test/cdf_*' not in defined

    # Local fallback without KAGGLE_ACCOUNT produces short readable H200 name.
    monkeypatch.delenv('KAGGLE_ACCOUNT', raising=False)
    monkeypatch.delenv('KAGGLE_USERNAME', raising=False)
    fake_local = _FakeWandb(fail_init=False)
    rep_local = ThreeSectionWandb(
        tmp_path / 'local_run',
        project='uav_v425_baselines',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        seed=44,
        mode='online',
        wandb_module=fake_local,
    )
    assert rep_local.data['run_name'].startswith('MATD3-S44-')
    assert rep_local.data['kaggle_account'] == 'local'
    rep_local.close()


def test_stale_eval_dir_rejected_on_actor_sha_or_contract_mismatch(tmp_path: Path):
    train_dir = tmp_path / 'train'
    eval_dir = tmp_path / 'eval'
    pre_dir = train_dir / 'precomputed_val_v425'
    pre_dir.mkdir(parents=True)
    eval_dir.mkdir()

    (train_dir / 'v424_runtime_contract.json').write_text(
        json.dumps({'algo': 'matd3', 'num_envs': 1024, 'world_contract': {'source_digest': 'aaaa1111bbbb2222', 'params': {'horizon': 200}}}),
        encoding='utf8',
    )
    (pre_dir / 'validation_step00000000.json').write_text(
        json.dumps({'vector_step': 0, 'actor_sha256': 'fresh_sha_111111', 'metrics': {'mean_episode_return': -49014.4}}),
        encoding='utf8',
    )
    (eval_dir / 'v424_runtime_contract.json').write_text(
        json.dumps({'algo': 'matd3', 'num_envs': 1024, 'world_contract': {'source_digest': 'stale9999dead8888'}}),
        encoding='utf8',
    )
    (eval_dir / 'validation_snapshots.jsonl').write_text(
        json.dumps({'vector_step': 0, 'actor_sha256': 'stale_sha_999999', 'metrics': {'mean_episode_return': -20000.0}}) + '\n',
        encoding='utf8',
    )
    (eval_dir / 'best_validation.json').write_text(
        json.dumps({'best_actor_step': 0, 'best_actor_sha256': 'stale_sha_999999'}), encoding='utf8'
    )
    (eval_dir / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': 4000, 'metrics': {'mean_episode_return': -1000.0, 'episode_records': []}}),
        encoding='utf8',
    )

    series = extract_scalar_series(train_dir, eval_dir)
    assert series['meta']['skipped_stale_eval_dir'] is True
    assert 'source_digest mismatch' in series['meta']['eval_mismatch_reason']
    assert len(series['evaluation']) == 1
    assert series['evaluation'][0]['Evaluation/episode_return'] == -49014.4
    assert series['test'] is None

    # Same source_digest but mismatched actor_sha256 must also reject stale eval_dir.
    (eval_dir / 'v424_runtime_contract.json').write_text(
        json.dumps({'algo': 'matd3', 'num_envs': 1024, 'world_contract': {'source_digest': 'aaaa1111bbbb2222', 'params': {'horizon': 200}}}),
        encoding='utf8',
    )
    series2 = extract_scalar_series(train_dir, eval_dir)
    assert series2['meta']['skipped_stale_eval_dir'] is True
    assert 'actor_sha256 mismatch' in series2['meta']['eval_mismatch_reason']
    assert series2['evaluation'][0]['Evaluation/episode_return'] == -49014.4
    assert series2['test'] is None



def test_live_and_bridge_only_publish_two_network_metrics_per_phase(tmp_path):
    tasks = {'episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum', 'safety_violations'}
    curves = {'gcs_payload_pct', 'comm_cost_kbit_per_target'}
    test_qos = {'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms', 'e2e_delay_ms_p95', 'avg_hops'}
    quality = {'gcs_matured_pdr_pct', 'ss_gcs_pdr_pct', 'gcs_e2e_delay_ms', 'avg_hops'}
    losses = {'actor_loss', 'critic_loss'}
    def point(section, keys):
        axis = 'best_actor_step' if section == 'Test' else 'vector_step'
        return {section + '/' + key: 1.0 for key in keys | tasks | {axis}}
    raw = curves | quality | {'direct_ack_phy_fail_pct', 'gcs_payload_bps', 'info_bandwidth_eff', 'recon_pdr_pct'}
    train = point('Training', raw | losses)
    ev = point('Evaluation', raw)
    test = point('Test', raw | {'pdr_weighted_pct', 'e2e_delay_ms_p95', 'heldout_episodes'})
    cdf = [{'test_percentile': 50, 'Test/cdf_pdr_pct': 97.0}]
    live, bridge = _FakeWandb(fail_init=False), _FakeWandb(fail_init=False)
    rep = ThreeSectionWandb(tmp_path, project='p', entity='e', algo='matd3', seed=44,
                            mode='online', wandb_module=live)
    assert rep.emit_training(train)
    assert rep.emit_evaluation([ev]) == 1
    assert rep.emit_test({**test, 'Test/_cdf_rows': cdf})
    rep.close()
    series = dict(meta={'horizon': 200}, training=[train], evaluation=[ev], test=test, test_cdf=cdf)
    push_scalars_to_wandb(series, project='p', entity='e', algo='matd3', run_name='mock', wandb_module=bridge)
    for wb in (live, bridge):
        run = wb.runs[0]
        assert [{k: v for k, v in row.items() if '/' in k} for row in run.logged] == [
            point('Training', curves | losses), point('Evaluation', curves), point('Test', curves | test_qos)]
        assert {k for k, _ in run.defined if k.startswith('Test/')} == set(point('Test', curves | test_qos))
        assert all('env_step' in row and 'training_episodes' in row for row in run.logged)
    assert series['test_cdf'] == cdf and 'Test/pdr_weighted_pct' in series['test']


def test_training_diagnostics_only_emits_new_convergence_metrics(tmp_path):
    td = tmp_path / 'train'
    td.mkdir()
    rec = {
        'schema': 'V421_TRAINING_DIAGNOSTICS_1',
        'step': 50,
        'point': {
            'Training/vector_step': 50.0,
            'Training/episode_length': 200.0,
            'Training/gcs_confirmed_targets': 15.0,
            'Training/gcs_uncertainty_sum': 160.0,
            'Training/gcs_matured_pdr_pct': 95.0,
            'Training/net_gcs_bits_events': 1500.0,
            'Training/net_gcs_arrivals_events': 1.5,
        },
    }
    (td / 'v424_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'horizon': 200}}}), encoding='utf-8')
    (td / 'training_diagnostics.jsonl').write_text(json.dumps(rec) + '\n', encoding='utf-8')
    import pytest
    series = extract_scalar_series(td, None)
    assert len(series['training']) == 1
    row = series['training'][0]
    assert row['Training/comm_cost_kbit_per_target'] == pytest.approx(20.0)
    assert row['Training/info_bandwidth_eff'] == pytest.approx(240.0 / 300.0)
    assert row['Training/recon_pdr_pct'] == pytest.approx(100.0 * 0.95 * (240.0 / 400.0))
