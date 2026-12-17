"""Evaluation must preserve missing AoI and reject stale evaluator output."""
import copy
import json

import pytest
import torch

from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe, summarize_episode_rows


def test_eval_aoi_ignores_all_dead_steps_and_preserves_undefined_world():
    from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
    env = WarpOneHopZeroSyncAdapter(2, device='cpu', seed=44, horizon=2)
    env.reset(seed=44)
    original = env.step
    tick = 0
    def controlled_telemetry(*args, **kwargs):
        nonlocal tick
        output = original(*args, **kwargs)
        output[-1]['aoi'] = torch.tensor([10. if tick == 0 else 0., 0.])
        output[-1]['aoi_valid_uavs'] = torch.tensor([6 if tick == 0 else 0, 0])
        tick += 1
        return output
    env.step = controlled_telemetry
    probe = V419EvalProbe(env)
    try:
        for _ in range(2):
            env.step(torch.zeros(2,6,5), torch.zeros(2,6,dtype=torch.uint8), auto_reset=False)
        result = probe.result()
    finally:
        probe.close()
    rows = result['episode_records']
    assert rows[0]['diagnostics']['mean_step_env_aoi'] == 10.
    assert rows[1]['diagnostics']['mean_step_env_aoi'] is None
    assert result['diagnostics']['mean_step_env_aoi'] == 10.


def test_summary_uses_valid_diagnostic_values_in_every_row():
    from tests.test_v420_deferred_seed_contract import row
    rows = copy.deepcopy(row()['metrics']['episode_records'])
    rows[0]['diagnostics'] = {'mean_step_env_aoi': None}
    rows[1]['diagnostics'] = {'mean_step_env_aoi': 8., 'extra_counter': 4.}
    result = summarize_episode_rows(rows)
    assert result['diagnostics'] == {'mean_step_env_aoi': 8., 'extra_counter': 4.}


def test_evaluator_digest_covers_metric_implementation(tmp_path):
    from scripts.eval_pool8100.coordinator import evaluation_source_digest
    (tmp_path/'scripts/eval_pool8100').mkdir(parents=True)
    (tmp_path/'baselines_clean').mkdir()
    (tmp_path/'scripts/v419_deferred_val100_test1000.py').write_text('# entry\n')
    metric=tmp_path/'baselines_clean/v419_deferred_eval_metrics.py'
    metric.write_text('# original reducer\n')
    before=evaluation_source_digest(tmp_path)
    metric.write_text('# corrected reducer\n')
    assert evaluation_source_digest(tmp_path) != before


@pytest.mark.parametrize('compressed_only',[False, True])
def test_production_resume_rejects_missing_evaluator_identity(tmp_path, compressed_only):
    from tests.test_v420_deferred_seed_contract import row
    from scripts.v419_deferred_val100_test1000 import _read_completed_validation
    from baselines_clean.journal_v420 import append_records
    from baselines_clean.compressed_journal_v420 import compact_journal
    path=tmp_path/'validation.jsonl'
    append_records(path,[row()])
    if compressed_only:
        compact_journal(path,force=True)
        path.unlink()
    bank={'snapshots':[{'vector_step':0,'sha256':'a'*64}]}
    with pytest.raises(ValueError,match='evaluator implementation'):
        _read_completed_validation(path,bank,2,batch_envs=2)
