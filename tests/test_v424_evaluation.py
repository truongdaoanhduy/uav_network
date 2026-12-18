import json
import pytest


@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_real_smoke_bank_validation_selection_and_heldout_test(tmp_path, algo):
    from scripts.presets.selected_v424 import main
    training = tmp_path/'train'; output = tmp_path/'eval'
    main(['train', '--algo', algo, '--profile', 'smoke', '--device', 'cpu',
          '--outer-steps', '8', '--checkpoint-dir', str(training)])
    main(['evaluate', '--algo', algo, '--profile', 'smoke', '--device', 'cpu',
          '--bank-dir', str(training/'actor_bank'), '--output-dir', str(output)])
    result = json.loads((output/'complete_v424.json').read_text())
    assert result['validation_snapshots'] == 3
    assert result['validation_episodes_per_snapshot'] == 4
    assert result['test_episodes'] == 8
    test = json.loads((output/'heldout_test.json').read_text())
    rows = test['metrics']['episode_records']
    assert len(rows) == 8 and len({r['eval_seed'] for r in rows}) == 8
    assert all(r['eval_seed'] >= 2000000044 for r in rows)
    assert result['batchnorm_buffers_unchanged'] is True
    # A completed evaluation is idempotent and never overwrites existing metrics.
    before = (output/'heldout_test.json').read_bytes()
    main(['evaluate', '--algo', algo, '--profile', 'smoke', '--device', 'cpu',
          '--bank-dir', str(training/'actor_bank'), '--output-dir', str(output)])
    assert (output/'heldout_test.json').read_bytes() == before
