"""A sequential child wave preserves metrics and releases its process before return."""
import json
import os
import pytest


@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_child_wave_matches_direct_eval_without_changing_seed_cases(tmp_path, algo):
    from scripts.presets.selected_v424 import main
    from baselines_clean.v419_actor_bank import read_bank
    from scripts.eval_pool4000.worker_v424 import evaluate_wave
    from scripts.eval_pool4000.wave_process_v425 import evaluate_wave_isolated
    train = tmp_path/'train'
    main(['train', '--algo', algo, '--profile', 'smoke', '--device', 'cpu',
          '--outer-steps', '8', '--checkpoint-dir', str(train)])
    bank_dir = train/'actor_bank'
    bank = read_bank(bank_dir)
    architecture = json.loads((bank_dir/'architecture_v424.json').read_text())
    kwargs = dict(device='cpu', episodes=4, seed=1_000_000_044, smoke=True, e_max_j=220000.)
    direct = evaluate_wave(bank_dir, bank, architecture, bank['snapshots'], **kwargs)
    isolated = evaluate_wave_isolated(bank_dir, bank, architecture, bank['snapshots'], **kwargs)
    assert isolated == direct
    outputs = list((train/'evaluation_workers_v425').glob('*/result.json'))
    assert len(outputs) == 1
    result = json.loads(outputs[0].read_text())
    assert result['worker_pid'] != os.getpid()
    assert result['cuda_process_exits_after_wave'] is True
