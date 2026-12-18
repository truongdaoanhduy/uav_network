import json
import pytest


def test_production_plan_keeps_owner_budgets_and_accepts_cuda(tmp_path, capsys):
    from scripts.presets.selected_v424 import main
    assert main(['train', '--algo', 'matd3', '--device', 'cuda:0',
        '--outer-steps', '8', '--checkpoint-dir', str(tmp_path/'run'), '--dry-run']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['baseline']['train_envs'] == 1024
    assert result['baseline']['replay_capacity'] == 1000000
    assert result['baseline']['boundary_mode'] == 'hard'
    assert result['baseline']['ds_fusion_mode'] == 'zhang_max'
    assert result['baseline']['e_max_j'] == 220000.
    assert result['reduced_smoke'] is False


def test_production_refuses_silent_cpu_budget_reduction(tmp_path):
    from scripts.presets.selected_v424 import main
    with pytest.raises(SystemExit):
        main(['train', '--algo', 'matd3', '--device', 'cpu', '--outer-steps', '8',
              '--checkpoint-dir', str(tmp_path/'run')])


@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_explicit_cpu_smoke_trains_real_world_and_saves_versioned_bank(tmp_path, algo):
    import torch
    from scripts.presets.selected_v424 import main
    output = tmp_path/algo
    main(['train', '--algo', algo, '--device', 'cpu', '--profile', 'smoke',
          '--outer-steps', '8', '--checkpoint-dir', str(output), '--save-full-checkpoint'])
    report = json.loads((output/'complete_v424.json').read_text())
    assert report['total_updates'] == 16
    assert report['reduced_smoke'] is True
    assert report['boundary_mode'] == 'hard'
    bank = json.loads((output/'actor_bank/manifest.json').read_text())
    assert [x['vector_step'] for x in bank['snapshots']] == [0, 4, 8]
    arch = json.loads((output/'actor_bank/architecture_v424.json').read_text())
    assert arch['model_config']['hidden_norm'] == 'batchnorm'
    checkpoint = torch.load(output/'session.pt', map_location='cpu', weights_only=False)
    assert checkpoint['step'] == 8 and checkpoint['total_updates'] == 16
    assert checkpoint['env_state']['world_state']['data']['v424_scenario_contract']['ds_fusion_mode'] == 'zhang_max'
