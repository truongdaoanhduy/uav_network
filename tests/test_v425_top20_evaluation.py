"""Selection-only actors between periodic snapshots must receive paired validation."""
import json


def test_evaluation_includes_extra_training_winners_without_plotting_them(tmp_path, monkeypatch):
    import baselines_clean.training_v424 as training
    from scripts.eval_pool4000 import pipeline_v424 as pipeline
    from scripts.presets.selected_v424 import main

    effective = training.effective_args
    def short_episode(cli, config):
        args = effective(cli, config)
        args.horizon = args.eval_horizon = args.log_interval = 5
        return args
    monkeypatch.setattr(training, 'effective_args', short_episode)
    train, output = tmp_path/'train', tmp_path/'eval'
    main(['train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
          '--outer-steps', '10', '--checkpoint-dir', str(train)])
    manifest = json.loads((train/'top20_bank/manifest.json').read_text())
    assert 5 in [s['vector_step'] for s in manifest['candidates']]
    visited = []
    original = pipeline.evaluate_wave
    def record_wave(bank_dir, bank, architecture, snapshots, **kwargs):
        visited.extend((bank_dir.name, s['vector_step']) for s in snapshots)
        return original(bank_dir, bank, architecture, snapshots, **kwargs)
    monkeypatch.setattr(pipeline, 'evaluate_wave', record_wave)
    main(['evaluate', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
          '--bank-dir', str(train/'actor_bank'), '--output-dir', str(output)])
    assert ('top20_bank', 5) in visited
    receipt = json.loads((output/'complete_v424.json').read_text())
    assert receipt['extra_top20_validation_candidates'] == 1
    plotted = [json.loads(line)['vector_step'] for line in
               (output/'validation_snapshots.jsonl').read_text().splitlines()]
    assert plotted == [0, 4, 8, 10]
    extra = [json.loads(line)['vector_step'] for line in
             (output/'validation_top20_candidates.jsonl').read_text().splitlines()]
    assert extra == [5]
