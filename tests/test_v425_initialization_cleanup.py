"""A learner/replay allocation failure must unwind the already-created world."""
import pytest


@pytest.mark.parametrize('failure', ['model', 'replay'])
def test_training_unwinds_world_after_initialization_failure(tmp_path, monkeypatch, failure):
    from scripts.presets.selected_v424 import main
    import baselines_clean.training_v424 as training
    created = []
    original = training.make_world_v424
    def factory(**kwargs):
        env = original(**kwargs)
        created.append(env)
        return env
    def fail(*args, **kwargs):
        raise RuntimeError('simulated allocation failure')
    monkeypatch.setattr(training, 'make_world_v424', factory)
    monkeypatch.setattr(training, 'build_model_v424' if failure == 'model' else
                        'build_training_buffer_v426', fail)
    with pytest.raises(RuntimeError, match='simulated allocation failure'):
        main(['train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
              '--outer-steps', '8', '--checkpoint-dir', str(tmp_path/'run')])
    assert len(created) == 1
    env = created[0]
    assert env._scenario_rule_v424.closed
    assert not hasattr(env.world, '_no_route_world_v422')
    assert env._closed_contact_rule_v421.closed
