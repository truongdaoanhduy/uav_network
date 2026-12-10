"""D1-C02: Explicit transition warmup without reinterpreting legacy vector steps."""
import inspect
import pytest

from scripts.gpu.warmup_units_v380 import resolve_learning_starts_v380
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
from scripts.gpu.hello_data_experiment_v338 import train_with_real_data


def test_warmup_resolver_preserves_legacy_but_has_explicit_transition_unit():
    assert resolve_learning_starts_v380(learning_starts=None, learning_starts_transitions=None, legacy_default=2) == (2, None)
    assert resolve_learning_starts_v380(learning_starts=3, learning_starts_transitions=None, legacy_default=2) == (3, None)
    assert resolve_learning_starts_v380(learning_starts=None, learning_starts_transitions=16, legacy_default=2) == (None, 16)
    for wrong in (-1, 3.0, True):
        with pytest.raises(ValueError):
            resolve_learning_starts_v380(learning_starts=None, learning_starts_transitions=wrong, legacy_default=2)
    with pytest.raises(ValueError, match='either'):
        resolve_learning_starts_v380(learning_starts=2, learning_starts_transitions=16, legacy_default=2)


def test_all_three_pilot_runners_accept_explicit_transitions():
    for fn in (run_one_hop_cpu_v365, run_joint_radio_cpu_v345, train_with_real_data):
        assert 'learning_starts_transitions' in inspect.signature(fn).parameters


def test_v379_transition_warmup_consistent_across_vectorization():
    base = dict(seed=44, batch_size=8, updates_per_step=1,
                hello_frame_bytes=82, neighbor82_v377=True,
                actor_obs_mode='compact90', power_mode='learned_both',
                learning_starts_transitions=16)
    a = run_one_hop_cpu_v365(envs=4, steps=7, **base)
    b = run_one_hop_cpu_v365(envs=8, steps=5, **base)
    assert a['training_updates'] == 4
    assert b['training_updates'] == 4
    assert a['effective_config']['run_settings']['learning_starts_transitions'] == 16
    assert b['effective_config']['run_settings']['learning_starts_transitions'] == 16


def test_legacy_warmup_keeps_original_step_count():
    r = run_one_hop_cpu_v365(envs=4, steps=6, seed=44, batch_size=4,
                             learning_starts=2, updates_per_step=1,
                             hello_frame_bytes=82, neighbor82_v377=True,
                             actor_obs_mode='compact90', power_mode='learned_both')
    assert r['training_updates'] == 4
    assert r['effective_config']['run_settings']['learning_starts_unit'] == 'vector_steps_legacy'


def test_v345_explicit_transitions_trigger_at_collected_count():
    rec = run_joint_radio_cpu_v345(envs=2,steps=5,seed=44,batch_size=2,
        learning_starts_transitions=4,updates_per_step=1,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert rec['training_updates'] == 4


def test_v338_explicit_transitions_trigger_at_collected_count():
    rec = train_with_real_data(envs=2,steps=5,seed=44,batch_size=2,
        learning_starts_transitions=4,updates_per_step=1,
        motion_mode='stationary')
    assert rec['training_updates'] == 4


def test_impossible_explicit_transition_warmup_rejected_before_world_init():
    with pytest.raises(ValueError, match='exceeds the number'):
        run_one_hop_cpu_v365(envs=2,steps=5,
            learning_starts_transitions=4096)
    with pytest.raises(ValueError, match='exceeds the number'):
        run_joint_radio_cpu_v345(envs=2,steps=5,
            radio_idle_power_w=.2,radio_rx_power_w=.25,
            learning_starts_transitions=4096)
    with pytest.raises(ValueError, match='exceeds the number'):
        train_with_real_data(envs=2,steps=5,
            learning_starts_transitions=4096)
