"""Optional scientific settings must be validated before creating a world."""
import json
from pathlib import Path
import pytest
from scripts.gpu.v380_neighbor82_schema import parse_v380_neighbor82_pilot_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('key,value', [
    ('ack_power_mode', 'invented'),
    ('reward_information_mode_v393', 'invented'),
    ('accel_energy_optin_v393', 'false'),
    ('accel_energy_optin_v393', 1),
    ('reward_local_weight_v394', float('nan')),
    ('reward_local_weight_v394', True),
    ('reward_gcs_weight_v394', float('inf')),
    ('reward_gcs_weight_v394', -1.),
    ('seed', 2**31),
    ('rx_power_w', 0.),
])
def test_optional_config_rejects_invalid_values(key, value):
    raw = json.loads((ROOT/'configs/v380_neighbor82_learned_actor90.json').read_text())
    raw[key] = value
    with pytest.raises((ValueError, TypeError)):
        parse_v380_neighbor82_pilot_config(raw, power_min=.025, power_max=.5, reference_power=.1)


def test_optional_weighted_settings_retain_exact_valid_values():
    raw = json.loads((ROOT/'configs/v380_neighbor82_learned_actor90.json').read_text())
    raw.update(ack_power_mode='learned', reward_information_mode_v393='weighted_gcs_v394',
        reward_local_weight_v394=.2, reward_gcs_weight_v394=24., accel_energy_optin_v393=True)
    parsed = parse_v380_neighbor82_pilot_config(raw, power_min=.025, power_max=.5, reference_power=.1)
    for key in ['ack_power_mode', 'reward_information_mode_v393', 'reward_local_weight_v394',
                'reward_gcs_weight_v394', 'accel_energy_optin_v393']:
        assert parsed[key] == raw[key]
