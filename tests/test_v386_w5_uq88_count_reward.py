"""W5-C02: DS reward must interpret UQ8.8 sample as one count, not 256."""
from dataclasses import replace
import warp as wp
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345, RadioListenWorldV345
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288


def test_uq88_stored_256_represents_one_evidence_not_256_observations():
    w = make_radio_energy_world_v345(envs=1, enabled=True, idle_power_w=.2, rx_power_w=.25)
    w = RadioListenWorldV345(
        replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False, ds_aoi_eta=0.02)
    )
    s = w.network.state
    wp.to_torch(s.ledger_pos)[0, 6, 0, 78] = 256
    wp.to_torch(s.ledger_neg)[0, 6, 0, 78] = 0
    wp.to_torch(s.ledger_gen)[0, 6, 0, 78] = 0
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0]) == 0
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0]) == 0.0
    assert 0. < float(w.buffers['v288_cognitive_bonus'].numpy()[0]) < 30.0


def test_uq88_stored_256_represents_one_evidence_legacy_uav_fusion():
    w = make_radio_energy_world_v345(envs=1, enabled=True, idle_power_w=.2, rx_power_w=.25)
    w = RadioListenWorldV345(
        replace(
            w.params,
            static_raw_count=False,
            zhang_max_fusion_v364=False,
            ds_aoi_eta=0.02,
            enforce_xue_blackout_c3_v395=False,
        )
    )
    s = w.network.state
    wp.to_torch(s.ledger_pos)[0, 0, 0, 78] = 256
    wp.to_torch(s.ledger_neg)[0, 0, 0, 78] = 0
    wp.to_torch(s.ledger_gen)[0, 0, 0, 78] = 0
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0]) == 0
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0]) == 0.0
    assert 0. < float(w.buffers['v288_cognitive_bonus'].numpy()[0]) < 30.0
