"""Guard against accidental claims that the frozen V336 YAML is V377's final config."""
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378


def test_effective_neighbor82_manifest_reports_critical_shadowed_fields():
    w = make_one_hop_world_v365(envs=1, seed=44,
                                hello_frame_bytes=82, neighbor82_v377=True)
    m = make_effective_manifest_v378(
        w, run_settings={'hello_frame_bytes': 82}, actor_obs_dim=90)
    s = m['resolved_semantics']
    assert m['source_yaml_matches_frozen_v336']
    assert s['routing'] == 'neighbor82_direct_one_hop_no_distance_vector'
    assert s['ds_fusion'] == 'max_by_origin_counts'
    assert not s['xue_style_aoi_decay_in_ds']
    assert not s['phy_updates_during_1_second_network_window']
    assert m['radio_dimensions_effective']['num_radios'] == 7
    differences = {r['yaml_field']: r for r in
                   m['source_yaml_values_not_equal_runtime']}
    assert differences['enable_peer_dissemination']['yaml_value'] is False
    assert differences['enable_peer_dissemination']['runtime_value'] is True
    assert differences['enable_data_mule_forwarding']['runtime_value'] is True
    assert differences['ds_fusion_mode']['yaml_value'] == 'sum'
    assert differences['ds_fusion_mode']['runtime_value'] == 'max_by_origin_counts'


def test_effective_manifest_legacy_dsdv_still_describes_legacy_truth():
    w = make_one_hop_world_v365(envs=1, seed=44,
                                hello_frame_bytes=110, neighbor82_v377=False)
    m = make_effective_manifest_v378(
        w, run_settings={'hello_frame_bytes': 110}, actor_obs_dim=90)
    assert m['resolved_semantics']['routing'].startswith('dsdv_distance_vector')
    assert m['radio_dimensions_effective']['neighbor82_v377'] is False


def test_real_onehop_training_returns_instantiated_world_manifest():
    r = run_one_hop_cpu_v365(envs=1, steps=4, batch_size=2,
             learning_starts=1, updates_per_step=1,
             hello_frame_bytes=82, neighbor82_v377=True,
             actor_obs_mode='compact90', power_mode='learned_both')
    m = r['effective_config']
    assert r['actor_obs_dim'] == m['resolved_semantics']['actor_local_obs_dim'] == 90
    assert r['hello_frame_bytes'] == m['resolved_semantics']['hello_frame_bytes'] == 82
    assert 'NO DSDV distance-vector' in r['semantics']
    assert r['training_updates'] > 0
    assert r['mac_overflow_worlds'] == 0
    assert m['world_params_effective']['zhang_max_fusion_v364'] is True
