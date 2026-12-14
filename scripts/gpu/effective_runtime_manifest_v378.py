"""V378: audit the resolved one-hop training flow, never infer it from YAML alone.

The V336 source YAML is frozen for scientific regression.  Later V377 pilots
intentionally override peer dissemination, data mule and DS fusion.  This
module records the *instantiated* World, not an imagined edited YAML.
Metadata-only: does not change training actions, radio, sensing or reward.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from hashlib import sha256
from pathlib import Path
import yaml
from zhang_xue.gpu.mission_v80_runtime_env_v395 import motion_ablation_snapshot_for_contract_v395

from scripts.gpu.train_fullflow_v336 import SCENARIO, SCENARIO_SHA256


def make_effective_manifest_v378(world, *, run_settings: dict, actor_obs_dim: int) -> dict:
    """Build JSON-compatible runtime provenance from actual World parameters."""
    if not is_dataclass(world.params):
        raise TypeError('Runtime world params must be a dataclass')
    p = asdict(world.params)
    raw = yaml.safe_load(Path(SCENARIO).read_text())
    if not isinstance(raw, dict):
        raise ValueError('Frozen scenario YAML must contain a mapping')

    neighbor = bool(world.network.dims.neighbor82_v377)
    if neighbor != bool(p['neighbor82_v377']):
        raise RuntimeError('World routing flag disagrees with actual network dimensions')
    requested_hello = run_settings['hello_frame_bytes']
    if neighbor != (requested_hello == 82):
        raise RuntimeError('Neighbor82/HELLO bytes inconsistent with executed configuration')

    flags = (
        ('enable_peer_dissemination', 'enable_peer', bool(p['enable_peer'])),
        ('enable_data_mule_forwarding', 'enable_data_mule', bool(p['enable_data_mule'])),
        ('ds_fusion_mode', 'zhang_max_fusion_v364',
         'max_by_origin_counts' if p['zhang_max_fusion_v364'] else 'sum_by_origin_counts'),
        ('obs_schema_v2', 'obs_schema_v2', bool(p['obs_schema_v2'])),
    )
    discrepancies = []
    for source_field, runtime_field, effective in flags:
        original = raw.get(source_field)
        comparable = ('sum_by_origin_counts' if original == 'sum'
                      else 'max_by_origin_counts' if original in ('max','zhang_max')
                      else original)
        if comparable != effective:
            discrepancies.append({
                'yaml_field': source_field, 'yaml_value': original,
                'runtime_field': runtime_field, 'runtime_value': effective,
                'intent': 'V377 opt-in world override; the YAML is frozen, not the final config',
            })

    source_hash = sha256(Path(SCENARIO).read_bytes()).hexdigest()
    if neighbor:
        from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_runtime
        active_science = validate_v395_neighbor82_runtime(world)
    else:
        active_science = None
    return {
        'active_v395_neighbor82_contract': active_science,
        'schema': 'V378_VERIFIED_RUNTIME_CONFIG_V1',
        'source_yaml': str(SCENARIO),
        'source_yaml_sha256': source_hash,
        'source_yaml_matches_frozen_v336': source_hash == SCENARIO_SHA256,
        'source_yaml_values_not_equal_runtime': discrepancies,
        'resolved_semantics': {
            'routing': ('neighbor82_direct_one_hop_no_distance_vector' if neighbor
                        else 'dsdv_distance_vector_with_direct_actor_recipient'),
            'routing_profile_runtime': p['routing_profile'],
            'mac_ack_compatibility_mode': 'source_mode_2',
            'actor_selects_immediate_receiver': True,
            'data_mule_enabled': bool(p['enable_data_mule']),
            'peer_dissemination_enabled': bool(p['enable_peer']),
            'ds_fusion': ('max_by_origin_counts' if p['zhang_max_fusion_v364']
                          else 'sum_by_origin_counts'),
            'xue_style_aoi_decay_in_ds': bool(
                not p['static_raw_count'] and float(p['ds_aoi_eta']) > 0),
            'phy_updates_during_1_second_network_window': bool(p['source_dynamic_phy_v330']),
            'hello_frame_bytes': int(requested_hello),
            'actor_local_obs_dim': int(actor_obs_dim),
            'world_device': p['device'],
            'motion_ablation_env':motion_ablation_snapshot_for_contract_v395(world),
        },
        'run_settings': dict(run_settings),
        'world_params_effective': p,
        'radio_dimensions_effective': {
            'num_uavs': int(world.network.dims.n_uav),
            'num_radios': int(world.network.dims.n_radio),
            'route_mode_legacy_code': int(world.network.dims.route_mode),
            'neighbor82_v377': neighbor,
            'enable_peer_telemetry': bool(world.network.dims.enable_peer_telemetry),
            'enable_data_mule': bool(world.network.dims.enable_data_mule),
            'hello_power_control':bool(world.network.dims.hello_power_control),
            'data_power_control':bool(world.network.dims.data_power_control),
            'radio_listen_energy':bool(world.network.dims.radio_listen_energy),
            'ack_tx_power_w':float(world.network.dims.ack_tx_power_w),
            'ack_power_control_v392':bool(world.network.dims.ack_power_control_v392),
            'dsdv_app_ack_priority_v388':bool(p['dsdv_app_ack_priority_v388']),
            'coalesce_queued_app_ack_v388':bool(p['coalesce_queued_app_ack_v388']),
        },
        'read_me': ('Only resolved_semantics/world_params_effective describe the run. '
                    'Do not edit the frozen V336 YAML to match V377 overrides. '
                    'This manifest is metadata, not proof of PHY parity or RL convergence.'),
    }
