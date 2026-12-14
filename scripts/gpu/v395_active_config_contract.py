"""Fail-closed V395 Neighbor82 science settings, without editing frozen V336 YAML.

V336 remains a source-compatibility scenario. V395 intentionally overrides
peer, routing and fusion. This separate active YAML prevents the overrides from
being invisible and makes the executed scientific contract checkable.
This is NOT yet a full single-YAML parameter loader (hence partial E-10 fix).
"""
from __future__ import annotations
from dataclasses import asdict,is_dataclass
from hashlib import sha256
from pathlib import Path
import yaml

_PATH=(Path(__file__).resolve().parents[2]/'research/zhang_xue/configs/production_v395_neighbor82_effective_contract.yaml')
_SCHEMA='V395_NEIGHBOR82_3RF_EFFECTIVE_CONTRACT_V1'
_V395_PROFILE_FIELDS={
 'routing_profile','neighbor82_v377','enable_peer','enable_data_mule',
 'decentralized_peer_select','obs_schema_v2','zhang_max_fusion_v364',
 'static_raw_count','ds_aoi_eta','w_blackout_aoi_v395',
 'enforce_xue_blackout_c3_v395','r_tp','w_aoi','r_fp','fp_hold',
 'hello_power_control_v337','data_power_control_v343',
 'source_dynamic_phy_v330','uav_alt_m','gcs_z_m','obstacle_model',
 'swept_penalty_optin','energy_full_step_preflight',
 'zhang_reward_no_shield','zhang_force_action','v_max_mps',
 'a_max_mps2','uav_safe_distance_m','e_max_j',
 'rect_building_height_m',
}
_V395_PROFILE_FIELDS.update({'gcs_rf_antenna_height_m', 'confirm_th', 'gcs_x_m', 'continuous_aoi_penalty_w', 'pd', 'pf', 'num_targets', 'rectangular_buildings', 'num_buildings', 'dt_s', 'ds_mf', 'blackout_radius_min_m', 'gcs_target_exclusion_m', 'zhang_padding_margin_m', 'sensor_revisit_cooldown_steps', 'random_geometry', 'launch_radius_m', 'lambda_b', 'blackout_shape_id', 'ds_uncertainty_ceiling', 'w_blocked_motion', 'num_blackouts', 'w_loc_team', 'zhang_require_truth_v395', 'scene_v240', 'blackout_radius_max_m', 'gcs_y_m', 'ds_me', 'fov_radius_m', 'exploration_reward_mode'})
_EXTRA_FIELDS={'ds_fusion_mode','learned_rf_max_w','blackout_mac_suspend_neighbor82_only','coalesce_queued_app_ack_v388'}


def load_v395_neighbor82_contract()->dict:
    raw=_PATH.read_bytes()
    cfg=yaml.safe_load(raw)
    if not isinstance(cfg,dict) or set(cfg)!={'schema','source_v336_locked','scientific'}:
        raise ValueError('V395 active scientific contract requires exact top-level keys')
    if cfg['schema']!=_SCHEMA:
        raise ValueError('V395 active scientific schema mismatch')
    sc=cfg['scientific']
    if not isinstance(sc,dict) or set(sc)!=_V395_PROFILE_FIELDS|_EXTRA_FIELDS:
        raise ValueError('V395 active scientific contract missing/unknown keys')
    if sc['ds_fusion_mode']!='zhang_max' or sc['zhang_max_fusion_v364'] is not True:
        raise ValueError('V395 active ds_fusion_mode must be zhang_max')
    if sc['ds_aoi_eta']!=0 or sc['w_blackout_aoi_v395']!=0:
        raise ValueError('V395 explicitly disables sample AoI weighting and blackout AoI reward')
    if sc['learned_rf_max_w']!=0.1:
        raise ValueError('V395 production RF max for all 3 learned heads must be 0.1W')
    if sc['blackout_mac_suspend_neighbor82_only'] is not True:
        raise ValueError('V395 Neighbor82 MAC suspend flag must be true')
    if sc['coalesce_queued_app_ack_v388'] is not True:
        raise ValueError('V418 canonical queued application ACKs must coalesce')
    from scripts.gpu.train_fullflow_v336 import SCENARIO, SCENARIO_SHA256
    if cfg['source_v336_locked'] != SCENARIO.name:
        raise ValueError('V395 frozen source filename mismatch')
    if sha256(SCENARIO.read_bytes()).hexdigest() != SCENARIO_SHA256:
        raise ValueError('V395 frozen source SHA256 mismatch')
    return cfg


def validate_v395_neighbor82_contract(params)->dict:
    if not is_dataclass(params):
        raise TypeError('V395 world params must be dataclass')
    p=asdict(params)
    if not p['neighbor82_v377']:
        raise ValueError('Not the V395 Neighbor82 active profile')
    cfg=load_v395_neighbor82_contract()
    for key in sorted(_V395_PROFILE_FIELDS):
        if key=='source_dynamic_phy_v330' and p.get(key) is True:
            # Explicit V411 moving-PHY research mode; preserve immutable V395 baseline YAML.
            if p.get('dynamic_phy_slices_v411') not in (10,20,50,100):
                raise ValueError('V411 dynamic PHY slice contract mismatch')
            continue
        if p.get(key)!=cfg['scientific'][key]:
            raise ValueError(f'V395 effective config drift at {key}: {p.get(key)!r} != {cfg["scientific"][key]!r}')
    return {
        'schema':cfg['schema'],
        'file':str(_PATH),
        'sha256':sha256(_PATH.read_bytes()).hexdigest(),
        'declared_scientific':dict(cfg['scientific']),
        'v411_dynamic_phy_optin':bool(p['source_dynamic_phy_v330']),
        'v411_dynamic_phy_slices':int(p.get('dynamic_phy_slices_v411',10)),
    }


def validate_v395_neighbor82_runtime(world)->dict:
    """Validate actual physical 100mW and map contracts, not only dataclass YAML."""
    report=validate_v395_neighbor82_contract(world.params)
    sc=report['declared_scientific']
    if not (sc['ds_fusion_mode']=='zhang_max' and
            world.params.zhang_max_fusion_v364 and world.params.static_raw_count):
        raise ValueError('V395 runtime D-S fusion contract mismatch')
    if abs(float(world.rf_max_w)-float(sc['learned_rf_max_w']))>1e-9:
        raise ValueError('V395 runtime RF action ceiling mismatch')
    if abs(float(world.maximum_rf_w)-float(sc['learned_rf_max_w']))>1e-9:
        raise ValueError('V395 runtime RF reserve ceiling mismatch')
    if sc['blackout_mac_suspend_neighbor82_only'] and (
        int(world.network.dims.neighbor82_v377)!=1 or
        not world.params.enforce_xue_blackout_c3_v395):
        raise ValueError('V395 runtime blackout contract mismatch')
    p=world.params
    if not (.025 <= float(p.ack_power_w_v373) <= .1 and
            .025 <= float(p.gcs_hello_power_w_v373) <= .1):
        raise ValueError("V405 Neighbor82 runtime 0.1W ACK/GCS power cap mismatch")
    # The V395 immutable YAML describes the locked scientific baseline.
    # Record every V401/V404 optional choice instead of silently discarding
    # effective runtime changes from checkpoint manifests.
    report['v405_executed_overrides'] = {
        k: getattr(p, k) for k in (
            'c3_gates_cognition_v401','enable_tp_unlatch',
            'zhang_once_per_cell_v387','network_information_gain_reward_v387',
            'radio_listen_energy_v345','radio_rx_power_w_v345',
            'radio_idle_power_w_v345','accel_energy_optin_v393',
            'source_multichannel','ack_power_w_v373','gcs_hello_power_w_v373',
            'num_targets','num_buildings','num_blackouts',
            'gcs_x_m','gcs_y_m','gcs_z_m','uav_alt_m',
            'ds_mf','ds_me','seed','horizon',
            'source_dynamic_phy_v330','dynamic_phy_slices_v411',
            'coalesce_queued_app_ack_v388',
        ) if hasattr(p,k)
    }
    report['runtime_verified']=True
    # V403 opt-in RF regime is not included in immutable V395 science YAML.
    # Record the measured mode to prevent accidental single-channel claims.
    report['source_multichannel']=bool(world.network.dims.source_multichannel)
    report['channel_choices']=[1,6,11] if report['source_multichannel'] else [1]
    report['learned_ack_power_v392']=bool(world._learned_ack_power_v392)
    return report
