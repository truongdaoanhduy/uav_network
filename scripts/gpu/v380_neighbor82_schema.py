"""D1-C04 strict Neighbor82 JSON profile, leaving frozen V365-V371 unchanged."""
from __future__ import annotations
import math

SCHEMA = 'V380_NEIGHBOR82_ONE_HOP_V1'
REQUIRED = {
    'schema','enabled','envs','steps','seed','batch_size',
    'learning_starts_transitions','updates_per_step','epsilon',
    'idle_power_w','rx_power_w','power_mode','power_min_w','power_max_w',
    'reference_power_w','hello_interval_seconds','routing_control_plane',
    'app_relay_semantics','hello_frame_bytes','neighbor82_v377',
    'actor_obs_mode','peer_observation_mode','max_learned_power_w',
    'fixed_hello_w_override','ack_power_w','gcs_hello_power_w',
    'max_events_per_step','prune_fixed_power_obs_v376',
}
OPTIONAL = {'replay_capacity','dsdv_app_ack_priority_v388','coalesce_queued_app_ack_v388',
            'ack_power_mode','reward_information_mode_v393','reward_local_weight_v394',
            'reward_gcs_weight_v394','accel_energy_optin_v393','world_device'}
EXPORTED = {
    'envs','steps','seed','batch_size','learning_starts_transitions',
    'updates_per_step','epsilon','idle_power_w','rx_power_w','power_mode',
    'hello_frame_bytes','neighbor82_v377','actor_obs_mode',
    'peer_observation_mode','max_learned_power_w','fixed_hello_w_override',
    'ack_power_w','gcs_hello_power_w','max_events_per_step',
    'prune_fixed_power_obs_v376',
}
RELAY = 'copy original DS provenance at receiver and wait for its later new Actor decision'
ROUTING = 'neighbor82_direct_one_hop_no_dsdv'
MODES = ('learned_both','fixed_hello_learn_data','fixed_both_learn_route','fixed_100mw')


def _finite_number(value: object, field: str, *, low: float, high: float) -> float:
    if type(value) not in (float,int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'V380 {field} must be a finite number in [{low},{high}]')
    return float(value)


def parse_v380_neighbor82_pilot_config(raw: dict, *, power_min: float,
                                        power_max: float,
                                        reference_power: float) -> dict:
    """Reject incompatible or mistyped scientific settings before World reset."""
    if not isinstance(raw,dict):
        raise ValueError('V380 config must be a JSON object')
    if raw.get('schema')!=SCHEMA:
        raise ValueError('Unexpected V380 Neighbor82 schema')
    extra=sorted(set(raw)-REQUIRED-OPTIONAL)
    missing=sorted(REQUIRED-set(raw))
    if extra or missing:
        raise ValueError(f'Unknown or missing V380 Neighbor82 fields: extra={extra}, missing={missing}')
    if raw['enabled'] is not True:
        raise ValueError('V380 Neighbor82 config is disabled')
    for key in ('envs','steps','seed','batch_size','learning_starts_transitions',
                'updates_per_step','max_events_per_step'):
        if type(raw[key]) is not int:
            raise ValueError(f'V380 {key} must be int, not bool or string')
    if not (1 <= raw['envs'] <= 1024 and 1 <= raw['steps']
            and 0 <= raw['seed'] <= 2**31-1 and raw['batch_size'] >= 1
            and raw['learning_starts_transitions'] >= 0
            and 0 <= raw['updates_per_step'] <= 100
            and 4096 <= raw['max_events_per_step'] <= 32768):
        raise ValueError('V380 Neighbor82 bounded training settings invalid')
    if (raw['updates_per_step'] > 0 and
            raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
        raise ValueError('V380 warmup exceeds available transitions')
    if raw['power_mode'] not in MODES:
        raise ValueError('V380 power_mode unsupported')
    if raw['power_mode']=='fixed_100mw' and raw['updates_per_step']!=0:
        raise ValueError('Fixed reference is evaluation-only')
    for key,expected in (('power_min_w',power_min),('power_max_w',power_max),
                         ('reference_power_w',reference_power),
                         ('hello_interval_seconds',0.5),
                         ('max_learned_power_w',0.1),
                         ('ack_power_w',0.1),
                         ('gcs_hello_power_w',0.1)):
        if type(raw[key]) not in (int,float) or raw[key]!=expected:
            raise ValueError(f'V380 {key} must equal {expected}')
    if (raw['routing_control_plane']!=ROUTING
        or raw['app_relay_semantics']!=RELAY
        or type(raw['neighbor82_v377']) is not bool
        or raw['neighbor82_v377'] is not True
        or type(raw['hello_frame_bytes']) is not int
        or raw['hello_frame_bytes']!=82):
        raise ValueError('V380 Neighbor82 must use direct one-hop HELLO82, not DSDV')
    if (raw['actor_obs_mode']!='compact90'
        or raw['peer_observation_mode'] not in ('auto','decoded')
        or type(raw['prune_fixed_power_obs_v376']) is not bool):
        raise ValueError('V380 Actor must use decoded HELLO82 compact90 with valid pruning flag')
    expected_pruning = raw['power_mode'] in ('fixed_hello_learn_data',
                                            'fixed_both_learn_route')
    if raw['prune_fixed_power_obs_v376']!=expected_pruning:
        raise ValueError('V380 Actor observation pruning must match fixed power heads')
    if raw['fixed_hello_w_override'] is not None:
        _finite_number(raw['fixed_hello_w_override'],'fixed_hello_w_override',
                       low=reference_power,high=reference_power)
        if raw['power_mode']!='fixed_hello_learn_data':
            raise ValueError('V380 fixed_hello_w_override only applies to fixed HELLO')
    for key,lo,hi in (('epsilon',0,1),('idle_power_w',0,10),('rx_power_w',0,10)):
        _finite_number(raw[key],key,low=lo,high=hi)
    if raw['rx_power_w'] < raw['idle_power_w']:
        raise ValueError('RX power must be at least idle power')
    parsed={key:raw[key] for key in EXPORTED}
    if 'replay_capacity' in raw:
        if type(raw['replay_capacity']) is not int or raw['replay_capacity']<1:
            raise ValueError('replay_capacity must be a positive integer')
        parsed['replay_capacity']=raw['replay_capacity']
    if 'dsdv_app_ack_priority_v388' in raw:
        if type(raw['dsdv_app_ack_priority_v388']) is not bool:raise ValueError('dsdv_app_ack_priority_v388 must be bool')
        parsed['dsdv_app_ack_priority_v388']=raw['dsdv_app_ack_priority_v388']
    if 'coalesce_queued_app_ack_v388' in raw:
        if type(raw['coalesce_queued_app_ack_v388']) is not bool:raise ValueError('coalesce_queued_app_ack_v388 must be bool')
        parsed['coalesce_queued_app_ack_v388']=raw['coalesce_queued_app_ack_v388']
    # Accept optional extensions only with an explicit runnable mapping.
    optional_run=('ack_power_mode','reward_information_mode_v393',
                  'reward_local_weight_v394','reward_gcs_weight_v394','accel_energy_optin_v393')
    ack_mode=raw.get('ack_power_mode','fixed')
    if ack_mode not in ('fixed','learned'):
        raise ValueError('ack_power_mode must be fixed or learned')
    if ack_mode=='learned' and raw['power_mode']!='learned_both':
        raise ValueError('Learned ACK requires all RF powers learned')
    if 'accel_energy_optin_v393' in raw and type(raw['accel_energy_optin_v393']) is not bool:
        raise ValueError('accel_energy_optin_v393 must be bool')
    if any(k in raw for k in optional_run[1:4]):
        from scripts.gpu.one_hop_reward_v393 import coefficients_v393
        mode=raw.get('reward_information_mode_v393','auto')
        coefficients_v393('gcs_c3_strict_v401' if mode=='auto' else mode,
            raw.get('reward_local_weight_v394'),raw.get('reward_gcs_weight_v394'))
    for key in optional_run:
        if key in raw:
            parsed[key]=raw[key]
    if 'world_device' in raw:
        name=raw['world_device']
        if not isinstance(name,str) or not (name=='cpu' or name=='cuda' or
                (name.startswith('cuda:') and name[5:].isdigit())):
            raise ValueError('world_device must be cpu, cuda, or cuda:<index>')
        parsed['world_device']=name
    return parsed
