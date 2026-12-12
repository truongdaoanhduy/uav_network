"""Strict CLI and versioned configuration parsing for the one-hop trainer."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from scripts.gpu.one_hop_action_units_v383 import P_MIN,P_MAX,POWER_REF
from scripts.gpu.v380_neighbor82_schema import SCHEMA as V380_SCHEMA, parse_v380_neighbor82_pilot_config

def load_pilot_config_v365(path:Path)->dict:
    raw=json.loads(path.read_text())
    if not isinstance(raw,dict):
        raise ValueError('Unexpected pilot configuration type')
    schema=raw.get('schema')
    if schema==V380_SCHEMA:
        return parse_v380_neighbor82_pilot_config(raw,power_min=P_MIN,
            power_max=P_MAX,reference_power=POWER_REF)
    if schema not in ('V365_OPTIONAL_APP_ONE_HOP_V1','V368_HELLO_POWER_COMPARISON_V1',
                      'V369_DSDV_HELLO_FRAME_ABLATION_V1',
                      'V370_COMPACT_ACTOR_POWER_ABLATION_V1',
                      'V371_FAIR_POWER_100MW_V1'):
        raise ValueError('Unexpected pilot configuration schema')
    keys=('envs','steps','seed','batch_size','learning_starts','updates_per_step',
          'epsilon','idle_power_w','rx_power_w','power_mode')
    if schema in ('V369_DSDV_HELLO_FRAME_ABLATION_V1',
                  'V370_COMPACT_ACTOR_POWER_ABLATION_V1',
                  'V371_FAIR_POWER_100MW_V1'):
        keys=(*keys,'hello_frame_bytes')
    if schema in ('V370_COMPACT_ACTOR_POWER_ABLATION_V1','V371_FAIR_POWER_100MW_V1'):
        keys=(*keys,'actor_obs_mode')
    if schema=='V371_FAIR_POWER_100MW_V1':
        keys=(*keys,'max_learned_power_w')
    if not all(key in raw for key in keys):
        raise ValueError('Incomplete pilot config')
    modes=('learned_both','fixed_100mw') if schema=='V365_OPTIONAL_APP_ONE_HOP_V1' else (
        'learned_both','fixed_hello_learn_data','fixed_100mw')
    if schema in ('V369_DSDV_HELLO_FRAME_ABLATION_V1',
                  'V370_COMPACT_ACTOR_POWER_ABLATION_V1',
                  'V371_FAIR_POWER_100MW_V1'):
        if type(raw['hello_frame_bytes']) is not int or raw['hello_frame_bytes'] not in (90,110):
            raise ValueError('hello_frame_bytes must be 90 or 110')
    elif 'hello_frame_bytes' in raw and raw['hello_frame_bytes']!=110:
        raise ValueError('Old pilot config cannot silently change HELLO frame bytes')
    if tuple(raw.get('power_modes_available',[]))!=modes or raw['power_mode'] not in modes:
        raise ValueError('Pilot power mode contract mismatch')
    if raw.get('power_min_w')!=P_MIN or raw.get('power_max_w')!=P_MAX or raw.get('reference_power_w')!=POWER_REF:
        raise ValueError('Pilot radio bounds must match actual PHY validation')
    if raw.get('hello_interval_seconds')!=.5:
        raise ValueError('HELLO interval is fixed by borrowed UavNetSim protocol')
    frozen_semantics={
        'routing_control_plane':'dsdv_hello_neighbors_and_reverse_ack',
        'actor_action':(
            'xy2 + learned_p_hello + learned_p_data + 8way_immediate_receiver'
            if schema=='V365_OPTIONAL_APP_ONE_HOP_V1' else
            'xy2 + mode_selected_p_hello + learned_p_data + 8way_immediate_receiver'
        ),
        'app_relay_semantics':'copy original DS provenance at receiver and wait for its later new Actor decision',
    }
    for key,expected in frozen_semantics.items():
        if raw.get(key)!=expected:
            raise ValueError(f'Pilot {key} differs from implemented runtime')
    if raw.get('enabled') is not True:
        raise ValueError('V365 opt-in config disabled: set enabled=true explicitly to use it')
    parsed={k:raw[k] for k in keys}
    if schema in ('V369_DSDV_HELLO_FRAME_ABLATION_V1',
                  'V370_COMPACT_ACTOR_POWER_ABLATION_V1',
                  'V371_FAIR_POWER_100MW_V1'):
        parsed['peer_observation_mode']=raw.get('peer_observation_mode','auto')
    if schema in ('V370_COMPACT_ACTOR_POWER_ABLATION_V1','V371_FAIR_POWER_100MW_V1'):
        if parsed['actor_obs_mode'] not in ('compact90','nopeer60'):
            raise ValueError('V370 actor_obs_mode requires compact90 or nopeer60')
        if parsed['actor_obs_mode']=='nopeer60' and parsed['hello_frame_bytes']!=90:
            raise ValueError('V370 nopeer60 requires HELLO90')
    if schema=='V371_FAIR_POWER_100MW_V1':
        if type(parsed['max_learned_power_w']) not in (float,int) or parsed['max_learned_power_w']!=.1:
            raise ValueError('V371 max_learned_power_w must equal 0.1 W')
        if (parsed['hello_frame_bytes'],parsed['actor_obs_mode']) not in ((90,'nopeer60'),(110,'compact90')):
            raise ValueError('V371 HELLO frame/Actor observation pairing invalid')
    return parsed


def main(run_one_hop_cpu_v365):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--replay-capacity',type=int,default=500_000)
    p.add_argument('--checkpoint-path',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--checkpoint-interval',type=int,default=0)
    p.add_argument('--stop-after-steps',type=int)
    p.add_argument('--learning-starts',type=int,default=None,
                   help='Legacy number of vector steps; default is 2 for historical pilots')
    p.add_argument('--learning-starts-transitions',type=int,default=None,
                   help='Explicit number of environment transitions before learning; cannot combine with --learning-starts')
    p.add_argument('--updates-per-step',type=int,default=1)
    p.add_argument('--epsilon',type=float,default=.3)
    p.add_argument('--idle-power-w',type=float,default=.2)
    p.add_argument('--rx-power-w',type=float,default=.25)
    p.add_argument('--prune-fixed-power-obs-v376',action='store_true')
    p.add_argument('--power-mode',choices=('learned_both','fixed_hello_learn_data','fixed_both_learn_route','fixed_100mw'),default='learned_both')
    p.add_argument('--fixed-hello-w-override',type=float,default=None,
                   help='Fixed HELLO override. Default is 0.1W; explicit higher values only for historical ablations')
    p.add_argument('--max-events-per-step',type=int,default=None,
                   help='V373 same event budget for both ACK arms, 4096 legacy or 16384 extended')
    p.add_argument('--gcs-hello-power-w',type=float,default=.1)
    p.add_argument('--accel-energy-optin-v393',action='store_true',
                   help='V393 CPU experiment: Zeng induced tilt + kinetic energy, no-shield only')
    p.add_argument('--reward-information-mode-v393',
                   choices=('zhang_oracle_v392','gcs_delivered_v393','gcs_balanced_v393','weighted_gcs_v394'),
                   default='zhang_oracle_v392',
                   help='V393 opt-in: Zhang CTDE oracle vs GCS delivered vs 0.2 local + 24 GCS ablation')
    p.add_argument('--reward-local-weight-v394',type=float,default=None,
                   help='V394 weighted_gcs_v394 only: Zhang oracle information coefficient 0..1')
    p.add_argument('--reward-gcs-weight-v394',type=float,default=None,
                   help='V394 weighted_gcs_v394 only: delivered GCS information coefficient 0..50')
    p.add_argument('--ack-power-mode',choices=('fixed','learned'),default='fixed',
                   help='V392 experimental: independent receiver-owned ACK head; requires Neighbor82 learned_both')
    p.add_argument('--ack-power-w',type=float,default=.1,
                   help='V373 opt-in: fixed PHY RF power for BOTH DSDV direct and app E2E ACK')
    p.add_argument('--max-learned-power-w',type=float,default=.1,
                   help='V375 default: both learned HELLO and DATA capped at 0.1W; use explicit override ONLY for historic ablation')
    p.add_argument('--hello-frame-bytes',type=int,choices=(82,90,110),default=110,
                   help='V377: 82B direct Neighbor Table + pose; 90B DSDV no pose; 110B DSDV + pose')
    p.add_argument('--dsdv-anti-farm-v394',action='store_true',
                   help='V394 DSDV90/110 opt-in: one discovery per cell + GCS high-watermark only')
    p.add_argument('--dsdv-app-ack-priority-v388',action='store_true')
    p.add_argument('--coalesce-queued-app-ack-v388',action='store_true')
    p.add_argument('--neighbor82-v377',action='store_true',
                   help='Enable 82B peer-telemetry Neighbor Table, NO DSDV multihop DV')
    p.add_argument('--peer-observation-mode',choices=('auto','decoded','unknown'),
                   default='auto',help='V369: ablate peer35 while preserving HELLO110 PHY')
    p.add_argument('--actor-obs-mode',choices=('full95','compact90','nopeer60'),default='full95',
                   help='V370 opt-in: compact90 drops 5 peer distances; nopeer60 drops all 35 DSDV90 peer slots')
    p.add_argument('--learner-device',default=None,
                   help='MATD3 device: cpu/cuda:0/cuda:1 (default cpu)')
    p.add_argument('--world-device',default=None,
                   help='Warp World device: cpu/cuda:0/cuda:1 (default cpu)')
    p.add_argument('--replay-device',default=None,
                   help='Replay ring device: cpu/cuda:0/cuda:1 (default auto)')
    p.add_argument('--config',type=Path,help='opt-in JSON; must set enabled=true')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.config is not None:
        # Scientific flags from the CLI must never be silently ignored by JSON.
        # Derive the list from argparse so newly added scientific flags are
        # guarded automatically; only operational flags may accompany --config.
        operational={'help','config','output','learner_device','world_device','replay_device',
                     'checkpoint_path','resume','checkpoint_interval','stop_after_steps'}
        scientific_flags={
            opt
            for action in p._actions if action.dest not in operational
            for opt in action.option_strings
        }
        explicit={
            arg.split('=',1)[0]
            for arg in sys.argv[1:] if arg.startswith('--')
        }
        conflicts=sorted(scientific_flags & explicit)
        if conflicts:
            p.error('scientific CLI flags cannot be combined with --config: '
                    +', '.join(conflicts)
                    +'; edit the JSON file instead')
        config=load_pilot_config_v365(a.config)
    else:
        # Directly invoking this distinct experimental script is itself an
        # explicit opt-in. Never modify or auto-select the V364 train command.
        config=dict(envs=a.envs,steps=a.steps,seed=a.seed,batch_size=a.batch,
            learning_starts=a.learning_starts,
            learning_starts_transitions=a.learning_starts_transitions,
            updates_per_step=a.updates_per_step,
            power_mode=a.power_mode,epsilon=a.epsilon,idle_power_w=a.idle_power_w,rx_power_w=a.rx_power_w,
            prune_fixed_power_obs_v376=a.prune_fixed_power_obs_v376)
    # D5-01: only explicitly supplied flags override a versioned JSON.
    # Direct CLI continues to default CPU for all devices.
    for key in ('learner_device','world_device','replay_device'):
        value=getattr(a,key)
        if value is not None:config[key]=value
    config.update(checkpoint_path=a.checkpoint_path,resume_path=a.resume,
        checkpoint_interval=a.checkpoint_interval,stop_after_steps=a.stop_after_steps)
    if a.config is None:
        config['replay_capacity']=a.replay_capacity
        config['hello_frame_bytes']=a.hello_frame_bytes
        config['neighbor82_v377']=a.neighbor82_v377
        config['dsdv_app_ack_priority_v388']=a.dsdv_app_ack_priority_v388
        config['coalesce_queued_app_ack_v388']=a.coalesce_queued_app_ack_v388
        config['peer_observation_mode']=a.peer_observation_mode
        config['actor_obs_mode']=a.actor_obs_mode
        config['max_learned_power_w']=a.max_learned_power_w
        config['fixed_hello_w_override']=a.fixed_hello_w_override
        config['ack_power_w']=a.ack_power_w
        config['ack_power_mode']=a.ack_power_mode
        config['reward_information_mode_v393']=a.reward_information_mode_v393
        config['reward_local_weight_v394']=a.reward_local_weight_v394
        config['reward_gcs_weight_v394']=a.reward_gcs_weight_v394
        config['accel_energy_optin_v393']=a.accel_energy_optin_v393
        config['dsdv_anti_farm_v394']=a.dsdv_anti_farm_v394
        config['gcs_hello_power_w']=a.gcs_hello_power_w
        config['max_events_per_step']=a.max_events_per_step
    r=run_one_hop_cpu_v365(**config)
    print(json.dumps(r,indent=2))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(r,indent=2)+'\n')
        # Always keep provenance alongside the measured metrics for each run.
        effective_path = a.output.with_name(a.output.stem + '.effective.json')
        effective_path.write_text(json.dumps(r['effective_config'],indent=2)+'\n')

