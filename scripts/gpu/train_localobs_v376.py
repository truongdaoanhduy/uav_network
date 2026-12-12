#!/usr/bin/env python3
"""V376 standalone from strict JSON: fixed 58/88D or learned 60/90D.

The enabled field must be true. Confirm the local-observation field removal,
MATD3 actor/critics, real DSDV/802.11b packet flow, reward and replay.
Both radio modes maintain learned XY movement and recipient.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.local_power_obs_v376 import actor_obs_dim_v376
from scripts.gpu.compare_rf100_learner_v375 import verify_100mw_run_v375

SCHEMA="V376_LOCAL_RADIO_MODE_100MW_V1"
NEIGHBOR82_SCHEMA="V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1"
REQUIRED={
    'schema','enabled','power_mode','hello_frame_bytes',
    'actor_obs_mode','actor_obs_dim','max_learned_power_w',
    'ack_power_w','gcs_hello_power_w','prune_fixed_power_obs_v376',
    'envs','steps','seed','batch_size','learning_starts','updates_per_step',
    'max_events_per_step'
}
MODES=("fixed_both_learn_route","learned_both")

def parse_v376_localobs_config(path:Path)->dict:
    data=json.loads(path.read_text())
    if not isinstance(data,dict) or data.get('schema') not in (SCHEMA,NEIGHBOR82_SCHEMA):
        raise ValueError('V376/V380 strict local-radio schema required')
    neighbor82 = data['schema']==NEIGHBOR82_SCHEMA
    required = REQUIRED | ({'neighbor82_v377'} if neighbor82 else set())
    if set(data)!=required:
        raise ValueError(f'V376/V380 fields must match strict schema: extra={set(data)-required}, missing={required-set(data)}')
    if neighbor82 and data['neighbor82_v377'] is not True:
        raise ValueError('V380 local-radio Neighbor82 must be explicitly enabled')
    if data['enabled'] is not True:
        raise ValueError('V376 config is disabled; explicit enabled=true required')
    if data['power_mode'] not in MODES:
        raise ValueError('V376 supports only fixed radio or both learned')
    expected_pairs = ((82,'compact90'),) if neighbor82 else (
        (90,'nopeer60'),(110,'compact90'))
    if (data['hello_frame_bytes'],data['actor_obs_mode']) not in expected_pairs:
        raise ValueError('V376/V380 HELLO profile and obs mode mismatch')
    base=60 if data['hello_frame_bytes']==90 else 90
    expected=actor_obs_dim_v376(base,data['power_mode'])
    if data['actor_obs_dim']!=expected:
        raise ValueError(f'V376 expected actor_obs_dim={expected}, got {data["actor_obs_dim"]}')
    if (data['max_learned_power_w']!=.1 or data['ack_power_w']!=.1 or
        data['gcs_hello_power_w']!=.1 or data['prune_fixed_power_obs_v376'] is not True):
        raise ValueError('V376 all RF cap/ACK/GCS power must remain 0.1 W and pruning enabled')
    for k in ('envs','steps','seed','batch_size','learning_starts',
              'updates_per_step','max_events_per_step'):
        if type(data[k]) is not int:
            raise ValueError(f'V376 {k} must be integer')
    if (not 1<=data['envs']<=1024 or not 2<=data['steps']<=1000
        or not 1<=data['batch_size'] or not 0<=data['learning_starts']<data['steps']
        or not 1<=data['updates_per_step']<=100
        or not 4096<=data['max_events_per_step']<=32768):
        raise ValueError('V376 bounded training configuration invalid')
    return dict(data)

def run_single_v376(config:dict)->dict:
    kwargs={k:config[k] for k in (
        'envs','steps','seed','batch_size','learning_starts','updates_per_step',
        'power_mode','hello_frame_bytes','actor_obs_mode','max_learned_power_w',
        'ack_power_w','gcs_hello_power_w','max_events_per_step',
        'prune_fixed_power_obs_v376')}
    if config['schema']==NEIGHBOR82_SCHEMA:
        kwargs['neighbor82_v377']=True
    x=run_one_hop_cpu_v365(**kwargs)
    verify_100mw_run_v375(x,mode=config['power_mode'],
        steps=config['steps'],envs=config['envs'])
    if x['actor_obs_dim']!=config['actor_obs_dim'] or not x['prune_fixed_power_obs_v376']:
        raise RuntimeError('Actual Actor+Critic ABI does not match configured local observation')
    if x['actor_continuous_learned_dim']!=(2 if x['power_mode']=='fixed_both_learn_route' else 4):
        raise RuntimeError('Actor radio output ABI does not match mode')
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    config=parse_v376_localobs_config(a.config)
    if a.output.exists():
        raise ValueError('Refuse overwrite existing experiment evidence')
    result=run_single_v376(config)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f'MODE={result["power_mode"]} ACTOR_LOCAL_OBS={result["actor_obs_dim"]}D '
          f'ACTOR_CONTINUOUS={result["actor_continuous_learned_dim"]}D '
          f'CRITIC_IN={6*(result["actor_obs_dim"]+4+8)}D')
    print(f'HELLO_W={result["mean_p_hello_w"]:.6f} DATA_W={result["mean_p_data_w"]:.6f} '
          f'GCS_DELIVERED={result["gcs_packets"]} PEER_DELIVERED={result["peer_packets"]} '
          f'UPDATES={result["training_updates"]} MAC_OVERFLOW={result["mac_overflow_worlds"]}')
    print(f'REPORT={a.output}')
if __name__=="__main__":
    main()
