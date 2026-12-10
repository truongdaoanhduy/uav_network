#!/usr/bin/env python3
"""V377 reproducible RF/Pmax ablation after replacing DSDV-DV with Neighbor82.

Two comparisons:
  controlled: same exact UAV XY trajectory + fixed GCS-request schedule,
   each uses fixed HELLO/DATA/ACK/GCS HELLO RF set to 25/50/75/100/200/500mW
   and 82B Neighbor Only; DSDV110/100mW frozen reference.
   Also adaptive recipient heuristic ('gcs_else_peer') with same rule but
   network-dependent offered traffic; do NOT attribute PDR changes solely
   to power if admission differs.
  learned: actual MATD3, XY, eight-way recipient, HELLO/DATA power 25mW..Pmax.
   ACK and GCS HELLO fixed at100mW, same 82B Neighbor Only and HELLO110
   DSDV baseline at Pmax100mW. Training gradients and packet network are live.
All V377 controlled power choices are EXPLICIT experiments, not a new default.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from scripts.gpu.compare_rf_controlled_v374 import simulate_case
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.compare_rf100_learner_v375 import NUMERICAL_FIELDS

LEVELS=(.025,.05,.075,.1,.2,.5)
MODES=(('dsdv110',110,False,.1),)+tuple(
    (f'neighbor82_{round(p*1000)}mw',82,True,p) for p in LEVELS)

def controlled(*,seeds=(44,55,66,77),steps=160,
        selections=('gcs_only','gcs_else_peer'),motion='radial'):
    runs=[];aggs={}
    for selection in selections:
        for seed in seeds:
            group=[]
            for label,frame,n82,power in MODES:
                a=simulate_case(seed=seed,power_w=power,
                    frame_bytes=frame,steps=steps,selection=selection,
                    motion=motion,neighbor82_v377=n82)
                a['variant']=label
                group.append(a);runs.append(a)
            traj={a['position_sha256'] for a in group}
            commands={a['command_sha256'] for a in group}
            if len(traj)!=1 or len(commands)!=1:
                raise RuntimeError(f'Protocol or RF changes affected paired UAV trajectories for seed={seed}; abort causal comparison')
        for label,_,_,_ in MODES:
            subset=[a for a in runs if a['variant']==label and a['selection']==selection]
            keys=('pdr_gcs_requested','pdr_gcs_offered','pdr_gcs_received',
                'pdr_gcs_admitted','stats_gcs','stats_peer','stats_retry',
                'stats_drop','stats_ttl','stats_e2e','source_direct_ack_phy_fail',
                'stats_control_generated_v312','uav_hello_tx_j','uav_data_tx_j',
                'uav_ack_tx_j','uav_battery_j','uav_meters_traveled',
                'uav_hello_tx_us','uav_data_tx_us','uav_ack_tx_us',
                'requested_schedule','valid_recipient_requests',
                'candidate_peer_mask_steps','choose_peer','choose_gcs',
                'sampled_radio_backoff_or_frozen','gcs_snr_eligible_pair_steps')
            a={k:sum(v[k] for v in subset) for k in keys}
            a['pdr_offered']=a['pdr_gcs_received']/a['pdr_gcs_offered'] if a['pdr_gcs_offered'] else None
            a['admission_fraction']=a['pdr_gcs_admitted']/a['requested_schedule'] if a['requested_schedule'] else None
            a['total_energy_j']=a['uav_battery_j']
            a['control_bytes_modeled_per_generated_hello']=82 if label.startswith('neighbor82') else 110
            aggs[f'{selection}_{label}']=a
    return dict(schema='V377_NEIGHBOR82_REAL_WARP_MAC_CONTROLLED_POWER',
        seeds=list(seeds),steps=steps,motion=motion,selections=list(selections),
        radio_mode='all HELLO/DATA/hop ACK/E2E ACK/GCS HELLO same power per arm',
        exact_same_physical_uav_motion=True,
        no_trained_actor_in_this_substudy=True,
        caveat='Neighbor82 uses PHY/MAC source-compatible buffers but no distance-vector advertisement. Physical packet serialization uses modeled size, not an actual byte-level Warp codec. PDR is unique network-offered, not fixed app request.',
        results=runs,aggregate=aggs)

LEARNED_LEVELS=(.05,.075,.1,.2,.5)
def learned(*,seeds=(44,55,66,77),steps=40,envs=4,batch_size=8):
    arms=[('dsdv110_100mw',110,False,.1)]+[
        (f'neighbor82_cap{int(p*1000)}mw',82,True,p) for p in LEARNED_LEVELS]
    rows=[];aggs={}
    for seed in seeds:
        for label,frame,neighbor,power in arms:
            x=run_one_hop_cpu_v365(envs=envs,steps=steps,seed=seed,
                batch_size=batch_size,learning_starts=2,updates_per_step=1,
                power_mode='learned_both',hello_frame_bytes=frame,
                actor_obs_mode='compact90',max_learned_power_w=power,
                ack_power_w=.1,gcs_hello_power_w=.1,
                neighbor82_v377=neighbor,max_events_per_step=16384)
            if (x['mac_overflow_worlds'] or x['training_updates']<2 or
                    x['replay_transitions_generated']!=steps*envs):
                raise RuntimeError(f'No trustworthy RF experiment after MAC overflow/missing gradients: {label} seed={seed} updates={x["training_updates"]}')
            if x['max_p_hello_setting_w']>power+1e-6 or x['max_p_data_setting_w']>power+1e-6:
                raise RuntimeError('Actor executed a learned RF value beyond its physical cap')
            if (x['last_loss'].get('actor_loss') is None
                or not math.isfinite(x['last_loss']['critic_loss'])):
                raise RuntimeError('Incomplete actor/critic full flow')
            rows.append({'variant':label,'seed':seed,**x})
    for label,frame,neighbor,power in arms:
        subset=[x for x in rows if x['variant']==label]
        a={k:sum(x[k] for x in subset) for k in NUMERICAL_FIELDS}
        a.update(max_learned_power_w=power,hello_size_bytes=frame,
            neighbor_only=neighbor,
            obs_dim=90,actor_power_heads=2,
            mean_p_hello_w=sum(x['mean_p_hello_w'] for x in subset)/len(subset),
            mean_p_data_w=sum(x['mean_p_data_w'] for x in subset)/len(subset),
            peak_hello_w=max(x['max_p_hello_setting_w'] for x in subset),
            peak_data_w=max(x['max_p_data_setting_w'] for x in subset),
            ack_power_w=.1,gcs_hello_power_w=.1,
            mean_last_critic_loss=sum(x['last_loss']['critic_loss'] for x in subset)/len(subset))
        aggs[label]=a
    return dict(schema='V377_NEIGHBOR82_MATD3_LEARNED_PMAX_ABLATION',
        seeds=list(seeds),envs=envs,steps=steps,
        source_control_plane='82B direct Neighbor Table, no full DV; DSDV-compatible MAC storage',
        min_power_w=.025,learned_hello_data_pmax_w=list(LEARNED_LEVELS),
        fixed_ack_w=.1,fixed_gcs_hello_w=.1,
        actor_obs_dim=90,action='XY2 + HELLO1 + DATA1 + 8-way recipient',
        no_convergence_claim=True,
        caveat='Different Pmax gives different learned Actor policies, trajectories and offered DATA; raw received DATA is not a causal PHY-only comparison.',
        runs=rows,aggregate=aggs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('controlled','learned'),required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--steps',type=int,default=None)
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--motion',choices=('orbit','radial'),default='radial')
    p.add_argument('--selections',nargs='+',choices=('gcs_only','gcs_else_peer'),default=['gcs_only','gcs_else_peer'])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Never overwrite existing experiment evidence')
    if not a.seeds or len(set(a.seeds))!=len(a.seeds):raise ValueError('Unique nonempty seeds required')
    if a.kind=='controlled':
        obj=controlled(seeds=tuple(a.seeds),steps=a.steps or 160,motion=a.motion,selections=tuple(a.selections))
    else:
        obj=learned(seeds=tuple(a.seeds),steps=a.steps or 40,envs=a.envs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for k,x in obj['aggregate'].items():
        fields=[('GCS',x['pdr_gcs_received'] if a.kind=='controlled' else x['gcs_packets']),
           ('peer',x['stats_peer'] if a.kind=='controlled' else x['peer_packets']),
           ('retry',x['stats_retry'] if a.kind=='controlled' else x['mac_retries']),
           ('drop',x['stats_drop'] if a.kind=='controlled' else 'NA'),
           ('batteryJ',round(x['uav_battery_j'] if a.kind=='controlled' else x['energy_total_battery_drain_j'],2))]
        if a.kind=='learned':
            fields += [('HELLOmeanW',round(x['mean_p_hello_w'],5)),
                       ('DATAmeanW',round(x['mean_p_data_w'],5))]
        print(k,fields)
    print('EVIDENCE',a.output)

if __name__=='__main__':
    main()
