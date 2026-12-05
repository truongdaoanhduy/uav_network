"""Validate and summarize 16 paired V271 CUDA oracle runs (not RL training)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from scripts.audits.v271_sinr_shadow_multipath_gpu import MODES
SEEDS=(44,45)
ROUTES=('no_return','return_home')


def summarize(folder:Path,seeds=SEEDS):
    rows=[]
    for seed in seeds:
        for route in ROUTES:
            signatures=set()
            for mode in MODES:
                p=folder/f'{mode}_{route}_s{seed}_e16_t600.json'
                data=json.loads(p.read_text())
                if int(data['envs'])!=16 or int(data['seed'])!=seed or int(data['steps'])!=600 or bool(data['return_home'])!=(route=='return_home'):
                    raise ValueError(f'Mismatched run metadata: {p}')
                if len(data['progress'])!=4 or data['progress'][-1]['tick']!=600:
                    raise ValueError(f'Incomplete 600-step run: {p}')
                if data['planned_targets']+data['planning_failures']!=640:
                    raise ValueError(f'Inconsistent oracle planner: {p}')
                signatures.add((data['planned_targets'],data['planning_failures'],
                                tuple(map(tuple,data['missed_targets_by_world']))))
                for t in data['progress']:
                    if t['failed'] or t['geometry'] or t['overflow']:
                        raise ValueError(f'Run has rejected world/network step {p}: {t}')
                last=data['progress'][-1]
                rows.append({'seed':seed,'route':route,'mode':mode,
                             'gcs_confirmed_mean':last['mean_gcs_confirmed'],
                             'sampled_mean':last['mean_target_cells_sensed'],
                             'full40_worlds':last['all40_gcs_worlds'],
                             'mean_gcs_evidence_seen':last['mean_gcs_evidence_seen'],
                             'mean_gcs_distance_m':last['mean_uav_distance_from_gcs_m'],
                             'planned_targets':data['planned_targets'],'planning_failures':data['planning_failures']})
            if len(signatures)!=1:
                raise ValueError(f'Non-paired oracle target plans or sampling: {seed} {route} {signatures}')
    aggregate=[]
    for route in ROUTES:
        for mode in MODES:
            part=[x for x in rows if x['route']==route and x['mode']==mode]
            aggregate.append({'route':route,'mode':mode,
                              'maps':len(part)*16,
                              'mean_sampled':sum(x['sampled_mean'] for x in part)/len(part),
                              'mean_gcs_confirmed':sum(x['gcs_confirmed_mean'] for x in part)/len(part),
                              'mean_gcs_evidence_seen':sum(x['mean_gcs_evidence_seen'] for x in part)/len(part),
                              'full40_maps':sum(x['full40_worlds'] for x in part)})
    return {'seeds':list(seeds),'envs_per_seed':16,'steps':600,
            'scenario':'V267 rooftop 6 UAV 20 buildings 110m 7 blackouts 40 targets 50m altitude',
            'policy':'truth-aware v268 A* oracle; no MATD3/MASAC learned training',
            'model':'rooftop gain with optional link shadowing/fading; interference already in existing DCF MAC',
            'scope':'illustrative stochastic sensitivity test, not exact paper reproduction or calibrated RF',
            'rows':rows,'aggregate':aggregate}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,45])
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    result=summarize(a.folder,tuple(a.seeds))
    for row in result['aggregate']:
        print(f"{row['route']:12} {row['mode']:10} sampled={row['mean_sampled']:.4f}/40 "
              f"gcs={row['mean_gcs_confirmed']:.4f}/40 full40={row['full40_maps']}/{row['maps']}")
    print('V271_PAIRED_SUMMARY_PASS',flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
