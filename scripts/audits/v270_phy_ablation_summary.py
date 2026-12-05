"""Summarize matched 3-PHY, 2-seed CUDA oracle runs; does not train any learner.

Raw run outputs live under ignored outputs/, not in Git. Reproduction uses
scripts/audits/v268_oracle_route_gpu.py; this checker ensures paired design.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

MODELS=('binary_nlos','multi_obstacle','rooftop_knife_edge')
MODES={'no_return':1200,'return_home':600}
DEFAULT_SEEDS=(44,45)


def summarize(root:Path,seeds=DEFAULT_SEEDS):
    rows=[]
    for seed in seeds:
        scene_sets={}
        plan_signatures=set()
        for mode,steps in MODES.items():
            for model in MODELS:
                p=root/f'{model}_{mode}_s{seed}_16x{steps}.json'
                obj=json.loads(p.read_text())
                progress=obj['progress']
                if obj.get('seed')!=seed or obj.get('envs')!=16 or obj.get('steps')!=steps:
                    raise ValueError(f'Bad run metadata in {p}')
                if obj['planned_targets']+obj['planning_failures']!=640:
                    raise ValueError(f'Inconsistent oracle planning count in {p}')
                plan_signatures.add((obj['planned_targets'],obj['planning_failures']))
                if obj.get('return_home',False)!=(mode=='return_home'):
                    raise ValueError(f'Wrong return-home branch: {p}')
                if progress[-1]['tick']!=steps:
                    raise ValueError(f'Incomplete run {p}')
                for row in progress:
                    if row['failed'] or row['geometry'] or row['overflow']:
                        raise ValueError(f'Safety/network error in {p} at tick={row["tick"]}')
                end=progress[-1]
                sixhundred=next((row for row in progress if row['tick']==600),None)
                if sixhundred is None:raise ValueError(f'Missing common tick 600: {p}')
                rows.append(dict(seed=seed,model=model,mode=mode,
                                 envs=16,steps=steps,planned_targets=obj['planned_targets'],planning_failures=obj['planning_failures'],
                                 target_sampled_mean=end['mean_target_cells_sensed'],
                                 gcs_confirmed_mean=end['mean_gcs_confirmed'],
                                 gcs_confirmed_at_600=sixhundred['mean_gcs_confirmed'],
                                 all40_gcs_worlds=end['all40_gcs_worlds'],
                                 complete_target_routes=end['target_route_done_agents'],
                                 complete_all_routes=end['route_done_agents'],
                                 mean_local_confirmable=end.get('mean_local_confirmable'),
                                 mean_distance_to_gcs_m=end.get('mean_uav_distance_from_gcs_m')))
                scene_sets.setdefault(mode,set()).add(tuple(tuple(int(i) for i in cells) for cells in obj['missed_targets_by_world']))
        if len(plan_signatures)!=1:
            raise ValueError(f'Oracle planner differs between PHY models: seed={seed}, plans={plan_signatures}')
        for mode,sets in scene_sets.items():
            if len(sets)!=1:
                raise ValueError(f'Unobserved target sets differ between PHY models: seed={seed} mode={mode}')
    overall=[]
    for mode in MODES:
        for model in MODELS:
            matches=[r for r in rows if r['mode']==mode and r['model']==model]
            n=16*len(matches)
            overall.append(dict(mode=mode,model=model,maps=n,
                                mean_sensed=sum(r['target_sampled_mean'] for r in matches)/len(matches),
                                total_planned_targets=sum(r['planned_targets'] for r in matches),
                                total_planning_failures=sum(r['planning_failures'] for r in matches),
                                mean_gcs_confirmed=sum(r['gcs_confirmed_mean'] for r in matches)/len(matches),
                                mean_gcs_confirmed_at_600=sum(r['gcs_confirmed_at_600'] for r in matches)/len(matches),
                                all40_gcs_worlds=sum(r['all40_gcs_worlds'] for r in matches),
                                complete_target_routes=sum(r['complete_target_routes'] for r in matches),
                                complete_all_routes=sum(r['complete_all_routes'] for r in matches)))
    return {'profile_models':MODELS,'seeds':list(seeds),'worlds_per_seed':16,
            'horizon_mode_steps':MODES,'entries':rows,'aggregate':overall,
            'caveat':'Oracle knows truth; not learned policy, nor ground-truth-calibrated PDR.'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results-dir',type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[44,45])
    ap.add_argument('--out-json',type=Path)
    a=ap.parse_args()
    result=summarize(a.results_dir,tuple(a.seeds))
    for row in result['aggregate']:
        print(f"{row['mode']:11s} {row['model']:20s} maps={row['maps']:2d} "
              f"planned={row['total_planned_targets']}/{row['maps']*40} sensed={row['mean_sensed']:.3f}/40 "
              f"gcs_tick600={row['mean_gcs_confirmed_at_600']:.3f}/40 final={row['mean_gcs_confirmed']:.3f}/40 "
              f"full40={row['all40_gcs_worlds']}/{row['maps']}")
    if a.out_json:
        a.out_json.parent.mkdir(parents=True,exist_ok=True)
        a.out_json.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('V270_PAIRED_RESULT_VALIDATION_PASS')


if __name__=='__main__':main()
