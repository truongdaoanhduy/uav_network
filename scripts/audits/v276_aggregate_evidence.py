"""Regenerate quantitative evidence summary from bundled GPU JSON (stdlib only)."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'audit_artifacts/v276/raw'

def get(n):
    return json.loads((RAW/n).read_text())

def main():
    baseline=get('v276_claim_probe_cuda.json')
    assert all(z['status']=='PASS' for z in baseline['results'].values())
    fp=get('v276_fp_iid_gpu.json')
    hover=get('v276_h1000_actual_gpu.json')
    geom=get('v276_geometry_300.json')
    phy=get('v276_phy_snapshot_1024.json')
    old=get('v276_repeated_priority_gpu.json')
    new=get('v276_fixed_priority_gpu.json')
    paired={}
    for mode in ('return_home','no_return'):
        vals={'v275':[],'v276':[]}
        for seed in (44,45):
            for version in vals:
                fname=f"v276_{'fixed_' if version=='v276' else ''}oracle_{mode}_s{seed}.json"
                d=get(fname);assert d['envs']==16 and d['steps']==600
                vals[version].append(d['progress'][-1])
        paired[mode]={v:{'mean_gcs_targets_per_world':sum(x['mean_gcs_confirmed'] for x in xs)/2,
                         'full40_worlds':sum(x['all40_gcs_worlds'] for x in xs),
                         'failed_total':sum(x['failed'] for x in xs),
                         'overflow_total':sum(x['overflow'] for x in xs)}
                      for v,xs in vals.items()}
    cooldown=[]
    for seed in (44,45):
        d=get(f'v276_oracle_cd5_return_home_s{seed}.json')
        cooldown.append(d['progress'][-1])
    arr=get('v276_priority_bench_old.json'); after=get('v276_priority_bench_new_opt80.json')
    result={
        'source_v275_commit':'1da15fba4063c2f17e89ab16e70fc42c51132f50',
        'gpu':'NVIDIA RTX3060 12GiB; Warp1.18.0; V275 clone',
        'ds_mass_100_cases_max_abs_err':baseline['results']['ds_mass']['data']['max_absolute_cpu_gpu_mass_difference'],
        'stopwait_dirty_gcs_timeline':baseline['results']['pending_ack']['data']['lost_ack_custody_timeline'],
        'baseline_starvation_last_high_acked':old['rounds'][-1]['high_cells_62_79_ever_ACKed'],
        'fix_first_round_high_acked':new['rounds'][0]['high_ACKed_count'],
        'iid_negative_360_fp_by_visits':{str(x['visits_per_non_target_cell']):x['mean_FP_ever_per_world'] for x in fp['results']},
        'actual_hover_32env_seed44_45_fp':{str(c):sum(r['snapshots'][-1]['mean_gcs_ever_fp'] for r in hover['run'] if r['cooldown']==c)/2 for c in (0,5)},
        'geometry_targets':geom['total_targets'],
        'geometry_target_inside_building':geom['inside_rectangle'],
        'geometry_percent_within_2m_of_wall':geom['percent_lt_2m'],
        'phy_ideal_a2a_6db_baseline_pct':100*sum(x['ideal_a2a']['ideal_snr_above_6db_total'] for x in phy if x['mode']=='base')/2,
        'paired_oracle_600steps_32scenes':paired,
        'oracle_cd5_return_home':{'mean_gcs_targets':sum(x['mean_gcs_confirmed'] for x in cooldown)/2,'full40_worlds':sum(x['all40_gcs_worlds'] for x in cooldown)},
        'priority_bench_32env_6uav_80dirty_60rounds_ms':{'v275':arr['ms_per_clear_plus_inject'],'v276':after['ms_per_clear_plus_inject'],'ratio':after['ms_per_clear_plus_inject']/arr['ms_per_clear_plus_inject']},
        'priority_bench_E1024_6uav_80dirty_24rounds_ms':{'v275':get('v276_priority_bench_old_E1024.json')['ms_per_clear_plus_inject'],'v276':get('v276_priority_bench_new_E1024.json')['ms_per_clear_plus_inject'],'ratio':get('v276_priority_bench_new_E1024.json')['ms_per_clear_plus_inject']/get('v276_priority_bench_old_E1024.json')['ms_per_clear_plus_inject']},
        'limitations':'Oracle knows target truth; i.i.d. FP not full mission; local injection timings not full training; no GPU PyTorch learner.'
    }
    assert result['baseline_starvation_last_high_acked']==0
    assert result['fix_first_round_high_acked']==18
    assert result['geometry_target_inside_building']==0
    assert result['paired_oracle_600steps_32scenes']['return_home']['v275']['full40_worlds']==29
    assert result['paired_oracle_600steps_32scenes']['return_home']['v276']['full40_worlds']==29
    assert result['oracle_cd5_return_home']['full40_worlds']==3
    out=ROOT/'audit_artifacts/v276/aggregate_verified.json'
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
