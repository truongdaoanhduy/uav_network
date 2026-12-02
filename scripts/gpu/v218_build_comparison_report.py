#!/usr/bin/env python3
"""Generate source-backed V215/V218 independent validation comparison without fabricated metrics."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
MODES=[('matd3','elliptical','T200','matd3_elliptical_T1000','paired_val100_matd3_elliptical_T200.json'),
('matd3','elliptical','T1000','matd3_elliptical_T1000','paired_val100_matd3_elliptical_T1000.json'),
('matd3','shirley','T200','matd3_shirley_T240','paired_val100_matd3_shirley_T200.json'),
('masac','elliptical','T200','masac_elliptical_T1000','paired_val100_masac_elliptical_1000run_T200.json'),
('masac','elliptical','T1000','masac_elliptical_T1000','paired_val100_masac_elliptical_1000run_T1000.json'),
('masac','shirley','T200','masac_shirley_T240','paired_val100_masac_shirley_T200.json')]
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--evidence-dir',type=Path,default=Path('/workspace/v218_evidence'))
 ap.add_argument('--control-json',type=Path,default=Path('/workspace/v215_evidence/V215_VAL100_PAIRED_SUMMARY.json'))
 ap.add_argument('--out',type=Path,default=REPO/'docs/v218_accel_causal_audit/REAL_GPU_COMPARE.json')
 args=ap.parse_args()
 originals={r['name']:r for r in json.loads(args.control_json.read_text())}
 assert 'control_matd3_t1000' in originals and 'control_masac_t200' in originals
 rows=[]
 for alg,mode,checkpoint,run,val in MODES:
  d=json.loads((args.evidence_dir/val).read_text())
  tr=json.loads((args.evidence_dir/run/'V218_TRAINING_VERIFIED.json').read_text())
  assert d['val100_completed'] and d['episodes']==100 and d['eval_seed']==144044
  p=tr['probe'][checkpoint[1:]]
  m=d['metrics_mean']
  orig_name=f'control_{alg}_{checkpoint.lower()}'
  original=originals.get(orig_name)
  rows.append(dict(algorithm=alg,action_semantics=mode,checkpoint=checkpoint,
   train_seed=44,eval_seed=d['eval_seed'],heldout_worlds=d['episodes'],
   original_matd3_masac_unchanged=tr['original_actor_critic_unchanged'],
   FP32=tr['FP32'],updates=tr['updates'],
   train_episodes_completed=tr['train_episodes'],
   return_mean=m['return'],delivery_pct=m['gcs_delivery_pct'],
   coverage_pct=m['team_coverage_pct'],discovery_pct=m['local_target_discovery_pct'],
   pre_tanh_abs_mean=p['pretanh_abs_mean'],saturation_abs_gt099=p['action_abs_gt_099'],
   v157_control_name=orig_name if original else 'NOT_AVAILABLE_MATCHED_CHECKPOINT',
   v157_return=original['return_mean'] if original else None,
   v157_delivery_pct=original['delivery_pct'] if original else None,
   v157_coverage_pct=original['coverage_pct'] if original else None,
   delta_delivery_pp=m['gcs_delivery_pct']-original['delivery_pct'] if original else None,
   delta_coverage_pp=m['team_coverage_pct']-original['coverage_pct'] if original else None))
 args.out.write_text(json.dumps(dict(provenance=dict(original_control=str(args.control_json),
   GPU='NVIDIA RTX3060',original_frozen_sha=hashlib.sha256(
       (REPO/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest(),
   env_modes=dict(mode0='V157 original',mode1='V218 Elliptical acceleration',
                mode2='V218 Shirley acceleration'),single_training_seed=True),
   results=rows),indent=2,ensure_ascii=False)+'\n')
 with args.out.with_suffix('.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for r in rows:print(r['algorithm'],r['action_semantics'],r['checkpoint'],
    'sat',round(r['saturation_abs_gt099']*100,2),'D',round(r['delivery_pct'],3),
    'C',round(r['coverage_pct'],3),'Return',round(r['return_mean'],3))
if __name__=='__main__':main()
