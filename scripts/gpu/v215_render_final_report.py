#!/usr/bin/env python3
"""Render V215 published report strictly from all 9 completed real Val100 results."""
from pathlib import Path
import json
R=Path('/workspace/uav_v215_environment_disk_ablation_20261202')
e=Path('/workspace/v215_evidence')
doc=R/'docs/v215_action_aliasing'
s=json.loads((doc/'REAL_GPU_RESULT_TABLE.json').read_text())
assert len(s['val100'])==9 and len(s['paired_world_95pct_t_intervals_not_seed_generalization'])==6
order=['control_matd3_t1000','penalty_trained_matd3_t1000','elliptical_matd3_t1000',
'control_matd3_t200','elliptical_matd3_t200','gauge_matd3_t200','penalty_trained_matd3_t200',
'control_masac_t200','elliptical_masac_t200']
intro="""# V215 — Real paired Val100 and completed 1024-episode learning trials

**This document is generated from the original GPU validation JSON, not hand-estimated.**
All numbers are means over the same 100 seed144044 heldout V157 worlds. For
penalty-trained policies, the reward penalty is disabled DURING validation
so Return uses the original V157 task objective. Nonlegacy decoders remain
enabled during their own validation; changing decoder changes the MDP.

## A. Original task scorecard

| Checkpoint / action decoder | Return mean | GCS Delivery (%) | Team Coverage (%) | Local Discovery (%) | GCS delivered Coverage (%) |
|---|---:|---:|---:|---:|---:|
"""
lines=[intro]
for name in order:
 d=s['val100'][name]
 def f(k):return f"{d[k]:.4f}" if isinstance(d.get(k),(int,float)) else 'n/a'
 lines.append(f"| {name} | {f('return_mean')} | {f('gcs_delivery_pct')} | {f('team_coverage_pct')} | {f('local_target_discovery_pct')} | {f('gcs_delivered_coverage_pct')} |\n")
lines.append("""
## B. Same heldout world paired differences (single training seed)

*95% approximate paired t-interval on world-level matched differences; it is
NOT confidence across independent training seeds. Comparator must match
algorithm and training vector-step budget.*

| Comparison | Paired delta mean Return | Approximate 95% CI | Delta Discovery | Delta Delivery | Delta Coverage |
|---|---:|---|---:|---:|---:|
""")
for name,md in s['paired_world_95pct_t_intervals_not_seed_generalization'].items():
 if 'return' not in md:continue
 r=md['return']
 def delta(k):
  v=md.get(k,{}).get('paired_delta_mean')
  return f'{v:+.4f}' if v is not None else 'n/a'
 lines.append(f"| {name} | {r['paired_delta_mean']:+.4f} | [{r['paired_95pct_CI_t_approx'][0]:+.4f}, {r['paired_95pct_CI_t_approx'][1]:+.4f}] | {delta('local_target_discovery_pct')} | {delta('gcs_delivery_pct')} | {delta('team_coverage_pct')} |\n")
lines.append("""
## C. Learning endpoint (T1000) on identical MATD3 update budget

| Mode | Completed episodes | Updates | Saturation at T1000 (abs(tanh)>0.99) | Mean abs raw actor logit |
|---|---:|---:|---:|---:|
""")
for name in ('control_matd3_1000','penalty_l2_matd3_1000','elliptical_matd3_1000'):
 d=s['all_runs'][name]
 lines.append(f"| {name} | {d['train_episodes_completed']} | {d['critic_updates']} | {d['T1000_saturation_gt_0_99']*100:.2f}% | {d['T1000_mean_abs_z']:.5f} |\n")
lines.append("""
## D. Decision with evidence levels

- Vanilla MATD3 T1000 is still 100% saturated. It remains ORIGINAL algorithm and
  ORIGINAL task baseline, not a success at preventing saturation.
- Elliptical decoder and linear residual-penalty w=.10 do not improve tanh and
  do not beat legacy MATD3 on matched T1000 Return / Delivery / Coverage.
- Gauge decoder is worse at matched T200 validation; no reason to promote.
- MASAC original has no early tanh saturation at T200, but its task Delivery/
  Coverage may be worse despite higher reward; do not select by return alone.
- Shirley concentric physical mapping is benchmarked, CPU/Warp parity is
  verified, but NO training/Val100 was performed for that mode; its performance
  remains unknown.
- Full baseline learner and V157 YAML source SHA unchanged. Only MDP
  environment ablation code in this branch, behind explicit env flags.
- Number of training seeds: 1. No full 20,000 train-episode run or heldout
  Test1000. Results should not be generalized to every training seed.
- Root cause is NOT simply raw observation values outside [-1,1]. Evidence
  supports state/action aliasing through disk projection and the acceleration
  cap, critic Q1 outward action-gradient, tanh Jacobian collapse. Adam scaling,
  reward profile and critic state normalization are plausible upstream factors
  not individually causally isolated by this ablation.
""")
out=doc/'RESULTS_ALL_REAL_GPU_VAL100.md'
out.write_text(''.join(lines))
readme=doc/'README.md'
body=readme.read_text()
tag='\n## 9. Actual Val100 comparison and decision\n'
body=body.split(tag)[0]+tag+'\nValidated **all nine** real GPU paired 100-world checkpoint evaluations, recorded in '+out.name+'. Training to 1,000 vector steps means exactly 1,024 complete episodes, **not** 20,000. None of the studied MATD3 decoder/penalty variants stopped tanh saturation. Report includes paired confidence intervals on worlds conditional on only one training seed. See real raw JSON in evidence folder.\n'
readme.write_text(body)
print('RENDERED_FINAL',out,'val100',len(s['val100']),'pairs',len(s['paired_world_95pct_t_intervals_not_seed_generalization']))
