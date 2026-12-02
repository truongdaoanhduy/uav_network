#!/usr/bin/env python3
"""Generate V216 original-task validation scorecard FROM completed raw GPU JSONs."""
import json
from pathlib import Path
R=Path('/workspace/uav_v216_observation_scaling_20261202')
D=R/'docs/v216_input_scaling'
r=json.loads((D/'REAL_GPU_RESULTS_AND_PAIRED_VAL100.json').read_text())
assert len(r['validation'])==8 and len(r['paired_CI_worlds_single_train_seed'])==5
lines=["# V216 — All true GPU paired Val100 input normalization findings\n\n",
 "**Training is 1 seed44; evaluation is same 100 V157 held-out worlds seed144044.**\n",
 "FP32 all, E1024 B2048 U4, actor/critic LR3e-4, MATD3 delay2, V157 original physics/reward, canonical vanilla algorithms byte identical.\n\n",
 "## Model input shape and range are not sufficient to claim task success\n\n",
 "| Input mode | T200 actor saturation | T1000 actor saturation | T1000 mean abs z | T24 raw/model L2 |\n",
 "|---|---:|---:|---:|---:|\n"]
for name,kind in [('raw','raw'),('semantic_minmax','semantic_minmax'),('semantic_centered','semantic_centered')]:
 t200_r='matd3_raw_T240' if kind=='raw' else f'matd3_{kind}_T240_corrected'
 t1000_r='matd3_raw_T1000' if kind=='raw' else f'matd3_{kind}_T1000_corrected'
 a=r['runs'][t200_r];b=r['runs'][t1000_r]
 range_entry=r['range_audit']['samples']['24'][kind]['whole']['l2_mean']
 lines.append(f"| {kind} | {a['saturation_T200']*100:.3f}% | {b['saturation_T1000']*100:.3f}% | {b['pretanh_abs_T1000']:.4f} | {range_entry:.4f} |\n")
lines+=["\n## Held-out Val100 checkpoint scorecard (100 worlds, original reward)\n\n",
 "| Checkpoint | Return mean | Delivery % | Coverage % | Discovery % |\n","|---|---:|---:|---:|---:|\n"]
order=['matd3_raw_T200','matd3_centered_T200','matd3_minmax_T200',
       'matd3_raw_T1000','matd3_centered_T1000','matd3_minmax_T1000',
       'masac_raw_T200','masac_centered_T200']
for n in order:
 m=r['validation'][n]
 lines.append(f"| {n} | {m['return']:.4f} | {m['gcs_delivery_pct']:.3f} | {m['team_coverage_pct']:.3f} | {m['local_target_discovery_pct']:.3f} |\n")
lines+=["\n## Matched per-world changes relative to ORIGINAL raw policy\n\n",
 "| Comparison | Paired ΔReturn mean | ~95% t CI (world-level) | ΔDelivery (pp) | ΔCoverage (pp) |\n",
 "|---|---:|---|---:|---:|\n"]
for name,metrics in r['paired_CI_worlds_single_train_seed'].items():
 m=metrics['return'];ci=m['approx_95pct_tCI_worlds']
 lines.append(f"| {name} | {m['mean_paired_diff']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {metrics['gcs_delivery_pct']['mean_paired_diff']:+.3f} | {metrics['team_coverage_pct']['mean_paired_diff']:+.3f} |\n")
lines+=["\n## Interpretation and required caution\n\n",
 "- semantic_centered is an observation interface ablation, NOT original frozen V157 representation; original MATD3/MASAC source is unchanged.\n",
 "- semantic_minmax can increase L2 due to 0→-1 on many sparse/no-evidence map cells even though all values fit [-1,1].\n",
 "- T200/T1000 saturation reported on fixed beginning-of-episode V157 worlds; an additional live replay minibatch gradient measurement is distinct, included in logs.\n",
 "- The paired world 95% intervals capture uncertainty across the SAME 100 validation worlds under ONE training seed. Not confidence across independent training seeds, not proof for 20k episodes.\n",
 "- Physics, network, safety shield and original V157 reward unchanged; no additional actor loss, LayerNorm or grad clipping.\n",
 "- Source references: Gymnasium RescaleObservation and NormalizeObservation, IsaacLab observation term scale/clip, RSL-RL normalization config. No claim framework requires all observations in [-1,1].\n"]
p=D/'RESULTS_VAL100_AND_TANH.md'
p.write_text(''.join(lines))
print('REPORT_GENERATED',p)
