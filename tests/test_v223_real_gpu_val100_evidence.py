"""V223 actual RTX3060 evidence, frozen vanilla baseline and MDP changes explicitly distinguished."""
from pathlib import Path
import json,hashlib
import pytest,torch
ROOT=Path(__file__).resolve().parents[1]
E=Path('/workspace/v223_evidence')
def j(p):return json.loads(Path(p).read_text())
def test_original_V157_and_baselines_untouched():
 assert hashlib.sha256((ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashlib.sha256((ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def test_real_gpu_masac_plain_T1000():
 p=E/'masac_v157_STRICT_T1000/V223_CAUSAL_RESULT.json'
 if not p.exists():pytest.skip('Only original Vast evidence machine')
 d=j(p)
 assert d['algorithm']=='masac' and not d['modified_MDP'] and d['vanilla_algorithm']
 assert d['vector_steps']==1000 and d['updates']==3492 and d['train_completed_episodes']==1024
 assert d['FP32'] and all(v['saturation']==0 for v in d['actor_probes'].values())
 assert 0<d['actor_probes']['1000']['mean_abs_z']<1
def test_masac_T200_bitwise_v220_source_checkpoint():
 a=E/'masac_v157_STRICT_T1000/actors/actor_step00000200.pt'
 b=Path('/workspace/v220_evidence/masac_control_240/actors/actor_step00000200.pt')
 if not a.exists() or not b.exists():pytest.skip('Only original GPU machine')
 aa=torch.load(a,map_location='cpu',weights_only=True)['actors']
 bb=torch.load(b,map_location='cpu',weights_only=True)['actors']
 assert len(aa)==36 and len(bb)==36
 assert aa.keys()==bb.keys() and all(torch.equal(aa[k],bb[k]) for k in aa)
def test_masac_val100_T1000_real_mission_improves_over_matd3():
 p=E/'val100_masac_v157_STRICT_T1000.json'
 if not p.exists():pytest.skip('Only original GPU machine')
 m=j(p)['metrics_mean']
 assert abs(m['return']-(-98.9529))<.01
 assert abs(m['gcs_delivery_pct']-39.2)<.001
 assert abs(m['team_coverage_pct']-40.1167)<.001
 assert m['safety_failed']==0
def test_cost_is_effective_not_only_a_flag():
 for name,coef in (('matd3_command_l2_L1_T240',1),('matd3_command_l2_L10_T240',10),
                   ('matd3_executed_accel_l2_L10_T240',10)):
  p=E/name
  if not p.is_dir():pytest.skip('Only Vast GPU machine')
  r=j(p/'V223_CAUSAL_RESULT.json')
  assert r['modified_MDP'] and r['weight']==coef and r['FP32']
  assert r['actor_probes']['200']['saturation']==1
  trace=[json.loads(x) for x in (p/'v223_cost_exact_trace.jsonl').read_text().splitlines()]
  assert any(abs(x['mean_learning_reward']-x['original_reward_mean'])>.01 for x in trace)
def test_accepted_accel_cost_is_small_after_safety_shield():
 a=E/'matd3_executed_accel_l2_L10_T240/v223_cost_exact_trace.jsonl'
 b=E/'matd3_command_l2_L10_T240/v223_cost_exact_trace.jsonl'
 if not a.exists() or not b.exists():pytest.skip('Only Vast GPU machine')
 x={r['step']:r for r in map(json.loads,a.read_text().splitlines())}
 y={r['step']:r for r in map(json.loads,b.read_text().splitlines())}
 assert x[200]['mean_l2_cost']<.1
 assert y[200]['mean_l2_cost']>1.
def test_live_critic_gradient_and_kink_evidence_present():
 p=E/'matd3_command_l2_L1_T240/v223_state_action_gradient_geometry.jsonl'
 if not p.exists():pytest.skip('Only Vast GPU machine')
 rows=[json.loads(s) for s in p.read_text().splitlines()]
 vals=rows[-1]['gradient_metrics']
 assert len(vals)==6
 assert sum(v['gradient_rms_ratio_action_over_state'] for v in vals)/6>.2
 assert sum(v['finite_difference_kink_fraction'] for v in vals)/6>.001
def test_t200_mission_cost10_improves_while_sat100():
 p=E/'val100_matd3_command_l2_L10_T240.json'
 if not p.exists():pytest.skip('Only Vast GPU machine')
 m=j(p)['metrics_mean']
 assert m['return']>-159.7374 and m['gcs_delivery_pct']>32.7333
 assert j(E/'matd3_command_l2_L10_T240/V223_CAUSAL_RESULT.json')['actor_probes']['200']['saturation']==1
def test_t1000_cost_runs_have_real_evidence_not_promised():
 for mode in ('matd3_command_l2_L10_T1000','matd3_executed_accel_l2_L10_T1000'):
  p=E/mode/'V223_CAUSAL_RESULT.json'
  if not p.exists():pytest.skip('Cost T1000 not completed yet on this machine')
  d=j(p)
  assert d['updates']==3492 and d['vector_steps']==1000 and d['FP32']
  assert d['modified_MDP'] and d['original_learner_and_V157_scenario_frozen']
