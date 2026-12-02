"""V222 real GPU and paired Val100 source/evidence invariants."""
from pathlib import Path
import json,hashlib,pytest
ROOT=Path(__file__).resolve().parents[1]
E=Path('/workspace/v222_evidence')
D=ROOT/'docs/v222_reward_observation_causality'
def j(p):return json.loads(Path(p).read_text())
def test_original_algorithm_and_scenario_frozen():
 assert hashlib.sha256((ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashlib.sha256((ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def test_reports_and_CSV_are_present():
 assert (D/'01_V222_BAO_CAO_CANH_BAO.md').is_file()
 assert (D/'V222_GPU_REWARD_OBS_VAL100_MATRIX.csv').is_file()
 assert (D/'V222_REWARD_COMPONENT_CAUSAL_TRACES.csv').is_file()
 data=j(D/'V222_PROVENANCE_AND_NUMERIC_AUDIT.json')
 assert len(data['rows'])==8 and len(data['reward_component_trace'])==20
 assert all(r['original_source'] for r in data['rows'])
def test_real_t1000_saturation_and_val100():
 if not E.exists():pytest.skip('CUDA artifacts only on Vast')
 for name in ('drop_firstvisit','obs_map_zero'):
  x=j(E/(name+'_T1000/V222_VERIFIED.json'))
  assert x['FP32'] and x['lr']==.0003 and x['policy_delay']==2
  assert x['updates']==3492 and x['vector_steps']==1000
  assert x['probe']['1000']['sat']==1.
  val=j(E/f'val100_{name}_T1000.json')
  assert val['metrics_mean']['safety_failed']==0.
  assert val['metrics_mean']['gcs_delivery_pct']<32.73334
def test_val100_actor_map_matches_training_transform():
 train=(ROOT/'scripts/gpu/v222_runner.py').read_text()
 eval_=(ROOT/'scripts/gpu/v222_val100_matched_observation.py').read_text()
 probe=(ROOT/'scripts/gpu/v222_masked_map_geometry.py').read_text()
 assert 'out[...,14:514]=0.0' in train
 assert 'v[...,14:514]=0.0' in eval_
 assert 'obs[...,14:514]=0.0' in probe
 assert "return old(v,deterministic=deterministic" in eval_
def test_original_reward_components_not_physics_mutation():
 s=(ROOT/'scripts/gpu/v222_runner.py').read_text()
 assert "new_rew=rew-component" in s
 assert "return original_store(replay,old,state,action,new_rew" in s
 assert "wp.to_torch(world.buffers['reward_components'])" in s
 assert 'world.step(' not in s
def test_original_baseline_is_better_val100_on_one_seed():
 m=j(D/'V222_PROVENANCE_AND_NUMERIC_AUDIT.json')
 d={(x['mode'],x['vector_step']):x for x in m['rows']}
 v=d['original_vanilla',1000]
 for name in ('drop_firstvisit','obs_map_zero'):
  a=d[name,1000]
  assert a['return_mean']<v['return_mean']
  assert a['delivery_pct']<v['delivery_pct']
  assert a['coverage_pct']<v['coverage_pct']
  assert a['saturation']==v['saturation']==1.
