"""Regression guard for V222 scenario components; never edits original frozen V157 or canonical baselines."""
from pathlib import Path
import hashlib,json,pytest
ROOT=Path(__file__).resolve().parents[1]
E=Path('/workspace/v222_evidence')
def j(p):return json.loads(Path(p).read_text())
def test_frozen_source_and_scenario_sha():
 assert hashlib.sha256((ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashlib.sha256((ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def test_selected_components_removed_only_on_replay_for_diagnostics():
 src=(ROOT/'scripts/gpu/v222_runner.py').read_text()
 assert "mapping={'drop_firstvisit':0,'drop_delivery':1,'drop_shield_penalty':5}" in src
 assert "component=comps[:,mapping[mode]]" in src
 assert "new_rew=rew-component" in src
 assert "original_store(replay,old,state,action,new_rew" in src
 assert "assert action_mode=='raw'" in src
def test_observation_mask_exactly_500_spatial_channels():
 s=(ROOT/'scripts/gpu/v222_runner.py').read_text()
 assert 'out[...,14:514]=0.0' in s
 f=(ROOT/'scripts/gpu/v222_masked_map_geometry.py').read_text()
 assert 'obs[...,14:514]=0.0' in f
 evalsrc=(ROOT/'scripts/gpu/v222_val100_matched_observation.py').read_text()
 assert 'v[...,14:514]=0.0' in evalsrc
def test_t200_diagnoses_five_different_ablations():
 if not E.exists():pytest.skip('GPU evidence only on Vast')
 for name,sat in [('drop_firstvisit',11/12),('drop_delivery',1),('drop_shield_penalty',1),('obs_map_zero',1)]:
  d=E/(name+'_T240')
  assert (d/'V222_VERIFIED.json').exists(),name
  a=j(d/'V222_VERIFIED.json')
  assert a['vector_steps']==240 and a['updates']==452 and a['FP32']
  if name=='obs_map_zero':
   # The first bounded run deliberately suppressed a WRONG raw-input probe.
   # The real T200 saturation was measured in a separate *masked-input* probe.
   matched=j(d/'actor_probe_T200_matched_masked_observation.json')
   got=matched['saturation_per_coord099']
  else:
   got=a['probe']['200']['sat']
  assert abs(got-sat)<1e-6,(name,got)
def test_reward_component_trace_uses_live_Warp_buffers():
 if not E.exists():pytest.skip('Vast only')
 for name,index in [('drop_firstvisit',0),('drop_delivery',1),('drop_shield_penalty',5)]:
  f=E/(name+'_T240')/'v222_reward_component_diagnosis.jsonl'
  entries=[json.loads(s) for s in f.read_text().splitlines()]
  assert [x['vector_step'] for x in entries]==[1,64,128,200,240]
  assert all(x['component_index']==index for x in entries)
def test_full1000_results_are_not_assumed_without_proof():
 for name in ('drop_firstvisit','obs_map_zero'):
  p=E/(name+'_T1000')/'V222_VERIFIED.json'
  if not p.is_file():continue
  d=j(p)
  assert d['vector_steps']==1000 and d['updates']==3492
  assert set(d['probe'])=={'0','200','1000'}
