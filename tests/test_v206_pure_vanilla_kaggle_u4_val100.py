"""V206 Kaggle 2T4 and Vast 1GPU pure canonical MATD3/MASAC, Val100 gates."""
from __future__ import annotations
import hashlib,json,compileall
from pathlib import Path
from types import SimpleNamespace
import pytest
import nbformat
from scripts.gpu.v206_fourway_fp32_val100_plan import HARDWARE,build
from scripts.gpu.v206_run_job import check_source,validate_bounded
from scripts.gpu.v206_build_kaggle_notebooks import build as build_notebook
from scripts.gpu.v196_cuda_compact_replay import compact_bytes
from scripts.gpu.v196_profile_setup import replay_budget
import torch
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('hardware',(list(HARDWARE)))
@pytest.mark.parametrize('episodes',(11000,20000))
def test_plans_four_same_vanilla_configuration_and_val100(hardware,episodes,tmp_path):
 p=build(hardware=hardware,episodes=episodes,destination=tmp_path,validation_episodes=100)
 x=HARDWARE[hardware]
 assert len(p['runs'])==4
 assert (p['batch'],p['updates_per_vector_step'],p['validation_episodes'],p['test_episodes'])==(2048,4,100,1000)
 assert p['envs']==1024
 assert p['replay_ratio']==8
 assert p['replay_gib']==compact_bytes(p['replay_capacity'],p['envs'],obs_storage_dtype='fp32')/2**30
 assert p['replay_capacity']==(524288 if hardware=='kaggle_2xt4' else 1024000 if hardware=='vast_24gb' else 262144)
 assert p['approximate_gpu_budget_gib'] < p['gpu_class_min_gib']
 assert all(p[k] is False for k in ('algorithm_changes','batchnorm','layernorm','critic_huber','grad_clip'))
 for job in p['runs']:
  cmd=job['worker_command_from_actual_parser']
  val=job['deferred_validation_command']
  assert '--execute' not in cmd
  for flag,want in {'--envs':'1024','--batch-size':'2048','--updates-per-step':'4',
       '--replay-capacity':str(p['replay_capacity']),'--replay-backend':'cuda_compact_fp32',
       '--fp32-matmul-precision':'highest','--learning-starts':'131072',
       '--lr-schedule':'constant','--baseline-mode':'canonical_continuous',
       '--replay-action-mode':'raw','--episode-steps':'1000','--seed':'44'}.items():
   assert cmd[cmd.index(flag)+1]==want
  assert val[val.index('--validation-episodes')+1]=='100'
  assert val[val.index('--test-episodes')+1]=='1000'
  assert ('--share-actor-parameters' in cmd)==(job['actor_parameters']=='shared')
  assert ('--independent-bmm' in cmd)==(job['actor_parameters']=='independent')
  assert not any(t in cmd for t in ('--amp-bf16','--amp-fp16','--fused-adam','--v149-per-agent-alpha','--v147-inactive-agent-mask'))
 assert {j['name'] for j in p['runs']}=={'matd3_independent','matd3_shared','masac_independent','masac_shared'}


def test_fp32_replay_1m_t4_exceeds_reserve_but_1m_vast24_possible():
 r1=compact_bytes(1024000,1024,obs_storage_dtype='fp32')/2**30
 r500=compact_bytes(524288,1024,obs_storage_dtype='fp32')/2**30
 assert r1+4 >16
 assert r500+4 <16
 assert r1+5.5 <24


def test_hardware_invalid_validation_rejected(tmp_path):
 with pytest.raises(ValueError,match='EXACT paired Val100'):
  build(hardware='kaggle_2xt4',episodes=11000,validation_episodes=50,destination=tmp_path)
 with pytest.raises(ValueError,match='11k pilot'):
  build(hardware='kaggle_2xt4',episodes=10000,destination=tmp_path)


def test_input_baseline_frozen_scenario_and_code_and_no_bn():
 assert check_source() is True
 source=(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_text()
 assert 'nn.BatchNorm1d' not in source
 assert 'nn.ReLU()' in source
 assert 'nn.Linear(' in source


@pytest.mark.parametrize('algorithm',('matd3','masac'))
def test_kaggle_notebooks_are_two_valid_ui_with_no_implicit_train(algorithm):
 path=f'V206_KAGGLE_UI_{algorithm.upper()}_T4X2_U4_FP32_VAL100.ipynb'
 b=nbformat.from_dict(build_notebook(algorithm))
 nbformat.validate(b)
 assert len(b.cells)>=10
 assert b.metadata.v206_algorithm==algorithm
 for c in b.cells:
  if c.cell_type=='code':compile(''.join(c.source),path,'exec')
 source='\n'.join(''.join(c.source) for c in b.cells if c.cell_type=='code')
 assert "RUN_MODE = 'preflight'" in source
 assert "PARAM_VARIANT = 'independent'" in source
 assert f"ALGORITHM = '{algorithm}'" in source
 assert "ACKNOWLEDGE_COLLAPSE_RISK = False" in source
 assert '--hardware' in source and 'kaggle_2xt4' in source
 assert 'BatchNorm1d' not in source


def test_bounded_exit_is_not_claimed_as_successful_training():
 # Recorded V204 same frozen algorithm / U4, 240 actual RTX3060 Warp steps.
 p=Path('/workspace/releases/V204_KAGGLE_V157_COLLAPSE_AUDIT_20261202/CONTROL_U4_OLD_UPDATE_RATE/bounded_result.json')
 if not p.is_file():pytest.skip('Vast-only regression artifact unavailable')
 data=validate_bounded(p,envs=1024,steps=240,updates_per_vector_step=4)
 assert data['bounded_dataflow_pass'] and not data['full_training_completed']
 assert data['optimizer_updates']==452
 assert data['real_gpu_overflow_checked_steps']==240


def test_v206_actor_saturation_gate_detects_known_bad_u4_snapshot():
 p=Path('/workspace/releases/V206_U4_200STEP_SATURATION_SOURCE_COMPAT.json')
 if not p.exists():pytest.skip('Vast-only real observation artifact unavailable')
 data=json.loads(p.read_text())
 assert data['possible_tanh_collapse'] is True
 assert data['action_abs_gt_099']==1.0
 assert data['sampled_coordinates']==768
 assert data['fp32_input'] and data['fp32_raw']
