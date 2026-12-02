"""Verify frozen V157/algorithm and the causal evidence matrix (real GPU artifacts via explicit env)."""
from pathlib import Path
import hashlib,json,os
import pytest
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/v220_causal_tanh'
SRC=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
YAML=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
R=ROOT/'scripts/gpu/replay_v84.py'
E=Path(os.environ.get('V220_EVIDENCE','/workspace/v220_evidence'))

def test_original_actor_critic_and_v157_unchanged():
 assert hashlib.sha256(SRC.read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashlib.sha256(YAML.read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'

def test_original_actor_critic_is_plain_relu_and_no_custom_init():
 s=SRC.read_text()
 assert 'return nn.Sequential(*layers)' in s
 assert 'nn.Linear(prev, out_dim)' in s
 assert 'nn.ReLU()' in s
 assert 'initialization != "default"' in s
 assert 'loss_a = -q_pi.mean()' in s
 assert 'self.updates % self.policy_delay == 0' in s
 assert 'self.actor_opts = [torch.optim.Adam' in s

def test_original_replay_raw_action_not_vsafe_relabelling():
 s=R.read_text()
 assert 'if mode=="raw":' in s
 assert 'replay.add_batch(old,state,action,rew,nextobs,nextstate,term)' in s
 assert 'executed=(safe/float(params.v_max_mps))' in s
 assert 'exec_action=Action(executed,action.destination)' in s

def test_gradient_math_and_q_counterfactual_source():
 s=(ROOT/'scripts/gpu/v199_independent_bmm.py').read_text()
 assert 'predicted=torch.tanh(_fwd(self.actors' in s
 assert '_counterfactuals(state,act,predicted)' in s
 assert 'per_actor=-_critic_fwd(self,self.critics_q1,inp).mean(dim=1)' in s
 assert 'logps=torch.stack(logps)' in s

def test_report_exists_and_has_causal_not_fix_scope():
 s=(D/'01_BAO_CAO_NGUYEN_NHAN_CHINH_XAC_VI.md').read_text()
 assert 'KHÔNG' in s or 'không' in s
 assert 'Adam' in s and 'entropy' in s and 'Shield' in s
 assert 'critic' in s.lower()

@pytest.mark.skipif(not (D/'V220_CAUSAL_EVIDENCE_AGGREGATED.json').exists(),reason="No evidence summary")
def test_13_real_gpu_causal_rows():
 d=json.loads((D/'V220_CAUSAL_EVIDENCE_AGGREGATED.json').read_text());rows=d['real_gpu_matd3_masac']
 assert len(rows)==13 and all(x['updates']==452 for x in rows)
 assert all(x['original_V157_YAML_sha256']==hashlib.sha256(YAML.read_bytes()).hexdigest() for x in rows)
 lookup={(r['algorithm'],r['intervention']):r for r in rows}
 assert lookup['matd3','control']['saturation_T200']==1
 assert lookup['matd3','critic_frozen']['saturation_T200']==1
 assert lookup['matd3','reward_zero']['saturation_T200']>.9
 assert lookup['matd3','terminal_one']['saturation_T200']==1
 for k in ('actor_frozen','actor_sgd','critic_action_blind','critic_frozen_actor_sgd','critic_frozen_adam_eps001'):
  assert lookup['matd3',k]['saturation_T200']==0
 assert lookup['matd3','critic_action_blind']['Q1_abs_gradient_update448']==0
 assert lookup['masac','control']['saturation_T200']==0
 assert lookup['masac','critic_frozen']['saturation_T200']==0
 assert lookup['masac','masac_alpha_zero']['saturation_T200']==1
 assert lookup['masac','masac_alpha_zero_critic_frozen']['saturation_T200']>.9

@pytest.mark.skipif(not (D/'V220_CAUSAL_EVIDENCE_AGGREGATED.json').exists(),reason="No evidence summary")
def test_12_random_seed_offline_controls():
 d=json.loads((D/'V220_CAUSAL_EVIDENCE_AGGREGATED.json').read_text())
 o=d['offline_original_12seeds']['original_full_features_and_3318_critic_state']
 assert o['adam']['mean_sat']==.875
 assert o['adam']['n_all_sat']==9
 assert o['sgd']['mean_sat']==0
 for c in ('all_features_zero','telemetry_only','low_dim_critic'):
  assert d['offline_observation_causality'][c]['adam']['mean_sat']>0
  assert d['offline_observation_causality'][c]['sgd']['mean_sat']==0

@pytest.mark.skipif(not E.is_dir(),reason="Original real CUDA evidence directory unavailable on this host")
def test_all_original_bounded_runs_and_1000_source_present():
 folders=('control_original_240','critic_frozen_240','reward_zero_240','terminal_one_240',
  'actor_frozen_240','critic_action_blind_240','actor_sgd_240','critic_frozen_actor_sgd_240',
  'critic_frozen_adam_eps001_240','masac_control_240','masac_critic_frozen_240',
  'masac_alpha_zero_240','masac_alpha_zero_critic_frozen_240')
 for folder in folders:
  p=E/folder
  assert (p/'bounded_result.json').is_file(),folder
  d=json.loads((p/'bounded_result.json').read_text())
  assert d['world_steps']==240 and d['updates']==452
  assert (p/'actors/actor_step00000200.pt').is_file()
  assert (p/'critic_action_gradient.jsonl').is_file()
