"""V221 invariant tests. Diagnostic-only source; original frozen V157/algorithm preserved."""
from pathlib import Path
import hashlib,json
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/'scripts/gpu/v221_alive_mask_bmm_matd3.py'
FACTORIAL=Path('/workspace/v221_evidence/V221_SYNTHETIC_Q_14_FACTORIAL_REAL_WARP_INIT_CPU_FP32_SEED44.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test_source_freeze():
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def test_isolated_alive_mask_layer_not_vanilla():
 assert 'alive=(obs.transpose(0,1)[...,9]>0.5)' in N.read_text()
 assert '(q_pi*alive).sum(dim=1)/alive.sum(dim=1).clamp_min(1.0)' in N.read_text()
 assert 'class AliveMaskedIndependentBMMMATD3' in N.read_text()
 assert 'loss_a = -q_pi.mean()' in (ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_text()
def test_mask_identity_when_all_alive():
 torch.manual_seed(0)
 q=torch.randn(6,2048,dtype=torch.float32)
 mask=torch.ones_like(q)
 base=-q.mean(dim=1)
 masked=-(q*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
 assert torch.allclose(base,masked,rtol=2e-7,atol=1e-7)
def test_mask_zero_gradient_for_inactive_and_skip_actors():
 q=torch.tensor([[1.,5.,9.],[2.,4.,7.]],requires_grad=True)
 alive=torch.tensor([[1.,0.,1.],[0.,0.,0.]])
 loss=(-(q*alive).sum(1)/alive.sum(1).clamp_min(1)).sum()
 loss.backward()
 assert torch.allclose(q.grad[0],torch.tensor([-.5,0.,-.5]))
 assert torch.all(q.grad[1]==0.)
def test_synthetic_q_factorial_separate_critic_error_and_alias():
 if not FACTORIAL.exists():pytest.skip('Only original Vast GPU evidence host')
 d=json.loads(FACTORIAL.read_text());r={x['name']:x for x in d['rows']}
 assert d['num_cases']==14
 assert r['C0_outward_adam']['snapshots']['150']['sat']==1
 assert r['C1_outward_sgd']['snapshots']['150']['sat']==0
 assert r['C4a_DDPG_last_init']['snapshots']['150']['sat']==1
 assert r['C4b_orthogonal_last_init']['snapshots']['150']['sat']==1
 assert r['C5_interior_Q']['snapshots']['150']['sat']==0
 assert r['C5b_interior_plus_bias_no_alias']['snapshots']['150']['sat']==0
 assert r['C5c_interior_target02_no_alias']['snapshots']['150']['sat']==0
 assert r['C6_aliased_physically_faithful_Q']['snapshots']['150']['sat']==0
 assert r['C7_aliased_plus_Q_approx_bias']['snapshots']['150']['sat']==1
 assert r['C9_pretanh_L2']['snapshots']['150']['sat']==0
 assert r['C9_pretanh_L2']['snapshots']['150']['disk_out']==1
def test_real_gpu_early_alive_mask_not_root_cause():
 p=Path('/workspace/v221_evidence/actor_alive_mask_T240/V221_VERIFIED.json')
 if not p.exists():pytest.skip('Only Vast GPU host')
 d=json.loads(p.read_text())
 assert d['actor_saturation']['200']==1
 assert all(x['dead_rows']==0 for x in d['alive_snapshots'])
def test_real_gpu_small_final_actor_init_cannot_stop_saturation_early():
 for kind in ('small_ddpg','orthogonal_small'):
  p=Path('/workspace/v221_evidence')/(kind+'_T240/V221_VERIFIED.json')
  if not p.exists():pytest.skip('Only Vast GPU host')
  d=json.loads(p.read_text())
  assert d['actor_saturation']['0']==0
  assert d['actor_saturation']['200']==1
