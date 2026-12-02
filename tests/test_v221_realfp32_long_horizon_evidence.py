"""Real GPU evidence gates for V221 T200/T1000 and 14-case 2x2 alias+Q-bias factorial.
No source or trained baseline modification.
"""
from pathlib import Path
import json,hashlib
import pytest
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/v221_factorial_mask_init_regularization'
E=Path('/workspace/v221_evidence')
def j(p):return json.loads(Path(p).read_text())
def test_source_sha():
 assert hashlib.sha256((ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 assert hashlib.sha256((ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def test_report_has_methods_and_no_fix_claim():
 s=(D/'01_BAO_CAO_GOC_RE_V221_FULL.md').read_text()
 assert 'KHÔNG' in s and 'pre-tanh L2' in s and 'Q bias' in s
 assert 'Val100' in s and 'T1000' in s and 'vanilla' in s
def test_real_evidence_audit_table():
 if not (D/'V221_PROVENANCE_AND_NUMERIC_AUDIT.json').exists():pytest.skip('V221 summarized evidence not yet available')
 q=j(D/'V221_PROVENANCE_AND_NUMERIC_AUDIT.json')
 data={(x['variant'],x['t']):x for x in q['GPU_real_training']}
 assert len(data)==11
 v=data['original_MATD3',1000]
 p=data['pre_tanh_L2_0p001',1000]
 m=data['actor_alive_mask',1000]
 a=data['Adam_actor_eps_0p01',1000]
 assert v['actor_saturation_fraction']==1.
 assert p['actor_saturation_fraction']==0.
 assert m['actor_saturation_fraction']==1.
 assert abs(p['Val100_delivery_pct']-32.1333333)<.001
 assert abs(p['Val100_coverage_pct']-38.355)<.001
 assert a['actor_saturation_fraction']>.9
 assert data['DDPG_last_uniform_0p003',200]['actor_saturation_fraction']==1.
 assert data['orthogonal_final_gain_0p01',200]['actor_saturation_fraction']==1.
 assert data['AdamW_actor_wd_0p01',200]['actor_saturation_fraction']==1.
 assert q['actor_t200_bitwise_mask_vs_vanilla'] and q['actor_t1000_bitwise_mask_vs_vanilla']
def test_synthetic_true_2_by_2_interaction():
 p=E/'V221_SYNTHETIC_Q_14_FACTORIAL_REAL_WARP_INIT_CPU_FP32_SEED44.json'
 if not p.exists():pytest.skip('Only original Vast GPU evidence')
 rows={d['name']:d for d in j(p)['rows']}
 assert len(rows)==14
 for name in ('C5b_interior_plus_bias_no_alias','C5c_interior_target02_no_alias','C6_aliased_physically_faithful_Q'):
  assert rows[name]['snapshots']['150']['sat']==0.
 assert rows['C7_aliased_plus_Q_approx_bias']['snapshots']['150']['sat']==1.
 assert rows['C9_pretanh_L2']['snapshots']['150']['sat']==0.
 assert rows['C9_pretanh_L2']['snapshots']['150']['disk_out']==1.
def test_trainings_all_fp32_and_no_changes_to_frozen_yaml():
 if not E.exists():pytest.skip('Only original Vast evidence')
 for folder in ('actor_alive_mask_T1000','preg_T1000','adam_eps001_T1000',
                'small_ddpg_T240','orthogonal_small_T240','adamw_wd01_T240'):
  d=j(E/folder/'V221_VERIFIED.json')
  assert d['F32'] and d['original_scenario'] and d['lr']==.0003 and d['policy_delay']==2
  assert d['updates']==(4*(d['steps']-127))
  assert d['actor_saturation']['0']==0.
