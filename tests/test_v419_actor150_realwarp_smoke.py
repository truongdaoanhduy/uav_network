"""Small genuine Warp CPU rehearsal of Actor150 / paired val / best-only heldout."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/'baselines_clean/unified_e2e_train_eval_2xt4.py'
EVAL=ROOT/'scripts/v419_deferred_val100_test1000.py'


@pytest.mark.parametrize('algo',['matd3','masac'])
def test_rehearsal_end_to_end_realwarp_cpu(tmp_path,algo):
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'research/zhang_xue/src'),
                                      str(ROOT/'baselines/matd3_masac/src'),env.get('PYTHONPATH','')])
    def call(args):
        p=subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,
                         capture_output=True,text=True,timeout=120)
        assert p.returncode==0,p.stdout+'\n'+p.stderr
        return p.stdout
    call([TRAIN,'--mode','single_gpu','--device','cpu','--algo',algo,'--seed','44',
          '--tau','0.01','--num-envs','2','--replay-capacity','16',
          '--batch-size','4','--utd','4','--outer-steps','5','--warmup-outer-steps','2',
          '--horizon','3','--obs-dim','91','--cont-dim','5','--disc-dim','8',
          '--eval-envs','0','--eval-interval','0','--log-interval','2',
          '--checkpoint-dir',tmp_path,'--actor-snapshot-every','3','--training-fig10-metrics',
          '--training-top20','--top20-min-episodes','1'])
    bank=json.loads((tmp_path/'actor_bank/manifest.json').read_text())
    assert bank['seed']==44 and bank['complete']
    assert [s['vector_step'] for s in bank['snapshots']]==[0,3,5]
    top=json.loads((tmp_path/'top20_bank/manifest.json').read_text())
    assert top['complete'] and top['capacity']==20
    assert top['candidates'] and {s['vector_step'] for s in top['candidates']}=={4}
    output=call([EVAL,'--bank-dir',tmp_path/'actor_bank','--device','cpu',
                 '--validation-episodes','2','--test-episodes','3','--eval-batch-envs','2',
                 '--allow-small-cpu-protocol'])
    assert '"status": "COMPLETE"' in output
    rows=[json.loads(line) for line in
          (tmp_path/'deferred_val100_test1000/validation_snapshots.jsonl').read_text().splitlines()]
    assert len(rows)==3
    top_rows=[json.loads(line) for line in
          (tmp_path/'deferred_val100_test1000/validation_top20_candidates.jsonl').read_text().splitlines()]
    assert len(top_rows)==1 and top_rows[0]['vector_step']==4
    # Plot-only feed excludes all Top20-only steps.
    assert 4 not in {r['vector_step'] for r in rows}
    assert all(r['vector_step'] in [0,3,5] for r in rows)
    assert {r['eval_seed_base'] for r in rows}=={1000000044}
    assert all(len(r['metrics']['episode_records'])==2 for r in rows)
    assert all(r['paired_seed_bank'] and r['deterministic'] for r in rows)
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    assert all(r['seed_protocol']==PROTOCOL for r in rows)
    assert all(r['case_seeds']==[1000000044,1000000045] for r in rows)
    assert all(r['case_map_sha256']==rows[0]['case_map_sha256'] for r in rows)
    best=json.loads((tmp_path/'deferred_val100_test1000/best_validation.json').read_text())
    test=json.loads((tmp_path/'deferred_val100_test1000/heldout_test.json').read_text())
    assert test['requested_episodes']==3
    assert test['eval_seed_base']==2000000044
    assert best['best_actor_sha256']==test['actor_sha256']
    assert best['best_actor_step'] in [0,3,4,5]
    assert best['best_actor_origin'] in ('actor150_plot','top20_selection_only')
    assert test['case_seeds']==[2000000044,2000000045,2000000046]
    assert len(set(test['case_map_sha256']))==3
    assert not set(test['case_seeds'])&set(rows[0]['case_seeds'])
    # Deterministic paired policy evaluation must reproduce identical
    # physical worlds and per-world metrics for the SAME actor and seed bank.
    from baselines_clean.v419_actor_bank import read_bank
    from scripts.v419_deferred_val100_test1000 import _eval_snapshot
    bank_dict=read_bank(tmp_path/'actor_bank')
    snap=bank_dict['snapshots'][1]
    kwargs=dict(bank=bank_dict,snapshot=snap,bank_dir=tmp_path/'actor_bank',
                device='cpu',eval_episodes=2,batch_envs=2,base_seed=1000000044)
    assert _eval_snapshot(**kwargs)['metrics']==_eval_snapshot(**kwargs)['metrics']
    # Independent episode identity remains fixed when the execution batch changes.
    kwargs['seed_protocol']=PROTOCOL
    together=_eval_snapshot(**kwargs)
    kwargs['batch_envs']=1
    separately=_eval_snapshot(**kwargs)
    assert together['seed_bank_id']==separately['seed_bank_id']
    from baselines_clean.eval_numeric_comparison_v421 import compare_evaluations
    comparison=compare_evaluations(together,separately)
    (tmp_path/'batch_numeric_comparison.json').write_text(json.dumps(comparison,indent=2))
    assert comparison['passed'],comparison
    # Restarting the evaluator must NOT evaluate the held-out test a second time.
    before=(tmp_path/'deferred_val100_test1000/heldout_test.json').read_bytes()
    same=call([EVAL,'--bank-dir',tmp_path/'actor_bank','--device','cpu',
                 '--validation-episodes','2','--test-episodes','3','--eval-batch-envs','2',
                 '--allow-small-cpu-protocol'])
    assert '"status": "COMPLETE"' in same
    assert (tmp_path/'deferred_val100_test1000/heldout_test.json').read_bytes()==before
