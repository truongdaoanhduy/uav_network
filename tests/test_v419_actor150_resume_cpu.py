"""Real Warp CPU: after crash, full-session resume rolls back future actor bank."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from baselines_clean.v419_actor_bank import _atomic_json,sha256_file,read_bank
from baselines_clean.v419_top20_training import read_top20

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'baselines_clean/unified_e2e_train_eval_2xt4.py'


def test_exact_full_session_resume_quarantines_and_regenerates_future_actor(tmp_path):
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'research/zhang_xue/src'),
                                      str(ROOT/'baselines/matd3_masac/src'),env.get('PYTHONPATH','')])
    args=[sys.executable,str(RUN),'--mode','single_gpu','--device','cpu',
          '--algo','matd3','--seed','44','--tau','0.01',
          '--num-envs','2','--replay-capacity','16','--batch-size','4',
          '--utd','4','--outer-steps','6','--warmup-outer-steps','2',
          '--horizon','3','--obs-dim','91','--cont-dim','5','--disc-dim','8',
          '--eval-envs','0','--eval-interval','0','--log-interval','2',
          '--checkpoint-interval','4','--actor-snapshot-every','2',
          '--training-fig10-metrics','--training-top20','--top20-min-episodes','1',
          '--checkpoint-dir',str(tmp_path)]
    def run(extra):
        p=subprocess.run(args+extra,cwd=ROOT,env=env,capture_output=True,text=True,timeout=100)
        assert p.returncode==0,p.stdout+'\n'+p.stderr
        return p.stdout
    run([])
    root=tmp_path/'actor_bank'
    before=read_bank(root)
    assert [s['vector_step'] for s in before['snapshots']]==[0,2,4,6]
    final_sha=before['snapshots'][-1]['sha256']
    top_before=read_top20(tmp_path/'top20_bank')
    top_sha={s['vector_step']:s['sha256'] for s in top_before['candidates']}
    original_jsonl=(tmp_path/'fig10_training_episodes.jsonl').read_bytes()
    # Emulate a crash after step 6 but BEFORE training finalized the bank;
    # the most recent rolling full-session checkpoint is at step 4.
    bank=json.loads((root/'manifest.json').read_text())
    bank['complete']=False
    bank['final_step']=None
    _atomic_json(root/'manifest.json',bank)
    tbank=json.loads((tmp_path/'top20_bank/manifest.json').read_text())
    tbank['complete']=False
    tbank['final_step']=None
    _atomic_json(tmp_path/'top20_bank/manifest.json',tbank)
    ckpt=tmp_path/'matd3_seed44_latest_full_session.pt'
    assert ckpt.is_file()
    output=run(['--resume-from',str(ckpt)])
    assert '(step=4, updates=8)' in output
    after=read_bank(root)
    assert [s['vector_step'] for s in after['snapshots']]==[0,2,4,6]
    assert after['snapshots'][-1]['sha256']==final_sha
    top_after=read_top20(tmp_path/'top20_bank')
    assert {s['vector_step']:s['sha256'] for s in top_after['candidates']}==top_sha
    assert (tmp_path/'fig10_training_episodes.jsonl').read_bytes()==original_jsonl
    orphaned=list(root.glob('orphaned_after_resume_at_00000004_*'))
    assert len(orphaned)==1
    assert sha256_file(orphaned[0]/'actor_step00000006.pt')==final_sha
