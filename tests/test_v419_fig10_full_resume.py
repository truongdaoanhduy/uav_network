"""Exact training-only full-session replay must reproduce Fig10 raw JSONL bytes."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'baselines_clean' / 'unified_e2e_train_eval_2xt4.py'


def test_fig10_full_session_resume_jsonl_exact_cpu(tmp_path):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT),str(ROOT/'research/zhang_xue/src'),
                                         str(ROOT/'baselines/matd3_masac/src'),
                                         env.get('PYTHONPATH','')])
    args = [sys.executable,str(RUNNER),'--mode','single_gpu','--device','cpu',
            '--algo','matd3','--tau','0.01','--num-envs','2',
            '--replay-capacity','16','--batch-size','4','--utd','4',
            '--warmup-outer-steps','2','--horizon','3','--obs-dim','91',
            '--cont-dim','5','--disc-dim','8','--eval-envs','0','--eval-interval','0',
            '--log-interval','2','--checkpoint-interval','5',
            '--training-fig10-metrics','--checkpoint-dir',str(tmp_path)]
    def run(*extra):
        p=subprocess.run([*args,*extra],cwd=ROOT,env=env,capture_output=True,text=True,timeout=100)
        assert p.returncode==0, p.stdout+'\n'+p.stderr
        assert '"last_eval": null' in p.stdout
        return p.stdout
    run('--outer-steps','9')
    rec=tmp_path/'fig10_training_episodes.jsonl'
    wins=tmp_path/'fig10_training_windows.jsonl'
    before=(rec.read_bytes(),wins.read_bytes())
    cp=tmp_path/'matd3_seed44_latest_full_session.pt'
    assert cp.is_file()
    text=run('--outer-steps','9','--resume-from',str(cp))
    assert '(step=5, updates=12)' in text
    assert (rec.read_bytes(),wins.read_bytes())==before
    assert before[0].count(b'\n')==6
