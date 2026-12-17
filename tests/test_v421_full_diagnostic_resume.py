"""Full-session resume preserves mid-window diagnostic and reward aggregates."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize("contact_rule",["v420","v421_closed"])
def test_mid_window_checkpoint_reproduces_next_complete_diagnostic_point(tmp_path,contact_rule):
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join((str(root),str(root/'research/zhang_xue/src'),str(root/'baselines/matd3_masac/src')))
    common=[sys.executable,str(root/'baselines_clean/unified_e2e_train_eval_2xt4.py'),
        '--mode','single_gpu','--device','cpu','--algo','matd3','--seed','44','--tau','.01',
        '--contact-rule',contact_rule,'--boundary-capacity','0',
        '--num-envs','2','--replay-capacity','16','--batch-size','4','--utd','4',
        '--warmup-outer-steps','2','--horizon','3','--obs-dim','91','--cont-dim','5','--disc-dim','8',
        '--eval-envs','0','--eval-interval','0','--log-interval','4','--checkpoint-interval','3',
        '--actor-snapshot-every','2','--training-fig10-metrics','--save-full-checkpoint']
    def run(folder,steps,extra=()):
        result=subprocess.run(common+['--outer-steps',str(steps),'--checkpoint-dir',str(folder),*extra],
            cwd=root,env=env,capture_output=True,text=True,timeout=120)
        assert result.returncode==0,result.stdout+'\n'+result.stderr
    reference=tmp_path/'reference';split=tmp_path/'split'
    run(reference,8);run(split,7)
    checkpoint=split/'matd3_seed44_latest_full_session.pt'
    run(split,8,['--resume-from',str(checkpoint)])
    branches=list(tmp_path.glob('split.resume_step00000006_*'));assert len(branches)==1
    def points(folder):
        return [json.loads(x)['point'] for x in (folder/'training_diagnostics.jsonl').read_text().splitlines()]
    expected=points(reference)[-1];actual=points(branches[0])[-1]
    assert expected['Training/vector_step']==actual['Training/vector_step']==8
    excluded={'Training/throughput_transitions_per_s'}
    assert {k:v for k,v in actual.items() if k not in excluded}=={
        k:v for k,v in expected.items() if k not in excluded}
