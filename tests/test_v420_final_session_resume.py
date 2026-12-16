import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]


def test_final_full_checkpoint_can_continue_without_overwriting_finalized_history(tmp_path):
    out=tmp_path/'run'
    command=[sys.executable,str(ROOT/'baselines_clean/unified_e2e_train_eval_2xt4.py'),
        '--mode','single_gpu','--device','cpu','--algo','matd3','--seed','44','--tau','.01',
        '--num-envs','2','--replay-capacity','16','--batch-size','4','--utd','4',
        '--warmup-outer-steps','2','--horizon','3','--obs-dim','91','--cont-dim','5',
        '--disc-dim','8','--eval-envs','0','--eval-interval','0','--log-interval','2',
        '--checkpoint-interval','4','--actor-snapshot-every','2','--training-fig10-metrics',
        '--training-top20','--top20-min-episodes','1','--save-full-checkpoint',
        '--checkpoint-dir',str(out)]
    def run(extra):
        result=subprocess.run(command+extra,cwd=ROOT,env=os.environ.copy(),
            text=True,capture_output=True,timeout=150)
        assert result.returncode==0,result.stdout+'\n'+result.stderr
    run(['--outer-steps','6'])
    checkpoint=next(out.glob('*_cpu_full_session.pt'))
    payload=torch.load(checkpoint,weights_only=False)
    assert payload['training_top20_state']['manifest']['complete'] is False
    before={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}
    run(['--outer-steps','8','--resume-from',str(checkpoint)])
    for name,value in before.items():assert (out/name).read_bytes()==value,name
    branches=list(tmp_path.glob('run.resume_step00000006_*'))
    assert len(branches)==1
    manifest=json.loads((branches[0]/'actor_bank/manifest.json').read_text())
    assert manifest['complete'] and manifest['final_step']==8
    assert (branches[0]/'RESUME_LINEAGE.json').is_file()


def test_resume_rejects_nonadvancing_outer_step_limit_before_loading_state(tmp_path):
    from baselines_clean.unified_e2e_cli_v414 import build_parser
    from baselines_clean.unified_e2e_common_v414 import FULL_CKPT_SCHEMA,_checkpoint_config,_baseline_source_digest
    from baselines_clean.unified_e2e_checkpoint_v414 import load_full_checkpoint
    args=build_parser().parse_args(['--outer-steps','9'])
    path=tmp_path/'checkpoint.pt'
    torch.save(dict(schema=FULL_CKPT_SCHEMA,algo=args.algo,step=9,
        experiment_contract=_checkpoint_config(args,args.seed),
        baseline_source_sha256=_baseline_source_digest(),training_fig10_state=None,
        training_top20_state=None),path)
    class NeverTouch:
        def __getattr__(self,name):raise AssertionError('Attempted to load state before validating progress')
    with pytest.raises(ValueError,match='outer-steps'):
        load_full_checkpoint(path,args=args,agent=NeverTouch(),replay=NeverTouch(),
                             env=NeverTouch(),device=torch.device('cpu'))
