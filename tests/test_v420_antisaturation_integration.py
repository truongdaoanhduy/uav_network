"""Keep the approved MATD3 loss experiment distinct through every boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from baselines_clean.v419_actor_bank import V419ActorBank
from tests.test_v419_actor150_bank_and_selection import _Mock

ROOT=Path(__file__).resolve().parents[1]


def bank(root,coefficient,**kw):
    return V419ActorBank(root,algo='matd3',seed=44,train_envs=2,stride=2,
        horizon=3,obs_dim=91,cont_dim=5,disc_dim=8,tau=.01,
        xy_geometry='radial_disk',share_param=True,source_digest='source',
        pre_tanh_reg=coefficient,**kw)


def test_profile_uses_approved_coefficient_and_keeps_baseline_default_zero():
    from scripts.v419_train_only_utd4 import build_parser,make_command
    baseline=build_parser().parse_args(['--outer-steps','150'])
    assert baseline.pre_tanh_reg==0 and '--pre-tanh-reg' not in make_command(baseline)
    result=subprocess.run([sys.executable,'scripts/v420_train_antisaturation.py',
        '--outer-steps','150','--dry-run'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    payload=json.loads(result.stdout);cmd=payload['command']
    assert payload['actor_pre_tanh_regularization']==.001
    assert cmd[cmd.index('--pre-tanh-reg')+1]=='0.001'
    for key,val in [('--num-envs','1024'),('--batch-size','2048'),('--replay-capacity','1000000'),
                    ('--utd','4'),('--tau','0.01'),('--horizon','1000'),('--seed','44')]:
        assert cmd[cmd.index(key)+1]==val


def test_builder_and_checkpoint_contract_distinguish_the_loss():
    from baselines_clean.unified_e2e_agents_v414 import build_agent
    from baselines_clean.unified_e2e_cli_v414 import build_parser
    from baselines_clean.unified_e2e_common_v414 import _checkpoint_config
    kw=dict(share_param=True,num_agents=2,obs_dim=16,cont_dim=5,disc_dim=0,
            device=torch.device('cpu'),seed=44,pre_tanh_reg=.001)
    assert build_agent('matd3',**kw).cfg.pre_tanh_reg==.001
    with pytest.raises(ValueError,match='MATD3'):build_agent('masac',**kw)
    args=build_parser().parse_args(['--pre-tanh-reg','.001'])
    assert _checkpoint_config(args,44)['pre_tanh_reg']==.001


def test_actor_bank_capture_and_resume_reject_different_loss_before_mutation(tmp_path):
    agent=_Mock();agent.cfg.pre_tanh_reg=.001
    b=bank(tmp_path/'bank',.001)
    b.capture(agent,step=0,updates=0,completed_episodes=0)
    state=torch.load(b.root/'actor_step00000000.pt',weights_only=True)
    assert state['pre_tanh_reg']==.001
    before={p.name:p.read_bytes() for p in b.root.iterdir()}
    with pytest.raises(ValueError,match='pre_tanh_reg'):bank(b.root,0.,resume_step=0)
    agent.cfg.pre_tanh_reg=0.
    with pytest.raises(ValueError,match='pre_tanh_reg'):
        b.capture(agent,step=2,updates=4,completed_episodes=1)
    assert before=={p.name:p.read_bytes() for p in b.root.iterdir()}


def test_deferred_eval_rejects_different_loss_before_constructing_world(tmp_path):
    from scripts.v419_deferred_val100_test1000 import _eval_snapshot
    agent=_Mock();agent.cfg.pre_tanh_reg=.001
    b=bank(tmp_path/'bank',.001)
    b.capture(agent,step=0,updates=0,completed_episodes=0)
    with pytest.raises(ValueError,match='pre_tanh_reg'):
        _eval_snapshot(bank={**b.meta,'pre_tanh_reg':0.},snapshot=b.manifest['snapshots'][0],
            bank_dir=b.root,device='cpu',eval_episodes=1,batch_envs=1,base_seed=100)


def test_new_diagnostics_keep_actor_update_denominator(tmp_path):
    from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
    args=SimpleNamespace(checkpoint_dir=tmp_path,wandb_online=False)
    hook=V419WandbTrainingHook(args,seed=44,start_step=0,device=torch.device('cpu'))
    hook.update({'critic_loss':1.})
    hook.update({'critic_loss':3.,'actor_loss':2.,'actor_rl_loss':1.5,
                 'actor_pre_tanh_regularization':.5,'pre_tanh_xy_abs_max':10.})
    measured=[float(t) for t in hook.extra_tensors()]
    result=hook.finish_window(measured)
    assert result['critic_loss']==2. and result['actor_loss']==2.
    assert result['actor_rl_loss']==1.5 and result['actor_pre_tanh_regularization']==.5
    assert result['pre_tanh_xy_abs_max']==10.
    hook.close()


def test_regularized_full_session_resumes_and_refuses_baseline_coefficient(tmp_path):
    out=tmp_path/'run'
    cmd=[sys.executable,str(ROOT/'baselines_clean/unified_e2e_train_eval_2xt4.py'),
        '--mode','single_gpu','--device','cpu','--algo','matd3','--seed','44','--tau','.01',
        '--num-envs','2','--replay-capacity','16','--batch-size','4','--utd','4',
        '--warmup-outer-steps','2','--horizon','3','--obs-dim','91','--cont-dim','5',
        '--disc-dim','8','--eval-envs','0','--eval-interval','0','--log-interval','2',
        '--checkpoint-interval','4','--actor-snapshot-every','2','--training-fig10-metrics',
        '--training-top20','--top20-min-episodes','1','--save-full-checkpoint',
        '--checkpoint-dir',str(out)]
    def run(extra):
        return subprocess.run(cmd+extra,cwd=ROOT,env=os.environ.copy(),
            text=True,capture_output=True,timeout=180)
    first=run(['--outer-steps','6','--pre-tanh-reg','.001'])
    assert first.returncode==0,first.stdout+'\n'+first.stderr
    checkpoint=next(out.glob('*_cpu_full_session.pt'))
    payload=torch.load(checkpoint,weights_only=False)
    assert payload['experiment_contract']['pre_tanh_reg']==.001
    assert payload['training_top20_state']['meta']['actor_meta']['pre_tanh_reg']==.001
    before={p.relative_to(out):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    wrong=run(['--outer-steps','8','--resume-from',str(checkpoint)])
    assert wrong.returncode!=0 and 'pre_tanh_reg' in wrong.stdout+wrong.stderr
    for name,value in before.items():assert (out/name).read_bytes()==value
    resumed=run(['--outer-steps','8','--resume-from',str(checkpoint),'--pre-tanh-reg','.001'])
    assert resumed.returncode==0,resumed.stdout+'\n'+resumed.stderr
    for name,value in before.items():assert (out/name).read_bytes()==value
    branch=next(tmp_path.glob('run.resume_step00000006_*'))
    manifest=json.loads((branch/'actor_bank/manifest.json').read_text())
    assert manifest['complete'] and manifest['final_step']==8 and manifest['pre_tanh_reg']==.001
