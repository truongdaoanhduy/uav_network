"""CPU execution tests of explicitly separated World and learner device wiring."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def test_documented_device_options_are_accepted():
    a=runner.build_parser().parse_args(['--mode','single_gpu',
        '--world-device','cpu','--learner-device','cpu'])
    assert a.device=='cpu' and a.world_device=='cpu'


def test_explicit_cpu_world_preserves_terminal_and_checkpoint_state():
    env=runner._make_env(use_warp=True,num_envs=2,obs_dim=82,cont_dim=4,
        disc_dim=8,horizon=3,device=torch.device('cpu'),world_device='cpu',seed=44)
    obs=env.reset();assert obs.device.type=='cpu'
    assert str(env.world_device)=='cpu' and str(env.learner_device)=='cpu'
    cont=torch.zeros(2,6,4);disc=torch.zeros(2,6,dtype=torch.int64)
    env.step(cont,disc)
    state=env.state_dict()
    expected=env.step(cont,disc,auto_reset=False)
    env.load_state_dict(state)
    actual=env.step(cont,disc,auto_reset=False)
    for x,y in zip(expected[:5],actual[:5]):assert torch.equal(x,y)
    for k in expected[5]:assert torch.equal(expected[5][k],actual[5][k]),k


def test_small_real_world_cli_saves_resolved_manifest(tmp_path):
    cmd=[sys.executable,str(Path(runner.__file__)), '--mode','single_gpu',
        '--algo','matd3','--q1-preset','q1_layernorm','--world-device','cpu',
        '--learner-device','cpu','--num-envs','2','--replay-steps-per-env','8',
        '--boundary-capacity','16','--batch-size','4','--outer-steps','5',
        '--warmup-outer-steps','1','--utd','1','--horizon','3',
        '--eval-envs','2','--eval-interval','5','--eval-horizon','3',
        '--critic-warmup-updates','0','--no-use-layer-norm','--matd3-pre-tanh-l2','0',
        '--deterministic','--save-full-checkpoint','--checkpoint-dir',str(tmp_path)]
    result=subprocess.run(cmd,text=True,capture_output=True,timeout=150,env=os.environ.copy())
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    manifest=json.loads(next(tmp_path.glob('*_manifest.json')).read_text())
    assert manifest['world_device']=='cpu' and manifest['learner_device']=='cpu'
    assert manifest['use_layer_norm'] is False
    assert manifest['critic_warmup_updates']==0 and manifest['matd3_pre_tanh_l2']==0
    assert manifest['resolved_agent_config']['preset']=='q1_layernorm'
    assert manifest['last_eval']['eval_pdr_scope']=='completed_valid_TTL_matured_cohorts_only'
