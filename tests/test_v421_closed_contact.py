"""Owner-selected V421 contact rule includes tangent/outward boundary contact."""
import copy
from pathlib import Path
import json

import numpy as np
import pytest
import torch
import warp as wp


def run_sweep(kernel,shape,device='cpu'):
    starts=[[-2.,1.],[0.,1.],[1.,0.],[0.,0.],[-2.,0.],[-2.,2.]]
    ends=[[2.,1.],[2.,1.],[2.,0.],[2.,0.],[2.,0.],[2.,2.]]
    n=len(starts);pos=np.zeros((n,6,3),np.float32);prev=np.zeros((n,6,2),np.float32)
    prev[:,0]=starts;pos[:,0,:2]=ends
    battery=np.zeros((n,6),np.float32);battery[:,0]=100.
    fourth=-1. if shape=='rectangle' else 0.
    buildings=np.tile(np.array([[0.,0.,1.,fourth]],np.float32),(n,1))
    values=[wp.array(a,dtype=wp.float32,device=device) for a in [pos,prev,battery,buildings]]
    reward=wp.zeros(n,dtype=wp.float32,device=device)
    components=wp.zeros((n,8),dtype=wp.float32,device=device)
    reason=wp.zeros(n,dtype=wp.uint8,device=device)
    violations=wp.zeros((n,3),dtype=wp.int32,device=device)
    blocked=wp.zeros(n,dtype=wp.uint8,device=device)
    wp.launch(kernel,n,[*values,1,1,50.,reward,components,reason,violations,blocked,10.],device=device)
    return reward.numpy(),violations.numpy()


@pytest.mark.parametrize('shape',['rectangle','circle'])
@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_closed_contact_penalizes_outside_tangent_boundary_tangent_and_outward_start(shape,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires Vast CUDA')
    from baselines_clean.closed_contact_kernel_v421 import extra_swept_closed_contact_v421
    reward,violations=run_sweep(extra_swept_closed_contact_v421,shape,device)
    np.testing.assert_array_equal(violations[:,0],[1,1,1,0,1,0])
    np.testing.assert_array_equal(reward,[-10.,-10.,-10.,0.,-10.,0.])
    assert not violations[:,1:].any()


def make(rule):
    from baselines_clean.runtime_guards_v421 import make_env_v421
    return make_env_v421(use_warp=True,num_envs=2,obs_dim=91,cont_dim=5,disc_dim=8,horizon=4,
        device=torch.device('cpu'),seed=44,reward_mode='auto',strict_host_checks=False,contact_rule=rule)


def test_v420_baseline_kernel_and_factory_remain_unchanged():
    from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
    reward,violations=run_sweep(_extra_swept_penalty_v306,'circle')
    np.testing.assert_array_equal(violations[:,0],[1,0,0,0,1,0])
    env=make('v420')
    assert 'v421_contact_mode' not in env.world.buffers


def test_full_world_checkpoint_preserves_rule_and_rejects_cross_rule_restore():
    source=make('v421_closed');state=source.world.export_state_dict()
    assert state['v421_contact_contract']['version']=='V421_CLOSED_CONTACT_1'
    target=make('v421_closed');target.world.load_state_dict(state)
    with pytest.raises(ValueError):make('v420').world.load_state_dict(state)
    bad=copy.deepcopy(state);bad['v421_contact_contract']['version']='wrong'
    before=target.world.buffers['battery'].numpy().copy()
    with pytest.raises(ValueError,match='contact'):target.world.load_state_dict(bad)
    np.testing.assert_array_equal(before,target.world.buffers['battery'].numpy())


def test_contact_yaml_and_dataclass_reject_unknown_semantics(tmp_path):
    from baselines_clean.contact_config_v421 import ContactRuleConfigV421
    path=tmp_path/'contact.yaml'
    path.write_text('schema: V421_CONTACT_CONFIG_1\ncontact_rule: v421_closed\n')
    cfg=ContactRuleConfigV421.from_yaml(path)
    assert cfg.contact_rule=='v421_closed'
    with pytest.raises(ValueError):ContactRuleConfigV421(contact_rule='ambiguous')
    path.write_text('schema: V421_CONTACT_CONFIG_1\ncontact_rule: v421_closed\nunknown: true\n')
    with pytest.raises(ValueError):ContactRuleConfigV421.from_yaml(path)


def test_live_dispatch_changes_only_contact_semantics_on_noncontact_hover():
    closed,legacy=make('v421_closed'),make('v420')
    a,b=closed.reset(seed=44),legacy.reset(seed=44)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    for _ in range(2):
        action=torch.zeros(2,6,5);dest=torch.zeros(2,6,dtype=torch.uint8)
        a=closed.step(action,dest,auto_reset=False);b=legacy.step(action,dest,auto_reset=False)
        for x,y in zip(a[:5],b[:5]):torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert closed._closed_contact_rule_v421.replaced_launches==2


def test_real_small_trial_cli_preserves_contact_mode_and_checkpoint_identity(tmp_path):
    import subprocess,sys,os
    root=Path(__file__).resolve().parents[1]
    output=tmp_path/'closed_trial'
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    command=[sys.executable,'scripts/experiments/v421_hidden_norm_trials.py','--output',str(output),
        '--device','cpu','--norms','none','--outer-steps','4','--num-envs','2','--batch-size','4',
        '--replay-capacity','16','--horizon','2','--log-interval','2','--eval-episodes','2',
        '--contact-config','configs/experiments/v421_closed_contact.yaml']
    result=subprocess.run(command,cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    assert result.returncode==0,result.stdout[-8000:]
    record=json.loads((output/'none/complete.json').read_text())
    assert record['contact_contract']['version']=='V421_CLOSED_CONTACT_1'
    assert record['config']['experiment_version']=='V421_HIDDEN_NORM_CLOSED_CONTACT_1'
    assert record['validation']['eval_envs']==2
