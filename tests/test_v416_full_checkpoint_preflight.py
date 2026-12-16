"""Unified production resume rejects bad env metadata before touching the learner."""
from pathlib import Path
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import build_parser, WarpOneHopZeroSyncAdapter
from baselines_clean.unified_e2e_agents_v414 import build_agent,build_replay_buffer
from baselines_clean.unified_e2e_checkpoint_v414 import save_full_checkpoint,load_full_checkpoint


@pytest.mark.parametrize('device_name',['cpu','cuda:0'])
@pytest.mark.parametrize('fault',['schema','world_dtype','prior_shape','replay_cursor',
    'replay_tensor','optimizer_group','model_shape','rng_cpu','best_eval','top20_manifest','top20_contract'])
@pytest.mark.parametrize('algo',['matd3','masac'])
def test_rejected_checkpoint_leaves_all_live_state_unchanged(tmp_path,algo,fault,device_name):
    if device_name.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    args=build_parser().parse_args(['--algo',algo,'--num-envs','2','--device',device_name,
        '--replay-steps-per-env','8','--boundary-capacity','4','--batch-size','4',
        '--horizon','8','--eval-envs','0','--eval-interval','0'])
    if fault.startswith('top20_'):args.training_top20=True
    device=torch.device(device_name)
    env=WarpOneHopZeroSyncAdapter(2,device=device_name,seed=44,horizon=8)
    obs=env.reset(seed=44)
    agent=build_agent(algo,True,6,91,5,8,device,44,num_envs=2)
    replay=build_replay_buffer(2,8,6,91,5,8,device,boundary_capacity=4)
    replay.obs.fill_(123.)
    path=tmp_path/'full.pt'
    save_full_checkpoint(path,args=args,agent=agent,replay=replay,env=env,obs=obs,
        step=0,total_updates=0,seed=44,device=device,last_eval=None,best_eval_return=-float('inf'))
    payload=torch.load(path,weights_only=False)
    key=next(k for k,v in agent.named_parameters() if v.ndim>1)
    payload['agent_state']['model_state_dict'][key].add_(7.)
    payload['agent_state']['update_steps']=999
    payload['env_state']['world_state']['data']['arrays']['buffers/battery'].fill_(999.)
    payload['replay_state']['tensors']['obs'].fill_(777.)
    if fault=='top20_manifest':payload['training_top20_state']={'schema':'broken'}
    elif fault=='top20_contract':
        from baselines_clean.top20_preflight_v420 import checkpoint_top20_metadata
        from copy import deepcopy
        meta=checkpoint_top20_metadata(payload)
        meta['min_episodes']+=1
        manifest={**deepcopy(meta), 'complete':False, 'final_step':None,
                  'candidates':[], 'last_considered_step':0}
        payload['training_top20_state']=dict(schema=meta['schema'],meta=meta,
                                            manifest=manifest,files={})
    elif fault=='schema':payload['env_state']['obs_schema_v404']='incompatible-world-schema'
    elif fault=='world_dtype':
        a=payload['env_state']['world_state']['data']['arrays']
        a['buffers/battery']=a['buffers/battery'].double()
    elif fault=='prior_shape':payload['env_state']['prior_data']=torch.zeros(1)
    elif fault=='replay_cursor':payload['replay_state']['t_ptr']=999
    elif fault=='replay_tensor':payload['replay_state']['tensors']['obs']=torch.zeros(1)
    elif fault=='optimizer_group':payload['agent_state']['actor_opt']['param_groups'][0]['params'].pop()
    elif fault=='model_shape':payload['agent_state']['model_state_dict'][key]=torch.zeros(1)
    elif fault=='rng_cpu':payload['rng_states']['torch_cpu']=torch.zeros(1,dtype=torch.uint8)
    elif fault=='best_eval':payload['best_eval_return']='invalid-scalar'
    torch.save(payload,path)
    before={k:v.clone() for k,v in agent.state_dict().items()}
    before_battery=env.world.buffers['battery'].numpy().copy()
    before_rng=torch.get_rng_state().clone()
    with pytest.raises((ValueError,RuntimeError)):
        load_full_checkpoint(path,args=args,agent=agent,replay=replay,env=env,device=device)
    for k,v in agent.state_dict().items():
        assert torch.equal(v,before[k]),f'failed resume changed learner tensor {k}'
    assert torch.equal(before_rng,torch.get_rng_state())
    assert agent.update_steps==0
    assert torch.all(replay.obs==123.)
    assert (env.world.buffers['battery'].numpy()==before_battery).all()
