"""An exact-resume source hash alone cannot identify the installed numerical runtime."""
from pathlib import Path
import pytest
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import build_parser,WarpOneHopZeroSyncAdapter
from baselines_clean.unified_e2e_agents_v414 import build_agent,build_replay_buffer
from baselines_clean.unified_e2e_checkpoint_v414 import save_full_checkpoint,load_full_checkpoint

@pytest.mark.parametrize('fault',['torch','warp','missing'])
def test_runtime_mismatch_is_rejected_before_state_mutation(tmp_path,fault):
    args=build_parser().parse_args(['--algo','matd3','--num-envs','2','--device','cpu',
        '--replay-steps-per-env','8','--boundary-capacity','4','--batch-size','4',
        '--horizon','8','--eval-envs','0','--eval-interval','0'])
    device=torch.device('cpu')
    env=WarpOneHopZeroSyncAdapter(2,device='cpu',seed=44,horizon=8)
    obs=env.reset(seed=44)
    agent=build_agent('matd3',True,6,91,5,8,device,44,num_envs=2)
    replay=build_replay_buffer(2,8,6,91,5,8,device,boundary_capacity=4)
    path=tmp_path/'full.pt'
    save_full_checkpoint(path,args=args,agent=agent,replay=replay,env=env,obs=obs,
        step=0,total_updates=0,seed=44,device=device,last_eval=None,best_eval_return=-float('inf'))
    payload=torch.load(path,weights_only=False)
    if fault=='missing':payload.pop('runtime_versions_v421',None)
    else:
        payload.setdefault('runtime_versions_v421',{})[fault]='different-runtime'
    torch.save(payload,path)
    before={k:v.clone() for k,v in agent.state_dict().items()}
    with pytest.raises(ValueError,match='[Rr]untime'):
        load_full_checkpoint(path,args=args,agent=agent,replay=replay,env=env,device=device)
    for key,value in agent.state_dict().items():assert torch.equal(value,before[key]),key
