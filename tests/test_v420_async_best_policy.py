import queue
from pathlib import Path
import torch
import pytest
from baselines_clean.unified_e2e_agents_v414 import build_agent,extract_actor_weights_cpu
from baselines_clean.async_best_policy_v420 import async_eval_worker_v420 as _async_eval_worker
from baselines_clean.unified_e2e_cli_v414 import main


def test_dual_seed_rejects_one_ambiguous_resume_file():
    with pytest.raises(SystemExit) as err:
        main(['--mode','dual_seed','--resume-from','session.pt'])
    assert err.value.code==2


def test_async_worker_saves_the_actor_it_actually_evaluated(tmp_path):
    agent=build_agent('matd3',True,6,91,5,8,torch.device('cpu'),44)
    snapshot=extract_actor_weights_cpu(agent)
    class Inputs(queue.Queue):
        def get_nowait(self):raise queue.Empty
    inputs=Inputs();outputs=queue.Queue()
    inputs.put((7,snapshot));inputs.put(None)
    _async_eval_worker(dict(algo='matd3',share_param=True,use_warp_world=False,
        eval_envs=1,obs_dim=91,cont_dim=5,disc_dim=8,eval_horizon=1,
        seed=44,checkpoint_dir=str(tmp_path)), 'cpu',inputs,outputs)
    output=outputs.get_nowait();assert output['train_outer_step']==7
    payload=torch.load(tmp_path/'matd3_seed44_best_async_actor.pt',weights_only=False)
    assert payload['train_outer_step']==7
    assert payload['policy_only'] is True
    for k,v in payload['actor_state_dict'].items():assert torch.equal(v,snapshot[k])
