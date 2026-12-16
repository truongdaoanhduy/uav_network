"""Exercise the legacy runner's real synthetic environment at fault boundaries."""
import pytest
import torch
from baselines_clean import fast_train_eval_2xt4 as runner
from baselines_clean.fast_train_components_v414 import evaluate_vectorized


@pytest.mark.parametrize('algo',['matd3','masac'])
def test_compat_builder_honors_seed_independently_of_global_rng(algo):
    def make():return runner.build_agent(algo,True,6,91,5,8,torch.device('cpu'),44)
    torch.manual_seed(1);a=make()
    torch.manual_seed(2);b=make()
    for x,y in zip(a.parameters(),b.parameters()):assert torch.equal(x,y)


def test_compat_eval_never_auto_resets_completed_worlds():
    class CheckedEnv(runner.SyntheticNeighbor82Env):
        def step(self,*args,auto_reset=True,**kw):
            assert auto_reset is False
            return super().step(*args,auto_reset=auto_reset,**kw)
    env=CheckedEnv(2,obs_dim=91,cont_dim=5,horizon=1,device='cpu')
    model=runner.build_agent('matd3',True,6,91,5,8,torch.device('cpu'),44)
    assert evaluate_vectorized(model,env,3)['eval_ep_len_mean']==1


@pytest.mark.parametrize('fault',['next_obs','reset_obs','overflow'])
def test_fault_stops_before_any_replay_insertion(monkeypatch,fault):
    class FaultyEnv(runner.SyntheticNeighbor82Env):
        def step(self,*args,**kw):
            out=super().step(*args,**kw)
            if fault=='next_obs':out[0][0,0,0]=float('nan')
            elif fault=='reset_obs':out[-1]['reset_obs'][0,0,0]=float('nan')
            else:out[-1]['overflow'].fill_(1)
            return out
    env=FaultyEnv(2,obs_dim=91,cont_dim=5,horizon=10,device='cpu')
    monkeypatch.setattr(runner,'_make_env',lambda **kw:env)
    real_replay=runner.build_replay_buffer;seen=[]
    def replay(**kw):
        result=real_replay(**kw);seen.append(result);return result
    monkeypatch.setattr(runner,'build_replay_buffer',replay)
    args=runner.build_parser().parse_args(['--mode','single_gpu','--device','cpu',
        '--num-envs','2','--replay-steps-per-env','4','--batch-size','100',
        '--outer-steps','3','--obs-dim','91','--cont-dim','5',
        '--eval-envs','0','--eval-interval','0','--log-interval','25'])
    with pytest.raises(RuntimeError,match='Invalid training transition'):
        runner.run_training_process(args,'cpu',44)
    assert len(seen[0])==0
