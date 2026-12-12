import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac.learner import MASAC

def test_inactive_temperatures_freeze_parameters_moments_and_adam_clocks():
    torch.set_num_threads(1);torch.manual_seed(44)
    m=MASAC(_config('masac'),21,126);b=_batch()
    m.update_actor(b)
    params=[m.log_alpha_continuous,m.log_alpha_discrete]
    values=[p.detach().clone() for p in params]
    states=[{k:v.clone() for k,v in m.alpha_optimizer.state[p].items()} for p in params]
    b['observation'][:,:,9]=0
    for _ in range(3):m.update_actor(b)
    for p,value,state in zip(params,values,states):
        torch.testing.assert_close(p,value,rtol=0,atol=0)
        for k,v in state.items():torch.testing.assert_close(m.alpha_optimizer.state[p][k],v,rtol=0,atol=0)

def test_masked_adam_matches_separate_scalar_adam_after_arbitrary_inactive_gaps():
    from uav_network.algorithms.core.masked_adam_v383 import MaskedAdamV383
    p=torch.nn.Parameter(torch.tensor([.2,-.7]))
    refs=[torch.nn.Parameter(x.detach().clone()) for x in p]
    opt=MaskedAdamV383([p],lr=.03)
    other=[torch.optim.Adam([r],lr=.03) for r in refs]
    for t in range(17):
        mask=torch.tensor([t%3!=0,t%5==0]);g=torch.tensor([.4+t*.01,-.5+t*.03])
        opt.set_masks([mask]);p.grad=g.clone();opt.step()
        for i,r in enumerate(refs):
            if mask[i]:r.grad=g[i].clone();other[i].step()
        torch.testing.assert_close(p,torch.stack(refs),rtol=2e-6,atol=2e-7)
