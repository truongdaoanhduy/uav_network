import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344

def test_appending_inactive_rows_does_not_dilute_live_actor_gradient():
    torch.set_num_threads(1);moments=[]
    for dead in (0,4):
        m=HybridMATD3V344(obs_dim=90,seed=44)
        for opt in m.critic_opt:
            for group in opt.param_groups:group['lr']=0.
        obs=torch.zeros(4+dead,6,90);obs[:4,:,9]=1.;obs[...,-8]=1.
        a=m.act(obs,deterministic=True)
        b=dict(observation=obs,next_observation=obs,continuous=a['continuous'],
            one_hot=a['one_hot'],reward=torch.zeros(4+dead),terminated=torch.zeros(4+dead))
        m.updates=1;torch.manual_seed(55);m.update(b)
        p=next(m.actors[0].parameters());moments.append(m.actor_opt[0].state[p]['exp_avg'].clone())
    torch.testing.assert_close(moments[0],moments[1],rtol=2e-5,atol=1e-8)
