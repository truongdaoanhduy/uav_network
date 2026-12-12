import torch
from uav_baselines import Config,MATD3
from uav_baselines.experiment import measure,state_hash


def test_layer_and_q_probes_do_not_change_training_state_or_rng():
    c=Config(agents=2,obs_dim=3,cont_dim=1,hidden=8,actor_activation='relu')
    a=MATD3(c)
    b=dict(obs=torch.randn(8,2,3),next_obs=torch.randn(8,2,3),act_cont=torch.zeros(8,2,1),
           reward=torch.ones(8),terminated=torch.zeros(8,dtype=torch.bool))
    a.update(b);a.update(b)
    before=state_hash(a.checkpoint());grads=[None if p.grad is None else p.grad.clone() for p in a.parameters()]
    d=measure(a,b,44)
    assert state_hash(a.checkpoint())==before
    assert d['q_gradient_probe']['measured'] and len(d['hidden_activations']['layers'])==2
    for p,g in zip(a.parameters(),grads):
        assert (p.grad is None and g is None) or (p.grad is not None and g is not None and torch.equal(p.grad,g))
