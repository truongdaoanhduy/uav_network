"""Rejected V423 learner checkpoints must preserve model, optimizers and RNG."""
import copy
import pytest
import torch
from tests.test_v423_batchnorm_models import make, batch


def same(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:same(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


@pytest.mark.parametrize("algo",["matd3","masac"])
@pytest.mark.parametrize("damage",[
    "shape","nan_weight","negative_bn_variance","optimizer_shape",
    "nan_moment","negative_second_moment","missing_optimizer","negative_update_counter",
])
def test_invalid_payload_is_rejected_before_any_mutation(tmp_path,algo,damage):
    model=make(algo);model.update(batch());model.update(batch())
    path=tmp_path/"learner.pt";model.save(path)
    payload=torch.load(path,weights_only=False)
    state=payload["model_state_dict"]
    keys=[key for key in state if key.startswith("actor.") and key.endswith("weight")]
    state[keys[0]]=state[keys[0]]+1
    optimizer=payload["critic_opt"]
    index=next(iter(optimizer["state"]))
    if damage=="shape":state[keys[-1]]=torch.zeros(99)
    elif damage=="nan_weight":state[keys[0]].view(-1)[0]=float("nan")
    elif damage=="negative_bn_variance":
        key=next(k for k in state if k.endswith("running_var"));state[key][0]=-1
    elif damage=="optimizer_shape":optimizer["state"][index]["exp_avg_sq"]=torch.zeros(99)
    elif damage=="nan_moment":optimizer["state"][index]["exp_avg"].view(-1)[0]=float("nan")
    elif damage=="negative_second_moment":
        optimizer["state"][index]["exp_avg_sq"].view(-1)[0]=-1
    elif damage=="missing_optimizer":payload.pop("critic_opt")
    else:payload["update_steps"]=-1
    torch.save(payload,path)
    before=copy.deepcopy(model.state_dict())
    actor=copy.deepcopy(model.actor_opt.state_dict());critic=copy.deepcopy(model.critic_opt.state_dict())
    rng=torch.get_rng_state();counter=model.update_steps
    with pytest.raises(ValueError):model.load(path)
    same(before,model.state_dict())
    same(actor,model.actor_opt.state_dict());same(critic,model.critic_opt.state_dict())
    assert model.update_steps==counter and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_weights_only_norm_mismatch_cannot_partially_overwrite_model(tmp_path,algo):
    source=make(algo);source.update(batch());path=tmp_path/"bn.pt";source.save(path)
    destination=make(algo,"none");before=copy.deepcopy(destination.state_dict())
    with pytest.raises(ValueError):destination.load(path,load_optimizers=False)
    same(before,destination.state_dict())


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_valid_weights_only_load_preserves_optimizer_states_and_rng(tmp_path,algo):
    source=make(algo);source.update(batch());path=tmp_path/"bn.pt";source.save(path)
    destination=make(algo);destination.update(batch());destination.update(batch())
    actor=copy.deepcopy(destination.actor_opt.state_dict())
    critic=copy.deepcopy(destination.critic_opt.state_dict())
    alpha={k:v.clone() for k,v in destination.state_dict().items() if k.startswith(("alpha_c_opt.","alpha_d_opt."))}
    rng=torch.get_rng_state()
    destination.load(path,load_optimizers=False)
    same(actor,destination.actor_opt.state_dict());same(critic,destination.critic_opt.state_dict())
    for key,value in alpha.items():assert torch.equal(value,destination.state_dict()[key])
    assert torch.equal(rng,torch.get_rng_state())
    for key,value in source.actor.state_dict().items():assert torch.equal(value,destination.actor.state_dict()[key])
