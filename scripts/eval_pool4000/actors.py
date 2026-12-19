"""Batch unchanged canonical actor forwards; keep canonical action postprocessing."""
import copy
import torch
from torch import nn
from torch.func import functional_call,stack_module_state,vmap


class BatchedActors(nn.Module):
    def __init__(self,actor,states,episodes):
        super().__init__()
        if not states or type(episodes) is not int or episodes<1:
            raise ValueError('Empty actor cohort or invalid episode count')
        models=[]
        for state in states:
            model=copy.deepcopy(actor).eval()
            model.load_state_dict(state,strict=True)
            models.append(model)
        params,buffers=stack_module_state(models)
        self.params={k:v.detach() for k,v in params.items()}
        self.buffers_=buffers
        self.template=models[0]
        self.groups=len(states)
        self.episodes=episodes
        self._forward=vmap(self._one,in_dims=(0,0,0))

    def train(self,mode=True):
        super().train(mode)
        self.template.eval()
        return self

    def _apply(self,fn):
        super()._apply(fn)
        self.params={k:fn(v) for k,v in self.params.items()}
        self.buffers_={k:fn(v) for k,v in self.buffers_.items()}
        return self

    def _one(self,params,buffers,obs):
        return functional_call(self.template,(params,buffers),(obs,))

    def forward(self,obs):
        if obs.shape[0]!=self.groups*self.episodes:
            raise ValueError('Actor cohort observations have wrong world count')
        grouped=obs.reshape(self.groups,self.episodes,*obs.shape[1:])
        result=self._forward(self.params,self.buffers_,grouped)
        return tuple(x.flatten(0,1) if x is not None else None for x in result)


def install_batched_actors(agent,states,episodes):
    agent.actor=BatchedActors(agent.actor,states,episodes)
    agent.eval()
    return agent
