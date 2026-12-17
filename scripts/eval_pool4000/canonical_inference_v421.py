"""Use the unchanged production 40x100 Actor path for CUDA reference/test."""
import torch
from scripts.eval_pool4000.actors import install_batched_actors,BatchedActors
from scripts.eval_pool4000.schedule import POOL_ENVS

COHORT=100
GROUPS=POOL_ENVS//COHORT

class CanonicalEvalInferenceV421:
    """Pad inference rows only; never allocate/reset extra simulation worlds."""
    def __init__(self,agent,*,num_envs,episode_offset=0):
        if (type(num_envs) is not int or not 1<=num_envs<=POOL_ENVS or
                type(episode_offset) is not int or episode_offset<0):
            raise ValueError('Invalid canonical inference layout')
        if isinstance(agent.actor,BatchedActors):
            raise ValueError('Canonical inference cannot be attached twice')
        if agent.actor.training:
            raise ValueError('Canonical inference requires agent.eval()')
        if (agent.num_agents,agent.obs_dim,agent.cont_dim,agent.disc_dim)!=(6,91,5,8):
            raise ValueError('Canonical inference requires the supported 91D/5+8 baseline')
        self.agent=agent;self.num_envs=num_envs
        parameters=list(agent.actor.parameters())
        devices={p.device for p in parameters}
        if not parameters or len(devices)!=1 or any(p.dtype!=torch.float32 for p in parameters):
            raise ValueError('Canonical inference requires FP32 Actor parameters on one device')
        self.device=next(iter(devices))
        state=agent.actor.state_dict()
        install_batched_actors(agent,[state]*GROUPS,COHORT)
        self.indices=(torch.arange(num_envs,device=self.device)+episode_offset)%POOL_ENVS
        self.staging=torch.zeros((POOL_ENVS,6,91),device=self.device,dtype=torch.float32)

    @torch.inference_mode()
    def act(self,obs,explore=False):
        if explore:
            raise ValueError('Canonical inference is evaluation-only')
        if (tuple(obs.shape)!=(self.num_envs,6,91) or obs.dtype!=torch.float32
                or obs.device!=self.device):
            raise ValueError('Canonical inference observation shape/dtype/device mismatch')
        self.staging.zero_()
        self.staging.index_copy_(0,self.indices,obs)
        cont,disc=self.agent.act(self.staging,explore=False)
        return cont.index_select(0,self.indices),(None if disc is None else disc.index_select(0,self.indices))
