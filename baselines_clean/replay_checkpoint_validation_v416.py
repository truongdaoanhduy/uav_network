"""Read-only replay layout and cursor validation at checkpoint boundaries."""
import torch


def validate_replay_state_v416(self,state):
    dims=(self.num_envs,self.time_capacity,self.num_agents,self.obs_dim,
          self.cont_dim,self.disc_dim,self.boundary_capacity,
          self.privileged_dim,self.per_agent_reward)
    if state.get('schema')!='V395_T3_FP32_REPLAY' or tuple(state.get('dims',()))!=dims:
        raise ValueError('Replay checkpoint schema/dimensions mismatch')
    local={k:v for k,v in vars(self).items() if isinstance(v,torch.Tensor)}
    loaded=state.get('tensors',{})
    if set(loaded)!=set(local):
        raise ValueError('Replay checkpoint tensor names mismatch')
    for name,dst in local.items():
        src=loaded[name]
        if not isinstance(src,torch.Tensor) or src.dtype!=dst.dtype or src.shape!=dst.shape:
            raise ValueError(f'Replay checkpoint tensor {name} dtype/shape mismatch')
    t_ptr=int(state['t_ptr']); steps=int(state['total_steps'])
    if not 0<=t_ptr<self.time_capacity or steps<0 or t_ptr!=steps%self.time_capacity:
        raise ValueError('Replay checkpoint ring cursor inconsistent')
