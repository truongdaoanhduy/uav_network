"""Read-only replay layout and cursor validation at checkpoint boundaries."""
import torch


def validate_replay_state_v416(self,state):
    dims=(self.num_envs,self.time_capacity,self.num_agents,self.obs_dim,
          self.cont_dim,self.disc_dim,self.boundary_capacity,
          self.privileged_dim,self.per_agent_reward)
    if not isinstance(state,dict) or state.get('schema')!='V395_T3_FP32_REPLAY' or tuple(state.get('dims',()))!=dims:
        raise ValueError('Replay checkpoint schema/dimensions mismatch')
    local={k:v for k,v in vars(self).items() if isinstance(v,torch.Tensor)}
    loaded=state.get('tensors')
    if not isinstance(loaded,dict) or set(loaded)!=set(local):
        raise ValueError('Replay checkpoint tensor names mismatch')
    for name,dst in local.items():
        src=loaded[name]
        if (not isinstance(src,torch.Tensor) or src.dtype!=dst.dtype or src.shape!=dst.shape
                or (src.is_floating_point() and not bool(torch.isfinite(src).all()))):
            raise ValueError(f'Replay checkpoint tensor {name} dtype/shape/finite mismatch')
    t_ptr=state.get('t_ptr'); steps=state.get('total_steps')
    if type(t_ptr) is not int or type(steps) is not int or not 0<=t_ptr<self.time_capacity or steps<0 or t_ptr!=steps%self.time_capacity:
        raise ValueError('Replay checkpoint ring cursor inconsistent')
