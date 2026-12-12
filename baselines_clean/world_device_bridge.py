"""Explicit, synchronizing transfers between World and learner devices.

This bridge does not make a CPU World run on CUDA and is not zero-sync when
devices differ. Same-device transfers are no-ops. CUDA validation is separate
from the CPU contract tests accompanying this module.
"""
import torch


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    return value


class WorldLearnerDeviceBridge:
    def __init__(self, world_env, learner_device):
        self.world_env = world_env
        self.world_device = torch.device(world_env.device)
        self.learner_device = torch.device(learner_device)
        self.device = self.learner_device

    def __getattr__(self, name):
        return getattr(self.world_env, name)

    @torch.no_grad()
    def reset(self, seed=None):
        return _move(self.world_env.reset(seed=seed), self.learner_device)

    @torch.no_grad()
    def step(self, cont_action, disc_action, *, auto_reset=True):
        result = self.world_env.step(_move(cont_action, self.world_device),
            _move(disc_action, self.world_device), auto_reset=auto_reset)
        return _move(result, self.learner_device)

    def state_dict(self):
        return dict(schema='V399R1_WORLD_DEVICE_BRIDGE',
            world_device=str(self.world_device), learner_device=str(self.learner_device),
            world_env=self.world_env.state_dict())

    def load_state_dict(self, state):
        if state.get('schema') != 'V399R1_WORLD_DEVICE_BRIDGE':
            raise ValueError('World device bridge checkpoint schema mismatch')
        for name in ('world_device', 'learner_device'):
            if state.get(name) != str(getattr(self, name)):
                raise ValueError(f'World device bridge {name} mismatch')
        self.world_env.load_state_dict(state['world_env'])
