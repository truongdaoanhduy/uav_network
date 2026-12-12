"""V337 experiment World: HELLO power is the *only* PHY control knob.

V336 mainline is unchanged by default (opt-in only); this world validates
six power decisions each 1s step and lets 802.11b MAC choose actual TX times.
"""
from __future__ import annotations

import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80

HELLO_POWER_MIN_W = 0.025
HELLO_POWER_MAX_W = 0.50
FIXED_DATA_ACK_POWER_W = 0.10


class HelloPowerWorldV337(WarpParallelMissionV80):
    def __init__(self,params):
        if not params.hello_power_control_v337:
            raise ValueError('HELLO power experiment requires explicit V337 opt-in')
        if params.enable_peer or params.enable_data_mule or params.obs_schema_v2:
            raise ValueError('V337 first ablation freezes GCS traffic and original HELLO90B')
        super().__init__(params)

    def step_hello_power(self, xy, dest, hello_power_w: torch.Tensor):
        if not isinstance(hello_power_w,torch.Tensor):
            raise TypeError('HELLO power requires Torch Tensor on world device')
        if hello_power_w.shape != (self.envs,6) or not hello_power_w.is_floating_point():
            raise ValueError('HELLO policy action must be a float tensor of shape (E,6)')
        if not bool(torch.isfinite(hello_power_w).all().item()) or not bool(
            ((hello_power_w>=HELLO_POWER_MIN_W)&(hello_power_w<=HELLO_POWER_MAX_W)).all().item()
        ):
            raise ValueError('HELLO power must be finite in [0.025,0.50] W')
        if hello_power_w.device.type != ('cuda' if 'cuda' in self.device else 'cpu'):
            raise ValueError('HELLO policy output must be on same device as world')
        gcs=torch.full_like(hello_power_w[...,:1],FIXED_DATA_ACK_POWER_W)
        power_all=torch.cat((hello_power_w,gcs),dim=1).contiguous()
        wp.copy(self.network.data['hello_power_setting'],wp.from_torch(power_all))
        return super().step(xy,dest)
