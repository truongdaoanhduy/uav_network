"""V343 isolated CPU opt-in DATA Tx power on top of V342 HELLO+DATA recipient.

Each UAV chooses separate HELLO and DATA RF power at simulation step. The DATA
setting is only applied when a real DATA frame starts. MAC/network ACK stays
100mW. Real PHY desired power, interference and CCA use frame power snapshot.
"""
from __future__ import annotations
from dataclasses import replace
import torch
import warp as wp
from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.recipient_world_v341 import HelloRecipientWorldV341

MIN_POWER=.025
MAX_POWER=.5

class DataPowerWorldV343(HelloRecipientWorldV341):
    def __init__(self,params):
        if not params.data_power_control_v343:
            raise ValueError('Requires V343 DATA power opt-in')
        super().__init__(params)
        if self.network.dims.data_power_control!=1:
            raise RuntimeError('DATA PHY power control not enabled')

    def step_radio_power(self,xy,dest,hello_power_w,data_power_w):
        if not isinstance(data_power_w,torch.Tensor) or not data_power_w.is_floating_point():
            raise ValueError('DATA power must be a floating tensor')
        if data_power_w.shape!=(self.envs,6) or not bool(torch.isfinite(data_power_w).all()):
            raise ValueError('DATA power must have shape (envs,6) with finite values')
        if not bool(((data_power_w>=MIN_POWER)&(data_power_w<=MAX_POWER)).all()):
            raise ValueError('DATA power outside [0.025,0.5] W')
        # Validate BOTH controls (and device) before any host->Warp mutation.
        # Otherwise an invalid HELLO raises only after DATA setting was copied.
        if (not isinstance(hello_power_w,torch.Tensor) or
            not hello_power_w.is_floating_point() or
            hello_power_w.shape!=(self.envs,6) or
            not bool(torch.isfinite(hello_power_w).all()) or
            not bool(((hello_power_w>=MIN_POWER)&(hello_power_w<=MAX_POWER)).all())):
            raise ValueError('HELLO power must be a finite (envs,6) floating tensor in [0.025,0.5] W')
        device_type='cuda' if 'cuda' in self.device else 'cpu'
        if data_power_w.device.type!=device_type or hello_power_w.device.type!=device_type:
            raise ValueError('HELLO and DATA power must match the world device')
        with torch.no_grad():
            setting=torch.cat((data_power_w,torch.full_like(data_power_w[:,:1],.1)),dim=1).contiguous()
        wp.copy(self.network.data['data_power_setting'],wp.from_torch(setting))
        return self.step_hello_power(xy,dest,hello_power_w)


def make_data_power_world_v343(*,envs:int=2,seed:int=44):
    base=make_world_params(envs=envs,steps=12,seed=seed)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=True,decentralized_peer_select=True,
        data_power_control_v343=True)
    return DataPowerWorldV343(params)
