"""V343 isolated CPU opt-in DATA Tx power on top of V342 HELLO+DATA recipient.

Each UAV chooses separate HELLO and DATA RF power at simulation step. The DATA
setting is only applied when a real DATA frame starts. MAC/network ACK stays
100mW. Real PHY desired power, interference and CCA use frame power snapshot.
"""
from __future__ import annotations
from dataclasses import replace
import math
import os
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

    def _preflight_v80_motion_flags(self):
        """D5-11: validation happened at World construction, not after power mutation."""
        if not getattr(self,'_motion_ablation_frozen_v395',False):
            from zhang_xue.gpu.mission_v80_runtime_env_v395 import resolve_motion_ablation_v395
            resolve_motion_ablation_v395(self.params.zhang_force_action)
        elif self._motion_ablation_v80 is None:
            raise RuntimeError('Motion ablation snapshot was not initialized')

    def step_radio_power(self,xy,dest,hello_power_w,data_power_w,*,strict:bool|None=None):
        if strict is None:
            strict=torch.device(str(self.device)).type=='cpu'
        # Stage zero: validate the complete 5-action ABI BEFORE writing either
        # power setting. On V347 invalid XY or destination mutated settings.
        if tuple(getattr(xy,'shape',()))!=(self.envs,6,2) or tuple(getattr(dest,'shape',()))!=(self.envs,6):
            raise ValueError('Radio action XY/destination shape must be (E,6,2)/(E,6)')
        if getattr(xy,'dtype',None)!=wp.float32 or getattr(dest,'dtype',None)!=wp.int32:
            raise ValueError('Radio action XY/destination dtype must be Warp float32/int32')
        ref_device=self.network.data['data_power_setting'].device
        if xy.device!=ref_device or dest.device!=ref_device:
            raise ValueError('Radio action device must match the world')
        xy_tensor=wp.to_torch(xy)
        dest_tensor=wp.to_torch(dest)
        if strict and not bool(torch.isfinite(xy_tensor).all()):
            raise ValueError('Radio action XY must be finite')
        if strict and not bool(((dest_tensor>=0)&(dest_tensor<=7)).all()):
            raise ValueError('Radio action destination must be in [0,7]')
        self._preflight_v80_motion_flags()
        if not isinstance(data_power_w,torch.Tensor) or not data_power_w.is_floating_point():
            raise ValueError('DATA power must be a floating tensor')
        # The Warp target arrays are float32. Accepting float16/bfloat16/float64
        # allows a late wp.copy dtype exception AFTER the other power setting
        # was committed, violating atomic validation of this 4-head action.
        if data_power_w.dtype != torch.float32:
            raise ValueError('DATA power must be torch.float32')
        if data_power_w.shape!=(self.envs,6) or (strict and not bool(torch.isfinite(data_power_w).all())):
            raise ValueError('DATA power must have shape (envs,6) with finite values')
        if strict and not bool(((data_power_w>=MIN_POWER)&(data_power_w<=MAX_POWER)).all()):
            raise ValueError('DATA power outside [0.025,0.5] W')
        # Validate BOTH controls (and device) before any host->Warp mutation.
        # Otherwise an invalid HELLO raises only after DATA setting was copied.
        if (not isinstance(hello_power_w,torch.Tensor) or
            not hello_power_w.is_floating_point() or
            hello_power_w.shape!=(self.envs,6) or
            (strict and (not bool(torch.isfinite(hello_power_w).all()) or
             not bool(((hello_power_w>=MIN_POWER)&(hello_power_w<=MAX_POWER)).all())))):
            raise ValueError('HELLO power must be a finite (envs,6) floating tensor in [0.025,0.5] W')
        if hello_power_w.dtype != torch.float32:
            raise ValueError('HELLO power must be torch.float32')
        from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
        enforce_same_device_v395(data_power_w,self.device,'DATA power')
        enforce_same_device_v395(hello_power_w,self.device,'HELLO power')
        with torch.no_grad():
            setting=torch.cat((data_power_w,torch.full_like(data_power_w[:,:1],.1)),dim=1).contiguous()
        wp.copy(self.network.data['data_power_setting'],wp.from_torch(setting))
        return self.step_hello_power(xy,dest,hello_power_w,strict=strict)


def make_data_power_world_v343(*,envs:int=2,seed:int=44):
    base=make_world_params(envs=envs,steps=12,seed=seed)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=True,decentralized_peer_select=True,
        data_power_control_v343=True)
    return DataPowerWorldV343(params)
