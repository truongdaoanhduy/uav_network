"""V339 opt-in HELLO110B decoded peer telemetry + V337 HELLO power control.

Unlike the frozen V337 HELLO90 pilot, 20 bytes of peer pose+timestamp are
transmitted. The network must decode each HELLO before its receiver-local cache
is eligible for decentralized Actor input. No change to V336/V337 baseline.
"""
from __future__ import annotations

import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
from scripts.gpu.hello_power_world_v337 import (
    HELLO_POWER_MIN_W,HELLO_POWER_MAX_W,FIXED_DATA_ACK_POWER_W,
)


class HelloTelemetryWorldV339(WarpParallelMissionV80):
    def __init__(self,params):
        if not params.hello_power_control_v337 or not params.obs_schema_v2:
            raise ValueError('V339 requires learned HELLO110 and opt-in HELLO power')
        if params.enable_peer or params.enable_data_mule:
            raise ValueError('V339 isolates GCS-only DATA and does not enable peer/mule')
        if params.routing_profile!='dsdv' or params.tx_power_w!=FIXED_DATA_ACK_POWER_W:
            raise ValueError('V339 requires DSDV and fixed 100mW DATA/ACK')
        super().__init__(params)
        if not self.network.dims.enable_peer_telemetry:
            raise RuntimeError('HELLO110 telemetry must be enabled in MAC')

    def step_hello_power(self,xy,dest,hello_power_w:torch.Tensor,*,strict:bool=True):
        if not isinstance(hello_power_w,torch.Tensor) or not hello_power_w.is_floating_point():
            raise ValueError('HELLO power must be floating torch tensor')
        if hello_power_w.shape!=(self.envs,6):
            raise ValueError('HELLO power must have shape (envs,6)')
        if strict and (not bool(torch.isfinite(hello_power_w).all()) or not bool(
            ((hello_power_w>=HELLO_POWER_MIN_W)&(hello_power_w<=HELLO_POWER_MAX_W)).all()
        )):
            raise ValueError('HELLO power must be finite in [0.025,0.50] W')
        from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
        enforce_same_device_v395(hello_power_w,self.device,'HELLO actor')
        with torch.no_grad():
            gcs=torch.full_like(hello_power_w[:,:1],FIXED_DATA_ACK_POWER_W)
            all_p=torch.cat((hello_power_w,gcs),dim=-1).contiguous()
        wp.copy(self.network.data['hello_power_setting'],wp.from_torch(all_p))
        return super().step(xy,dest)
