"""V345 radio power world; V364 production opts into Zhang MAX Eq16.

V357 changes the training MDP/reward; old V345 pilot reward results and
checkpoints are NOT directly comparable. CPU-only until CUDA parity is run.
"""
from dataclasses import replace
import math
from zhang_xue.mobility.rotary_energy import rf_pa_dc_power_w
from zhang_xue.gpu.state_v67 import wp
from zhang_xue.gpu.mission_v288 import (
    NUM_CELLS, apply_zhang_reward_v288,
    _clear_zhang_reward_v288, _reset_zhang_reward_diagnostics_v288,
)
from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.data_power_world_v343 import DataPowerWorldV343

class RadioListenWorldV345(DataPowerWorldV343):
    def __init__(self,params):
        if params.radio_listen_energy_v345 and (
            not math.isfinite(params.radio_idle_power_w_v345) or
            not math.isfinite(params.radio_rx_power_w_v345) or
            params.radio_idle_power_w_v345<0 or
            params.radio_rx_power_w_v345<params.radio_idle_power_w_v345):
            raise ValueError('Invalid radio RX/idle power profile')
        if (not params.zhang_force_action or not params.zhang_reward_no_shield
                or params.exploration_reward_mode!='ds_ignorance'
                or params.w_loc_team!=0.0):
            raise ValueError('V345 requires Zhang force, no shield, Eq27/28 and zero legacy cognitive reward')
        super().__init__(params)
        # G09: V80 reserves a whole tick of propulsion plus max 500mW-TX
        # DC (3W). V345 allows calibrated RX/IDLE profiles above 3W, so a
        # transmitter-only reserve no longer bounds the maximum cost of a
        # complete tick. TX and (RX/IDLE) occupy complementary airtime in
        # apply_radio_listen_energy_v345: use max(TX_DC, RX_DC) for a tight
        # upper bound. Keep default <=3W profiles exactly unchanged.
        if params.radio_listen_energy_v345 and params.energy_full_step_preflight:
            max_tx_dc_w=rf_pa_dc_power_w(0.5)
            self.full_step_reserve_j += params.dt_s*max(
                0.0,params.radio_rx_power_w_v345-max_tx_dc_w)
        # G08: V345 inherits V80, not the V288 reward subclass. Previously
        # w_loc_team=0 removed the legacy cognitive reward, but no Eq27/28
        # replacement was ever called by the ACTUAL joint-radio training loop.
        # Reuse the verified V288 kernels/state; do not change frozen V336 YAML
        # or the model/observation ABI.
        dims=(self.envs,NUM_CELLS)
        b=self.buffers
        b['v288_prev_ignorance']=wp.full(dims,1.0,dtype=wp.float32,device=self.device)
        b['v288_was_above']=wp.zeros(dims,dtype=wp.uint8,device=self.device)
        b['v288_u_delta']=wp.zeros(dims,dtype=wp.float32,device=self.device)
        b['v288_crossed']=wp.zeros(dims,dtype=wp.uint8,device=self.device)
        b['v288_cognitive_bonus']=wp.zeros(self.envs,dtype=wp.float32,device=self.device)
        b['v288_discovery_bonus']=wp.zeros(self.envs,dtype=wp.float32,device=self.device)
        b['v288_discoveries']=wp.zeros(self.envs,dtype=wp.int32,device=self.device)

    def _reset_with_device_mask(self,done_wp):
        # super().__init__ calls reset before our V288 buffers exist.
        b=self.buffers
        if 'v288_was_above' in b:
            self._launch(_clear_zhang_reward_v288,(self.envs,NUM_CELLS),[
                done_wp,b['v288_prev_ignorance'],b['v288_was_above'],
                b['v288_u_delta'],b['v288_crossed']])
            self._launch(_reset_zhang_reward_diagnostics_v288,self.envs,[
                done_wp,b['v288_cognitive_bonus'],b['v288_discovery_bonus'],
                b['v288_discoveries']])
        return super()._reset_with_device_mask(done_wp)

    def step_hello_power(self,xy,dest,hello_power_w):
        # HelloTelemetryWorldV339.step_hello_power calls super().step()
        # FROM ITS OWN CLASS, bypassing a V345.step override. Apply Eq27/28
        # here so actual step_radio_power() does not silently miss it.
        result=super().step_hello_power(xy,dest,hello_power_w)
        apply_zhang_reward_v288(self)
        return result

    def step(self,continuous,discrete):
        # Direct callers also get exactly one Eq27/28 update. The inherited
        # step_hello_power does NOT dispatch through this override.
        result=super().step(continuous,discrete)
        apply_zhang_reward_v288(self)
        return result


def make_radio_energy_world_v345(*,envs:int=2,seed:int=44,
    rx_power_w:float=0.,idle_power_w:float=0.,enabled:bool=False,
    zhang_max_fusion_v364:bool=True):
    if (enabled and (not math.isfinite(rx_power_w) or not math.isfinite(idle_power_w)
       or idle_power_w<0 or rx_power_w<idle_power_w)):
        raise ValueError('Invalid radio power profile: require finite RX >= IDLE >=0 W')
    if type(zhang_max_fusion_v364) is not bool:
        raise ValueError('zhang_max_fusion_v364 must be strictly bool')
    base=make_world_params(envs=envs,steps=12,seed=seed)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=True,decentralized_peer_select=True,
        # V364: Zhang Eq.(16) MAX (separate positive/negative counts) in
        # Actor, GCS, and Eq27/28. Freeze upstream scenario YAML unchanged.
        zhang_max_fusion_v364=zhang_max_fusion_v364,
        data_power_control_v343=True,radio_listen_energy_v345=enabled,
        radio_rx_power_w_v345=float(rx_power_w),radio_idle_power_w_v345=float(idle_power_w))
    return RadioListenWorldV345(params)
