"""V345 opt-in hardware-profile RX/IDLE + TX energy on real 802.11b network."""
from dataclasses import replace
import math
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
        super().__init__(params)


def make_radio_energy_world_v345(*,envs:int=2,seed:int=44,
    rx_power_w:float=0.,idle_power_w:float=0.,enabled:bool=False):
    if (enabled and (not math.isfinite(rx_power_w) or not math.isfinite(idle_power_w)
       or idle_power_w<0 or rx_power_w<idle_power_w)):
        raise ValueError('Invalid radio power profile: require finite RX >= IDLE >=0 W')
    base=make_world_params(envs=envs,steps=12,seed=seed)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=True,decentralized_peer_select=True,
        data_power_control_v343=True,radio_listen_energy_v345=enabled,
        radio_rx_power_w_v345=float(rx_power_w),radio_idle_power_w_v345=float(idle_power_w))
    return RadioListenWorldV345(params)
