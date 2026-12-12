"""D5 red/green invariants: independently owned obs, Episode-0 config, atomic radio."""
import pytest
import torch

from scripts.gpu.one_hop_world_v365 import OneHopWorldV365, make_one_hop_world_v365
from zhang_xue.gpu.state_v67 import wp


@pytest.fixture(scope='module')
def neighbor_world():
    return make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82,
                                   neighbor82_v377=True, learned_ack_power_v392=True)


@pytest.mark.parametrize('module_name,func_name,cache_name', [
    ('zhang_building_fov_v285','building_fov_from_world_v285','_zhang_building_scratch_v285'),
    ('zhang_eq26_nfz_v286','eq26_obstacles_from_world_v286','_zhang_eq26_nfz_scratch_v286'),
    ('zhang_peer_fov_v333','peer_fov_from_world_v333','_zhang_peer_fov_v333_scratch'),
    ('zhang_peer_fov_v336','peer_fov_from_world_v336','_zhang_peer_fov_v336_scratch'),
])
def test_d5_03_observation_is_not_warp_scratch_alias(neighbor_world, module_name, func_name, cache_name):
    from importlib import import_module
    f=getattr(import_module('zhang_xue.gpu.'+module_name),func_name)
    observation=f(neighbor_world,learner_device='cpu')
    snapshot=observation.clone()
    scratch=wp.to_torch(getattr(neighbor_world,cache_name))
    assert observation.data_ptr()!=scratch.data_ptr(), 'saved observation aliases next step scratch'
    scratch.fill_(123.0)
    assert torch.equal(observation,snapshot), 'previous observation changed without stepping world'


def test_d5_14_episode_zero_radio_flags_before_first_reset(monkeypatch):
    captured=[]
    original=OneHopWorldV365._reset_with_device_mask
    def check(self,done_wp):
        d=self.network.dims
        captured.append((int(d.hello_power_control),int(d.data_power_control),
                         int(d.ack_power_control_v392),int(d.radio_listen_energy)))
        return original(self,done_wp)
    monkeypatch.setattr(OneHopWorldV365,'_reset_with_device_mask',check)
    w=make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82,
                              neighbor82_v377=True, learned_ack_power_v392=True)
    assert captured and captured[0]==(1,1,1,1), f'first reset uses wrong radio flags: {captured}'
    assert int(w.buffers['episode_id'].numpy()[0])==1


def test_d5_15_radio_overflow_does_not_debit_sibling_batteries(neighbor_world):
    from zhang_xue.gpu.kernels.radio_energy_v383 import validate_radio_energy_v383, commit_actual_radio_v383
    from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
    w,n=neighbor_world,neighbor_world.network
    n.data['overflow'].zero_()
    w.buffers['step_blocked'].zero_()
    for k in ('tx_airtime','hello_tx_airtime_us','data_tx_airtime_us','tx_union_airtime_us_v388'):
        n.data[k].zero_()
    wp.to_torch(w.buffers['battery']).fill_(100.0)
    wp.to_torch(w.buffers['battery_comp']).zero_()
    wp.to_torch(n.data['radio_alive']).fill_(1)
    tx=wp.to_torch(n.data['tx_airtime'])
    hu=wp.to_torch(n.data['hello_tx_airtime_us'])
    tx[0,0]=1000
    hu[0,5]=400  # impossible negative ACK airtime; must reject whole environment
    before=w.buffers['battery'].numpy().copy()
    w._launch(validate_radio_energy_v383,(w.envs,6),[
        n.state,n.dims,w.buffers['battery'],w.buffers['step_blocked'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j'],
        float(w.params.dt_s),float(w.pa_dc_w),
        float(w.params.radio_idle_power_w_v345),float(w.params.radio_rx_power_w_v345)])
    w._launch(reject_mac_overflow_v248,w.envs,[
        n.data['overflow'],w.buffers['step_blocked'],w.buffers['failed'],w.buffers['safety_reason']])
    w._launch(commit_actual_radio_v383,(w.envs,6),[
        n.state,n.dims,w.buffers['battery'],w.buffers['battery_comp'],
        w.buffers['step_blocked'],w.buffers['step_radio_energy_j'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j']])
    assert int(n.data['overflow'].numpy()[0])==1
    assert (w.buffers['battery'].numpy()==before).all(), 'overflow partially debited sibling UAVs'
