"""First-confirmation reward must use novel packet age, separately from cell AoI."""
import numpy as np
import pytest
from tests.test_v250_network_window_aoi import CFG, common, load_scenario, ZhangXue7NodePacketEnv


@pytest.mark.parametrize('generation',[90,100,101])
def test_cpu_novel_confirmation_age_and_duplicate_reset(generation):
    env=ZhangXue7NodePacketEnv(load_scenario(CFG),seed=44);env.reset(seed=44)
    net=env.net;gcs=env.gcs_id;cid=int(np.flatnonzero(env.true_targets)[0]);env.t=104
    def clock(target):net.sim_time_us=target;return True
    net.run_until_us=clock
    packets=[]
    for origin,gen,rx in [(0,100,104_000_782),(1,generation,105_000_738)]:
        net.sim_time_us=env.epoch_us+rx;net.radios[origin].active_next_hop=gcs
        packet=common.Packet(900+origin,net.episode_id,common.PKT_DATA,origin,gcs,
            1300+origin,net.sim_time_us-312,net.sim_time_us+10_000_000,
            packed_entries=(common.pack_entry_2x_uint32(origin,cid,gen,1,0),))
        net._handle_rx_frame(gcs,origin,packet);packets.append(packet)
        *_,info=env.step(np.zeros((6,2)),np.zeros(6,np.int32))
        assert bool(env.gcs_tp_latch[cid])==bool(origin)
    # Delayed evidence from an older origin does not inherit another packet's
    # younger reception age. The mapwide freshest pair remains monotonic.
    expected_age=105.000738-generation
    assert env.confirm_latencies_s==[pytest.approx(expected_age)]
    assert info['r_gcs_aoi']==pytest.approx(env.cfg.w_aoi*np.exp(-expected_age/env.cfg.t_ref_s),abs=5.1e-5)
    assert net.gcs_trigger_gen_s[cid]==generation
    assert net.gcs_latest_u_s[cid]==max(100,generation)
    last_rx=int(net.gcs_last_novel_rx_us[cid])
    net.sim_time_us+=1000;net.radios[1].active_next_hop=gcs
    net._handle_rx_frame(gcs,1,packets[1])
    assert net.gcs_trigger_gen_s[cid]==generation
    assert net.gcs_last_novel_rx_us[cid]==last_rx
    env.reset(seed=44)
    assert np.all(env.net.gcs_trigger_gen_s==-1)
    assert np.all(env.net.gcs_last_novel_rx_us==-1)
