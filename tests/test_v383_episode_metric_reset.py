import numpy as np
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381

def test_warmup_only_reset_is_not_a_completed_mission_episode():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    assert int(w.network.data['v313_completed_episodes'].numpy()[0])==0
    w.reset()
    assert int(w.network.data['v313_completed_episodes'].numpy()[0])==0

def test_control_fifo_loss_survives_episode_reset_in_historical_metrics():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network
    n.data['now'].numpy()[0]+=1000000
    n.data['dsdv_control_lost'].fill_(3)
    n.reset(np.array([True]))
    r=read_neighbor82_production_metrics_v381(n)
    assert r['all_at_stop_control_fifo_lost']==3
    assert r['completed_episodes_count']==1
