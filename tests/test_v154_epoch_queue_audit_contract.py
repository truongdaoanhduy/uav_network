"""Prevent false-positive audit results for warmup clock and CPU queue telemetry."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.communication.common import Packet, PKT_DATA

V103=ROOT/'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml'

def test_hello_warmup_epoch_is_not_rl_episode_clock():
    env=ZhangXue7NodePacketEnv(load_scenario(V103),seed=44)
    obs,state,mask=env.reset(seed=44)
    assert env.epoch_us==600_000
    assert env.net.sim_time_us==env.epoch_us
    obs,state,mask,reward,terminated,truncated,info=env.step(
        np.zeros((6,2)),np.zeros(6,dtype=np.int32))
    assert env.net.sim_time_us-env.epoch_us==1_000_000
    assert info['step']==1
    assert not terminated and not truncated

def test_cpu_queue_overflow_is_drop_qfull_not_nonexistent_queue_overflow():
    env=ZhangXue7NodePacketEnv(load_scenario(V103),seed=44)
    env.reset(seed=44)
    net=env.net
    assert 'drop_qfull' in net.stats
    assert 'queue_overflow' not in net.stats
    assert net.stats['drop_qfull']==0
    for i in range(net.queue_cap):
        p=Packet(pkt_id=i+1,episode_id=env.episode_id,pkt_type=PKT_DATA,
            app_src=0,app_dst=net.gcs_id,app_seq=i+1,create_us=net.sim_time_us,
            expire_us=net.sim_time_us+10_000_000,hop_cnt=0,visited_mask=1)
        assert net._enqueue_packet_internal(0,p)
    extra=Packet(pkt_id=net.queue_cap+1,episode_id=env.episode_id,pkt_type=PKT_DATA,
        app_src=0,app_dst=net.gcs_id,app_seq=net.queue_cap+1,
        create_us=net.sim_time_us,expire_us=net.sim_time_us+10_000_000,
        hop_cnt=0,visited_mask=1)
    assert not net._enqueue_packet_internal(0,extra)
    assert net.stats['drop_qfull']==1
    assert len(net.radios[0].queue)==net.queue_cap
