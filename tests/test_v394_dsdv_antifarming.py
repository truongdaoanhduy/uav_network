"""DSDV90/110 opt-in anti-farming: one discovery, GCS-only info, no peer spam."""
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288

@pytest.mark.parametrize('hello_bytes',[90,110])
def test_dsdv_antifarm_blocks_recross_and_repeat_gossip(hello_bytes):
    old=make_one_hop_world_v365(envs=1,hello_frame_bytes=hello_bytes)
    assert not old.params.zhang_once_per_cell_v387
    assert not old.params.network_information_gain_reward_v387
    world=make_one_hop_world_v365(envs=1,hello_frame_bytes=hello_bytes,
                                  dsdv_anti_farm_v394=True)
    assert world.params.zhang_once_per_cell_v387
    assert world.params.network_information_gain_reward_v387
    assert world.params.routing_profile=='dsdv'
    # Explicit historical DSDV experiment: retain Zhang-only local reward
    # while testing anti-farming; production Neighbor82 uses Xue C3.
    from dataclasses import replace
    world.params=replace(world.params,enforce_xue_blackout_c3_v395=False,
                         zhang_require_truth_v395=False)
    s=world.network.data;cell=51
    pos=wp.to_torch(s['ledger_pos']);neg=wp.to_torch(s['ledger_neg']);gen=wp.to_torch(s['ledger_gen'])
    gen[0,0,0,cell]=1
    discoveries=[]
    for p,n in ((3,0),(3,3),(7,3),(3,3),(7,3)):
        pos[0,0,0,cell]=p;neg[0,0,0,cell]=n
        apply_zhang_reward_v288(world)
        discoveries.append(float(world.buffers['v288_discovery_bonus'].numpy()[0]))
    assert discoveries==[10.,0.,0.,0.,0.]
    gen[0,6,0,cell]=1
    novelty=[]
    for p in (0,1,1,1,2):
        pos[0,6,0,cell]=p
        wp.to_torch(world.buffers['episode_step'])[0]+=1  # distinct network tick
        novelty.append(float(gcs_information_gain_v387(world)[0]))
    assert novelty[0]==0 and novelty[1]>0 and novelty[2:4]==[0.,0.]
    assert novelty[4]>0
    assert sum(novelty)<=1.

@pytest.mark.parametrize('hello_bytes,obs',[ (90,'nopeer60'),(110,'compact90') ])
def test_real_dsdv_matd3_fp32_antifarm_cpu(hello_bytes,obs):
    out=run_one_hop_cpu_v365(envs=2,steps=12,seed=44,batch_size=8,
        learning_starts_transitions=8,updates_per_step=1,replay_capacity=128,
        hello_frame_bytes=hello_bytes,actor_obs_mode=obs,
        max_learned_power_w=.1,power_mode='learned_both',learner_device='cpu',
        dsdv_anti_farm_v394=True)
    assert out['training_updates']==9
    assert out['dsdv_anti_farm_v394'] is True
    assert out['max_p_data_setting_w']<=.100001
    assert out['max_p_hello_setting_w']<=.100001
    assert out['ack_power_mode']=='fixed'
    assert out['mac_overflow_worlds']==0
    assert out['peer_information_bonus']==0.
    assert out['gcs_information_bonus']==pytest.approx(2.*out['gcs_info_gain_v387'])
    assert out['effective_config']['run_settings']['dsdv_anti_farm_v394'] is True


def test_dsdv_antifarm_conflicting_frozen_flags_rejected():
    with pytest.raises(ValueError,match='anti.farm'):
        make_one_hop_world_v365(hello_frame_bytes=90,dsdv_anti_farm_v394=True,
                                zhang_once_per_cell_v387=False)
    with pytest.raises(ValueError,match='bool'):
        make_one_hop_world_v365(hello_frame_bytes=110,dsdv_anti_farm_v394=1)
