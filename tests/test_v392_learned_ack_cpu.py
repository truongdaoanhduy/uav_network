"""V392 ACK head: causal receiver power, bounded RF, learned CTDE/replay/PHY/energy."""
import numpy as np
import pytest
import torch
import warp as wp
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


def test_ack_learned_actor_is_real_fifth_continuous_action_and_float32():
    m=HybridMATD3V344(obs_dim=90,device='cpu',learn_ack_power=True,max_learned_power_w=.1)
    assert m.cont_dim==5
    assert m.actor_policy_cont_dim==5
    assert all(p.dtype==torch.float32 for p in m.actors.parameters())
    o=torch.zeros((2,6,90),dtype=torch.float32)
    o[...,9]=1.
    o[...,-8]=1.
    act=m.act(o,epsilon=0,noise_std=0,deterministic=True)
    assert act['continuous'].shape==(2,6,5)
    assert bool((act['continuous'][...,4]>=-1.).all())
    assert bool((act['continuous'][...,4]<=-1+2*(.1-.025)/(.5-.025)+1e-6).all())


def test_fixed_and_learned_ack_same_cpu_profile_and_both_train():
    base=dict(envs=2,steps=6,batch_size=4,learning_starts_transitions=4,
              updates_per_step=1,replay_capacity=64,neighbor82_v377=True,
              hello_frame_bytes=82,actor_obs_mode='compact90',power_mode='learned_both',
              max_learned_power_w=.1,learner_device='cpu',seed=44)
    fixed=run_one_hop_cpu_v365(**base,ack_power_mode='fixed')
    learned=run_one_hop_cpu_v365(**base,ack_power_mode='learned')
    assert fixed['training_updates']==learned['training_updates']>0
    assert fixed['ack_power_mode']=='fixed' and learned['ack_power_mode']=='learned'
    assert fixed['actor_continuous_learned_dim']==4
    assert learned['actor_continuous_learned_dim']==5
    assert learned['replay_continuous_dim']==5
    assert learned['min_p_ack_setting_w']>=.025-1e-6
    assert learned['max_p_ack_setting_w']<=.100001
    assert learned['ack_phy_ok']+learned['ack_phy_fail']>0
    assert np.isfinite(learned['reward_total'])
    assert learned['mac_overflow_worlds']==0


def test_ack_power_per_receiver_separate_from_sender_data_setting():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True,
                                learned_ack_power_v392=True)
    assert w.network.dims.ack_power_control_v392==1
    x=np.full((1,7),.1,dtype=np.float32)
    x[0,0]=.025;x[0,1]=.087
    w.set_ack_power_v392(torch.from_numpy(x[:,:6].copy()))
    np.testing.assert_allclose(w.network.data['ack_power_setting_v392'].numpy()[0,:6],x[0,:6],atol=1e-7)


def test_learned_ack_disallows_unmatched_fixed_hello_ablation():
    with pytest.raises(ValueError):
        HybridMATD3V344(obs_dim=90,learn_ack_power=True,fixed_hello_power_w=.1)
