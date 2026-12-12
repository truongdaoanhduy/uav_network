"""G10: actual V358 95D Actor observation, receiver-private HELLO/DS masks.

The five sender-ID slots, DS masses and recipient permissions must NEVER read
unreceived peer truth or origin data held exclusively by a different UAV.
"""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.train_joint_radio_v345 import _obs95
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from zhang_xue.gpu.state_v67 import ROUTE_TTL_US


def _world():
    return make_radio_energy_world_v345(envs=2,seed=44,enabled=False)


def _ob(w,p_hello=None,p_data=None):
    shape=(w.envs,6)
    h=p_hello if p_hello is not None else torch.full(shape,.1)
    d=p_data if p_data is not None else torch.full(shape,.1)
    return _obs95(w,h,d)


def test_95d_field_offsets_earliest_known_local_sensor_and_action_mask():
    w=_world()
    obs=_ob(w)
    raw=wp.to_torch(w.buffers['obs'])
    native=wp.to_torch(w.buffers['battery'])
    assert obs.shape==(2,6,95)
    torch.testing.assert_close(obs[...,:9],raw[...,:9])
    torch.testing.assert_close(obs[...,10:14],raw[...,10:14])
    torch.testing.assert_close(obs[...,16],raw[...,9])  # GCS distance moved to local index 16
    torch.testing.assert_close(obs[...,9],(native>0).to(torch.float32))
    assert bool(((obs[...,14:16]>=0)&(obs[...,14:16]<=1)).all())
    assert bool((obs[...,14:16].sum(-1)<=1.00001).all())
    assert bool((obs[...,17:47].abs()<=1.0).all())
    assert bool(torch.isfinite(obs).all())
    assert bool((obs[...,87]==1).all())  # SILENT always legal
    for i in range(6):
        assert bool((obs[:,i,88+i]==0).all()), 'Self recipient is forbidden'
    # The last 2 powers and 8 recipient bits never replace source sensor F/U.
    torch.testing.assert_close(obs[...,85],torch.full((2,6),2*(.1-.025)/.475-1))
    torch.testing.assert_close(obs[...,86],obs[...,85])


def test_peer_truth_and_private_other_uav_ds_cannot_change_observer0_without_packet():
    w=_world()
    net=w.network.data
    wp.to_torch(net['hello_rx_at_us'])[0,0,:6]=-1
    w._observe()
    before=_ob(w)[0,0].clone()
    # Poison sender1 truth pose + velocity and another UAV's private ledger
    # without a successfully decoded HELLO or DATA to receiver UAV0.
    wp.to_torch(w.buffers['positions'])[0,1,:2]+=torch.tensor([400.,-130.])
    wp.to_torch(w.buffers['velocities'])[0,1,:]+=torch.tensor([6.,-8.])
    wp.to_torch(net['ledger_gen'])[0,1,1,120]=77
    wp.to_torch(net['ledger_pos'])[0,1,1,120]=200
    wp.to_torch(w.buffers['truth'])[0,131]=1-wp.to_torch(w.buffers['truth'])[0,131]
    w._observe()
    after=_ob(w)[0,0]
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    assert bool((after[47:82].reshape(5,7)[:,4]==0).all())
    assert bool((after[88:94]==0).all())


def test_receiver_local_hello_timestamp_future_or_expired_never_unmasks_peer():
    w=_world()
    state=w.network.data
    timestamps=wp.to_torch(state['hello_rx_at_us'])
    pose=wp.to_torch(state['hello_rx_pose'])
    timestamps[0,0,:6]=-1
    now=int(state['now'].numpy()[0])
    # A malicious/faulty future timestamp is not genuine decoded history.
    timestamps[0,0,1]=now+5
    pose[0,0,1,:]=torch.tensor([500.,500.,30.,-20.])
    w._observe()
    invalid=_ob(w)[0,0]
    assert invalid[47+4]==0
    assert invalid[47+5]==1
    assert invalid[47+6]==1
    assert invalid[89]==0  # ID1 requires valid HELLO + route + evidence
    timestamps[0,0,1]=now-ROUTE_TTL_US
    w._observe()
    expired=_ob(w)[0,0]
    assert expired[47+4]==0
    assert expired[47+5]==1


def test_hello_fields_indexed_by_real_recipient_id_in_95d_not_nearest():
    w=_world()
    t=wp.to_torch(w.network.data['hello_rx_at_us'])
    p=wp.to_torch(w.network.data['hello_rx_pose'])
    now=int(w.network.data['now'].numpy()[0]);t[0,0,:6]=-1
    own=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    t[0,0,1]=now;t[0,0,3]=now
    p[0,0,1,:]=torch.tensor([own[0]+200.,own[1],0.,0.])
    p[0,0,3,:]=torch.tensor([own[0]+10.,own[1],0.,0.])
    s=_ob(w)[0,0,47:82].reshape(5,7)
    assert float(s[0,0])==pytest.approx(.2,abs=1e-5)
    assert float(s[2,0])==pytest.approx(.01,abs=1e-5)
    assert bool((s[[1,3,4],4]==0).all())


def test_local_power_history_has_independent_hello_data_and_does_not_modify_mask():
    w=_world()
    h=torch.tensor([[.025,.10,.5,.025,.10,.5],[.5,.025,.1,.5,.025,.1]])
    d=torch.tensor([[.5,.025,.1,.5,.025,.1],[.025,.1,.5,.025,.1,.5]])
    base=_ob(w)
    got=_ob(w,h,d)
    torch.testing.assert_close(got[...,:85],base[...,:85])
    torch.testing.assert_close(got[...,-8:],base[...,-8:])
    torch.testing.assert_close(got[...,85],2*(h-.025)/.475-1,atol=1e-7,rtol=0)
    torch.testing.assert_close(got[...,86],2*(d-.025)/.475-1,atol=1e-7,rtol=0)
    assert bool((got[...,85:87].abs()<=1.000001).all())


def test_actor_deterministic_and_exploratory_paths_follow_actual_95d_mask():
    w=_world()
    model=HybridMATD3V344(obs_dim=95,seed=44)
    p=torch.full((2,6),.1)
    w.step_radio_power(wp.zeros((2,6,2),dtype=wp.float32,device='cpu'),
                       wp.zeros((2,6),dtype=wp.int32,device='cpu'),p,p)
    o=_ob(w)
    for eps in (0.,1.):
        action=model.act(o,epsilon=eps)
        assert bool((o[...,-8:].gather(-1,action['destination'].unsqueeze(-1))>0).all())
        for u in range(6):
            assert bool((action['destination'][:,u]!=(u+1)).all())
        assert bool((action['continuous'][...,:2].norm(dim=-1)<=1.0001).all())
        assert bool((action['continuous'].abs()<=1.).all())


def test_poisoning_unused_500d_raw_pooled_map_never_changes_95d_policy_input():
    # The network world maintains a 20x20 ledger; G10 actor should see only
    # native-cell F/U and compact locally visible buildings, not 10x10 maps.
    w=_world()
    before=_ob(w).clone()
    raw=wp.to_torch(w.buffers['obs'])
    raw[...,14:514]=torch.arange(500,dtype=torch.float32)*1000.+125.
    after=_ob(w)
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    assert bool((wp.to_torch(w.buffers['obs'])[...,:14]==raw[...,:14]).all())


def test_private_ds_mass_changes_only_own_native_cell_observation():
    w=_world()
    net=w.network.data
    pos=wp.to_torch(w.buffers['positions'])
    cx=min(19,int(float(pos[0,0,0])/50))
    cy=min(19,int(float(pos[0,0,1])/50))
    cell=cy*20+cx
    before=_ob(w).clone()
    # New local DS evidence in UAV0's own ledger: it must affect only native
    # F/U for UAV0, not any other agent's private observation.
    wp.to_torch(net['ledger_pos'])[0,0,0,cell]=2
    wp.to_torch(net['ledger_gen'])[0,0,0,cell]=0
    after=_ob(w)
    assert not torch.equal(before[0,0,14:16],after[0,0,14:16])
    torch.testing.assert_close(before[0,1:,:],after[0,1:,:],rtol=0,atol=0)
    torch.testing.assert_close(before[1],after[1],rtol=0,atol=0)
