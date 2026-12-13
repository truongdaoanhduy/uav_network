"""RED/GREEN NEW-A-02: no extra penalty for escaping initial collision.

Full continuous swept kernel, not geometry math mocks.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306


def swept(starts,ends,battery,buildings):
    pos=np.zeros((1,6,3),dtype=np.float32)
    prev=np.zeros((1,6,2),dtype=np.float32)
    for i in range(6):
        pos[0,i,:]=[800+i*100,800,100]
        prev[0,i,:]=pos[0,i,:2]
    for i,xy in starts.items():
        prev[0,i,:]=xy
    for i,xy in ends.items():
        pos[0,i,:2]=xy
    p=wp.array(pos,dtype=wp.float32,device="cpu")
    q=wp.array(prev,dtype=wp.float32,device="cpu")
    b=wp.array(np.asarray(buildings,dtype=np.float32).reshape(-1,4),
               dtype=wp.float32,device="cpu")
    life=wp.array(np.asarray([battery],np.float32),dtype=wp.float32,device="cpu")
    reward=wp.zeros(1,dtype=wp.float32,device="cpu")
    comps=wp.zeros((1,8),dtype=wp.float32,device="cpu")
    counts=wp.zeros((1,3),dtype=wp.int32,device="cpu")
    flags=wp.zeros(1,dtype=wp.uint8,device="cpu")
    blocked=wp.zeros(1,dtype=wp.uint8,device="cpu")
    wp.launch(_extra_swept_penalty_v306,dim=1,
       inputs=[p,q,life,b,len(buildings),0,50.,reward,comps,flags,counts,blocked,30.],device="cpu")
    return float(reward.numpy()[0]),counts.numpy()[0].tolist()


def test_a02_building_exit_from_inside_does_not_charge_again():
    value,counts=swept({0:(500,500)},{0:(530,500)},
        [1000,0,0,0,0,0],[[500,500,10,-10]])
    assert value==pytest.approx(0.)
    assert counts[0]==0


def test_a02_exiting_one_building_and_crossing_another_still_penalizes():
    value,counts=swept({0:(500,500)},{0:(620,500)},
        [1000,0,0,0,0,0],
        [[500,500,10,-10],[560,500,10,-10]])
    assert value==pytest.approx(-30.)
    assert counts[0]==1


def test_a02_pair_monotone_separation_gets_no_new_penalty():
    value,counts=swept({0:(500,500),1:(530,500)},
        {0:(500,500),1:(580,500)},[1000,1000,0,0,0,0],[])
    assert value==pytest.approx(0.)
    assert counts[1]==0


def test_a02_pair_starts_inside_but_crosses_closer_before_separating_still_penalized():
    value,counts=swept({0:(500,500),1:(530,500)},
        {0:(500,500),1:(420,500)},[1000,1000,0,0,0,0],[])
    assert value==pytest.approx(-60.)
    assert counts[1]==2


def test_a02_outside_outside_tunneling_keeps_penalty():
    value,counts=swept({0:(470,500)},{0:(530,500)},
        [1000,0,0,0,0,0],[[500,500,10,-10]])
    assert value==pytest.approx(-30.)
    assert counts[0]==1
