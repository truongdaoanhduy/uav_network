"""Strict actor validation accepts D5-05 missing peers but rejects bad triples."""
import numpy as np
import pytest
import torch
from zhang_xue.learners.actor_adapter import encode_actor_observation_v277


def encode(peer, backend):
    raw=np.zeros((1,6,514),np.float32);raw[...,4]=1
    mask=np.zeros((1,6,3),np.float32);mask[...,0]=1
    ds=np.zeros((1,6,2),np.float32)
    buildings=np.zeros((1,6,30),np.float32)
    if backend=='torch':
        raw,mask,ds,buildings,peer=map(torch.from_numpy,(raw,mask,ds,buildings,peer))
    return encode_actor_observation_v277(raw,mask,'zhang_obstacle_peer65',
        local_ds=ds,building_fov=buildings,peer_fov=peer,peer_fov_radius_m=100.)


@pytest.mark.parametrize('backend',['numpy','torch'])
def test_exact_missing_peer_sentinel_preserved_with_visible_peer(backend):
    peer=np.ones((1,6,15),np.float32)
    peer[...,0:3]=[.1,-.1,0.]
    output=encode(peer,backend)
    actual=output.numpy() if backend=='torch' else output
    np.testing.assert_array_equal(actual[...,47:62],peer)


@pytest.mark.parametrize('backend',['numpy','torch'])
@pytest.mark.parametrize('triple',[[1.,1.,0.],[1.,0.,0.],[.101,0.,0.],
    [.05,.101,0.],[float('nan'),1.,1.],[float('inf'),1.,1.],[-.01,0.,0.]])
def test_partial_sentinel_or_out_of_fov_is_rejected(backend,triple):
    peer=np.ones((1,6,15),np.float32);peer[0,0,:3]=triple
    with pytest.raises(ValueError,match='Peer triples'):
        encode(peer,backend)
