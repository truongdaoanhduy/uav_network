"""D3-C01: GCS recipient request counter counts admitted and masked attempts."""
import torch
import pytest
import warp as wp

from scripts.gpu.recipient_world_v341 import make_recipient_world_v341, recipient_mask_v341


def test_valid_gcs_recipient_requests_increment_request_counter_even_when_delivered():
    world=make_recipient_world_v341(envs=1,seed=44)
    move=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    mute=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    world.step_hello_power(move,mute,torch.full((1,6),.1))
    mask=recipient_mask_v341(world)
    assert int(mask[...,7].sum().item())==6
    before=int(world.network.data['pdr_gcs_requested'].numpy()[0])
    offered_before=int(world.network.data['pdr_gcs_offered'].numpy()[0])
    gcs=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    world.step_hello_power(move,gcs,torch.full((1,6),.1))
    after=int(world.network.data['pdr_gcs_requested'].numpy()[0])
    offered_after=int(world.network.data['pdr_gcs_offered'].numpy()[0])
    assert offered_after>offered_before  # actual MAC/DATA offer happened
    assert after-before==6, (before,after,offered_before,offered_after)


@pytest.mark.parametrize('seed',[44,55,66,77])
@pytest.mark.parametrize('choices',[(7,0,7,0,7,0),(7,7,7,7,7,7),(0,0,0,0,0,0)])
def test_property_requested_counts_selected_alive_dirty_gcs_intents(seed,choices):
    import numpy as np
    world=make_recipient_world_v341(envs=1,seed=seed)
    move=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    world.step_hello_power(move,wp.zeros((1,6),dtype=wp.int32,device='cpu'),torch.full((1,6),.1))
    net=world.network
    g=net.dims.gcs_id
    dirty=net.data['dirty_dest'].numpy()[0,:,g]
    alive=net.data['radio_alive'].numpy()[0]
    expected=sum(int(code==7 and dirty[u]!=0 and alive[u]!=0) for u,code in enumerate(choices))
    before=int(net.data['pdr_gcs_requested'].numpy()[0])
    world.step_hello_power(move,wp.array(np.array([choices],dtype=np.int32),dtype=wp.int32,device='cpu'),torch.full((1,6),.1))
    assert int(net.data['pdr_gcs_requested'].numpy()[0])-before==expected
