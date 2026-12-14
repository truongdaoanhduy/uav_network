"""Canonical Neighbor82 coalesces identical queued application ACKs."""
import pytest
import warp as wp
from tests.test_v418_verified_adapter_reset import adapter
from tests.test_v389_ack_coalesce_identity import deliver_twice
from tests.test_v388_ack_queue_ownership import queued_duplicate

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_canonical_duplicate_delivery_keeps_one_app_ack_identity(device):
    env=adapter(device);n=env.world.network
    before=int(n.data['next_pid'].numpy()[0])
    wp.launch(deliver_twice,1,[n.state,n.dims],device=device)
    assert int(n.data['q_count'].numpy()[0,n.dims.gcs_id])==1
    assert int(n.data['next_pid'].numpy()[0])==before+1

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_coalescing_preserves_distinct_sequence_numbers(device):
    env=adapter(device);n=env.world.network
    out=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(queued_duplicate,1,[n.state,n.dims,0,out],device=device)
    assert int(n.data['q_count'].numpy()[0,n.dims.gcs_id])==3
