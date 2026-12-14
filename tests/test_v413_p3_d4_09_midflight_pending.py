"""D4-09: TTL-expired TX cannot hold original source pending when first attempt never admitted."""
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import ST_TX, PKT_DATA
from tests.test_v408_domain4_p1_critical import network, setval, finish

@pytest.mark.parametrize("attempts,expected", [(1,0),(2,2)])
def test_midflight_expiry_pending_counts_only_prior_possible_inflight_acks(attempts,expected):
    n=network(device="cpu")
    for k,idx,v in [
        ("state",(0,0),ST_TX),("next_hop",(0,0),1),
        ("active_slot",(0,0),0),("q_used",(0,0,0),1),
        ("q_order",(0,0,0),0),("q_count",(0,0),1),
        ("q_type",(0,0,0),PKT_DATA),("q_src",(0,0,0),0),
        ("q_dst",(0,0,0),1),("q_seq",(0,0,0),7),
        ("q_pid",(0,0,0),91),("tx_pkt_id",(0,0),91),
        ("q_expiry",(0,0,0),999999),
        ("q_upstream_ttl",(0,0,0),attempts),
        ("pending_valid",(0,0,0),1),
        ("pending_seq",(0,0,0),7),("pending_dst",(0,0,0),1),
        ("pending_expiry",(0,0,0),3000000),
    ]: setval(n,k,idx,v)
    wp.launch(finish,1,[n.state,n.dims],device="cpu")
    assert int(n.data["overflow"].numpy()[0])==0
    assert int(n.data["stats_ttl"].numpy()[0])==1
    assert int(n.data["pending_valid"].numpy()[0,0,0])==expected
    if expected:
        assert int(n.data["pending_expiry"].numpy()[0,0,0])==1500000
