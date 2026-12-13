"""D4-10: final completed attempt denied its ACK by blackout must count retry."""
import warp as wp
from zhang_xue.gpu.state_v67 import ST_WAIT_ACK,PKT_DATA,NEVER_US
from tests.test_v408_domain4_p1_critical import network,setval
from tests.test_v408_d4_05_blackout_attempt5 import _seed_bucket,_choose

def test_blackout_suspend_final_wait_ack_keeps_drop_retry_symmetric():
    n=network(device="cpu")
    n.dims.max_retx=5
    for k,idx,v in [
        ("state",(0,0),ST_WAIT_ACK),("deadline",(0,0),1001000),
        ("wait_ack_deadline",(0,0),1001000),("wait_ack_pid",(0,0),99),
        ("wait_ack_nh",(0,0),1),("next_hop",(0,0),1),
        ("tx_pkt_id",(0,0),99),("active_slot",(0,0),0),
        ("retries",(0,0),4),("q_used",(0,0,0),1),
        ("q_count",(0,0),1),("q_order",(0,0,0),0),
        ("q_type",(0,0,0),PKT_DATA),("q_src",(0,0,0),0),
        ("q_dst",(0,0,0),1),("q_pid",(0,0,0),99),
        ("q_seq",(0,0,0),77),("q_upstream_ttl",(0,0,0),5),
        ("q_expiry",(0,0,0),1100000),("route_expiry",(0,0,1),1100000),
        ("route_hop",(0,0,1),1),("radio_in_blackout_v396",(0,0),1),
    ]:setval(n,k,idx,v)
    wp.launch(_seed_bucket,1,[n.state,n.dims],device="cpu")
    before=int(n.data["stats_retry"].numpy()[0])
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    setval(n,"radio_in_blackout_v396",(0,0),0)
    out=wp.zeros(1,dtype=wp.int32,device="cpu")
    wp.launch(_choose,1,[n.state,n.dims,out],device="cpu")
    assert int(n.data["stats_drop"].numpy()[0])==1
    assert int(n.data["stats_retry"].numpy()[0])==before+1
