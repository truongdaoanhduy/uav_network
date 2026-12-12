"""Neighbor82 reward: a single cell cannot pay discovery twice per episode."""
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288


def test_confirmed_cell_latch_blocks_repeated_threshold_farming_neighbor82():
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82,
        zhang_once_per_cell_v387=True)
    cid=51;s=w.network.data
    pos=wp.to_torch(s['ledger_pos']);neg=wp.to_torch(s['ledger_neg']);gen=wp.to_torch(s['ledger_gen'])
    # D2 Xue-C3 gates Zhang discovery on GCS-delivered DS and ground
    # truth. An old local-only fixture can no longer trigger a discovery.
    wp.to_torch(w.buffers['truth'])[0,cid]=1
    gen[0,6,0,cid]=1
    pos[0,6,0,cid]=3
    neg[0,6,0,cid]=0
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==1
    pos[0,6,0,cid]=3
    neg[0,6,0,cid]=3
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==0
    pos[0,6,0,cid]=7
    neg[0,6,0,cid]=3
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==0
