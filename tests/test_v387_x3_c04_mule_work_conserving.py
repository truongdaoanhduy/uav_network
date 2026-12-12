"""Data mule fairness reserve must not waste 75% of payload with no own DS."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67


def _pack(own,peer):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,q_cap=8,
        device='cpu',routing_profile='neighbor82',neighbor82_v377=True,
        enable_peer=True,enable_peer_telemetry=True)
    n.dims.enable_data_mule=1
    s=n.data; gen=s['ledger_gen'].numpy()
    gen[0,0,0,:own]=1
    gen[0,0,1,:peer]=2
    wp.copy(s['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cpu'))
    dst=np.full((1,6),-1,np.int32);dst[0,0]=6
    wp.launch(inject_v67,dim=(1,6),inputs=[n.state,n.dims,wp.array(dst,dtype=wp.int32,device='cpu')],device='cpu')
    count=int(s['q_entries'].numpy()[0,0,0]);word=s['q_word0'].numpy()[0,0,0,:count]
    got=[(int(x)&7,(int(x)>>3)&511) for x in word]
    assert len(set(got))==len(got)
    return n,got


def test_no_own_peer_fills_entire_k_without_duplicate_cells():
    n,got=_pack(0,150)
    assert len(got)==n.dims.k_entries==62,got
    assert all(origin==1 for origin,cid in got)


def test_few_own_peer_uses_all_slots_and_keeps_own_data():
    n,got=_pack(10,150)
    assert len(got)==n.dims.k_entries==62
    assert sum(org==0 for org,cid in got)==10
    assert sum(org==1 for org,cid in got)==52
