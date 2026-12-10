"""RED/GREEN for data-mule Top-K and bounded peer-origin fair share."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67


def test_high_cell_ids_and_peer_origins_survive_full_packet_selection():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,q_cap=8,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer=True,enable_peer_telemetry=True)
    n.dims.enable_data_mule=1
    s=n.data
    gen=s['ledger_gen'].numpy()
    gen[0,0,0,:70]=1
    gen[0,0,0,300]=700
    gen[0,0,1,:70]=1
    gen[0,0,1,350]=800
    wp.copy(s['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cpu'))
    dst=np.full((1,6),-1,np.int32);dst[0,0]=6
    wp.launch(inject_v67,dim=(1,6),inputs=[n.state,n.dims,wp.array(dst,dtype=wp.int32,device='cpu')],device='cpu')
    assert int(s['q_count'].numpy()[0,0])==1
    got=[]
    words=s['q_word0'].numpy()[0,0,0]
    for k in range(int(s['q_entries'].numpy()[0,0,0])):
        w=int(words[k]);got.append((w&7,(w>>3)&511))
    assert (0,300) in got, got
    assert (1,350) in got, got
    assert any(o==0 for o,cid in got)
    assert any(o==1 for o,cid in got)
    assert len(got)==n.dims.k_entries==62
    # A continuously dirty own-origin ledger must not starve every peer.
    assert sum(1 for o,cid in got if o==1)>=1


def test_neighbor82_equal_freshness_ties_rotate_high_cell_ids_over_time():
    selected=[]
    for tick in (0,62):
        n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,q_cap=8,
            k_entries=16,device='cpu',routing_profile='neighbor82',
            neighbor82_v377=True,enable_peer=True,enable_peer_telemetry=True)
        s=n.data
        gen=s['ledger_gen'].numpy()
        gen[0,0,0,:120]=1
        wp.copy(s['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cpu'))
        time=s['now'].numpy();time[0]=tick*1_000_000
        wp.copy(s['now'],wp.array(time,dtype=wp.int32,device='cpu'))
        dst=np.full((1,6),-1,np.int32);dst[0,0]=6
        wp.launch(inject_v67,dim=(1,6),inputs=[n.state,n.dims,wp.array(dst,dtype=wp.int32,device='cpu')],device='cpu')
        count=int(s['q_entries'].numpy()[0,0,0])
        selected.append([(int(v)>>3)&511 for v in s['q_word0'].numpy()[0,0,0,:count]])
    assert len(selected[0])==len(selected[1])==16
    assert selected[0]!=selected[1]
    assert 62 in selected[1]
