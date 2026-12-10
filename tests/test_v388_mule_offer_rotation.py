"""Equal-freshness payload ties rotate across offers within one second."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67

def test_two_offer_sequences_at_same_clock_do_not_repeat_tie_prefix():
    selections=[]
    for sequence in (1,17):
        n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,q_cap=8,k_entries=16,device='cpu',routing_profile='neighbor82',neighbor82_v377=True,enable_peer=True,enable_peer_telemetry=True)
        s=n.data;gen=s['ledger_gen'].numpy();gen[0,0,0,:120]=1;s['ledger_gen'].assign(gen)
        s['now'].zero_();s['next_seq'].fill_(sequence)
        dst=np.full((1,6),-1,np.int32);dst[0,0]=6
        wp.launch(inject_v67,(1,6),inputs=[n.state,n.dims,wp.array(dst,dtype=wp.int32,device='cpu')],device='cpu')
        q=s['q_word0'].numpy()[0,0,0,:16]
        selections.append([(int(x)>>3)&511 for x in q])
        assert s['q_entries'].numpy()[0,0,0]==16
    assert selections[0]!=selections[1],selections
    assert all(0<=x<120 for row in selections for x in row)
