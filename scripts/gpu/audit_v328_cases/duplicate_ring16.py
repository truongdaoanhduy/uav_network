"""V328 audit: source unbounded unique IDs versus Warp delivered 16-ring."""
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _dedup_seen_v67

@wp.kernel
def stress(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    # 17 unique delivered packets from one source to GCS.
    g=d.gcs_id
    for seq in range(1,18):
        out[e,seq-1]=_dedup_seen_v67(s.delivered_seq,s.delivered_ptr,e,g,0,seq)
    # An old source packet arrives again (e.g. duplicate after lost ACK).
    out[e,17]=_dedup_seen_v67(s.delivered_seq,s.delivered_ptr,e,g,0,1)

def main():
    native_seen=set()
    source_results=[]
    for seq in list(range(1,18))+[1]:
        source_results.append(int(seq in native_seen))
        native_seen.add(seq)
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,
        routing_profile="dsdv",source_multichannel=True,device="cpu")
    out=wp.zeros((1,18),dtype=wp.int32,device="cpu")
    wp.launch(stress,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    actual=out.numpy()[0].tolist()
    print("SOURCE_FIRST17_AND_REPLAY",source_results)
    print("WARP_FIRST17_AND_REPLAY",actual)
    print("SOURCE_REPLAY_DEDUP",source_results[-1],"WARP_REPLAY_DEDUP",actual[-1])
    assert all(x==0 for x in source_results[:17])
    assert all(x==0 for x in actual[:17])
    assert source_results[-1]==1 and actual[-1]==0
    print("CONFIRMED_BOUNDED_DELIVERY_16_RING_SOURCE_PARITY_GAP")

if __name__=="__main__":main()
