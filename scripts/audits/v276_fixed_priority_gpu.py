"""V276 GPU regression oracle: newest-K source selection when >62 own dirty cells."""
from __future__ import annotations
import argparse,json,numpy as np,warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67

@wp.kernel
def _ack(s:NetworkBuffersV67, dims:SimDimsV67, seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,dims,0,0,6,seq)

def run():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cuda:0',
                                      enable_data_mule=False,enable_peer=False)
    act=np.full((1,6),-1,dtype=np.int32);act[0,0]=6
    dest=wp.array(act,dtype=wp.int32,device='cuda:0')
    results=[]
    for tick in range(6):
        gen=net.data['ledger_gen'].numpy()
        gen[0,0,0,0:62]=tick+1
        gen[0,0,0,62:80]=1000
        wp.copy(net.data['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cuda:0'))
        pos=net.data['ledger_pos'].numpy();pos[0,0,0,:80]=2
        wp.copy(net.data['ledger_pos'],wp.array(pos,dtype=wp.uint16,device='cuda:0'))
        wp.launch(inject_v67,(1,6),inputs=[net.state,net.dims,dest],device='cuda:0')
        cnt=int(net.data['pending_entries'].numpy()[0,0,5])
        words=net.data['pending_word0'].numpy()[0,0,5,:cnt]
        ids=((words>>3)&0x1ff).astype(int).tolist()
        assert cnt==62 and len(set(ids))==62
        seq=int(net.data['pending_seq'].numpy()[0,0,5])
        wp.launch(_ack,1,inputs=[net.state,net.dims,seq],device='cuda:0')
        wm=net.data['ack_origin_gen'].numpy()[0,0,6,0:80]
        result={'tick':tick,'selected_low_count':sum(cid<62 for cid in ids),
                'selected_high_count':sum(cid>=62 for cid in ids),
                'high_ACKed_count':int(np.sum(wm[62:80]>=0)),
                'last_low_ack_min':int(wm[:62].min()),
                'pending_clear':bool(int(net.data['pending_valid'].numpy()[0,0,5])==0)}
        results.append(result)
    assert results[0]['selected_high_count']==18 and results[0]['high_ACKed_count']==18
    assert all(x['high_ACKed_count']==18 and x['pending_clear'] for x in results)
    return {'case':'6 rounds, high 18 cell gens 1000, low 62 redirty each round, ACK each round',
            'result':'PASS_PRIORITY_STARVATION_CORRECTED_IN_V276_ACTIVE_MODE',
            'rounds':results}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='/tmp/v276_fixed_priority_gpu.json');x=p.parse_args()
    r=run();print('V276_FIXED_PRIORITY_GPU',json.dumps(r),flush=True)
    with open(x.out,'w') as f:json.dump(r,f,indent=2)
if __name__=='__main__':main()
