"""Controlled GPU persistent backlog test with immediate matching E2E ACK; no packet loss."""
from __future__ import annotations
import json, argparse, numpy as np, warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67

@wp.kernel
def _ack(s:NetworkBuffersV67, dims:SimDimsV67, seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,dims,0,0,6,seq)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='/tmp/v276_repeated_priority_gpu.json');x=p.parse_args()
 net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cuda:0')
 dst=np.full((1,6),-1,np.int32);dst[0,0]=6
 dstw=wp.array(dst,dtype=wp.int32,device='cuda:0')
 traj=[]
 for tick in range(6):
  gen=net.data['ledger_gen'].numpy()
  gen[0,0,0,:62]=tick+1
  gen[0,0,0,62:80]=1000
  wp.copy(net.data['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cuda:0'))
  pos=net.data['ledger_pos'].numpy();pos[0,0,0,0:80]=2
  wp.copy(net.data['ledger_pos'],wp.array(pos,dtype=wp.uint16,device='cuda:0'))
  wp.launch(inject_v67,(1,6),inputs=[net.state,net.dims,dstw],device='cuda:0')
  n=int(net.data['pending_entries'].numpy()[0,0,5])
  seq=int(net.data['pending_seq'].numpy()[0,0,5])
  words=net.data['pending_word0'].numpy()[0,0,5,:n]
  ids=((words>>3)&0x1ff).astype(int).tolist()
  assert len(ids)==62 and ids==list(range(62)),(tick,ids)
  wp.launch(_ack,1,inputs=[net.state,net.dims,seq],device='cuda:0')
  ack=net.data['ack_origin_gen'].numpy()[0,0,6,0:80]
  assert int(net.data['pending_valid'].numpy()[0,0,5])==0
  traj.append({'round':tick,'ACK_received':True,'first_6_sent':ids[:6],
               'last_6_sent':ids[-6:],'high_cells_62_79_ever_ACKed':int(np.count_nonzero(ack[62:80]>=0)),
               'low_cells_0_61_last_ACK_generation':int(ack[:62].min())})
 res={'experiment':'GPU app E2E ACK succeeds 6/6 rounds; low 62 cells re-dirtied every round; high 18 cells always generation 1000','rounds':traj,'result':'GPU cid-ascending selection indefinitely postpones high ids under repeated low-id updates, even with successful E2E ACK; artificial adversarial state, not observed V275 mission distribution'}
 print('PRIORITY_STRESS_GPU',res,flush=True)
 with open(x.out,'w') as f:json.dump(res,f,indent=2)
if __name__=='__main__':main()
