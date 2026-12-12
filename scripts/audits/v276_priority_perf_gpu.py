"""GPU packet injection benchmark: 32x6 senders, >62 dirty cells, exact Warp kernel."""
import argparse,time,json
import numpy as np, warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67

@wp.kernel
def _clear(s:NetworkBuffersV67,dims:SimDimsV67):
 e,u=wp.tid()
 for dest in range(dims.p_cap):s.pending_valid[e,u,dest]=wp.uint8(0)
 for j in range(dims.q_cap):s.q_used[e,u,j]=wp.uint8(0)
 s.q_count[e,u]=wp.uint8(0)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--envs',type=int,default=32)
 p.add_argument('--rounds',type=int,default=60)
 p.add_argument('--dirty',type=int,default=80)
 p.add_argument('--mode',required=True)
 p.add_argument('--out',required=True)
 x=p.parse_args()
 net=WarpCompressedRadioNetworkV67(x.envs,num_uavs=6,grid_w=20,device='cuda:0',enable_data_mule=False,enable_peer=False)
 gen=net.data['ledger_gen'].numpy()
 gen[:,:, :, :] = -1
 for u in range(6):gen[:,u,u,:x.dirty]=np.arange(1,x.dirty+1,dtype=np.int16)
 wp.copy(net.data['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cuda:0'))
 pos=net.data['ledger_pos'].numpy()
 for u in range(6):pos[:,u,u,:x.dirty]=2
 wp.copy(net.data['ledger_pos'],wp.array(pos,dtype=wp.uint16,device='cuda:0'))
 dest=wp.array(np.full((x.envs,6),6,dtype=np.int32),dtype=wp.int32,device='cuda:0')
 def once():
  wp.launch(_clear,(x.envs,6),inputs=[net.state,net.dims],device='cuda:0')
  wp.launch(inject_v67,(x.envs,6),inputs=[net.state,net.dims,dest],device='cuda:0')
 for i in range(5):once()
 wp.synchronize_device('cuda:0')
 start=time.perf_counter()
 for i in range(x.rounds):once()
 wp.synchronize_device('cuda:0')
 sec=time.perf_counter()-start
 entries=net.data['pending_entries'].numpy()[:,0,5]
 ids=((net.data['pending_word0'].numpy()[0,0,5,:int(entries[0])]>>3)&0x1ff).astype(int)
 out={'impl':x.mode,'envs':x.envs,'uavs':6,'backlog_per_uav':x.dirty,'packet_entries':int(entries[0]),'min_cell_id_selected':int(ids.min()),'max_cell_id_selected':int(ids.max()),'ms_per_clear_plus_inject':sec*1000/x.rounds,'rounds':x.rounds,'checksum_selected':int(ids.sum())}
 print('BENCH',out,flush=True)
 with open(x.out,'w') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
