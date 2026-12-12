import argparse,json
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cuda:0',seed=44,q_cap=64,enable_peer=True,enable_data_mule=True,aoi_ewma=True,aoi_eta=0.,enable_peer_telemetry=True,cw_inclusive_upper=0,enable_strongest_capture=True)
live=np.array([[1,1,0,0,0,0,1]],dtype=np.uint8);net.set_radio_alive(live)
pos=np.zeros((1,7,3),np.float32);pos[0,0]=[100,20,50];pos[0,1]=[170,30,50];pos[0,2:6]=[900,900,50];pos[0,6]=[0,0,0]
bl=np.array([[2,0,100]],dtype=np.int32)
build=np.array([[500.,500.,20.,-20.,110.]],np.float32)
def calc():
 wp.launch(compute_channel_gain_v67,dim=(1,7),inputs=[wp.array(pos,dtype=wp.float32,device='cuda:0'),net.data['radio_alive'],wp.array(build,dtype=wp.float32,device='cuda:0'),wp.array(bl,dtype=wp.int32,device='cuda:0'),net.data['gain'],7,1,1,0,20,50.,4,12.,0,1,2],device='cuda:0')
calc()
blocked_gains=net.data['gain'].numpy()[0,0].copy()
print('IN_BLACKOUT gain sourceGCS',blocked_gains[6],'source_peer',blocked_gains[1],flush=True)
net.step(3_000_000,max_events=8192)
blocked_route=int(net.data['route_hop'].numpy()[0,0,6])
print('PATH_BLACKOUT',blocked_route,flush=True)
sense=np.full((1,6),-1,np.int32);sense[0,0]=3
hits=np.zeros((1,6),np.int32);hits[0,0]=1
net.sense_batch(sense,hits,t_s=3)
act=np.zeros((1,6),np.int32);act[0,0]=1
net.inject_compact3(act,pos[:,:6,:2])
blocked_dest=int(net._dest_buf.numpy()[0,0])
print('DST_BLACKOUT',blocked_dest,flush=True)
net.step(1_000_000,max_events=8192)
blocked_delivered=int(net.data['stats_gcs'].numpy()[0])
print('AFTER_BLACKOUT',blocked_delivered,flush=True)
pos[0,0]=[270,20,50];pos[0,1]=[310,30,50]
calc()
unblocked_gains=net.data['gain'].numpy()[0,0].copy()
print('LEFT_BLACKOUT gains',unblocked_gains[6],unblocked_gains[1],flush=True)
net.step(3_000_000,max_events=8192)
reconnected_route=int(net.data['route_hop'].numpy()[0,0,6])
print('PATH_AFTER_EXIT',reconnected_route,flush=True)
net.inject_compact3(act,pos[:,:6,:2])
reconnected_dest=int(net._dest_buf.numpy()[0,0])
print('DST_AFTER_EXIT',reconnected_dest,flush=True)
net.step(1_000_000,max_events=8192)
print('AFTER_EXIT_STATS', {k:net.data[k].numpy().tolist() for k in ('stats_gcs','stats_e2e','stats_mac_ack','stats_retry','stats_drop','overflow')},'gcs_gen',net.data['ledger_gen'].numpy()[0,6,0,3],flush=True)

stats={k:int(net.data[k].numpy().sum()) for k in ('stats_gcs','stats_e2e','stats_mac_ack','stats_retry','stats_drop','overflow')}
gcs_gen=int(net.data['ledger_gen'].numpy()[0,6,0,3])
assert blocked_gains[6]==blocked_gains[1]==0.0
assert blocked_route==-1 and blocked_dest==-1 and blocked_delivered==0
assert unblocked_gains[6]>0.0 and unblocked_gains[1]>0.0
assert reconnected_route==6 and reconnected_dest==6
assert stats['stats_gcs']==1 and stats['stats_e2e']==1 and stats['stats_mac_ack']==2
assert stats['overflow']==0 and stats['stats_drop']==0 and gcs_gen==3
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps({
 'status':'V300_BLACKOUT_STORE_AND_RECONNECT_PASS',
 'scope':'Real CUDA Warp A2A PHY metric-circle blackout; link down -> retain evidence -> HELLO reconnect -> GCS delivery',
 'gain_in_blackout_uav_to_gcs':float(blocked_gains[6]),
 'route_in_blackout':blocked_route,'application_destination_in_blackout':blocked_dest,
 'gcs_packets_while_blocked':blocked_delivered,
 'gain_outside_blackout_uav_to_gcs':float(unblocked_gains[6]),
 'route_after_reconnect':reconnected_route,'application_destination_after_reconnect':reconnected_dest,
 'stats':stats,'gcs_origin0_cell3_generation':gcs_gen},indent=2)+'\n')
print('V300_BLACKOUT_RECONNECTION_PASS',args.output,flush=True)
