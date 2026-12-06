import argparse, json
from pathlib import Path
import numpy as np
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import UAVNETSIM_TX_POWER_W,UAVNETSIM_NOISE_W,UAVNETSIM_SNR_TH_LIN
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np

RESULTS=[]
def one(tag,srcpos,peerpos,building,actions,after_peer=False):
 print('START',tag,flush=True)
 result={'case':tag,'timeline':[],'a2a':True,'route_origin':None}
 net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cuda:0',seed=44,
            q_cap=64,enable_peer=True,enable_data_mule=True,
            aoi_ewma=True,aoi_eta=0.,enable_peer_telemetry=True,
            decentralized_peer_select=True,cw_inclusive_upper=0,enable_strongest_capture=True)
 net.dims.enable_pdr_audit=1
 pos=np.zeros((1,7,3),dtype=np.float32)
 pos[0,0]=srcpos
 pos[0,1]=peerpos
 pos[0,2:6]=[900.,900.,50.]
 pos[0,6]=[0.,0.,0.]
 live=np.array([[1,1,0,0,0,0,1]],np.uint8)
 net.set_radio_alive(live)
 net.update_phy_from_positions(pos,np.asarray(building,np.float32).reshape(-1,5),[],0,50.0,obstacle_model='uavnetsim_a2a')
 gains=net.data['gain'].numpy()[0]
 snrs=[round(float(UAVNETSIM_TX_POWER_W*gains[i,j]/UAVNETSIM_NOISE_W),3) for i,j in ((0,1),(1,6),(0,6))]
 result['snr_linear_uav0_to_peer_uav1_to_gcs_and_direct']=snrs
 print('GAIN_A2A',snrs,flush=True)
 net.step(duration_us=3_000_000,max_events=8192)
 routes=net.data['route_hop'].numpy()[0];dists=net.data['route_dist'].numpy()[0]
 result['route_origin']={'next_hop_to_gcs':int(routes[0,6]),'distance_to_gcs':int(dists[0,6]),
                      'peer_next_hop':int(routes[0,1]),'peer_to_gcs_next_hop':int(routes[1,6])}
 print('ROUTES',result['route_origin'],flush=True)
 if not (routes[0,1]>=0 and routes[1,6]>=0):print('MISSING REQUIRED',flush=True)
 sense_cells=np.full((1,6),-1,np.int32);sense_cells[0,0]=3
 det=np.zeros((1,6),np.int32);det[0,0]=1
 net.sense_batch(sense_cells,det,t_s=3)
 pos_xy=pos[:,:6,:2].copy()
 act=np.zeros((1,6),np.int32);act[0,0]=actions
 for k in range(4):
  if after_peer and k>=1:act[0,0]=0;act[0,1]=1
  net.inject_compact3(act,pos_xy)
  dest=net._dest_buf.numpy()[0].tolist()
  net.step(duration_us=1_000_000,max_events=8192)
  keys=['stats_gcs','stats_peer','stats_mac_ack','stats_e2e','stats_retry','stats_drop','stats_ttl','stats_loop','pdr_gcs_offered','pdr_gcs_received','overflow','q_count']
  snap=net.snapshot(keys)
  record={'step':k,'application_destinations':dest,'metrics':{key:int(np.asarray(snap[key]).sum()) for key in keys},
          'gcs_ledger_generation':int(net.data['ledger_gen'].numpy()[0,6,0,3]),
          'peer_ledger_generation':int(net.data['ledger_gen'].numpy()[0,1,0,3])}
  result['timeline'].append(record)
  print('STEP',tag,k,record,flush=True)
 final=result['timeline'][-1]
 assert final['metrics']['overflow']==0,(tag,final)
 assert final['metrics']['stats_drop']==0,(tag,final)
 if tag=='direct_GCS':
  assert result['route_origin']['next_hop_to_gcs']==6
  assert final['metrics']['stats_gcs']==1 and final['metrics']['stats_peer']==0
  assert final['metrics']['stats_e2e']==1 and final['metrics']['stats_mac_ack']==2
 elif tag=='peer_then_mule':
  assert result['timeline'][0]['metrics']['stats_peer']==1
  assert result['timeline'][0]['metrics']['stats_gcs']==0
  assert final['metrics']['stats_gcs']==1 and final['metrics']['stats_e2e']==2
  assert final['peer_ledger_generation']==final['gcs_ledger_generation']==3
 elif tag=='multi_hop':
  assert result['route_origin']['next_hop_to_gcs']==1 and result['route_origin']['distance_to_gcs']==2
  assert result['snr_linear_uav0_to_peer_uav1_to_gcs_and_direct'][2]<UAVNETSIM_SNR_TH_LIN
  assert final['metrics']['stats_gcs']==1 and final['metrics']['stats_e2e']==1 and final['metrics']['stats_mac_ack']==4
 assert final['gcs_ledger_generation']==3
 RESULTS.append(result)
 return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    one('direct_GCS',(100.,20.,50.),(170.,30.,50.),[],1)
    one('peer_then_mule',(100.,20.,50.),(170.,30.,50.),[],2,True)
    one('multi_hop',(500.,0.,50.),(250.,200.,50.),[[300.,0.,30.,-50.,110.]],1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({
      'status':'V300_REAL_CUDA_A2A_DIRECT_PEER_MULE_MULTIHOP_PASS',
      'scope':'Controlled A2A links and real Warp PHY/MAC/HELLO/ACK; not full UavNetSim parity',
      'cases':RESULTS},indent=2)+'\n')
if __name__=='__main__':main()
