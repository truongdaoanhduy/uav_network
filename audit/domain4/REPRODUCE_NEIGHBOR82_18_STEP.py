import torch,warp as wp, numpy as np
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
print('RAW',w.params.static_raw_count,'ETA',w.params.ds_aoi_eta,'NEIGHBOR',w.params.neighbor82_v377,'C3',w.params.enforce_xue_blackout_c3_v395)
xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
act=wp.full((1,6),7,dtype=wp.int32,device='cpu')
pwr=torch.full((1,6),.5,dtype=torch.float32)
for t in range(18):
 w.step_radio_power(xy,act,pwr,pwr)
 d=w.network.data
 print(t,'GCS',int(d['stats_gcs'].numpy()[0]),'ACK',int(d['stats_e2e'].numpy()[0]),'PDR',int(d['pdr_gcs_requested'].numpy()[0]),'novel',int(d['gcs_novel_evidence_v362'].numpy()[0]),'overflow',int(d['overflow'].numpy()[0]))
 if int(d['overflow'].numpy()[0]):break
print('ALL',int((w.network.data['ledger_gen'].numpy()[0,6]>=0).sum()), 'gcs_maxgain',w.network.data['gcs_max_gain_v364'].numpy())
