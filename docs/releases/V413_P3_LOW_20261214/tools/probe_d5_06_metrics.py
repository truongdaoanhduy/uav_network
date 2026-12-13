import sys,json,hashlib
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
w=make_one_hop_world_v365(envs=2,device=device,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
d=w.network.data
for k,v in [('pdr_gcs_offered',10),('pdr_gcs_received',5),('stats_gcs',5),('stats_gcs_delivery_bits_v312',2048),('stats_gcs_delivery_delay_us_v312',100000),('stats_gcs_hops_v312',12)]:
    d[k].fill_(v)
out=read_neighbor82_gcs_metrics_v381(w.network)
print('METRICS='+json.dumps(out,sort_keys=True))
