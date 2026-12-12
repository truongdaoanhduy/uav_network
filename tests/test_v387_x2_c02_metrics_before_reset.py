"""GCS packet evidence of a completed episode must survive selective reset."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_metrics_v387 import completed_neighbor82_before_reset_v387,accumulate_neighbor82_completed_v387
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381


def test_capture_gcs_completed_before_selective_reset_no_loss():
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network.data
    for name in ('pdr_gcs_offered','pdr_gcs_received','stats_gcs'):
        wp.to_torch(n[name])[0]=2
    mask=np.array([True,False])
    frozen=completed_neighbor82_before_reset_v387(w.network,mask)
    acc=accumulate_neighbor82_completed_v387(w.network,mask)
    assert acc['completed_episodes']==1 and acc['completed_pdr_percent']==100.0
    assert len(frozen)==1 and frozen[0]['generated_to_gcs']==2
    assert frozen[0]['delivered_to_gcs']==2
    w.reset(mask.astype(np.uint8))
    after=read_neighbor82_gcs_metrics_v381(w.network)['rows'][0]
    assert after['generated_to_gcs']==0 and after['delivered_to_gcs']==0
    assert frozen[0]['delivered_to_gcs']==2
    assert frozen[0]['world']==0
    assert acc['generated_to_gcs']==2 and acc['delivered_to_gcs']==2
