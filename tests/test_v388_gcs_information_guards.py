from types import SimpleNamespace
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@pytest.mark.parametrize('flag',['failed','step_blocked','post_step_blocked'])
def test_failed_or_blocked_world_cannot_consume_information_credit(flag):
    w=make_one_hop_world_v365(envs=2,neighbor82_v377=True,hello_frame_bytes=82)
    wp.to_torch(w.network.data['ledger_pos'])[:,6,0,68]=3
    wp.to_torch(w.network.data['ledger_gen'])[:,6,0,68]=3
    wp.to_torch(w.buffers[flag])[0]=1
    gain=gcs_information_gain_v387(w)
    assert gain[0]==0 and gain[1]>.99
    assert w.buffers['gcs_min_u_v387'].numpy()[0,68]==1.
    wp.to_torch(w.buffers[flag])[0]=0
    gain=gcs_information_gain_v387(w)
    assert gain[0]>.99 and gain[1]==0


def test_information_component_uses_network_grid_shape_not_literal_400():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu')
    b={name:wp.zeros(1,dtype=wp.uint8,device='cpu') for name in ('failed','step_blocked','post_step_blocked')}
    b['gcs_min_u_v387']=wp.full((1,4),1.,dtype=wp.float32,device='cpu')
    b['gcs_info_delta_v387']=wp.zeros((1,4),dtype=wp.float32,device='cpu')
    # Modern V395 GCS idempotence ABI needs episode/tick and last-processed
    # buffers. This focused small-grid test previously supplied an incomplete
    # SimpleNamespace, unrelated to the 4-cell shape under verification.
    b['episode_id']=wp.zeros(1,dtype=wp.int32,device='cpu')
    b['episode_step']=wp.zeros(1,dtype=wp.int32,device='cpu')
    b['gcs_info_last_ep_v387']=wp.full(1,-1,dtype=wp.int32,device='cpu')
    b['gcs_info_last_step_v387']=wp.full(1,-1,dtype=wp.int32,device='cpu')
    wp.to_torch(n.data['ledger_pos'])[0,2,0,3]=3
    wp.to_torch(n.data['ledger_gen'])[0,2,0,3]=3
    def launch(kernel,dim,inputs):
        from scripts.gpu.gcs_information_gain_v387 import update_gcs_info_v387
        if kernel is update_gcs_info_v387:
            assert dim==(1,4),'update must match the actual network grid'
        else:
            assert dim==1,'episode-level marker uses one thread per world'
        wp.launch(kernel,dim,inputs=inputs,device='cpu')
    w=SimpleNamespace(network=n,buffers=b,envs=1,_launch=launch,logmf=-2.30258509299,
        logme=-2.30258509299,params=SimpleNamespace(network_information_gain_reward_v387=True,
            static_raw_count=True,zhang_max_fusion_v364=True,ds_aoi_eta=0.0))
    assert gcs_information_gain_v387(w)[0]>.99
