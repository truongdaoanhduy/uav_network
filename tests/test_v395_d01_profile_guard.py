"""D-01 distinguishes OneHop mission forwarding from raw upstream DSDV."""
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from tests.test_v394_domain4_relay_pid import _relay_once


def test_d01_mission_profile_is_explicit_and_benchmark_off():
    for profile in [('neighbor82',82,True),('dsdv',110,False)]:
        _,length,neighbor82=profile
        w=make_one_hop_world_v365(envs=1, seed=44,hello_frame_bytes=length,
                                   neighbor82_v377=neighbor82)
        assert int(w.network.dims.mission_one_hop_guard_v396)==1
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    assert int(n.dims.mission_one_hop_guard_v396)==0


def test_d01_neighbor82_never_transits_unselected_data_even_without_visited_mask():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    out=wp.zeros(5,dtype=wp.int32,device='cpu')
    wp.launch(_relay_once,1,[w.network.state,w.network.dims,out],device='cpu')
    assert int(out.numpy()[2])==0, 'Receiver 1 was neither source nor selected application destination'
