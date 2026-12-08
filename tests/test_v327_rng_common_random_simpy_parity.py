"""V327 controlled RNG parity: *same* upstream MT19937 draws, not same seed.

Pinned UavNetSim CsmaCa draws random.Random(seed+id+5). The V316
controlled harness computes these precise first two backoff slots and
injects a SplitMix64 preimage which produces the same choices. It then
runs unchanged original SimPy MAC and Warp event schedulers.

The source channel selector also uses Python MT19937(seed+id+66),
whereas Warp draws SplitMix64. Same numeric seed is not bit-exact.
"""
import random
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _channel_next_v323
from tests.test_v316_original_multiflow_source_parity import replay


@wp.kernel
def _warp_channel_draw64(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    for k in range(64):
        out[e,k]=_channel_next_v323(s.hello_rng,d.n_radio,1,e,0)


def test_same_numeric_seed_python_mt_vs_warp_splitmix_does_not_mean_same_draws():
    seed=44
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=6,grid_w=2,q_cap=8,k_entries=1,seed=seed,
        routing_profile="dsdv",source_multichannel=True,device="cpu",
    )
    out=wp.zeros((1,64),dtype=wp.int32,device="cpu")
    wp.launch(_warp_channel_draw64,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    actual=out.numpy()[0].tolist()
    r=random.Random(seed+0+66)
    source=[r.choice((1,6,11)) for _ in range(64)]
    assert set(actual).issubset({1,6,11})
    assert set(source).issubset({1,6,11})
    matches=sum(x==y for x,y in zip(actual,source))
    assert 0<matches<64,("different PRNG algorithms should not be bit-exact",matches)


def test_150_pinned_simpy_warp_mac_replays_match_with_identical_upstream_rng_tape():
    for seed in range(150,300):
        native_data,warp_data,native_ack,warp_ack,delivered,stats=replay(
            "cpu",seed=seed,stop_us=810,
        )
        assert native_data==warp_data,(seed,"DATA",native_data,warp_data)
        assert native_ack==warp_ack,(seed,"ACK",native_ack,warp_ack)
        assert delivered==stats["stats_gcs"],(seed,"PDR",delivered,stats)
        assert stats["overflow"]==0,(seed,"overflow",stats)


@pytest.mark.parametrize("seed",[222,240])
def test_pinned_simpy_half_open_event_window_is_aligned(seed):
    for stop_us in (810,811):
        sd,wd,sa,wa,received,stats=replay("cpu",seed=seed,stop_us=stop_us)
        assert sd==wd and sa==wa and received==stats["stats_gcs"]
        if stop_us==811:
            assert (1,810,312) in sd
        else:
            assert all(t<810 for _,t,_ in sd)
