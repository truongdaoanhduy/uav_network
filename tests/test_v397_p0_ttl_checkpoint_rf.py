"""P0 RED->GREEN tests for NEW-B-01/NEW-D-01/NEW-D-05, NEW-E-01/E-07, NEW-C-02.

Production Warp CPU kernels and real OneHopWorld/Adapter; GPU acceptance separate.
"""
import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, PKT_DATA, PKT_TTL_US
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, hop_observation95_v365
from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


def _world():
    return make_one_hop_world_v365(envs=1, seed=44, device="cpu",
                                  hello_frame_bytes=82, neighbor82_v377=True,
                                  learned_ack_power_v392=True, horizon=12)


def _set_arr(n, name, index, value):
    a=n.data[name].numpy().copy()
    a[index]=value
    n.data[name].assign(a)


def _blackout_network():
    n=WarpCompressedRadioNetworkV67(
        1, num_uavs=1, grid_w=2, device="cpu",
        routing_profile="neighbor82", neighbor82_v377=True, enable_peer_telemetry=True, q_cap=16)
    n.data["hello_due"].fill_(NEVER_US)
    n.data["source_listen_poll_due"].fill_(NEVER_US)
    return n


def test_blackout_queue_keeps_immutable_pdr_identity_and_extends_retry_state():
    n=_blackout_network()
    now=int(n.data["now"].numpy()[0])
    orig_expiry=now+500_000
    _set_arr(n,"q_used",(0,0,0),1)
    _set_arr(n,"q_count",(0,0),1)
    _set_arr(n,"q_type",(0,0,0),PKT_DATA)
    _set_arr(n,"q_src",(0,0,0),0)
    _set_arr(n,"q_seq",(0,0,0),77)
    _set_arr(n,"q_expiry",(0,0,0),orig_expiry)
    _set_arr(n,"source_attempt_key",(0,0,0,77),77)
    _set_arr(n,"source_attempt_count",(0,0,0,77),3)
    _set_arr(n,"source_attempt_expiry",(0,0,0,77),orig_expiry)
    _set_arr(n,"radio_in_blackout_v396",(0,0),1)
    n.step(duration_us=1_000_000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    effective=int(n.data["q_expiry"].numpy()[0,0,0])
    extended=int(n.data["q_expiry"].numpy()[0,0,3*n.dims.q_cap])
    assert effective==orig_expiry+1_000_000
    assert extended==1_000_000
    assert effective-extended==orig_expiry
    assert int(n.data["source_attempt_expiry"].numpy()[0,0,0,77])==effective
    assert int(n.data["source_attempt_count"].numpy()[0,0,0,77])==3
    assert int(n.data["pdr_invalid"].numpy()[0,0])==0


def test_world_checkpoint_after_obs_loads_into_world_before_obs():
    w=_world()
    prior=torch.full((1,6),.05,dtype=torch.float32)
    _=hop_observation95_v365(w,prior,prior,prior_ack=prior,learner_device="cpu")
    s=w.export_state_dict()
    assert not any("_scratch" in k for k in s["arrays"])
    w2=_world()
    w2.load_state_dict(s)
    s2=w2.export_state_dict()
    assert s["arrays"].keys()==s2["arrays"].keys()
    for k in s["arrays"]:
        torch.testing.assert_close(s["arrays"][k],s2["arrays"][k],atol=0,rtol=0)


def test_adapter_fallback_resume_handles_unsigned_warp_arrays():
    a=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device="cpu",horizon=12,learned_ack_power_v392=True)
    w=a.state_dict()
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    w["world_state"]={"mode":"world_arrays",
                      "data":{k:torch.from_numpy(v.numpy().copy()) for k,v in world_arrays(a.world).items()}}
    b=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device="cpu",horizon=12,learned_ack_power_v392=True)
    b.load_state_dict(w)
    assert int(b.world.network.data["overflow"].numpy().sum())==0


def test_adapter_resume_rejects_ack_abi_mismatch():
    a=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device="cpu",horizon=12,learned_ack_power_v392=True)
    w=a.state_dict()
    w["learned_ack_power_v392"]=False
    with pytest.raises(ValueError,match="learned_ack_power_v392"):
        a.load_state_dict(w)


@pytest.mark.parametrize("head",["HELLO","DATA","ACK"])
@pytest.mark.parametrize("corrupt",[float("nan"),float("inf"),-.5,.5])
def test_nonstrict_3rf_invalid_is_fail_closed_without_nan(head,corrupt):
    w=_world()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device="cpu")
    dst=wp.zeros((1,6),dtype=wp.int32,device="cpu")
    h=torch.full((1,6),.05,dtype=torch.float32)
    d=h.clone();ack=h.clone()
    obj={"HELLO":h,"DATA":d,"ACK":ack}[head]
    obj[0,0]=corrupt
    # Strict=False is the same no-host-check device branch used by CUDA.
    w.step_radio_power(xy,dst,h,d,ack_power_w=ack,strict=False)
    assert int(w.network.data["overflow"].numpy()[0])==1
    for name in ("hello_power_setting","data_power_setting","ack_power_setting_v392"):
        assert np.isfinite(w.network.data[name].numpy()).all(),name
    assert np.isfinite(w.buffers["battery"].numpy()).all()


@pytest.mark.parametrize("missing",["HELLO","DATA"])
def test_missing_required_power_has_valueerror_even_if_nonstrict(missing):
    w=_world()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device="cpu")
    dst=wp.zeros((1,6),dtype=wp.int32,device="cpu")
    p=torch.full((1,6),.05,dtype=torch.float32)
    with pytest.raises(ValueError,match=missing):
        w.step_radio_power(xy,dst,None if missing=="HELLO" else p,
                           None if missing=="DATA" else p,ack_power_w=p,strict=False)
