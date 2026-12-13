"""B-05 TTL/PDR regression: original cohort identity survives blackout storage.

This invokes production Warp PDR and MAC delivery functions, not mocked counters.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import PKT_TTL_US,PKT_DATA,NetworkBuffersV67,SimDimsV67,NEVER_US
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251
from zhang_xue.gpu.kernels.mac_delivery_v383 import _deliver_data_v67


@wp.kernel
def seed_cohort(s:NetworkBuffersV67,d:SimDimsV67,expiry:int):
    e=wp.tid()
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,77,expiry)


@wp.kernel
def deliver_cohort(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _deliver_data_v67(s,d,e,d.gcs_id,0,0,0,77)


def _set(n,name,idx,val):
    a=n.data[name].numpy().copy();a[idx]=val;n.data[name].assign(a)


def test_blackout_preserves_pdr_cohort_identity_and_full_delivery_age():
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=1,grid_w=2,device="cpu",
        q_cap=16,routing_profile="neighbor82",neighbor82_v377=True,
        enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    n.dims.enable_pdr_audit=1  # mission profile enables PDR cohort audit
    n.data["hello_due"].fill_(NEVER_US)
    n.data["source_listen_poll_due"].fill_(NEVER_US)
    expiry=PKT_TTL_US
    for k,idx,v in [
        ("q_used",(0,0,0),1),("q_count",(0,0),1),
        ("q_type",(0,0,0),PKT_DATA),("q_src",(0,0,0),0),
        ("q_dst",(0,0,0),1),("q_seq",(0,0,0),77),
        ("q_expiry",(0,0,0),expiry),("q_entries",(0,0,0),0),
        ("radio_in_blackout_v396",(0,0),1)]:
        _set(n,k,idx,v)
    wp.launch(seed_cohort,dim=1,inputs=[n.state,n.dims,expiry],device="cpu")
    assert int(n.data["pdr_gcs_offered"].numpy()[0])==1
    assert int(n.data["pdr_gcs_received"].numpy()[0])==0
    n.step(duration_us=1_000_000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    assert int(n.data["q_expiry"].numpy()[0,0,0])==expiry+1_000_000
    _set(n,"radio_in_blackout_v396",(0,0),0)
    wp.launch(deliver_cohort,dim=1,inputs=[n.state,n.dims],device="cpu")
    assert int(n.data["pdr_invalid"].numpy()[0,0])==0
    assert int(n.data["pdr_gcs_received"].numpy()[0])==1
    assert int(n.data["stats_gcs"].numpy()[0])==1
    assert int(n.data["stats_gcs_delivery_delay_us_v312"].numpy()[0])==1_000_000
