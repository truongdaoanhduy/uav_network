"""D6-C01: successfully received packet (negative seq) is NOT outstanding."""
from types import SimpleNamespace
import numpy as np
from zhang_xue.gpu.metrics_v312 import read_uavnetsim_gcs_metrics_v312


class A:
    def __init__(self,value): self.array=np.asarray(value)
    def numpy(self): return self.array


def mock_net(seq,expiry):
    fields=dict(
        pdr_cohort_v308_enabled=A([1]),pdr_gcs_offered=A([1]),
        pdr_gcs_received=A([int(seq<0)]),
        stats_gcs_delivery_delay_us_v312=A([100]),
        stats_gcs_delivery_bits_v312=A([128]),
        stats_gcs_hops_v312=A([1]),stats_control_generated_v312=A([0]),
        pdr_invalid=A([[0]]),now=A([100]),mission_epoch_us=A([0]),
        pdr_expiry_v308=A([[[expiry,0]]]),
        pdr_seq_v308=A([[[seq,0]]]),
        stats_gcs=A([int(seq<0)]),
    )
    return SimpleNamespace(routing_profile='dsdv',dims=SimpleNamespace(enable_pdr_audit=1),data=fields)


def test_delivered_packet_not_miscounted_as_unmatured():
    row=read_uavnetsim_gcs_metrics_v312(mock_net(-7,110))['rows'][0]
    assert row['delivered_to_gcs']==1
    assert row['active_unmatured_cohorts_in_ring']==0
    assert row['pdr_matured_at_cutoff'] is True


def test_pending_unexpired_offer_is_unmatured():
    row=read_uavnetsim_gcs_metrics_v312(mock_net(7,110))['rows'][0]
    assert row['active_unmatured_cohorts_in_ring']==1
    assert row['pdr_matured_at_cutoff'] is False


def test_expired_unreceived_offer_is_matured():
    row=read_uavnetsim_gcs_metrics_v312(mock_net(7,99))['rows'][0]
    assert row['active_unmatured_cohorts_in_ring']==0
    assert row['pdr_matured_at_cutoff'] is True
