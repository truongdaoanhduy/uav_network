from types import SimpleNamespace
import numpy as np
import pytest
import torch
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
from scripts.gpu.one_hop_metrics_v387 import accumulate_neighbor82_completed_v387


class Array:
    def __init__(self,x):self.x=np.asarray(x)
    def numpy(self):return self.x.copy()


def net(delivered):
    data={k:Array(v) for k,v in dict(pdr_cohort_v308_enabled=[1],pdr_gcs_offered=[8],
        pdr_gcs_received=[delivered],stats_gcs_delivery_delay_us_v312=[500000],
        stats_gcs_delivery_bits_v312=[100],stats_gcs_hops_v312=[10],
        stats_control_generated_v312=[15],pdr_invalid=[[0]],now=[2000000],
        mission_epoch_us=[0],pdr_expiry_v308=[[[0]]],pdr_seq_v308=[[[0]]],stats_gcs=[5]).items()}
    return SimpleNamespace(data=data,dims=SimpleNamespace(enable_pdr_audit=1),routing_profile='neighbor82')


@pytest.mark.parametrize('delivered',[0,2,5])
def test_delay_hops_and_load_describe_the_packets_their_numerators_count(delivered):
    n=net(delivered);r=read_neighbor82_gcs_metrics_v381(n)['rows'][0]
    assert r['mean_e2e_delay_ms']==pytest.approx(100.)
    assert r['average_forward_hops']==pytest.approx(2.)
    assert r['hello_only_routing_load']==pytest.approx(3.)
    assert r['pdr_percent_at_cutoff']==pytest.approx(100*delivered/8)


def test_pooled_completed_delay_uses_all_arrivals_even_if_no_timely_delivery():
    a=accumulate_neighbor82_completed_v387(net(0),torch.tensor([True]))
    b=accumulate_neighbor82_completed_v387(net(2),torch.tensor([True]),old=a)
    assert b['mean_e2e_delay_ms']==pytest.approx(100.)
    assert b['valid_mean_e2e_delay_ms']==pytest.approx(100.)
