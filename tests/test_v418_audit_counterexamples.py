"""Executable counterexamples to findings that do not apply to this baseline."""
from dataclasses import replace
import numpy as np
import pytest
import torch
import warp as wp
from tests.test_v418_verified_adapter_reset import adapter
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.belief.dempster_shafer import fuse_provenance_counts

def test_declared_zhang_eq16_max_is_distinct_from_an_alternative_sum_model():
    args=([1]*6,[0]*6,[1]*6,[0.]*6)
    maximum=fuse_provenance_counts(*args,mf=.8,me=.8,mode='zhang_max')
    summation=fuse_provenance_counts(*args,mf=.8,me=.8,mode='sum')
    assert maximum[0]==pytest.approx(.8)
    assert summation[0]>.99

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_selective_reset_already_clears_the_full_phy_accumulators(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('requires CUDA')
    n=WarpCompressedRadioNetworkV67(2,num_uavs=2,grid_w=2,q_cap=2,device=device,
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    for key in ['rx_interf_energy','rx_rf_exposure_v383']:n.data[key].fill_(3.5)
    n.reset(np.array([True,False]))
    for key in ['rx_interf_energy','rx_rf_exposure_v383']:
        np.testing.assert_array_equal(n.data[key].numpy()[0],0.)
        np.testing.assert_array_equal(n.data[key].numpy()[1],3.5)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_full_step_retirement_has_no_post_step_zombie_alive_observation(device):
    env=adapter(device);w=env.world
    wp.to_torch(w.buffers['battery'])[:,:6].fill_(500.)
    wp.to_torch(w.buffers['battery_comp'])[:,:6].zero_()
    wp.to_torch(w.network.data['radio_alive'])[:,:6].fill_(1)
    cont=torch.zeros(2,6,5,device=device)
    disc=torch.full((2,6),7,dtype=torch.long,device=device)
    obs,_,_,_,_,info=env.step(cont,disc,auto_reset=False)
    assert (info['overflow']==0).all()
    assert (info['alive_count_pre_step']==6).all()
    assert (info['alive_count_post_step']==0).all()
    assert (obs[...,9]==0.).all()
    # This KPI is explicitly pre-step actor intent, not physical DATA count.
    assert (info['gcs_tx_count']==6).all()

@pytest.mark.parametrize('field',['ds_mf','ds_me'])
def test_dogmatic_sensor_evidence_is_rejected_before_world_execution(field):
    p=adapter('cpu').world.params
    with pytest.raises(ValueError,match='strictly in'):
        replace(p,**{field:1.0}).validate()
