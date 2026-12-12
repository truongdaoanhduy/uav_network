"""V384 RED/GREEN CPU probes against real Warp MAC and DS, not mocks."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79
from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362


@wp.kernel
def _ds_boundary_eval(p: wp.array(dtype=wp.float32), n: wp.array(dtype=wp.float32),
                      lmf: wp.array(dtype=wp.float32), lme: wp.array(dtype=wp.float32),
                      out: wp.array(dtype=wp.vec3)):
    i=wp.tid()
    out[i]=_ds_v79(p[i],n[i],wp.float64(lmf[i]),wp.float64(lme[i]))


def test_v5_c21_ds_boundary_real_warp():
    cases=[
        (0.,0.,-.5,-.5,[0.,0.,1.]),
        (0.,2.,float('-inf'),-.5,[0.,1.-np.exp(-1.),np.exp(-1.)]),
        (1.,0.,float('-inf'),-.5,[1.,0.,0.]),
        (0.,1.,-.5,float('-inf'),[0.,1.,0.]),
        (1.,1.,float('-inf'),float('-inf'),[0.,0.,1.]),
        (100000.,100000.,-.5,-.5,[.5,.5,0.]),
    ]
    arrs=[wp.array([c[k] for c in cases],dtype=wp.float32,device='cpu') for k in range(4)]
    out=wp.zeros(len(cases),dtype=wp.vec3,device='cpu')
    wp.launch(_ds_boundary_eval,dim=len(cases),inputs=[*arrs,out],device='cpu')
    got=out.numpy()
    assert np.isfinite(got).all(), got
    np.testing.assert_allclose(got.sum(axis=-1),1,rtol=0,atol=2e-6)
    np.testing.assert_allclose(got,np.array([c[4] for c in cases]),rtol=0,atol=2e-5)


def test_v5_c05_failed_world_cannot_earn_auxiliary_reward():
    mission=torch.tensor([1.5,-3.0],dtype=torch.float32)
    extra=torch.tensor([2.,4.])
    radio=torch.tensor([1.,3.])
    retries=torch.tensor([2.,7.])
    failed=torch.tensor([0,1],dtype=torch.uint8)
    reward=_reward_from_novel_gcs_evidence_v362(mission,extra,extra,radio,retries,failed=failed)
    assert reward[1].item()==mission[1].item()
    assert reward[0].item()==pytest.approx(1.5+4+.4-10-.04)


def _mac_run_sliced(sliced:bool):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',
          routing_profile='dsdv',source_multichannel=True)
    gain=np.full((1,3,3),1.e-8,dtype=np.float32)
    for i in range(3):gain[0,i,i]=0.
    net.set_channel_gain(gain)
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    if sliced:
        event_budget_baseline=wp.array(net.data["event_count"].numpy(),dtype=wp.int32,device="cpu")
        for i in range(100):
            net.step(duration_us=10_000,max_events=4096,failed=blocked,
                clear_accumulators=(i==0),event_budget_baseline=event_budget_baseline,
                check_host_guards=True)
    else:
        net.step(duration_us=1_000_000,max_events=4096,failed=blocked,check_host_guards=True)
    return {k:net.data[k].numpy().copy() for k in (
        'now','overflow','stats_control_generated_v312',
        'tx_airtime','hello_tx_airtime_us','radio_listen_energy_j','event_count')}


def test_v3_c23_moving_phy_preserves_all_airtime_across_100_windows():
    base=_mac_run_sliced(False)
    split=_mac_run_sliced(True)
    assert int(base['now'][0])==int(split['now'][0])==1_000_000
    assert int(base['overflow'][0])==int(split['overflow'][0])==0
    assert int(base['tx_airtime'].sum())>0
    np.testing.assert_array_equal(base['tx_airtime'],split['tx_airtime'])
    np.testing.assert_array_equal(base['hello_tx_airtime_us'],split['hello_tx_airtime_us'])
    np.testing.assert_array_equal(base['event_count'],split['event_count'])


def test_v4_c04_global_event_budget_cannot_be_evaded_by_slicing():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',
            routing_profile='dsdv',source_multichannel=True)
    gain=np.full((1,3,3),1.e-8,dtype=np.float32)
    for i in range(3):gain[0,i,i]=0.
    net.set_channel_gain(gain)
    baseline=wp.zeros((1,),dtype=wp.int32,device='cpu')
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    for i in range(100):
        net.step(duration_us=10_000,max_events=30,failed=blocked,
              clear_accumulators=(i==0),event_budget_baseline=baseline,
              check_host_guards=False)
    assert int(net.data['overflow'].numpy()[0])==1
    assert int(net.data['event_count'].numpy()[0])<=30
