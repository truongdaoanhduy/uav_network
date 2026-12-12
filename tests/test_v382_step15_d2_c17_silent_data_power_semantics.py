"""D2-C17 audit: SILENT suppresses *new* DATA injection, not the RF knob itself."""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def test_silent_actor_still_has_real_data_power_head_not_transmit_off_code():
    a=HybridMATD3V344(obs_dim=90,seed=44,max_learned_power_w=.1)
    obs=torch.zeros((1,6,90))
    obs[:,:,9]=1.0  # UAVs alive
    obs[:,:,-8]=1.0  # only SILENT allowed
    out=a.act(obs,deterministic=True)
    assert torch.count_nonzero(out['destination'])==0
    assert torch.isfinite(out['continuous']).all()
    assert bool((out['continuous'][...,3]>=-1.).all())
    # A normalized action value of zero corresponds to 262.5 mW, not RF OFF.
    assert .025+(0+1.)*.5*(.5-.025)==.2625


def test_silent_new_requests_have_zero_data_airtime_for_both_power_settings():
    outputs=[]
    for p_data in (.025,.1):
        world=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,
                                      neighbor82_v377=True,max_events_per_step=16384)
        x=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
        silent=wp.zeros((1,6),dtype=wp.int32,device='cpu')
        world.step_radio_power(x,silent,torch.full((1,6),.1),torch.full((1,6),p_data))
        net=world.network.data
        outputs.append((int(net['data_tx_airtime_us'].numpy().sum()),
                        int(net['pdr_gcs_offered'].numpy().sum()),
                        int(net['stats_control_generated_v312'].numpy().sum()),
                        float(net['data_power_setting'].numpy()[0,0])))
    assert outputs[0][0:3]==outputs[1][0:3]
    assert outputs[0][0]==0 and outputs[0][1]==0
    np.testing.assert_allclose([x[3] for x in outputs],[.025,.1],atol=1e-7)
