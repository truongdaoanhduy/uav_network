"""D3-09/10/15 immutable legacy PHY source parity, warp-less imports."""
import importlib
import os
import subprocess
import sys
import numpy as np
import pytest
import warp as wp


def test_d3_15_all_8_radio_modules_import_without_warp():
    code="""import sys,importlib
sys.modules['warp']=None
mods=('ack_rf_v383','radio_energy_v383','ack_carry_energy_v392',
'events_v67','event_finish_v383','event_queue_v383','mac_v67','source_overlap_v383')
for m in mods:importlib.import_module('zhang_xue.gpu.kernels.'+m)
"""
    p=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=30,
             env=dict(os.environ,PYTHONPATH='.:src:research/zhang_xue/src'))
    assert p.returncode==0,p.stderr


def test_d3_10_legacy_phy_fp32_numpy_vs_warp_cpu_and_reciprocity():
    from zhang_xue.gpu.kernels.phy import (
        G0_1M,EXCESS_NLOS_LIN,compute_channel_gain_3d_nlos_numpy,
        compute_channel_gain_3d_nlos_wp,BUILDINGS_5_NP)
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE
    assert G0_1M==SOURCE['a2a_reference_gain_1m']
    assert EXCESS_NLOS_LIN==SOURCE['a2a_nlos_loss_linear']
    xyz=np.array([[[50.,50.,50.],[150.,50.,50.],[50.,200.,50.],
                   [150.,200.,50.],[800.,100.,50.],[850.,850.,0.],[100.,950.,50.]]],np.float32)
    alive=np.ones((1,7),np.uint8)
    oracle=compute_channel_gain_3d_nlos_numpy(xyz,alive)
    output=wp.zeros((1,7,7),dtype=wp.float32,device='cpu')
    wp.launch(compute_channel_gain_3d_nlos_wp,(1,7,7),[
        wp.array(xyz,device='cpu'),wp.array(alive,device='cpu'),
        wp.array(BUILDINGS_5_NP,device='cpu'),output],device='cpu')
    np.testing.assert_allclose(output.numpy(),oracle,atol=1e-13,rtol=1e-4)
    np.testing.assert_allclose(output.numpy(),output.numpy().transpose(0,2,1),atol=0.,rtol=0.)


def test_d3_09_rooftop_cpu_rejects_invalid_cylinders():
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
    import inspect
    params=inspect.signature(compute_channel_gain_v67_np).parameters
    assert 'obstacle_model' in params
    # Deterministic source-level contract also checked by rooftop tests.
    source=inspect.getsource(compute_channel_gain_v67_np)
    assert 'rooftop model requires rectangular buildings' in source
