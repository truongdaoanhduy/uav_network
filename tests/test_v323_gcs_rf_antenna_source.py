"""V323 GCS logical coordinates stay fixed while RF antenna uses PHY XYZ."""
import math
import numpy as np
import pytest,warp as wp
from zhang_xue.gpu.kernels.gcs_rf_v323 import build_rf_positions_v323
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
from zhang_xue.gpu.state_v67 import UAVNETSIM_TX_POWER_W
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/UavNetSim'))
from phy.a2a import path_gain
from utils import config

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('antenna_height',[0.,1.5,2.])
def test_gcs_antenna_distinct_from_logical_gcs_and_source_a2a_gain(device,antenna_height):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    xyz=np.zeros((1,7,3),np.float32)
    for k in range(6):xyz[0,k,:]=[300.+k*20,0.,50.]
    xyz[0,6,:]=[0.,0.,0.]
    original=wp.array(xyz,device=device)
    radio=wp.zeros((1,7,3),dtype=wp.float32,device=device)
    wp.launch(build_rf_positions_v323,dim=(1,7),inputs=[original,radio,float(antenna_height)],device=device)
    got=radio.numpy()
    assert float(original.numpy()[0,6,2])==0.0
    assert float(got[0,6,2])==antenna_height
    np.testing.assert_array_equal(got[0,:6],xyz[0,:6])
    gain=wp.zeros((1,7,7),dtype=wp.float32,device=device)
    buildings=wp.array(np.zeros((1,5),np.float32),device=device)
    blackout=wp.array(np.zeros((1,3),np.int32),device=device)
    wp.launch(compute_channel_gain_v67,dim=(1,7),inputs=[
        radio,wp.array(np.ones((1,7),np.uint8),device=device),
        buildings,blackout,gain,7,0,0,0,20,50.,4,12.,1,1,2,
    ],device=device)
    actual=float(gain.numpy()[0,0,6])
    want=path_gain(math.dist(xyz[0,0],got[0,6]),config.CARRIER_FREQUENCY,config.LOS_A2A_MODEL,True)
    assert actual==pytest.approx(want,rel=2e-6)
    assert gain.numpy()[0,6,0]==pytest.approx(actual,rel=1e-7)

def test_v323_source_channels_generated_from_original_import_not_yaml():
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE,SOURCE_HASHES
    assert tuple(SOURCE['channel_choices_80211b'])==(1,6,11)
    assert SOURCE['channel_overlap_delta_limit']==5
    assert SOURCE['channel_seed_addend']==66
    assert 'allocation/channel_assignment.py' in SOURCE_HASHES
    assert 'scene/airspace.py' in SOURCE_HASHES
    assert 'phy/sionna_rt.py' in SOURCE_HASHES
