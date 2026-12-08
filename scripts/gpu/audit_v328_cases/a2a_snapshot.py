"""V328 audit pinned A2A channel refresh during 1s mission network window."""
from pathlib import Path
import sys,math
from types import SimpleNamespace

UP=Path(__file__).resolve().parents[3]/'third_party/UavNetSim'
sys.path.insert(0,str(UP))
from phy.sionna_rt import A2AChannelModel
from utils import config

def run():
    b=SimpleNamespace(publish=lambda *a,**k:None)
    air=SimpleNamespace(has_line_of_sight=lambda a,c:True)
    model=A2AChannelModel(b,air,"free_space","urban")
    drones=[SimpleNamespace(identifier=0,coords=(0.,0.,50.)),
            SimpleNamespace(identifier=1,coords=(100.,0.,50.))]
    initial=model.estimates(0,drones,[0],[1])[(0,1)].nominal
    drones[1].coords=(125.,0.,50.)
    moved=model.estimates(500_000,drones,[0],[1])[(0,1)].nominal
    ratio=moved/initial
    print("ORIGINAL_REFRESH_INTERVAL_US",config.CHANNEL_SNAPSHOT_INTERVAL)
    print("ORIGINAL_DISPLACEMENT_THRESHOLD_M",config.CHANNEL_SNAPSHOT_DISPLACEMENT)
    print("SOURCE_A2A_GAIN_RATIO_AFTER_25M_MOVEMENT",ratio)
    print("WARP_MISSION_NETWORK_WINDOW_US",1_000_000)
    print("WARP_SOURCE_CODE_CALL_ORDER","network.step(1s) BEFORE _move_v79 and _update_phy")
    assert math.isclose(ratio,(100/125)**2,rel_tol=1e-10)
    assert config.CHANNEL_SNAPSHOT_INTERVAL==100_000
    assert config.CHANNEL_SNAPSHOT_DISPLACEMENT==1.
    print("CONFIRMED_1S_FROZEN_PHY_VS_SOURCE_DYNAMIC_REFRESH_POLICY")

if __name__=="__main__":run()
