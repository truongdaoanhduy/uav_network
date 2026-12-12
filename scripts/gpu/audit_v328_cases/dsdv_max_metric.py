"""V328 audit source DSDV route metric > Warp max_hops limit (6 UAV+GCS)."""
from pathlib import Path
from types import SimpleNamespace
import sys
import simpy
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test
from tests.test_v315_dsdv_event_parity import put

UP=Path(__file__).resolve().parents[3]/'third_party/UavNetSim'
sys.path.insert(0,str(UP))
from routing.dsdv.dsdv_routing_table import DsdvRoutingTable


def original_route():
    env=simpy.Environment()
    rx=SimpleNamespace(identifier=1)
    tx=SimpleNamespace(identifier=0)
    tbl=DsdvRoutingTable(env,rx)
    packet=SimpleNamespace(src_drone=tx,routing_table={6:[6,6,10,0]})
    tbl.update_item(packet,0)
    return tbl.table.get(6)


def warp_route():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,k_entries=1,
          routing_profile="dsdv",source_multichannel=True,device="cpu")
    put(net,"hello_dv_seq",(0,0,6),10)
    put(net,"hello_dv_dist",(0,0,6),6)
    wp.launch(v312_inject_decoded_hello_test,dim=1,inputs=[net.state,net.dims,1,0],device="cpu")
    return {
        "max_hops":net.dims.max_hops,
        "hop":int(net.data["route_hop"].numpy()[0,1,6]),
        "distance":int(net.data["route_dist"].numpy()[0,1,6]),
        "seq":int(net.data["route_seq"].numpy()[0,1,6]),
    }

if __name__=="__main__":
    src=original_route()
    wp_rt=warp_route()
    print("SOURCE_DSDV_TABLE_FOR_GCS",src)
    print("WARP_ROUTE",wp_rt)
    assert src==[0,7,10,0]
    assert wp_rt["hop"]==-1 and wp_rt["distance"]==127 and wp_rt["seq"]==10
    print("CONFIRMED_SOURCE_V327_DSDV_MAX_HOPS_METRIC_DIVERGENCE")
