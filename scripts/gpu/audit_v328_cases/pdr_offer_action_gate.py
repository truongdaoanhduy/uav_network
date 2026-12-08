"""V328 audit: original generated-PDR denominator versus action-gated Warp offers.

Pinned source calls metrics.record_generated BEFORE checking route/queue.
Canonical Warp action=GCS is resolved to -1 if route missing, so
inject does not create a DATA packet and the network PDR denominator
remains zero. These metrics MUST NOT be called source-equivalent PDR.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import (
    compute_dirty_dest_v67,resolve_compact3_v67,inject_v67,
)

UP=Path(__file__).resolve().parents[3]/"third_party/UavNetSim"
sys.path.insert(0,str(UP))
from simulator.metrics import Metrics
from entities.packet import DataPacket

def source_record_no_route():
    sim=SimpleNamespace(env=SimpleNamespace(now=0),
        event_bus=SimpleNamespace(publish=lambda *a,**k:None),drones=[])
    sim.metrics=Metrics(sim)
    src=SimpleNamespace(identifier=0)
    dst=SimpleNamespace(identifier=1)
    sim.drones=[src,dst]
    p=DataPacket(src,dst,0,111,624,sim,channel_id=1)
    sim.metrics.record_generated(p)
    return sim.metrics.datapacket_generated_num

def warp_attempt_no_route():
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
        routing_profile="dsdv",source_multichannel=True,device="cpu",
    )
    net.dims.enable_pdr_audit=1
    state=net.state
    g=net.data["ledger_gen"].numpy()
    g[0,0,0,0]=1
    wp.copy(net.data["ledger_gen"],wp.array(g,dtype=net.data["ledger_gen"].dtype,device="cpu"))
    wp.launch(compute_dirty_dest_v67,dim=(1,1,2),inputs=[state,net.dims],device="cpu")
    act=wp.array(np.array([[1]],dtype=np.int32),device="cpu",dtype=wp.int32)
    pos=wp.zeros((1,1,2),dtype=wp.float32,device="cpu")
    dest=wp.zeros((1,1),dtype=wp.int32,device="cpu")
    wp.launch(resolve_compact3_v67,dim=(1,1),inputs=[state,net.dims,act,pos,dest],device="cpu")
    wp.launch(inject_v67,dim=(1,1),inputs=[state,net.dims,dest],device="cpu")
    return (int(net.data["dirty_dest"].numpy()[0,0,1]),
        int(dest.numpy()[0,0]),
        int(net.data["pdr_gcs_offered"].numpy()[0]),
        int(net.data["q_count"].numpy()[0,0]))

def main():
    native=source_record_no_route()
    dirty,destination,offered,queued=warp_attempt_no_route()
    print("SOURCE_GENERATED_NO_ROUTE",native)
    print("WARP_DIRTY_GCS",dirty,"ACTION_GCS_RESOLVED_DEST",destination,
          "WARP_PDR_OFFERS",offered,"WARP_DATA_QUEUED",queued)
    assert native==1 and dirty==1 and destination==-1 and offered==0 and queued==0
    print("CONFIRMED_SOURCE_V327_GENERATED_VS_ACTION_GATED_PDR_DENOMINATOR_DIFFERENCE")

if __name__=="__main__":main()
