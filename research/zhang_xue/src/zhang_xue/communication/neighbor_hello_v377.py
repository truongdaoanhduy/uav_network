"""V377 proposed 82-byte Neighbor HELLO wire-format *reference codec*.

This codec is a byte-exact contract for the replacement protocol. The existing
GPU/CPU Warp radio transmits a simulated 82-byte airtime frame and snapshots
decoded sender telemetry in SoA, rather than calling this Python struct codec
on each event. It therefore checks layout sizes / type bounds but DOES NOT
prove byte-for-byte over-the-air serialization in Warp.

Frame = 20B IP + 14B MAC + 24B PHY + 4B control + 20B telemetry.
Control: version/type 1B, sender id 1B, unsigned seq16 2B.
Telemetry: x,y,vx,vy float32 16B, timestamp_us unsigned32 4B.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import struct

IPH_BYTES=20
MAC_BYTES=14
PHY_BYTES=24
HEADER_BYTES=IPH_BYTES+MAC_BYTES+PHY_BYTES
CONTROL_TYPE=0x01
CTRL_STRUCT=struct.Struct("!BBH")
POSE_STRUCT=struct.Struct("!ffffI")
HELLO82_PAYLOAD_BYTES=CTRL_STRUCT.size+POSE_STRUCT.size
HELLO82_BYTES=HEADER_BYTES+HELLO82_PAYLOAD_BYTES
HELLO82_US_AT_2MBPS=HELLO82_BYTES*8*1_000_000//2_000_000
assert (CTRL_STRUCT.size,POSE_STRUCT.size,HELLO82_PAYLOAD_BYTES,HELLO82_BYTES,HELLO82_US_AT_2MBPS)==(4,20,24,82,328)

@dataclass(frozen=True)
class NeighborHelloV377:
    sender_id:int
    sequence:int
    x_m:float
    y_m:float
    vx_mps:float
    vy_mps:float
    timestamp_us:int

def encode_neighbor_hello_payload_v377(data:NeighborHelloV377,max_radio_id:int=6)->bytes:
    if type(max_radio_id)!=int or not 0<=max_radio_id<=255:
        raise ValueError('max_radio_id must be in 0..255')
    if type(data.sender_id)!=int or not 0<=data.sender_id<=max_radio_id:
        raise ValueError("sender_id must identify UAV0..UAV5 or GCS6")
    if type(data.sequence)!=int or not 0<=data.sequence<=65535:
        raise ValueError("HELLO sequence must fit uint16")
    if type(data.timestamp_us)!=int or not 0<=data.timestamp_us<=0xFFFFFFFF:
        raise ValueError("HELLO timestamp must fit uint32 microseconds")
    values=(data.x_m,data.y_m,data.vx_mps,data.vy_mps)
    if not all(type(v) in (float,int) and math.isfinite(v) and
               abs(v)<1e6 for v in values):
        raise ValueError("Pose values must be bounded finite float32")
    payload=(CTRL_STRUCT.pack(CONTROL_TYPE,data.sender_id,data.sequence)
             +POSE_STRUCT.pack(*values,data.timestamp_us))
    assert len(payload)==HELLO82_PAYLOAD_BYTES
    return payload

def decode_neighbor_hello_payload_v377(payload:bytes,max_radio_id:int=6)->NeighborHelloV377:
    if type(payload) is not bytes or len(payload)!=HELLO82_PAYLOAD_BYTES:
        raise ValueError("Expected 24B V377 neighbor HELLO payload")
    typ,node,seq=CTRL_STRUCT.unpack_from(payload,0)
    if type(max_radio_id)!=int or not 0<=max_radio_id<=255:
        raise ValueError('max_radio_id must be in 0..255')
    if typ!=CONTROL_TYPE or node>max_radio_id:
        raise ValueError("Unknown HELLO type or invalid node")
    x,y,vx,vy,time=POSE_STRUCT.unpack_from(payload,CTRL_STRUCT.size)
    return NeighborHelloV377(node,seq,x,y,vx,vy,time)
