#!/usr/bin/env python3
"""Run unmodified UavNetSim-v2.0.0 MAC, PHY, channel, Greedy RX and Drone packet routines.

The *external* upstream source must be independently pinned. Minimal controlled
node/airspace/event-bus fixtures replace full mobile UAV startup and routing
timers, not the studied upstream packet routines. Physical channel is actual
upstream A2A, not the cleanroom DES. Evidence includes raw packet-event traces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import queue
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

EXPECTED_UPSTREAM_SHA = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


class TraceHandler(logging.Handler):
    def __init__(self, env):
        super().__init__(logging.INFO)
        self.env = env
        self.events = []

    def emit(self, record):
        msg = record.getMessage()
        if any(word in msg for word in (
            "sets its back-off counter", "can send packet", "starts to wait ACK",
            "ACK timeout of packet", "Packet: ", "receives the ACK",
            "wait_ack process", "was interrupted", "has been added to the buffer",
        )):
            self.events.append({
                "time_us": float(self.env.now),
                "type": "UPSTREAM_LOG",
                "message": msg,
            })


class EventBus:
    def __init__(self):
        self.events = []

    def publish(self, event_type, time_us, **kwargs):
        if event_type in ("packet_tx_started", "packet_rx_succeeded", "packet_rx_failed", "packet_dropped"):
            event = {"time_us": float(time_us), "type": event_type}
            for key in ("packet_id", "packet_type", "source", "destination",
                        "destinations", "duration_us", "sinr_db", "reason", "interferers"):
                if key in kwargs:
                    event[key] = kwargs[key]
            self.events.append(event)


class ProbeMetrics:
    def __init__(self):
        self.mac_delay = []
        self.datapacket_arrived = set()
        self.phy_ok = 0
        self.phy_failed = 0
        self.phy_failed_collisions = 0

    def record_phy_result(self, success, has_interferers):
        if success:
            self.phy_ok += 1
        else:
            self.phy_failed += 1
            if has_interferers:
                self.phy_failed_collisions += 1

    def calculate_metrics(self, packet):
        self.datapacket_arrived.add(int(packet.packet_id))


class LineOfSightAirspace:
    def has_line_of_sight(self, *_):
        return True


def run_upstream_case(upstream: Path, *, num_senders: int, payload_bytes: int,
                      seed: int, drop_ack: bool, duration_us: int = 200_000, silent_radios: int = 0):
    import simpy
    from entities.drone import Drone
    from entities.packet import DataPacket, AckPacket
    from mac.csma_ca import CsmaCa
    from phy.channel import Channel
    from routing.greedy.greedy import Greedy
    from utils import config

    if not (config.CHANNEL_MODE in ("online", "a2a")):
        raise ValueError("Invariant failed: config.CHANNEL_MODE in ('online', 'a2a')")
    config.CHANNEL_MODE = "a2a"  # real upstream A2A physical model; no SionnaRT
    config.GL_ID_ACK_PACKET = 20000
    env = simpy.Environment()
    metrics = ProbeMetrics()
    events = EventBus()
    if not (0 <= silent_radios <= 27):
        raise ValueError("Invariant failed: 0 <= silent_radios <= 27")
    n_radios = num_senders + 1 + silent_radios
    gcs_id = n_radios - 1
    simulator = SimpleNamespace(env=env,seed=seed,metrics=metrics,event_bus=events,
                                airspace=LineOfSightAirspace(),n_drones=n_radios,
                                channel_states={i: simpy.Resource(env,capacity=1) for i in range(n_radios)},
                                drones=[])
    simulator.channel = Channel(env,simulator)
    if drop_ack:
        actual_eval = simulator.channel._evaluate

        def controlled_ack_loss(target, rx):
            if isinstance(target.packet, AckPacket):
                return -200.0, -200.0, []
            return actual_eval(target,rx)

        simulator.channel._evaluate=controlled_ack_loss

    # All packet, channel, MAC, PHY, Greedy RX and Drone receive/packet_coming
    # methods below are ORIGINAL upstream unmodified class implementations.
    # Only the initialization fixture is minimized to suppress random traffic.
    for i in range(n_radios):
        node=SimpleNamespace(
            identifier=i,env=env,simulator=simulator,
            coords=(((10.0,34.0,42.0)[i] if n_radios==3 else (10.0 if i==0 else (26.0 if i==gcs_id else 200.0+16.0*i))),40.0,50.0),
            residual_energy=20_000.0,sleep=False,
            mac_process_finish={},mac_process_dict={},mac_process_count=0,
            transmitting_queue=queue.Queue(),max_queue_size=200,
            buffer=simpy.Resource(env,capacity=1),
            inbox=simulator.channel.create_inbox_for_receiver(i),
            waiting_list=[],
        )
        simulator.drones.append(node)
        node.mac_protocol=CsmaCa(node)
        routing=object.__new__(Greedy)
        routing.my_drone=node
        routing.simulator=simulator
        node.routing_protocol=routing
        node.packet_coming=lambda p,n=node: Drone.packet_coming(n,p)
        node.receive=lambda n=node: Drone.receive(n)
        node.remove_from_queue=lambda p,n=node: Drone.remove_from_queue(n,p)
        env.process(node.receive())

    for i in range(num_senders):
        sender=simulator.drones[i]
        target=simulator.drones[gcs_id]
        # This chooses a controlled 312us frame (624bits) or the upstream
        # DEFAULT 1024B payload with IEEE headers (8656bits, 4328us).
        hdr=config.IP_HEADER_LENGTH+config.MAC_HEADER_LENGTH+config.PHY_HEADER_LENGTH
        frame_bits=hdr+8*payload_bytes
        p=DataPacket(sender,dst_drone=target,creation_time=0.0,
                     data_packet_id=i+1,data_packet_length=frame_bits,
                     simulator=simulator,channel_id=0)
        p.transmission_mode=0
        p.next_hop_id=gcs_id
        sender.transmitting_queue.put(p)
        env.process(sender.packet_coming(p))

    handler=TraceHandler(env)
    upstream_logger=logging.getLogger()
    prior_level=upstream_logger.level
    upstream_logger.setLevel(logging.INFO)
    upstream_logger.addHandler(handler)
    try:
        env.run(until=duration_us)
    finally:
        upstream_logger.removeHandler(handler)
        upstream_logger.setLevel(prior_level)
        simulator.channel.close()

    tx=[e for e in events.events if e["type"]=="packet_tx_started"]
    data_tx=[e for e in tx if e.get("packet_type")=="DataPacket"]
    ack_tx=[e for e in tx if e.get("packet_type")=="AckPacket"]
    data_rx=[e for e in events.events if e["type"]=="packet_rx_succeeded" and e.get("packet_type")=="DataPacket"]
    ack_rx=[e for e in events.events if e["type"]=="packet_rx_succeeded" and e.get("packet_type")=="AckPacket"]
    return dict(status="UPSTREAM_ACTUAL_SIMPY_PHY_MAC_PACKET_EVENTS_RECORDED",
                upstream_commit=EXPECTED_UPSTREAM_SHA,
                fixture_scope="Real upstream Channel A2A, Phy, CsmaCa, DataPacket, Greedy.packet_reception, Drone.receive and packet_coming; minimal fixed-position fixture excludes mobility and routing timers",
                source_code_modified=False,
                num_senders=num_senders,silent_radios=silent_radios,n_radios=n_radios,gcs_id=gcs_id,seed=seed,payload_bytes=payload_bytes,
                drop_ack=drop_ack,sim_duration_us=duration_us,frame_bits=frame_bits,
                data_airtime_us=frame_bits / config.BIT_RATE * 1e6,
                upstream_default_1024B=(payload_bytes==1024),
                timeline_mac_logs=handler.events,
                timeline_packet_events=events.events,
                summary=dict(data_tx=len(data_tx),mac_ack_tx=len(ack_tx),
                             data_rx_succeeded=len(data_rx),mac_ack_rx_succeeded=len(ack_rx),
                             phy_pass=metrics.phy_ok,phy_fail=metrics.phy_failed,
                             phy_collided=metrics.phy_failed_collisions,
                             delivered_unique=len(metrics.datapacket_arrived),
                             mean_mac_delay_ms=(sum(metrics.mac_delay)/len(metrics.mac_delay)) if metrics.mac_delay else None),
                caution="The actual full upstream Simulator with mobility, dynamic routing, SionnaRT is NOT used. Inferences must be limited to controlled fixed-position original MAC/PHY/packet methods.")


def choose_seed_for_backoff(*, num_senders: int, desired: int):
    from utils import config
    for seed in range(400_000):
        if all(random.Random(i+seed+5).randint(0,config.CW_MIN-1)==desired
               for i in range(num_senders)):
            return seed
    raise AssertionError("No seed with desired backoff found")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--case",choices=("single_1024","single_312","collision_312","ack_loss_312"),required=True)
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--silent-radios",type=int,default=0,help="Add silent original Drone/Phy entities; n_drones+1 TTL threshold scales")
    args=p.parse_args()
    repo=args.upstream.resolve()
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if sha!=EXPECTED_UPSTREAM_SHA:
        raise ValueError("Pin UavNetSim original commit exactly: "+EXPECTED_UPSTREAM_SHA)
    sys.path.insert(0,str(repo))
    from utils import config
    sc={
      "single_1024":(1,1024,False),
      # 312us at 2Mbps = 624 bits, headers 464bits ->20B payload:
      "single_312":(1,20,False),
      "collision_312":(2,20,False),
      "ack_loss_312":(1,20,True),
    }
    senders,bytes_,drop=sc[args.case]
    seed=args.seed if args.seed is not None else choose_seed_for_backoff(
        num_senders=senders,desired=0 if senders==1 else 1)
    result=run_upstream_case(repo,num_senders=senders,payload_bytes=bytes_,seed=seed,
                             drop_ack=drop,duration_us=200_000,silent_radios=args.silent_radios)
    result["case"]=args.case
    result["upstream_source_files_sha256"]={
        name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in
        ("mac/csma_ca.py","phy/channel.py","phy/phy.py",
         "routing/greedy/greedy.py","entities/drone.py","entities/packet.py","utils/config.py")}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+"\n")
    print(json.dumps({k:result[k] for k in ("case","upstream_commit","seed","silent_radios","n_radios","frame_bits",
                                            "data_airtime_us","summary")},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
