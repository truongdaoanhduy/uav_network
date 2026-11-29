#!/usr/bin/env python3
"""Run REAL UavNetSim Simulator/Drone/Greedy/MAC/PHY on compiled default scene.

No mobility/routing/ACK source stubs. Uses upstream official CHANNEL_MODE='a2a'
(avoids expensive online SionnaRT) and its own default_scene.json compiled via
main.py compile-scene --no-osm2world. Upstream scene != frozen V157 geometry.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from pathlib import Path

UPSTREAM_COMMIT="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--nodes",type=int,default=3)
    p.add_argument("--duration-s",type=float,default=2.0)
    a=p.parse_args()
    repo=a.upstream.resolve()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    assert commit==UPSTREAM_COMMIT,commit
    scene=repo/"artifacts/scene/scene.json"
    if not scene.exists():
        raise FileNotFoundError("Run upstream main.py compile-scene scenarios/default_scene.json --output artifacts/scene --no-osm2world first")
    sys.path.insert(0,str(repo))
    import simpy
    from telemetry import EventBus
    from simulator.simulator import Simulator
    from utils import config
    config.CHANNEL_MODE="a2a"
    config.ROUTING_PROTOCOL="Greedy"
    config.MAC_PROTOCOL="CSMA_CA"
    config.MOBILITY_MODEL="GaussMarkov3D"
    config.NUMBER_OF_DRONES=a.nodes
    config.MAX_TTL=a.nodes+1
    env=simpy.Environment()
    bus=EventBus(history_size=300000)
    sim=Simulator(seed=a.seed,env=env,n_drones=a.nodes,
                  total_simulation_time=a.duration_s*1e6,event_bus=bus)
    try:
        env.run(until=a.duration_s*1e6)
        metrics=sim.metrics.snapshot()
        events=bus.since(0)
    finally:
        sim.close()
    filt=[x for x in events if x["event_type"].startswith("packet_")]
    report={
      "status":"ORIGINAL_UPSTREAM_FULL_SIMPY_A2A_SIMULATOR_EXECUTED",
      "upstream_commit":UPSTREAM_COMMIT,
      "original_simulator_class":"simulator.simulator.Simulator",
      "real_original_drone_routing_mac_phy_channel":True,
      "channel_mode":"a2a","routing":"Greedy","mac":"CSMA_CA",
      "mobility":"GaussMarkov3D",
      "scene_sha256":hashlib.sha256(scene.read_bytes()).hexdigest(),
      "scenario_equivalent_to_frozen_V157":False,
      "seed":a.seed,"nodes":a.nodes,"duration_s":a.duration_s,
      "upstream_metrics":metrics,
      "event_count_all":len(events),"event_count_packet":len(filt),
      "packet_events":filt,
      "restrictions":"Full upstream own scene/traffic/mobility, not controlled 6-UAV V157 1km DS/GCS mission. No identical packet-event parity claim."
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ("status","upstream_commit","seed","nodes","duration_s",
                                            "event_count_all","event_count_packet","upstream_metrics")},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
