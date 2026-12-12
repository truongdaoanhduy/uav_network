#!/usr/bin/env python3
"""Measure ORIGINAL UavNetSim's actual channel API (including Sionna worker IPC).

Uses one frozen V298 scene, 7 radios, 42 directed links. Timed cold refreshes
are forced by CHANNEL_SNAPSHOT_INTERVAL; same-timestamp repeat is a cache hit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

PIN = 'c2703f24eb58cdb557a5f67ded5c7b0368a964ed'


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--upstream', type=Path, default=Path(__file__).resolve().parents[2]/'third_party/UavNetSim')
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--samples', type=int, default=100000)
    p.add_argument('--repetitions', type=int, default=8)
    args = p.parse_args()
    assert args.samples > 0 and 2 <= args.repetitions <= 50
    upstream = args.upstream.resolve()
    assert subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip() == PIN
    sys.path.insert(0,str(upstream))
    from scene.models import SceneModel
    from scene.airspace import Airspace
    from phy.sionna_rt import OnlineSionnaRtChannelModel, A2AChannelModel, HybridSionnaRtChannelModel
    from utils import config

    base = args.data_dir.resolve()
    config.SIONNA_SCENE_PATH = str(base/'compiled_scene/scene.xml')
    config.SIONNA_SAMPLES_PER_SOURCE = args.samples
    model = SceneModel.model_validate_json((base/'scene_v298_seed44.json').read_text())
    airspace = Airspace(model,max_height=300.,building_clearance=0.,boundary_clearance=0.,min_flight_height=0.,max_flight_height=300.)
    geometry = json.loads((base/'geometry_v298_seed44.json').read_text())
    layout = {'v298_spawn':geometry['positions'],
              'spread': [[120.,150.,50.],[350.,350.,50.],[650.,350.,50.],
                         [850.,650.,50.],[550.,820.,50.],[900.,120.,50.],[0.,0.,0.]]}
    class Bus:
        def publish(self,*a,**k):pass
    class Drone:
        def __init__(self,i,position):
            self.identifier=i
            self.coords=position
    start=time.perf_counter()
    rt=OnlineSionnaRtChannelModel(Bus())
    rt_setup_ms=(time.perf_counter()-start)*1e3
    a2a=A2AChannelModel(Bus(),airspace,'free_space','urban')
    hybrid=HybridSionnaRtChannelModel(Bus(),airspace,'free_space')
    ids=list(range(7))
    data={'rt_worker_init_ms':rt_setup_ms,'samples_per_source':args.samples,
          'repetitions':args.repetitions,'data':{}}
    try:
        for name,poses in layout.items():
            nodes=[Drone(i,v) for i,v in enumerate(poses)]
            a_times=[];r_times=[];h_times=[]
            los_links = sum(airspace.has_line_of_sight(poses[i],poses[j])
                            for i in ids for j in ids if i != j)
            for i in range(args.repetitions):
                # Directly invokes UavNetSim channel models, including cache expiry.
                t_us=100001*(i+1)+2000000*(name=='spread')
                t=time.perf_counter()
                ag=a2a.gains(t_us,nodes,ids,ids)
                a_times.append((time.perf_counter()-t)*1e3)
                t=time.perf_counter()
                rg=rt.gains(t_us,nodes,ids,ids)
                r_times.append((time.perf_counter()-t)*1e3)
                t=time.perf_counter()
                hg=hybrid.gains(t_us,nodes,ids,ids)
                h_times.append((time.perf_counter()-t)*1e3)
                assert len(ag)==42==len(rg)==len(hg)
            t=time.perf_counter()
            _ = a2a.gains(t_us,nodes,ids,ids)
            a_cache_ms=(time.perf_counter()-t)*1e3
            t=time.perf_counter()
            _ = rt.gains(t_us,nodes,ids,ids)
            r_cache_ms=(time.perf_counter()-t)*1e3
            t=time.perf_counter()
            _ = hybrid.gains(t_us,nodes,ids,ids)
            h_cache_ms=(time.perf_counter()-t)*1e3
            data['data'][name]={
                'los_links':los_links,'nlos_links':42-los_links,
                'a2a_ms':a_times,'rt_worker_ms':r_times,'hybrid_ms':h_times,
                'a2a_median_ms':statistics.median(a_times[1:]),
                'rt_worker_median_ms':statistics.median(r_times[1:]),
                'hybrid_median_ms':statistics.median(h_times[1:]),
                'hybrid_over_a2a_ratio':statistics.median(h_times[1:])/statistics.median(a_times[1:]),
                'rt_over_a2a_ratio':statistics.median(r_times[1:])/statistics.median(a_times[1:]),
                'cache_hit_a2a_ms':a_cache_ms,'cache_hit_rt_ms':r_cache_ms,
                'cache_hit_hybrid_ms':h_cache_ms,
                'hybrid_worker_created':hybrid._client is not None,
            }
            print('ORIGINAL_CHANNEL_API',name,'A2A',round(data['data'][name]['a2a_median_ms'],3),
                  'RT+IPC',round(data['data'][name]['rt_worker_median_ms'],3),
                  'Hybrid',round(data['data'][name]['hybrid_median_ms'],3),
                  'ratio',round(data['data'][name]['rt_over_a2a_ratio'],2),flush=True)
    finally:
        hybrid.close()
        rt.close()
    output=args.output or base/'benchmark_original_channel_api.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,indent=2)+'\n')
    print('CHANNEL_API_BENCHMARK_OK',output,flush=True)


if __name__=='__main__':
    main()
