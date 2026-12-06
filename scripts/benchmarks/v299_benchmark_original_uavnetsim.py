"""Benchmark unchanged UavNetSim PHY models on the SAME V298 seed44 scene.

Two sets of 7 radio positions (6 UAV + GCS), all 42 nonself ordered pairs.
Source: upstream c2703f24... phy/a2a.py, phy/sionna_rt.py, phy/sionna_worker.py.
Sionna solve includes PathSolver, frequency responses, 32 frequencies and gain pooling.
"""
import sys, json, time, statistics, importlib.metadata, argparse, subprocess
from pathlib import Path
import numpy as np
import mitsuba as mi
parser = argparse.ArgumentParser(description="Original UavNetSim A2A vs Sionna RT worker benchmark")
parser.add_argument("--upstream", type=Path, default=Path(__file__).resolve().parents[2] / "third_party/UavNetSim")
parser.add_argument("--data-dir", type=Path, required=True, help="Contains scene_v298_seed44.json, geometry_v298_seed44.json, compiled_scene/scene.xml")
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()
U = args.upstream.resolve()
assert subprocess.check_output(["git", "-C", str(U), "rev-parse", "HEAD"], text=True).strip() == "c2703f24eb58cdb557a5f67ded5c7b0368a964ed", "Must use pinned upstream source"
sys.path.insert(0, str(U))
from scene.models import SceneModel
from scene.airspace import Airspace
from phy.sionna_rt import A2AChannelModel
from phy.sionna_worker import _configure_scene, _solve_snapshot
from utils import config

BASE=args.data_dir.resolve()
geom=json.loads((BASE/'geometry_v298_seed44.json').read_text())
scene_model=SceneModel.model_validate_json((BASE/'scene_v298_seed44.json').read_text())
airspace=Airspace(scene_model,max_height=300.,building_clearance=0.,boundary_clearance=0.,min_flight_height=0.,max_flight_height=300.)
ids=list(range(7))
spawn=geom['positions']
spread=[[120.,150.,50.],[350.,350.,50.],[650.,350.,50.],[850.,650.,50.],[550.,820.,50.],[900.,120.,50.],[0.,0.,0.]]
layouts={'v298_spawn':spawn,'spread':spread}
class Bus:
    def publish(self,*a,**k):pass
class Drone:
    def __init__(self,i,position):
        self.identifier=i
        self.coords=position
def a2a_run(positions):
    model=A2AChannelModel(Bus(),airspace,'free_space','urban')
    nodes=[Drone(i,p) for i,p in enumerate(positions)]
    t=time.perf_counter()
    gains=model.gains(0,nodes,ids,ids)
    return (time.perf_counter()-t)*1000,gains

t0=time.perf_counter()
rt_scene=_configure_scene(BASE/'compiled_scene/scene.xml',config.CARRIER_FREQUENCY)
scene_init_ms=(time.perf_counter()-t0)*1000
print('SIONNA_SCENE_LOAD_MS',round(scene_init_ms,3),flush=True)
result={'hardware':'NVIDIA RTX 3060 12GB','upstream_commit':'c2703f24eb58cdb557a5f67ded5c7b0368a964ed',
        'sionna_rt':importlib.metadata.version('sionna-rt'),
        'mitsuba':importlib.metadata.version('mitsuba'),
        'drjit':importlib.metadata.version('drjit'),
        'scene_buildings':len(geom['buildings']),
        'num_radios':7,'directed_links':42,
        'rt_config':{'max_depth':4,'frequency_samples':32,'los':True,'specular_reflection':True,
                     'diffuse_reflection':False,'refraction':False,'diffraction':False,'edge_diffraction':False,
                     'carrier_hz':config.CARRIER_FREQUENCY,
                     'channel_bandwidth_hz':config.BANDWIDTH,'seed':2025},
        'scene_load_ms':scene_init_ms,'layouts':{}}
for name,positions in layouts.items():
    times=[];gains=None
    for _ in range(60):
        t,g=a2a_run(positions)
        times.append(t);gains=g
    assert len(gains)==42
    # cache reference just to distinguish reuse from recompute
    model=A2AChannelModel(Bus(),airspace,'free_space','urban')
    nodes=[Drone(i,p) for i,p in enumerate(positions)]
    model.gains(0,nodes,ids,ids)
    cache_times=[]
    for _ in range(100):
        start=time.perf_counter();model.gains(0,nodes,ids,ids);cache_times.append((time.perf_counter()-start)*1000)
    rec={'a2a_upstream_ms':{'first':times[0],'median':statistics.median(times),'mean':statistics.mean(times),
                           'p95':float(np.percentile(times,95)),'n':len(times)},
         'a2a_cached_ms':{'median':statistics.median(cache_times),'n':len(cache_times)},
         'sionna_rt':{}}
    for samples in [1000,10000,100000]:
        request={'transmitters':[{'id':i,'position':p} for i,p in enumerate(positions)],
                 'receivers':[{'id':i,'position':p} for i,p in enumerate(positions)],
                 'max_depth':4,'samples_per_source':samples,'bandwidth_hz':config.BANDWIDTH,
                 'frequency_samples':32,'seed':2025,
                 'los':True,'specular_reflection':True,'diffuse_reflection':False,
                 'refraction':False,'diffraction':False,'edge_diffraction':False}
        times=[];gtimes=[];matrix=None
        for i in range(6):
            start=time.perf_counter()
            output=_solve_snapshot(rt_scene,request)
            elapsed=(time.perf_counter()-start)*1000
            times.append(elapsed);gtimes.append(output['solve_time_ms'])
            matrix=np.asarray(output['gains'],dtype=float)
            assert matrix.shape == (7,7),matrix.shape
            assert np.isfinite(matrix).all()
            print(name,'samples',samples,'rep',i,'ms',round(elapsed,3),'solver_ms',round(gtimes[-1],3),flush=True)
        good=times[1:]
        rec['sionna_rt'][str(samples)]={'first_ms':times[0],
          'median_warm_ms':statistics.median(good),
          'p95_warm_ms':float(np.percentile(good,95)),'n_warm':len(good),
          'median_worker_solver_ms':statistics.median(gtimes[1:]),
          'speed_ratio_vs_a2a':statistics.median(good)/rec['a2a_upstream_ms']['median'],
          'gcs_rx_gains':matrix[-1,:-1].tolist(),
          'positive_offdiag':int(np.sum((matrix>0) & (~np.eye(7,dtype=bool))))}
    result['layouts'][name]=rec
    print('LAYOUT_COMPLETE',name,'A2A_ms',round(rec['a2a_upstream_ms']['median'],3),
          'SIONNA100K_ms',round(rec['sionna_rt']['100000']['median_warm_ms'],3),flush=True)
output = (args.output or BASE/'benchmark_results.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result,indent=2))
print('BENCHMARK_FINAL_JSON',json.dumps(result,indent=2),flush=True)
