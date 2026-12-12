"""Audit recorded V299 RT benchmark artifacts; verifies receipts, not future speed."""
from pathlib import Path
import json
import math
import statistics
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'docs/V299_UAVNETSIM_A2A_VS_SIONNA_RT_GPU'


def read(name):
    return json.loads((DATA/name).read_text())


def test_actual_scenario_geometry_captured_from_gpu():
    geo=read('geometry_v298_seed44.json')
    scene=read('scene_v298_seed44.json')
    assert len(geo['buildings'])==10
    assert len(geo['positions'])==7
    assert len(geo['blackouts'])==3
    assert len(scene['features'])==10
    for b,feature in zip(geo['buildings'],scene['features']):
        assert feature['height']==b[4]
        assert len(feature['footprint'])==4
        assert b[2]>0>b[3]
    assert geo['positions'][-1]==[0.0,0.0,0.0]


def test_original_worker_real_cuda_benchmark_scope():
    report=read('benchmark_original_a2a_vs_sionna.json')
    assert report['upstream_commit']=='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
    assert report['sionna_rt']=='2.0.1'
    assert report['num_radios']==7 and report['directed_links']==42
    assert report['scene_buildings']==10
    cfg=report['rt_config']
    assert cfg['max_depth']==4 and cfg['frequency_samples']==32
    assert cfg['los'] and cfg['specular_reflection']
    assert not cfg['diffraction'] and not cfg['edge_diffraction']


@pytest.mark.parametrize('layout',['v298_spawn','spread'])
def test_source_benchmark_derived_ratios(layout):
    r=read('benchmark_original_a2a_vs_sionna.json')['layouts'][layout]
    a=r['a2a_upstream_ms']['median']
    assert r['a2a_upstream_ms']['n']==60
    for key in ['1000','10000','100000']:
        rt=r['sionna_rt'][key]
        assert rt['n_warm']==5
        assert rt['positive_offdiag']<=42
        assert rt['median_warm_ms']==pytest.approx(rt['median_worker_solver_ms'],rel=.03)
        assert rt['speed_ratio_vs_a2a']==pytest.approx(rt['median_warm_ms']/a,rel=1e-9)


@pytest.mark.parametrize('layout',['v298_spawn','spread'])
def test_actual_uavnetsim_api_and_hybrid_timings(layout):
    r=read('benchmark_original_channel_api_hybrid.json')['data'][layout]
    assert len(r['a2a_ms'])==8
    assert len(r['rt_worker_ms'])==8
    assert len(r['hybrid_ms'])==8
    assert r['a2a_median_ms']==pytest.approx(statistics.median(r['a2a_ms'][1:]))
    assert r['rt_worker_median_ms']==pytest.approx(statistics.median(r['rt_worker_ms'][1:]))
    assert r['hybrid_median_ms']==pytest.approx(statistics.median(r['hybrid_ms'][1:]))
    assert r['los_links']+r['nlos_links']==42
    assert r['rt_over_a2a_ratio']==pytest.approx(r['rt_worker_median_ms']/r['a2a_median_ms'])


def test_warp_gpu_real_random_worlds_benchmark():
    r=read('benchmark_native_v298_world.json')
    assert r['seed']==44 and r['device']=='cuda:0'
    assert r['results']['1']['directed_links']==42
    assert r['results']['1024']['different_worlds']==1024
    assert r['results']['1024']['directed_links']==43008
    for v in r['results'].values():
        assert v['iterations']==70 and 0<v['median_ms']<v['p95_ms']
        assert v['buildings_per_world']==10


def test_script_reproduction_artifacts_present():
    a=read('benchmark_reproduced_original.json')
    b=read('benchmark_reproduced_warp.json')
    assert set(a['layouts'])=={'v298_spawn','spread'}
    assert set(b['layouts'])=={'v298_spawn','spread'}
    assert set(b['layouts']['v298_spawn'])=={'1','128','1024'}
    assert (DATA/'benchmark_log.txt').is_file()
    assert (DATA/'benchmark_reproduction.log').is_file()
