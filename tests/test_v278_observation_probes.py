"""Numerical and geometric guardrails for V278 evidence scripts."""
import math
import numpy as np
from scripts.audits.v278_observation_geometry_probe import a_star,segment_box_intersect


def test_segment_vs_rectangle_exact_hit_and_miss():
    r=(300.,300.,400.,400.)
    assert segment_box_intersect((0.,350.),(900.,350.),r)
    assert not segment_box_intersect((0.,0.),(200.,200.),r)
    assert segment_box_intersect((345.,345.),(346.,345.),r)
    assert not segment_box_intersect((0.,200.),(900.,200.),r)
    assert segment_box_intersect((0.,296.),(900.,296.),r,margin=7.)


def test_Astar_open_area_and_detour_are_safe_against_exact_rectangles():
    s=(75.,75.);t=(925.,925.)
    empty=a_star(s,t,[],margin=7.)
    assert empty is not None
    assert empty[0]>=math.dist(s,t)
    b=(300.,300.,450.,450.)
    path=a_star(s,t,[b],margin=7.)
    assert path is not None
    length,waypoints=path
    assert length>math.dist(s,t)
    for p,q in zip(waypoints[:-1],waypoints[1:]):
        assert not segment_box_intersect(p,q,b,margin=7.)


def test_target_pool_alias_counter_cast_prevents_uint8_underflow():
    t=np.zeros((20,20),dtype=np.uint8)
    for y,x in ((0,0),(0,1),(1,1),(5,5)):
        t[y,x]=1
    coarse=t.reshape(10,2,10,2).sum(axis=(1,3))
    lost=int(np.maximum(coarse.astype(np.int32)-1,0).sum())
    assert lost==2  # 3 native targets in one 100m block collapse to one coarse location
    assert np.count_nonzero(coarse>1)==1
    assert int(coarse.sum())==4


def test_paired_eval_bootstrap_tracks_matched_records_without_oracle():
    from scripts.audits.v278_paired_eval_summary import compare, METRICS
    def build(vals):
        return {'algorithm':'masac','heldout_evaluation':{'eval_seed':101,'eval_episodes_requested':3,
                'episode_records':{'length':[1000,1000,1000],**{k:list(vals) for k in METRICS}}}}
    base=build([1.,1.,1.]);improved=build([2.,3.,4.])
    d=compare(base,improved)['metrics']['gcs_delivery_pct']
    assert d['n']==3
    assert d['lean_higher_count']==3 and d['full_higher_count']==0
    assert abs(d['lean_minus_full_mean']-2.)<1.e-10
    broken=build([2.,3.,4.]);broken['heldout_evaluation']['episode_records']['length'][0]=500
    import pytest
    with pytest.raises(AssertionError):compare(base,broken)
