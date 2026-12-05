"""V268: falsifiable structural oracle tests, no modification to V267 runtime."""
import numpy as np
import pytest

from scripts.audits.v268_target_reachability import (
    free_grid, audit_geometry, target_los_vantages, segment_hits_rect_xy,
)
from scripts.audits.v268_oracle_route_gpu import (
    occupancy, near_index, a_star, rect_segment_blocked,
    plan_single, COORD,
)


def test_rectangle_los_blocks_oblique_sight_below_110m_roof():
    roof=np.asarray([[500.,500.,50.,-65.,110.]],np.float32)
    assert segment_hits_rect_xy((400,500),(600,500),roof)
    assert rect_segment_blocked((400,500),(600,500),roof,0.)
    assert not segment_hits_rect_xy((400,590),(600,590),roof)
    assert not rect_segment_blocked((400,590),(600,590),roof,0.)


def test_inflated_obstacle_is_nested_and_blocks_tighter_corridor():
    b=np.asarray([[500.,500.,60.,-55.,110.]],np.float32)
    f2=free_grid(b,2.); f15=free_grid(b,15.);f25=free_grid(b,25.)
    assert np.all((~f2) <= (~f15))
    assert np.all((~f15) <= (~f25))
    assert np.array_equal(f15,occupancy(b,15.))
    assert f2.sum() > f15.sum() > f25.sum()


def test_astar_waypoints_do_not_cross_inflated_building():
    b=np.asarray([[500.,500.,90.,-90.,110.]],np.float32)
    free=occupancy(b,15.)
    start=near_index((290.,500.),free); goal=near_index((710.,500.),free)
    path=a_star(free,start,goal)
    assert path and len(path)>2
    for a,c in zip(path,path[1:]):
        assert not rect_segment_blocked((COORD[a[1]],COORD[a[0]]),
                                        (COORD[c[1]],COORD[c[0]]),b,15.)
    assert sum(1 for z in path if COORD[z[0]]>600. or COORD[z[0]]<400.)>0


def test_legal_target_needs_accessible_unoccluded_vantage():
    b=np.asarray([[500.,500.,60.,-60.,110.]],np.float32)
    truth=np.zeros(400,np.uint8)
    # Cell center (625,525): legal and can be observed outside a building.
    truth[10*20+12]=1
    g=audit_geometry(b,truth,np.asarray([[100.,100.]]*6),2.)
    assert g['total']==1 and g['possible']==1
    assert target_los_vantages(10*20+12,free_grid(b,2.),b)


def test_oracle_route_planner_on_actual_v267_seed44_cpu_scene():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    cfg='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml'
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(cfg,envs=1,device='cpu',seed=44))
    b=w.build_wp.numpy().reshape(1,20,5)[0]
    truth=w.buffers['truth'].numpy()[0]
    starts=w.buffers['positions'].numpy()[0,:6,:2]
    paths,ordered,skipped,lengths=plan_single(b,truth,starts,margin=15.,return_home=True)
    assert len(paths)==len(ordered)==len(lengths)==6
    assert set(sum(ordered,[]))==set(np.flatnonzero(truth).tolist())
    assert not skipped
    assert all(x<1200*7 for x in lengths)
    for route in paths:
        for x,y,_,_ in route:
            assert 10.<=x<=990. and 10.<=y<=990.
            assert not any(abs(x-row[0])<=row[2]+15. and abs(y-row[1])<=-row[3]+15. for row in b)


def test_optional_scipy_and_builtin_bfs_match_component_connectivity(monkeypatch):
    from scripts.audits import v268_target_reachability as mod
    grid=np.ones((99,99),dtype=bool)
    grid[:,48:51]=False
    grid[24:30,48:51]=True  # a narrow passage
    _,ref_count=mod.label_free_cells(grid)
    monkeypatch.setattr(mod,'ndimage',None)
    labels_fallback,num=mod.label_free_cells(grid)
    assert num==ref_count
    assert labels_fallback[10,10]==labels_fallback[10,80]
    assert labels_fallback[20,50]==0
