"""V419 Fig.10 training metrics: exact per-world boundaries and restore semantics."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics


def _new(tmp_path, *, restored_state=None, start_step=0, log_interval=3):
    return TrainingFig10Metrics(envs=3,device=torch.device('cpu'),
           log_interval=log_interval,output_dir=tmp_path,seed=44,
           start_step=start_step,restored_state=restored_state)


def _observe(m,step,rew,done,tp,unc,coll,oob):
    t=lambda a:torch.tensor(a,dtype=torch.float32)
    m.observe(step,t(rew),t(done).to(torch.uint8),
              {'collision_uav_events':t(coll),'oob_uav_events':t(oob)},
              t(tp),t(unc))


def _lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def test_completed_episode_rows_exact_in_heterogeneous_worlds(tmp_path):
    m=_new(tmp_path)
    _observe(m,1,[1,2,3],[0,0,0],[0,0,0],[400,400,400],[1,0,2],[0,1,0])
    _observe(m,2,[4,5,6],[1,0,0],[2,0,0],[299,400,400],[0,1,0],[0,0,1])
    _observe(m,3,[7,8,9],[0,1,0],[0,5,0],[400,288,400],[0,0,1],[1,2,0])
    win=m.flush(3)
    assert win['completed_episodes']==2
    assert win['mean_episode_return']==pytest.approx((5+15)/2)
    assert win['mean_gcs_true_targets']==pytest.approx(3.5)
    assert win['mean_gcs_uncertainty_sum']==pytest.approx(293.5)
    assert win['mean_safety_uav_step_events']==pytest.approx((1+4)/2)
    rec=_lines(m.episodes_path)
    assert [(x['train_outer_step'],x['world_id']) for x in rec]==[(2,0),(3,1)]
    assert rec[0]['episode_length']==2
    assert rec[0]['episode_return']==5
    assert rec[0]['collision_uav_step_events']==1
    assert rec[0]['oob_uav_step_events']==0
    assert rec[1]['episode_length']==3
    assert rec[1]['episode_return']==15
    assert rec[1]['collision_uav_step_events']==1
    assert rec[1]['oob_uav_step_events']==3
    # Unfinished world 2 keeps its episode, not miscounted as a completion.
    assert m.ep_length.tolist()==[1,0,3]
    assert m.ep_return.tolist()==[7,0,18]
    _observe(m,4,[1,1,1],[1,0,1],[3,0,1],[277,399,333],[2,0,1],[0,0,0])
    assert m.stage_filled==1
    assert m.ep_length.tolist()==[0,1,0]
    assert m.ep_return.tolist()==[0,1,0]


def test_no_completed_episode_is_null_not_false_zero(tmp_path):
    m=_new(tmp_path)
    for s in (1,2,3):
        _observe(m,s,[1,1,1],[0,0,0],[0,0,0],[400,400,400],[0,0,0],[0,0,0])
    result=m.flush(3)
    assert result['completed_episodes']==0
    assert result['mean_gcs_true_targets'] is None
    assert result['mean_episode_return'] is None
    assert _lines(m.windows_path)[0]['mean_gcs_uncertainty_sum'] is None
    assert not m.episodes_path.exists()


def test_checkpoint_recovery_truncates_only_future_outputs_and_restores_partial_episodes(tmp_path):
    m=_new(tmp_path)
    for s in (1,2,3):
        _observe(m,s,[1,2,3],[1 if s==3 else 0,0,0],[1,0,0],[390,400,400],[0,0,0],[0,0,0])
    m.flush(3)
    _observe(m,4,[7,1,1],[0,0,0],[0,0,0],[400,400,400],[1,0,0],[0,0,0])
    ckpt=m.state_dict()
    # Emulate outputs written after a rolling full-session checkpoint at step 4.
    _observe(m,5,[8,1,1],[1,0,0],[5,0,0],[300,400,400],[1,0,0],[0,0,0])
    m.flush(5)
    assert len(_lines(m.episodes_path))==2
    recover=_new(tmp_path,restored_state=ckpt,start_step=4)
    assert len(_lines(recover.episodes_path))==1
    assert recover.total_episodes==1
    assert recover.stage_filled==1
    assert recover.ep_return.tolist()==[7,7,10]
    _observe(recover,5,[8,1,1],[1,0,0],[5,0,0],[300,400,400],[1,0,0],[0,0,0])
    recover.flush(5)
    assert len(_lines(recover.episodes_path))==2
    assert [(e['train_outer_step'],e['world_id']) for e in _lines(recover.episodes_path)]==[(3,0),(5,0)]
    assert recover.total_episodes==2


def test_incompatible_checkpoint_or_existing_output_rejected(tmp_path):
    m=_new(tmp_path)
    _observe(m,1,[1,1,1],[0,0,0],[0,0,0],[400,400,400],[0,0,0],[0,0,0])
    state=m.state_dict()
    with pytest.raises(ValueError,match='incompatible'):
        _new(tmp_path,restored_state={**state,'log_interval':5},start_step=1)
    m.flush(1)
    with pytest.raises(ValueError,match='already exists'):
        _new(tmp_path)


def test_live_warp_hook_is_read_only_and_matches_authoritative_pre_reset_coverage():
    # Paired real Warp worlds: same seed/actions, hook must preserve all outputs.
    from baselines_clean.unified_e2e_evaluation_v414 import _make_env
    from baselines_clean.v419_fig10_capture import Fig10PreResetCapture
    kwargs=dict(use_warp=True,num_envs=2,obs_dim=91,cont_dim=5,disc_dim=8,
                horizon=3,device=torch.device('cpu'),seed=57,
                reward_mode='auto',strict_host_checks=False)
    a=_make_env(**kwargs);b=_make_env(**kwargs)
    aa=a.reset(seed=57);bb=b.reset(seed=57)
    hook=Fig10PreResetCapture(a)
    # Independent check against the GCS cache that canonical C3 reward actually
    # consumed this tick (before auto-reset destroys terminal DS evidence).
    import warp as wp
    original_auto_reset=hook.original_auto_reset
    confirmed_cache_checks=[]
    def compare_before_reset():
        masks=wp.to_torch(a.world.buffers['done']).bool()
        if bool(masks.any()):
            cached=wp.to_torch(a.world.buffers['gcs_ds_cache_v407'])[:,:,2].sum(-1)
            observed=hook.snapshot_tensors()[1]
            assert torch.allclose(cached[masks],observed[masks],rtol=2e-5,atol=2e-3)
            # Compare the packet snapshot against the V381 source-audited
            # authoritative reader, including V414 TTL-censored cohorts.
            from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
            authoritative=read_neighbor82_gcs_metrics_v381(a.world.network)['rows']
            captured=hook.network_snapshot_tensor()
            for wi in masks.nonzero(as_tuple=False).flatten().tolist():
                row=authoritative[wi]
                assert int(captured[wi,0])==row['generated_to_gcs']
                assert int(captured[wi,1])==row['delivered_to_gcs']
                assert int(captured[wi,3])==row['active_unmatured_cohorts_in_ring']
                assert int(captured[wi,4])==int(row['cohort_invalid'])
                assert int(captured[wi,5])==1
                assert int(captured[wi,6])==int(a.world.network.data['stats_gcs'].numpy()[wi])
                # Validate E2E numerator via actual cumulative per-world counter.
                assert int(captured[wi,2])==int(a.world.network.data['stats_gcs_delivery_delay_us_v312'].numpy()[wi])
            confirmed_cache_checks.append(int(masks.sum()))
        return original_auto_reset()
    hook.original_auto_reset=compare_before_reset
    for step in range(1,5):
        action=torch.zeros((2,6,5),dtype=torch.float32)
        route=torch.zeros((2,6),dtype=torch.int64)
        ao,ar,at,ax,ad,ai=a.step(action,route,auto_reset=True)
        bo,br,bt,bx,bd,bi=b.step(action,route,auto_reset=True)
        assert torch.equal(ad,bd)
        assert torch.allclose(ar,br,atol=0,rtol=0)
        assert torch.allclose(ao,bo,atol=0,rtol=0)
        assert torch.allclose(ai['coverage'],bi['coverage'],atol=0,rtol=0)
        tp,unc=hook.snapshot_tensors()
        if step==3:
            assert ad.tolist()==[1,1]
            assert torch.allclose(tp,ai['coverage']*15,atol=1e-5)
            assert torch.isfinite(unc).all()
            assert (unc>=0).all() and (unc<=400).all()
    assert hook.call_count==4
    assert confirmed_cache_checks == [2]
    hook.uninstall()
    assert getattr(a.world,'auto_reset_gpu') is not hook._wrapped


def test_resume_fails_closed_when_old_raw_history_missing(tmp_path):
    origin=_new(tmp_path/'original')
    for step in (1,2,3):
        _observe(origin,step,[1,1,1],[1 if step==3 else 0,0,0],
                 [1,0,0],[399,400,400],[0,0,0],[0,0,0])
    origin.flush(3)
    saved=origin.state_dict()
    with pytest.raises(ValueError,match='raw episode history missing'):
        _new(tmp_path/'different_output', restored_state=saved,start_step=3)


def test_network_metrics_packet_weighted_pdr_delay_and_censored(tmp_path):
    m=_new(tmp_path,log_interval=1)
    t=lambda values:torch.tensor(values,dtype=torch.float32)
    # Four worlds: matured, matured, pending (E2E still observed), invalid.
    # Env 3 is not allocated: simulate over four sequential completed cycles.
    cases=[
        (0,10,5,500_000,0,0,1),        # 50% PDR, 100 ms delay
        (1,100,90,27_000_000,0,0,1),  # 90% PDR, 300 ms delay
        (2,50,20,10_000_000,12,0,1), # Pending: no mature PDR, 500 ms delay
    ]
    for wi,off,rec,us,pending,invalid,enabled in cases:
        net=torch.full((3,7),-1,dtype=torch.int64)
        net[wi]=torch.tensor([off,rec,us,pending,invalid,enabled,rec])
        done=[0,0,0];done[wi]=1
        m.observe(wi+1,t([0,0,0]),t(done).to(torch.uint8),
            {'collision_uav_events':t([0,0,0]),'oob_uav_events':t([0,0,0])},
            t([0,0,0]),t([400,400,400]),net)
        row=m.flush(wi+1)
        if wi==2:
            assert row['mean_gcs_matured_pdr_pct'] is None
            assert row['mean_gcs_e2e_delay_ms']==pytest.approx(500)
            assert row['pending_packets_at_cutoff']==12
    # Test pooled weighting with two simultaneous completed worlds.
    pooled=_new(tmp_path/'pooled',log_interval=1)
    net=torch.tensor([[10,5,500_000,0,0,1,5],
                      [100,90,27_000_000,0,0,1,90],
                      [50,20,10_000_000,12,0,1,20]],dtype=torch.int64)
    pooled.observe(1,t([1,1,1]),t([1,1,1]).to(torch.uint8),
        {'collision_uav_events':t([0,0,0]),'oob_uav_events':t([0,0,0])},
        t([0,0,0]),t([400,400,400]),net)
    win=pooled.flush(1)
    assert win['matured_valid_episodes']==2
    assert win['matured_valid_offered']==110
    assert win['matured_valid_received']==95
    assert win['mean_gcs_matured_pdr_pct']==pytest.approx(100*95/110)
    assert win['mean_gcs_e2e_delay_ms']==pytest.approx(37_500_000/(115*1000))
    assert win['unmatured_episodes']==1
    assert win['pending_packets_at_cutoff']==12
    events=_lines(pooled.episodes_path)
    assert events[2]['gcs_matured_pdr_pct'] is None
    assert events[2]['gcs_cohort_matured'] is False


def test_network_metrics_invalid_no_data_missing_and_big_int(tmp_path):
    m=_new(tmp_path,log_interval=1)
    t=lambda a:torch.tensor(a,dtype=torch.float32)
    large=9_007_199_254_740_991 # exact int64 is required, not float32
    net=torch.tensor([[0,0,0,0,0,1,0],
                      [10,9,large,0,1,1,9],
                      [-1,-1,-1,-1,-1,-1,-1]],dtype=torch.int64)
    m.observe(1,t([1,2,3]),t([1,1,1]).to(torch.uint8),
        {'collision_uav_events':t([0,0,0]),'oob_uav_events':t([0,0,0])},
        t([0,0,0]),t([400,400,400]),net)
    win=m.flush(1)
    events=_lines(m.episodes_path)
    assert events[0]['gcs_matured_pdr_pct'] is None # no offered DATA
    assert events[0]['gcs_e2e_delay_ms'] is None
    assert events[1]['gcs_data_delay_sum_us']==large
    assert events[1]['gcs_cohort_valid'] is False
    assert events[1]['gcs_e2e_delay_ms'] is None
    assert events[2]['gcs_cohort_valid'] is None
    assert win['mean_gcs_matured_pdr_pct'] is None
    assert win['mean_gcs_e2e_delay_ms'] is None
    assert win['invalid_cohort_episodes']==1
    assert win['unavailable_network_snapshots']==1


def test_e2e_delay_includes_late_gcs_arrivals_but_pdr_excludes_them(tmp_path):
    m=_new(tmp_path,log_interval=1)
    t=lambda a:torch.tensor(a,dtype=torch.float32)
    # 10 offered, 4 on-time received, 5 unique actually reached GCS.
    # Delay sum includes all five arrivals. The two denominators MUST differ.
    net=torch.tensor([[10,4,1_000_000,0,0,1,5],
                      [-1,-1,-1,-1,-1,-1,-1],
                      [-1,-1,-1,-1,-1,-1,-1]],dtype=torch.int64)
    m.observe(1,t([0,0,0]),t([1,0,0]).to(torch.uint8),
        {'collision_uav_events':t([0,0,0]),'oob_uav_events':t([0,0,0])},
        t([0,0,0]),t([400,400,400]),net)
    win=m.flush(1)
    assert win['mean_gcs_matured_pdr_pct']==pytest.approx(40)
    assert win['mean_gcs_e2e_delay_ms']==pytest.approx(200)
    ep=_lines(m.episodes_path)[0]
    assert ep['gcs_data_received']==4
    assert ep['gcs_data_unique_arrivals']==5
    assert ep['gcs_e2e_delay_ms']==pytest.approx(200)
