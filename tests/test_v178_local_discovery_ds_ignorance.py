"""Local target confirmations and DS ignorance are observed, not oracle-reward proxies."""
from __future__ import annotations
from types import SimpleNamespace
import math
import numpy as np
import pytest
from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
from scripts.gpu.v178_ds_monitor import inspect_cpu, mass_from_counts
from scripts.gpu.v177_model_metrics import completed_episode_fields
from scripts.gpu.v174_tracking import metrics
from scripts.gpu.v151_tracking import metrics as legacy_metrics


def fixture_world():
    pos=np.zeros((1,7,6,4),dtype=np.uint16)
    neg=np.zeros_like(pos)
    gen=np.full((1,7,6,4),-1,dtype=np.int16)
    truth=np.array([[1,0,0,0]],dtype=np.uint8)
    legal=np.array([0,1,2,3],dtype=np.int32)
    # One UAV has 4 genuinely positive confirmations at cell 0.
    pos[0,0,0,0]=4
    gen[0,0,0,0]=1
    return pos,neg,gen,truth,legal


def test_true_local_confirmation_vs_gcs_lack_of_delivery_and_ds_ignorance():
    pos,neg,gen,truth,legal=fixture_world()
    r=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([2]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=0.0,static_raw_count=True,
                  confirm_th=.99,uncertainty_ceiling=.20)
    assert r.shape==(1,3)
    assert r[0,0]==1
    assert r[0,1]<1
    assert r[0,2]==pytest.approx(1.)
    assert r[0,1]==pytest.approx((5.+.2**4+6*3)/24,abs=1e-6)
    # GCS did not receive the observation, so it retains full ignorance.


def test_confirmation_requires_threshold_and_correct_truth_and_unique_target():
    pos,neg,gen,truth,legal=fixture_world()
    for c in (1,2):
        pos[0,c,c,c]=10
        gen[0,c,c,c]=1
    r=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([2]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=0.,static_raw_count=True,
                  confirm_th=.99,uncertainty_ceiling=.20)
    assert r[0,0]==1  # false positives never become targets found
    pos[0,0,0,0]=1
    r=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([2]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=0.,static_raw_count=True,
                  confirm_th=.99,uncertainty_ceiling=.20)
    assert r[0,0]==0 # single sensor hit != confirmed


def test_ds_not_shannon_entropy_and_stale_counts_decay():
    m=mass_from_counts(0,0,math.log(.2),math.log(.2))
    assert m==(0.,0.,1.)
    m=mass_from_counts(1,0,math.log(.2),math.log(.2))
    assert m[0]==pytest.approx(.8)
    assert m[2]==pytest.approx(.2)
    pos,neg,gen,truth,legal=fixture_world()
    a=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([2]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=.5,static_raw_count=False,
                  confirm_th=.99,uncertainty_ceiling=.2)
    b=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([90]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=.5,static_raw_count=False,
                  confirm_th=.99,uncertainty_ceiling=.2)
    assert b[0,1]>a[0,1]
    assert b[0,0]<=a[0,0]
    assert b[0,2]==pytest.approx(1.0)


def test_only_completed_episodes_have_new_metrics():
    t=CompletedEpisodeTracker(2,e_max_j=100,num_targets=15,include_local_ds=True)
    assert t.record_step_np(
        reward=[2,2],done=[0,0],termination_reason=[0,0],gcs_tp_counts=[0,0],
        gcs_fp_counts=[0,0],coverage_pct=[0,0],battery_pct=[90,90])==0
    assert not t.records["local_targets_found"]
    assert t.record_step_np(
        reward=[3,4],done=[1,0],termination_reason=[0,0],gcs_tp_counts=[0,0],
        gcs_fp_counts=[0,0],coverage_pct=[10,10],battery_pct=[70,70],
        local_targets_found=[9,0],ds_uav_ignorance_legal_mean=[.3,.9],
        ds_gcs_ignorance_legal_mean=[.8,.9],
        team_legal_coverage_pct=[10,20],
        gcs_legal_coverage_pct=[5,15],gcs_coverage_pct=[5,15])==1
    assert t.records["return"]==[5.]
    assert t.records["local_targets_found"]==[9.]
    assert t.records["local_target_discovery_pct"]==[60.]
    assert t.records["ds_uav_ignorance_legal_mean"]==[.3]
    assert t.records["ds_gcs_ignorance_legal_mean"]==[.8]
    d=completed_episode_fields(t,completed=1,new_count=1)
    assert d["train_episode_local_targets_found_mean"]==9
    assert d["train_episode_local_target_discovery_pct_mean"]==60
    assert d["train_episode_ds_uav_ignorance_legal_mean"]==.3
    assert completed_episode_fields(t,completed=1,new_count=0)=={}
    with pytest.raises(ValueError,match="local"):
        t.record_step_np(reward=[0,0],done=[1,0],termination_reason=[0,0],
            gcs_tp_counts=[0,0],gcs_fp_counts=[0,0],coverage_pct=[0,0],
            battery_pct=[50,50])


def test_wandb_keys_training_validation_test_and_return_alias():
    r={"vector_step":100,"true_transition_count":102400,
       "training_episodes_completed":1024,
       "train_episode_local_targets_found_mean":8,
       "train_episode_local_target_discovery_pct_mean":8/15*100,
       "train_episode_ds_uav_ignorance_legal_mean":.52,
       "train_episode_ds_gcs_ignorance_legal_mean":.73}
    w=metrics("progress",r,1024)
    assert w["train/local_targets_found_mean"]==8
    assert w["train/local_target_discovery_pct_mean"]==pytest.approx(8/15*100)
    assert w["train/ds_uav_ignorance_legal_mean"]==.52
    assert w["train/ds_gcs_ignorance_legal_mean"]==.73
    metrics_list=tuple(("return","gcs_delivery_pct","team_coverage_pct",
                     "team_coverage_legal_pct","gcs_delivered_coverage_pct",
                     "gcs_delivered_coverage_legal_pct","full15_success",
                     "false_confirmed_cells","safety_failed","battery_pct","length",
                     "local_targets_found","local_target_discovery_pct",
                     "ds_uav_ignorance_legal_mean","ds_gcs_ignorance_legal_mean"))
    e={"deterministic":True,"completed_episodes":100,"metrics":
       {key:{"mean":10., "iqm":9.,"std":2.,"median":9.} for key in metrics_list}}
    vals=legacy_metrics("validation",{**r,"evaluation":e},1024)
    assert vals["validation/return/mean"]==10.
    assert vals["validation/local_targets_found/mean"]==10.
    assert vals["validation/ds_uav_ignorance_legal_mean/mean"]==10.
    assert vals["validation/ds_gcs_ignorance_legal_mean/iqm"]==9.
    tst=legacy_metrics("test",{**r,"evaluation":e},1024)
    assert tst["test/local_target_discovery_pct/mean"]==10.


def test_duplicate_local_discovery_count_is_one_per_true_target():
    pos,neg,gen,truth,legal=fixture_world()
    for rec in range(1,6):
        pos[0,rec,rec,0]=5
        gen[0,rec,rec,0]=1
    o=inspect_cpu(pos,neg,gen,truth,legal,episode_steps=np.array([2]),
                  ds_mf=.8,ds_me=.8,ds_aoi_eta=0.,static_raw_count=True,
                  confirm_th=.99,uncertainty_ceiling=.2)
    assert o[0,0]==1



def test_warp_gpu_ds_observer_matches_independent_cpu_and_does_not_mutate_network():
    import torch
    import warp as wp
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    wp.init()
    root=__import__('pathlib').Path(__file__).resolve().parents[1]
    scenario=root/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
    p=GPUWorldV80Params.from_yaml(scenario,envs=2,device="cuda:0",seed=44)
    world=WarpParallelMissionV80(p)
    bank=world.network.data
    truth=wp.to_torch(world.buffers["truth"])
    observed_true=truth.cpu().numpy()
    pos=wp.to_torch(bank["ledger_pos"])
    neg=wp.to_torch(bank["ledger_neg"])
    gen=wp.to_torch(bank["ledger_gen"])
    legal=wp.to_torch(world.legal).cpu().numpy()
    target0=int(np.flatnonzero(observed_true[0])[0])
    target1=int(np.flatnonzero(observed_true[1])[0])
    with torch.no_grad():
        pos[0,0,0,target0]=7
        gen[0,0,0,target0]=1
        pos[1,1,1,target1]=7
        gen[1,1,1,target1]=1
        pos[0,6,0,target0]=2  # GCS has a stale/different subset.
        gen[0,6,0,target0]=1
        wp.to_torch(world.buffers["episode_step"])[:]=2
        wp.to_torch(world.buffers["done"])[:]=1
    pos_before=pos.clone()
    neg_before=neg.clone()
    gen_before=gen.clone()
    from scripts.gpu.v178_ds_monitor import observe_done_world
    actual=observe_done_world(world)
    reference=inspect_cpu(
        pos.cpu().numpy(),neg.cpu().numpy(),gen.cpu().numpy(),
        observed_true,legal,episode_steps=np.array([2,2]),
        ds_mf=p.ds_mf,ds_me=p.ds_me,ds_aoi_eta=p.ds_aoi_eta,
        static_raw_count=p.static_raw_count,confirm_th=p.confirm_th,
        uncertainty_ceiling=p.ds_uncertainty_ceiling)
    np.testing.assert_allclose(actual,reference,rtol=3e-5,atol=3e-5)
    assert np.array_equal(actual[:,0],[1,1]),actual
    assert torch.equal(pos,pos_before) and torch.equal(neg,neg_before)
    assert torch.equal(gen,gen_before),"Observer must be read-only"
    tracker=CompletedEpisodeTracker(2,e_max_j=p.e_max_j,num_targets=15,
                                    include_local_ds=True)
    rewards=torch.tensor([3.0,5.0],device="cuda:0")
    done=torch.ones(2,device="cuda:0")
    reasons=torch.zeros(2,dtype=torch.uint8,device="cuda:0")
    assert tracker.record_step_world(world,rewards,done,reasons)==2
    assert tracker.records["local_targets_found"]==[1.,1.]
    assert tracker.records["return"]==[3.,5.]
    assert tracker.summary()["metrics"]["ds_gcs_ignorance_legal_mean"]["count"]==2


def test_deferred_resume_rejects_incomplete_local_metrics_when_contract_requires():
    from scripts.gpu.v176_deferred_eval import validate_eval_result
    from scripts.gpu.v176_deferred_eval import CORE_EVAL_METRICS
    m={k:{"mean":0.0,"iqm":0.0,"median":0.0,"std":0.0,
          "min":0.0,"max":0.0,"count":100} for k in CORE_EVAL_METRICS}
    r=dict(deterministic=True,eval_seed=100044,completed_episodes=100,
           eval_episodes_requested=100,metrics=m)
    assert validate_eval_result(r,episodes=100,seed=100044)
    with pytest.raises(ValueError,match="local_targets_found"):
        validate_eval_result(r,episodes=100,seed=100044,require_local_ds=True)
    for k in ("local_targets_found","local_target_discovery_pct",
              "ds_uav_ignorance_legal_mean","ds_gcs_ignorance_legal_mean"):
        m[k]={"mean":1.,"iqm":1.,"median":1.,"std":0.,"min":1.,"max":1.,"count":100}
    assert validate_eval_result(r,episodes=100,seed=100044,require_local_ds=True)
