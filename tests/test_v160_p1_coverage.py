"""Coverage reporting differentiates physically legal area, local discovery and delivery."""
from __future__ import annotations
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
V157=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

def test_392_legal_vs_400_raw_and_delivered_gap():
    from scripts.gpu.episode_metrics_v87 import coverage_percentages
    own=np.zeros((1,400),dtype=np.bool_)
    legal=np.array([i for i in range(400) if i not in (105,130,209,214,215,229,286,306)],dtype=np.int32)
    assert len(legal)==392
    own[:,legal]=True
    delivered=np.zeros_like(own)
    delivered[:,legal[:196]]=True
    p=coverage_percentages(own,delivered,legal)
    assert p["team_coverage_pct"][0]==98
    assert p["team_coverage_legal_pct"][0]==100
    assert p["gcs_delivered_coverage_pct"][0]==49
    assert p["gcs_delivered_coverage_legal_pct"][0]==50

def test_episode_tracker_records_new_metrics_without_fabricating_legacy_calls():
    from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
    tr=CompletedEpisodeTracker(1)
    tr.record_step_np([1],[1],[8],[0],[0],[98],[80],
                      team_legal_coverage_pct=[100],gcs_legal_coverage_pct=[50],gcs_coverage_pct=[49])
    metrics=tr.summary()["metrics"]
    assert metrics["team_coverage_legal_pct"]["mean"]==100
    assert metrics["gcs_delivered_coverage_legal_pct"]["mean"]==50
    assert metrics["gcs_delivered_coverage_pct"]["mean"]==49
    legacy=CompletedEpisodeTracker(1)
    legacy.record_step_np([1],[1],[8],[0],[0],[25],[95])
    assert legacy.summary()["metrics"]["team_coverage_legal_pct"]["count"]==0

def test_cpu_step_reports_separate_legal_and_delivered_coverage():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    cfg=load_scenario(V157);env=ZhangXue7NodePacketEnv(cfg)
    env.reset(seed=44)
    act=np.zeros((6,2),dtype=np.float64)
    _,_,_,_,term,trunc,info=env.step(act,np.ones(6,dtype=np.int32))
    assert info["legal_target_cell_count"]==392
    assert 0<=info["team_coverage_legal_pct"]<=100
    assert 0<=info["gcs_delivered_coverage_legal_pct"]<=100
    diag=np.any(env.net.ledger_gen_ts_s[env._actor_diag,env._actor_diag,:]>=0,axis=0)
    ix=np.asarray(env.legal_cell_ids,dtype=np.int32)
    assert abs(info["team_coverage_legal_pct"]-float(diag[ix].mean()*100))<.011
    assert abs(info["gcs_delivered_coverage_legal_pct"]-float((env.net.gcs_latest_u_s[ix]>=0).mean()*100))<.011

def test_wandb_valid_and_test_emit_legal_coverage():
    from scripts.gpu.v151_tracking import metrics
    def stat(mean):
        return {"mean":mean,"std":0.,"iqm":mean,"median":mean}
    ev={"deterministic":True,"completed_episodes":2,"metrics":{
        "team_coverage_pct":stat(98.0),"team_coverage_legal_pct":stat(100.0),
        "gcs_delivered_coverage_pct":stat(49.0),"gcs_delivered_coverage_legal_pct":stat(50.0)}}
    row={"evaluation":ev,"true_transition_count":10240,"vector_step":10}
    vals=metrics("validation",row,envs=1024)
    assert vals["validation/team_coverage_legal_pct/mean"]==100
    assert vals["validation/gcs_delivered_coverage_legal_pct/mean"]==50
