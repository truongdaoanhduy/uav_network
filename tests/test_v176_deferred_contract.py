"""V176: exact vector-step Actor-only snapshots and post-train paired Val100/Test1000."""
from __future__ import annotations
import json
from pathlib import Path
import pytest
import torch
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3,CanonicalContinuousMASAC,
)
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint, policy_actions
from scripts.gpu.v176_actor_bank import ActorBank, read_manifest, expected_steps
from scripts.gpu.v176_deferred_eval import select_best, validate_eval_result
from scripts.gpu.v176_deferred_launch import parse_args, plan


ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"


def test_exact_step_schedule_final_off_grid():
    assert expected_steps(0,100)==[0]
    assert expected_steps(100,100)==[0,100]
    assert expected_steps(215,100)==[0,100,200,215]
    assert expected_steps(1000,100)==list(range(0,1001,100))
    with pytest.raises(ValueError):
        expected_steps(-1,100)


@pytest.mark.parametrize("name,cls",[
    ("matd3",CanonicalContinuousMATD3),
    ("masac",CanonicalContinuousMASAC),
])
def test_actor_bank_immutable_hash_and_action_parity(tmp_path,name,cls):
    torch.manual_seed(44)
    orig=cls(load_learner_config(CFG),553,3318,device="cpu")
    bank=ActorBank(tmp_path/"actors",name,100)
    assert bank.capture(orig,0,episodes=0)
    assert not bank.capture(orig,1,episodes=3)
    assert bank.capture(orig,100,episodes=100)
    assert not bank.capture(orig,100,episodes=100)
    assert bank.capture(orig,121,episodes=140,final=True)
    data=read_manifest(bank.root,required_final_step=121)
    assert [r["vector_step"] for r in data["snapshots"]]==[0,100,121]
    assert all(r["kind"]=="actor_only" for r in data["snapshots"])
    light=ActorOnlyCheckpoint.load(bank.root/data["snapshots"][1]["file"],name,"cpu")
    obs=torch.randn(3,6,553)
    obs[...,9]=torch.tensor([1.,0.,1.])[:,None]
    obs[...,10]=1
    obs[...,-3:]=torch.tensor([0.,1.,0.])
    actual=policy_actions(light,obs)
    expected=orig.act_batch(obs,deterministic=True,return_tensors=True)
    torch.testing.assert_close(actual,expected.continuous,rtol=0,atol=0)
    tamper=bank.root/data["snapshots"][1]["file"]
    with tamper.open("ab") as f:f.write(b"attack")
    with pytest.raises(ValueError,match="SHA|hash|mutated"):
        read_manifest(bank.root,required_final_step=121)


def test_no_synthetic_missing_checkpoint(tmp_path):
    orig=CanonicalContinuousMATD3(load_learner_config(CFG),553,3318,"cpu")
    bank=ActorBank(tmp_path/"a","matd3",100)
    bank.capture(orig,0,episodes=0)
    bank.capture(orig,200,episodes=1,final=True)
    with pytest.raises(ValueError,match="grid|cadence|missing"):
        read_manifest(bank.root,required_final_step=200)


def test_best_by_validation_only_and_test_is_one_shot():
    def val(ret,success,delivery,coverage,n=100,seed=100044):
        return dict(eval_seed=seed,deterministic=True,
              completed_episodes=n,eval_episodes_requested=n,
              metrics={"full15_success":{"mean":success,"count":n},
                       "gcs_delivery_pct":{"mean":delivery,"count":n},
                       "team_coverage_pct":{"mean":coverage,"count":n},
                       "return":{"mean":ret,"count":n},
                       "battery_pct":{"mean":50,"count":n},
                       "safety_failed":{"mean":0,"count":n}})
    assert validate_eval_result(val(-1,0,25,20),episodes=100,seed=100044)
    with pytest.raises(ValueError,match="incomplete"):
        validate_eval_result(val(-1,0,25,20,n=99),episodes=100,seed=100044)
    with pytest.raises(ValueError,match="seed"):
        validate_eval_result(val(-1,0,25,20,seed=100045),episodes=100,seed=100044)
    rows=[{"vector_step":0,"evaluation":val(0,0,30,40)},
          {"vector_step":100,"evaluation":val(-10,1,10,20)},
          {"vector_step":200,"evaluation":val(99,0,60,90)}]
    assert select_best(rows)["vector_step"]==100


def test_launcher_20000_snapshot100_val100_test1000(tmp_path):
    args=parse_args(["--algorithm","matd3","--runs-dir",str(tmp_path),"--offline-ok"])
    d=plan(args,"matd3",tmp_path/"example","v176testcase")
    assert args.episodes==20000 and args.validation_episodes==100
    assert args.eval_episodes==1000
    assert d["actor_snapshot_every_vector_steps"]==100
    assert d["post_training"]["validation_seed"]==100044
    assert d["post_training"]["test_seed"]==200044
    assert d["post_training"]["validation_episodes_per_checkpoint"]==100
    assert d["post_training"]["test_episodes_best_only"]==1000
    assert d["training_command"][d["training_command"].index("--eval-episodes")+1]=="0"
    assert d["training_command"][d["training_command"].index("--validation-every-episodes")+1]=="0"
    assert "--no-save-validation-snapshots" in d["training_command"]
    assert "--deferred-actor-every-vector-steps" in d["training_command"]
    assert "--deferred-actor-dir" in d["training_command"]
    assert args.log_interval==100


def test_invalid_launcher_test_budget_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--algorithm","matd3","--eval-episodes","4096","--offline-ok"])

def test_tracker_waits_for_exact_test1000_completion_marker(tmp_path):
    from scripts.gpu.v176_tracking import should_finish
    result=tmp_path/"result.json"
    marker=tmp_path/"complete.marker"
    result.write_text(json.dumps({"status":"V84_ROLLOUT_COMPLETED"}))
    assert not should_finish(result,marker)
    marker.write_text("COMPLETE\\n")
    with pytest.raises(RuntimeError,match="exact 1000"):
        should_finish(result,marker)
    result.write_text(json.dumps({
      "status":"V84_ROLLOUT_COMPLETED",
      "deferred_evaluation":{"status":"COMPLETE"},
      "heldout_evaluation":{"completed_episodes":1000}}))
    assert should_finish(result,marker)

def test_train_battery_end_is_real_end_episode_mean():
    from scripts.gpu.v174_tracking import metrics
    row={"vector_step":100,"true_transition_count":102400,
         "training_episodes_completed":12,
         "train_episode_battery_pct_mean":15.5}
    d=metrics("progress",row,1024)
    assert d["train/battery_end_pct_mean"]==15.5
    assert d["time/train_episodes"]==12
    row["train_episode_battery_pct_mean"]=110.0
    with pytest.raises(ValueError,match="battery"):
        metrics("progress",row,1024)


def test_val_resume_and_test1000_once_even_if_supervisor_crashes(tmp_path,monkeypatch):
    from scripts.gpu import v176_deferred_eval as flow
    orig=CanonicalContinuousMATD3(load_learner_config(CFG),553,3318,"cpu")
    bank=ActorBank(tmp_path/"actors","matd3",100)
    bank.capture(orig,0,episodes=0)
    bank.capture(orig,100,episodes=20000,final=True)
    p=tmp_path/"result.json"
    training={"status":"V84_ROLLOUT_COMPLETED","algorithm":"matd3",
       "deferred_actor_snapshot_every_vector_steps":100,
       "deferred_actor_snapshots_complete":True,
       "deferred_actor_dir":str(bank.root),"world_steps":100,
       "training_episodes_completed":20000,"train_episode_target":20000,
       "validation_history":[],"validation_every_episodes":0,"seed":44}
    p.write_text(json.dumps(training))
    calls=[]
    def fake_evaluate(path,algo,*,seed,episodes,**opts):
        calls.append((str(path),seed,episodes))
        metric={"mean":5.0,"count":episodes,"iqm":5.0,"std":0,"median":5.0}
        return {"deterministic":True,"eval_seed":seed,
                "completed_episodes":episodes,"eval_episodes_requested":episodes,
                "metrics":{name:metric for name in (
                    "return","full15_success","gcs_delivery_pct",
                    "team_coverage_pct","battery_pct","safety_failed")}}
    monkeypatch.setattr(flow,"evaluate_one",fake_evaluate)
    out=flow.execute(result=p,algorithm="matd3",validation_seed=100044,
                     test_seed=200044)
    assert len(out["validation_history"])==2
    assert calls==[(str(bank.root/"actor_step00000000.pt"),100044,100),
                   (str(bank.root/"actor_step00000100.pt"),100044,100),
                   (str(tmp_path/"model.best.pt"),200044,1000)]
    assert (tmp_path/"heldout_test1000.immutable.json").is_file()
    # Pretend a power loss happened just after the immutable Final Test
    # was persisted but before the final result was merged.
    p.write_text(json.dumps(training))
    again=flow.execute(result=p,algorithm="matd3",validation_seed=100044,
                       test_seed=200044)
    assert len(calls)==3, "Finished held-out test must NOT be re-executed"
    assert again["heldout_evaluation"]["completed_episodes"]==1000

def test_real_v151_cli_accepts_deferred_actor_schedule(tmp_path,monkeypatch):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args
    args_for_real_runner=[
        "run_v151_episode_rollout.py",
        "--algorithm","matd3",
        "--scenario",str(ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"),
        "--learner-config",str(CFG),
        "--baseline-mode","canonical_continuous",
        "--episodes","20000","--episode-steps","1000",
        "--validation-every-episodes","0","--eval-episodes","0",
        "--no-save-validation-snapshots",
        "--deferred-actor-every-vector-steps","100",
        "--deferred-actor-dir",str(tmp_path/"actors"),
        "--output",str(tmp_path/"result.json"),
    ]
    monkeypatch.setattr("sys.argv",args_for_real_runner)
    args=parse_and_validate_args(ROOT,"runner")
    assert args.deferred_actor_every_vector_steps==100
    assert args.validation_every_episodes==0
    assert args.eval_episodes==0
    assert args.save_validation_snapshots is False
    assert args.steps==20000
    assert args.envs==1024
