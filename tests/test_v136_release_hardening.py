"""V136 red-to-green scenario lock + pilot launcher + P3 reporting tests.

V136 never trains MATD3/MASAC as part of these tests.
"""
from __future__ import annotations
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import pytest
from scripts.gpu import v135_locked_ds_pair_launcher as launcher
from scripts.gpu import p3_paired_network_ablation as p3
from scripts.gpu import p3_train_comm_head as p3_train

ROOT=Path(__file__).resolve().parents[1]
EXE=ROOT/"scripts/gpu/v135_locked_ds_pair_launcher.py"

def base_args(**kwargs):
    x=dict(profile="v103",algorithm="matd3",seed=44,envs=64,batch_size=256,
           steps=900,replay_capacity=131072,learning_starts=16384,
           updates_per_step=4,log_interval=25,eval_episodes=0,eval_seed=10044,
           validation_seed=20044,validation_episodes=4,eval_interval=0,
           checkpoint_interval=0,uniform_warmup=16384,save_checkpoint=None,
           resume=None,device="cuda:0",output=Path("/tmp/v136_never_run.json"))
    x.update(kwargs)
    return argparse.Namespace(**x)

@pytest.mark.parametrize("bad",[-5,0])
def test_reject_log_interval_zero_or_negative_upstream_before_gpu(bad):
    with pytest.raises(ValueError,match="log.interval"):
        launcher.create_plan(base_args(log_interval=bad))

def test_reject_resume_without_checkpoint_interval():
    with pytest.raises(ValueError,match="resume.*checkpoint.interval"):
        launcher.create_plan(base_args(
            uniform_warmup=0,learning_starts=4096,resume=Path("/tmp/old_full_state.resume.pt"),
            save_checkpoint=Path("/tmp/model.pt"),checkpoint_interval=0))

def test_reject_resume_file_must_exist_before_gpu():
    with pytest.raises((ValueError,FileNotFoundError),match="resume"):
        launcher.create_plan(base_args(
            uniform_warmup=0,learning_starts=4096,resume=Path("/tmp/V136_NO_REAL_RESUME.pt"),
            save_checkpoint=Path("/tmp/model.pt"),checkpoint_interval=900))

def test_reject_resume_pointing_to_same_model_checkpoint(tmp_path):
    path=tmp_path/"somefile.pt"
    path.write_bytes(b"not a valid checkpoint - only dry-run validation")
    with pytest.raises(ValueError,match="resume.*model"):
        launcher.create_plan(base_args(
            uniform_warmup=0,learning_starts=4096,
            resume=path,save_checkpoint=path,checkpoint_interval=900))

def test_execution_stdout_preview_is_truthful_and_includes_replay_diagnostics(tmp_path):
    output=tmp_path/"preview_v136.json"
    cmd=[sys.executable,str(EXE),"--profile","v103","--algorithm","matd3",
         "--envs","64","--batch-size","256","--replay-capacity","131072",
         "--updates-per-step","4","--learning-starts","16384",
         "--uniform-warmup","16384","--output",str(output)]
    r=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=10)
    assert r.returncode==0,r.stderr
    record=next(x.partition(" ")[2] for x in r.stdout.splitlines()
                if x.startswith("V135_PINNED_CANONICAL_DS_PLAN "))
    data=json.loads(record)
    assert data["execution_requested"] is False
    assert data["executed"] is False
    assert data["replay_window_vector_steps"]==2048
    assert data["optimizer_updates_per_transition"]==pytest.approx(4/64)
    assert data["replay_horizon_fraction"]==pytest.approx(2048/900)
    assert not output.exists()

def test_execute_fails_closed_if_explicit_budget_flags_omitted(tmp_path):
    output=tmp_path/"no_training.json"
    cmd=[sys.executable,str(EXE),"--profile","v103","--algorithm","masac",
         "--output",str(output),"--execute",
         "--accept-synthetic-scope","--accept-physics-limitations"]
    r=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=10)
    assert r.returncode!=0
    assert "explicit" in (r.stdout+r.stderr).lower()
    assert not output.exists()

def test_complete_required_pilot_canonical_budget_preview_valid():
    x=base_args(
        save_checkpoint=Path("/tmp/v136_new_model.pt"),
        eval_interval=900,checkpoint_interval=1800,steps=9000)
    cmd,d=launcher.create_plan(x)
    assert cmd[cmd.index("--baseline-mode")+1]=="canonical_continuous"
    assert cmd[cmd.index("--envs")+1]=="64"
    assert cmd[cmd.index("--batch-size")+1]=="256"
    assert cmd[cmd.index("--replay-capacity")+1]=="131072"
    assert cmd[cmd.index("--uniform-warmup")+1]=="16384"
    assert d["replay_window_vector_steps"]==2048

def test_p3_mean_power_is_implemented_at_effective_physical_power_and_report_is_explicit():
    s=inspect.getsource(p3.evaluate_one)
    assert 'row["power_w"].append(float(tx_w.mean().item()))' in s
    assert '"tx_mean_w"' in s
    assert '"tx_requested_mean_w"' in s
    s=inspect.getsource(p3_train.run_train)
    assert 'per_step_power.append(float(actual_tx_power.detach().mean().item()))' in s
    assert '"mean_sampled_power_w"' in s

def test_separate_motion_anchor_checked_for_failed_and_overflow_after_step():
    s=inspect.getsource(p3.evaluate_one)
    assert 'motion_anchor.step(xywp,wp.from_torch(motion_disc))' in s
    last=s.split('motion_anchor.step(xywp,wp.from_torch(motion_disc))',1)[1]
    assert 'motion_anchor.network.data["overflow"]' in last
    assert 'motion_anchor.buffers["failed"]' in last
    assert 'raise RuntimeError("motion_anchor' in last
