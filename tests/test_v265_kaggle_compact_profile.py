"""V265 Kaggle 2xT4 FP32 compact replay/20k-episode training contract."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from scripts.gpu.v196_cuda_compact_replay import compact_bytes

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh"
RUNNER = ROOT / "scripts/gpu/run_v81_real_rollout.py"


def test_kaggle_profile_is_original_v208_budget_plus_v254_scene(tmp_path):
    proc = subprocess.run(
        ["bash", str(LAUNCH), str(tmp_path)], cwd=ROOT, text=True, capture_output=True,
        check=True, timeout=12, env={**os.environ,"V255_DRY_RUN":"1","V255_SEEDS":"44"},
    )
    argv = shlex.split(proc.stdout)
    expected = {
        "--algorithm":"matd3", "--replay-backend":"cuda_compact_fp32",
        "--replay-capacity":"524288", "--updates-per-step":"4",
        "--learning-starts":"131072", "--envs":"1024",
        "--batch-size":"2048", "--target-episodes":"20000",
        "--horizon":"1200", "--steps":"24000",
        "--world-device":"cuda:0","--learner-device":"cuda:1",
        "--scenario":"research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml",
        "--replay-action-mode":"raw", "--seed":"44",
    }
    for key,value in expected.items():
        assert argv[argv.index(key)+1]==value, (key,argv)
    assert "--matd3-actor-hidden-bn" in argv
    assert "--checkpoint-interval" not in argv
    gib = compact_bytes(524288,1024,obs_storage_dtype="fp32") / 2**30
    assert 7.3 < gib < 7.5


def test_compact_full_rollout_cpu_small_exact_episode_and_four_updates(tmp_path):
    pytest.importorskip("warp")
    prefix = tmp_path / "compact_profile"
    cmd = [
        sys.executable, str(RUNNER), "--algorithm","matd3","--matd3-actor-hidden-bn",
        "--scenario","research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml",
        "--learner-config","configs/learners/v85_canonical_matd3_masac_baseline.yaml",
        "--baseline-mode","canonical_continuous","--replay-action-mode","raw",
        "--replay-backend","cuda_compact_fp32","--compact-final-capacity","32",
        "--allow-experimental-physics", "--world-device","cpu","--learner-device","cpu",
        "--seed","44","--envs","4","--batch-size","4","--learning-starts","4",
        "--updates-per-step","4","--replay-capacity","16",
        "--horizon","3","--steps","9","--target-episodes","5",
        "--log-interval","5","--eval-episodes","0",
        "--output",str(prefix.with_suffix(".json")),
    ]
    proc = subprocess.run(
        cmd, cwd=ROOT, text=True, capture_output=True, timeout=130,
        env={**os.environ,"PYTHONPATH":".:src:research/zhang_xue/src",
             "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""},
    )
    assert proc.returncode==0, proc.stderr[-1600:]+proc.stdout[-800:]
    x=json.loads(prefix.with_suffix(".json").read_text())
    assert x["status"]=="V84_ROLLOUT_COMPLETED"
    assert x["replay_backend"]=="cuda_compact_fp32"
    assert x["replay_storage_dtype"]=="fp32"
    assert x["replay_capacity_requested"]==16
    assert x["replay_allocated_bytes"]==compact_bytes(16,4,final_capacity=32,obs_storage_dtype="fp32")
    assert x["target_episodes"]==5
    assert x["episodes_ended_total"]==8
    assert x["world_steps"]==6
    assert x["true_transition_count"]==24
    assert x["updates"]==6*4  # 4 gradient updates per vector step from the first step.


@pytest.mark.parametrize("args,excerpt",[
    (["--replay-backend","cuda_compact_fp32","--replay-action-mode","dual"],"raw"),
    (["--replay-backend","cuda_compact_fp32","--baseline-mode","hybrid"],"canonical"),
    (["--replay-backend","cuda_compact_fp32","--checkpoint-interval","100"],"checkpoint"),
])
def test_compact_rejects_unsupported_modes_without_creating_output(tmp_path,args,excerpt):
    cmd=[sys.executable,str(RUNNER),"--algorithm","matd3","--steps","3",
         "--output",str(tmp_path/"fail.json"),*args]
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=12)
    assert p.returncode!=0 and excerpt in p.stderr.lower()
    assert not (tmp_path/"fail.json").exists()

def test_mem_preflight_fails_closed_before_allocating_oversized_t4_replay(monkeypatch):
    from types import SimpleNamespace
    import torch
    from scripts.gpu.v265_replay_backend import make_replay
    args=SimpleNamespace(replay_backend="cuda_compact_fp32", replay_capacity=524288,
        envs=1024, compact_final_capacity=65536, learner_device="cuda:1", seed=44)
    hp=SimpleNamespace(replay_capacity=524288)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8*2**30, 16*2**30))
    with pytest.raises(MemoryError, match="cannot pool VRAM"):
        make_replay(args, hp, 553, 3318)
