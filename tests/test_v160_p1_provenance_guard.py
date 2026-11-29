"""V160 P1: executable provenance/masking metadata, silent-config guards, CW saturation."""
import json,subprocess,sys,types,math
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
V157=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

def test_actual_result_labels_v157_and_records_alpha(monkeypatch,tmp_path):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args,build_initial_result
    monkeypatch.setattr(sys,"argv",["rollout","--algorithm","masac","--scenario",str(V157),
        "--episodes","2","--episode-steps","1000","--v149-per-agent-alpha",
        "--output",str(tmp_path/"result.json")])
    args=parse_and_validate_args(ROOT,"V160 provenance")
    d=build_initial_result(args)
    assert d["version"]=="V157"
    assert d["scenario_lineage"]=="V157"
    assert d["v149_per_agent_alpha"] is True
    assert d["v147_inactive_agent_mask"] is False

def plans(tmp_path):
    proc=subprocess.run([sys.executable,str(ROOT/"scripts/gpu/v157_launch.py"),
       "--algorithm","both","--steps","1000","--episodes","2","--offline-ok",
       "--runs-dir",str(tmp_path/"out")],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=30)
    assert proc.returncode==0,proc.stderr
    dec=json.JSONDecoder();text=proc.stdout.strip(); result=[]
    while text:
        obj,end=dec.raw_decode(text);result.append(obj);text=text[end:].strip()
    assert len(result)==2
    return {p["algorithm"]:p for p in result}

def test_tracker_command_contains_real_mask_and_alpha_flags(tmp_path):
    p=plans(tmp_path)
    for algo,payload in p.items():
        train=payload["training_command"]
        monitor=payload["tracking_command"]
        for flag in ("--v149-per-agent-alpha","--v147-inactive-agent-mask"):
            assert (flag in monitor)==(flag in train),(algo,flag,monitor)

def test_wandb_mask_attributes_available_and_true(monkeypatch,tmp_path):
    from scripts.gpu.v151_tracking import Mirror
    from hashlib import sha256
    written={}
    fake=types.SimpleNamespace(define_metric=lambda *x,**k:None,finish=lambda:None)
    monkeypatch.setitem(sys.modules,"wandb",types.SimpleNamespace(init=lambda **kw:(written.update(kw) or fake)))
    args=types.SimpleNamespace(
        result=tmp_path/"r.json",run_id="v160audit001",algorithm="matd3",seed=44,
        train_episodes=15,episode_steps=1000,validation_episodes=3,test_episodes=4,
        envs=1024,batch_size=2048,replay_capacity=500000,wandb=True,hf=False,hf_repo="test/no",
        wandb_entity="test",wandb_project="test",scenario_label="V157",scenario_path=V157,
        scenario_sha256=sha256(V157.read_bytes()).hexdigest(),v147_inactive_agent_mask=True,
        v149_per_agent_alpha=False)
    m=Mirror(args);m.connect()
    assert written["config"]["v147_inactive_agent_mask"] is True
    assert written["config"]["v149_per_agent_alpha"] is False
    assert written["config"]["learner_variant"]=="v147_masked_continuous"
    assert written["config"]["scenario_lineage"]=="V157"

def test_gpu_refuses_unsupported_tp_unlatch_and_geometry_flags():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    for param,setting in [("enable_tp_unlatch",True),("scale_obstacles_with_map",False),
                          ("peer_reward_mode","cell_count")]:
        with pytest.raises(ValueError):
            GPUWorldV80Params.from_yaml(V157,envs=1,device="cpu",seed=44,
                                       scenario_overrides=(f"{param}={setting}",))

def test_cpu_cw_saturation_ieee1023_without_v157_change():
    from zhang_xue.communication.scheduler import contention_window_for_retry
    assert contention_window_for_retry(31,0)==31
    assert contention_window_for_retry(31,5)==1023
    assert contention_window_for_retry(31,6)==1023
    assert contention_window_for_retry(31,100)==1023
