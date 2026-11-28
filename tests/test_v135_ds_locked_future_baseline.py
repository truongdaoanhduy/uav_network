"""V135 future baseline wrapper: scenario/algorithms strictly separated.

Wrapper dry-run must never execute a learner. 33 frozen files unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import pytest
from scripts.gpu.v135_locked_ds_pair_launcher import (
    SCENARIOS,LEARNER,LEARNER_SHA,validate_config,create_plan,digest,
)

ROOT=Path(__file__).resolve().parents[1]
WRAPPER=ROOT/"scripts/gpu/v135_locked_ds_pair_launcher.py"

def options(profile:str,alg:str="matd3")->argparse.Namespace:
    return argparse.Namespace(
        profile=profile,algorithm=alg,seed=44,envs=2048,batch_size=4096,
        steps=900,replay_capacity=65536,learning_starts=4096,
        updates_per_step=1,log_interval=30,eval_episodes=0,
        eval_seed=10044,validation_seed=20044,validation_episodes=4,
        eval_interval=0,checkpoint_interval=0,
        uniform_warmup=0,save_checkpoint=None,resume=None,device="cuda:0",
        output=Path("/tmp/v135_never_execute_synthetic_test.json")
    )

@pytest.mark.parametrize("profile,peer",[
    ("v103",False),("v105",True)])
def test_two_active_DS_scenarios_are_immutable_and_explicit(profile,peer):
    c=validate_config(profile)
    assert c["belief"]=="dempster_shafer"
    assert c["no_runtime_Bayesian"] is True
    assert c["action_dim"]==2
    assert c["tx_power_w"]==.1
    assert c["enable_peer"]==peer
    assert c["enable_data_mule"]==peer
    assert c["learner_SHA256"]==LEARNER_SHA
    assert c["scenario_SHA256"]==SCENARIOS[profile][1]
    assert c["noise_power_w"]==SCENARIOS[profile][2]
    assert digest(LEARNER)==LEARNER_SHA

@pytest.mark.parametrize("profile",["v103","v105"])
@pytest.mark.parametrize("algorithm",["matd3","masac"])
def test_preview_canonical_in_both_network_regimes(profile,algorithm):
    cmd,meta=create_plan(options(profile,algorithm))
    assert cmd[cmd.index("--baseline-mode")+1]=="canonical_continuous"
    assert cmd[cmd.index("--replay-action-mode")+1]=="raw"
    assert cmd[cmd.index("--algorithm")+1]==algorithm
    assert cmd[cmd.index("--scenario")+1]==str(SCENARIOS[profile][0])
    assert cmd[cmd.index("--learner-config")+1]==str(LEARNER)
    assert cmd[cmd.index("--batch-size")+1]=="4096"
    assert cmd[cmd.index("--envs")+1]=="2048"
    assert "--allow-experimental-physics" in cmd
    assert meta["executed"] is False
    assert meta["scientific_network_packet_event_parity_verified"] is False

def test_v105_old_pure_gcs_launcher_fails_closed_and_new_is_explicit():
    from scripts.gpu import run_v115_canonical_ds_baseline as v115
    with pytest.raises(ValueError,match="SHA256"):
        v115._validate_pinned(SCENARIOS["v105"][0],
                              v115.V118_CANONICAL_SCENARIO_SHA256,"scenario")
    assert validate_config("v105")["enable_peer"]

def test_mutated_YAML_rejected_even_if_it_is_still_DS(tmp_path):
    changed=tmp_path/"changed_ds.yaml"
    changed.write_text(SCENARIOS["v105"][0].read_text()+"\n# tampered\n")
    with pytest.raises(ValueError,match="SHA256"):
        validate_config("v105",_scenario=changed)
    changed_cfg=tmp_path/"changed_learner.yaml"
    changed_cfg.write_text(LEARNER.read_text()+"\n# changed\n")
    with pytest.raises(ValueError,match="SHA256"):
        validate_config("v103",_learner=changed_cfg)

def test_disallow_MASAC_uniform_warmup_and_other_invalid_schedule():
    x=options("v105","masac");x.uniform_warmup=2048
    with pytest.raises(ValueError,match="MATD3"):
        create_plan(x)
    x=options("v103","matd3");x.uniform_warmup=8192
    with pytest.raises(ValueError,match="precede"):
        create_plan(x)
    x=options("v105","masac");x.replay_capacity=128
    with pytest.raises(ValueError,match="replay"):
        create_plan(x)
    x=options("v105","masac");x.validation_seed=x.eval_seed
    with pytest.raises(ValueError,match="distinct"):
        create_plan(x)

def test_execute_requires_explicit_two_ack_and_does_not_start_without_them():
    cmd=[sys.executable,str(WRAPPER),"--profile","v105",
         "--algorithm","masac","--output","/tmp/v135_never_execute_synthetic_test.json",
         "--execute"]
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=10)
    assert p.returncode!=0
    assert "--accept-synthetic-scope" in p.stderr
    assert "V135_PINNED_CANONICAL_DS_PLAN" in p.stdout
    assert not Path("/tmp/v135_never_execute_synthetic_test.json").exists()

def test_default_dry_run_v105_keeps_learner_untouched():
    cmd=[sys.executable,str(WRAPPER),"--profile","v105",
         "--algorithm","matd3","--output","/tmp/v135_never_execute_synthetic_test.json"]
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=10)
    assert p.returncode==0,p.stderr
    assert "V135_DRY_RUN_ONLY: 0 training steps" in p.stdout
    assert not Path("/tmp/v135_never_execute_synthetic_test.json").exists()
