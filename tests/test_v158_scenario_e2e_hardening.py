"""V158 fail-closed version provenance, hermetic historical evidence, action mask."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
V157=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
SHA="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"

def test_v158_reproducible_historical_evidence_inside_git_source():
    paths = {
        "reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json":
          "7db452c9fdc0c591e92d029d50978b5f4b13c515bc74734d52145ec969c8de46",
        "legacy_evidence/v127/V127_ACTION_PILOT_CRN_RESULTS.json":
          "fca37cfee008a6b7238c78935ca3ca44f39eff0d47346f395cca99c00c3df41e",
        "legacy_evidence/v127/V127_CONSOLIDATED_CONFLICTS_C01_C102.json":
          "28ee6cf4c7aab90576d6694c07fbefb57c7527ad124b84f6f2d63db924d9d8b4",
    }
    for rel,sha in paths.items():
        p=ROOT/rel
        assert p.is_file(),f"Missing evidence in cold clone: {rel}"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    frozen=json.loads((ROOT/"reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json").read_text())["frozen33_hashes"]
    assert len(frozen)==33
    assert all(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==sha
               for rel,sha in frozen.items())

def test_peer_mask_column_is_2_not_gcs_column_1():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    e=ZhangXue7NodePacketEnv(load_scenario(V157))
    obs,state,mask=e.reset(seed=44)
    assert np.all(mask[:,0]==1)  # SILENT always allowed
    assert np.all(mask[:,2]==0)  # PEER forbidden by V157 YAML
    assert mask.shape==(6,3)
    for i in range(5):
        obs,state,mask,r,term,trunc,info=e.step(np.zeros((6,2)),np.ones(6,np.int32))
        assert np.all(mask[:,2]==0)
        assert np.any(mask[:,1]==1), "GCS action should be available with dirty evidence"

def test_v157_launcher_passes_versioned_tracking_identity(tmp_path):
    cmd=[sys.executable,str(ROOT/"scripts/gpu/v157_launch.py"),
         "--offline-ok","--algorithm","masac","--episodes","20",
         "--steps","1000","--runs-dir",str(tmp_path)]
    p=subprocess.run(cmd,capture_output=True,text=True,cwd=ROOT,timeout=30)
    assert p.returncode==0,p.stderr
    plan=json.loads(p.stdout)
    tc=plan["tracking_command"]
    assert tc[tc.index("--scenario-label")+1]=="V157"
    assert tc[tc.index("--scenario-sha256")+1]==SHA
    assert Path(tc[tc.index("--scenario-path")+1])==V157
    assert "--execute" not in tc
    assert not list(tmp_path.glob("v157_*"))

def tracker_args(tmp_path,**kw):
    args=dict(result=tmp_path/"result.json",run_id="v157audit001",algorithm="masac",
              seed=46,train_episodes=314,episode_steps=1000,validation_episodes=7,
              test_episodes=15,envs=1024,batch_size=2048,replay_capacity=500000,
              wandb=True,wandb_entity="safe_test",wandb_project="safe_test_project",
              hf=False,hf_repo="test/none",scenario_label="V157",scenario_path=V157,scenario_sha256=SHA)
    args.update(kw)
    return argparse.Namespace(**args)

def test_wandb_identity_matches_actual_v157_source_and_seed(monkeypatch,tmp_path):
    from scripts.gpu.v151_tracking import Mirror
    written={}
    fake_run=types.SimpleNamespace(define_metric=lambda *a,**k:None,
                                   finish=lambda:None)
    def wandb_init(**kw):
        written.update(kw)
        return fake_run
    monkeypatch.setitem(sys.modules,"wandb",types.SimpleNamespace(init=wandb_init))
    mirror=Mirror(tracker_args(tmp_path))
    mirror.connect()
    assert written["id"]=="v157audit001"
    assert written["name"]=="V157-MASAC-EP314-STEP1000-S46"
    assert written["group"]=="V157-XY2-E1024-B2048-R500000"
    assert "V157" in written["tags"] and "seed46" in written["tags"]
    assert "V151" not in written["name"] and "V103" not in str(written["config"])
    assert written["config"]["scenario_lineage"]=="V157"
    assert written["config"]["scenario_sha256"]==SHA
    assert written["config"]["scenario_path"]==str(V157)
    assert mirror.state["version"]=="V157"

def test_legacy_v151_tracking_schema_default_unchanged():
    from scripts.gpu.v151_tracking import archive
    payload=b'{"vector_step":1}\n'
    for ver in ["V151","V157"]:
        data=archive("progress",payload,0,len(payload),version=ver)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            manifest=json.loads(z.read("SHA256_MANIFEST.json"))
        assert manifest["schema"]==ver+"_LOG_SHARD"

@pytest.mark.parametrize("kwargs",[
    {"scenario_sha256":"0"*64},
    {"scenario_sha256":None},
    {"scenario_path":None},
    {"scenario_label":"../../bad"}])
def test_tracker_rejects_mismatched_or_missing_provenance(tmp_path,kwargs):
    from scripts.gpu.v151_tracking import Mirror
    with pytest.raises(ValueError):
        Mirror(tracker_args(tmp_path,**kwargs))

def test_v157_unmodified_scenario_and_frozen_actor_hashes():
    assert hashlib.sha256(V157.read_bytes()).hexdigest()==SHA
    actor=ROOT/"uav_network/algorithms/baselines/canonical_continuous.py"
    assert hashlib.sha256(actor.read_bytes()).hexdigest()=="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"


def test_endurance_gate_label_does_not_falsely_claim_step900_or_e4096():
    from scripts.gpu.v98_warp_4096x900_endurance_gate import effective_gate_name
    assert effective_gate_name(4096,1000)=="WARP_ENDURANCE_E4096_STEP1000"
    assert effective_gate_name(8,1000)=="WARP_ENDURANCE_E8_STEP1000"
    assert effective_gate_name(4096,900)=="WARP_ENDURANCE_E4096_STEP900"
