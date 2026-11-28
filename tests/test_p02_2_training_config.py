"""P02.2 2048 parallel worlds × 4096 replay mini-batch — canonical only."""
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WRAPPER=ROOT/"scripts/gpu/run_v115_canonical_ds_baseline.py"

def _dry(*args):
    return subprocess.run([sys.executable,str(WRAPPER),
                           "--algorithm","matd3","--output","/tmp/p02_2_not_created.json",
                           "--allow-experimental-physics","--dry-run",*args],
                          capture_output=True,text=True,timeout=20)

def test_default_vectorized_training_is_2048_envs_batch4096():
    p=_dry()
    assert p.returncode==0,p.stderr
    items=p.stdout.split()
    assert items[items.index("--envs")+1]=="2048"
    assert items[items.index("--batch-size")+1]=="4096"
    assert items[items.index("--replay-capacity")+1]=="65536"

def test_override_remains_available_for_resource_or_reproduction():
    p=_dry("--envs","4","--batch-size","16","--replay-capacity","256")
    assert p.returncode==0,p.stderr
    items=p.stdout.split()
    assert items[items.index("--envs")+1]=="4"
    assert items[items.index("--batch-size")+1]=="16"

def test_frozen_scenario_and_original_algorithm_not_edited():
    import hashlib
    src=ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
    learner=ROOT/"configs/learners/v85_canonical_matd3_masac_baseline.yaml"
    assert hashlib.sha256(src.read_bytes()).hexdigest()=="3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
    assert hashlib.sha256(learner.read_bytes()).hexdigest()=="f75ab58ad939ae829225ca65f623ed4d289d52bc89c7b9f03745d84482138e94"

def test_masac_same_training_dimensions():
    p=subprocess.run([sys.executable,str(WRAPPER),"--algorithm","masac",
                      "--output","/tmp/p02_2_no_file.json",
                      "--allow-experimental-physics","--dry-run"],
                     capture_output=True,text=True,timeout=20)
    assert p.returncode==0,p.stderr
    items=p.stdout.split()
    assert items[items.index("--envs")+1]=="2048"
    assert items[items.index("--batch-size")+1]=="4096"
