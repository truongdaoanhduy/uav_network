"""The public setup flags must run current gates, preserve failures and avoid duplicate runs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def invoke(tmp_path,flags,fail=''):
    checkout=tmp_path/'checkout';checkout.mkdir(exist_ok=True)
    script=checkout/'setup.sh';shutil.copyfile(ROOT/'setup.sh',script)
    log=tmp_path/'calls.jsonl'
    fake=tmp_path/'python-probe'
    fake.write_text('#!'+sys.executable+'\n'+
        'import json,os,sys\n'+
        'with open(os.environ["CALL_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n'+
        'sys.exit(23 if os.environ.get("FAIL_TARGET") and os.environ["FAIL_TARGET"] in sys.argv[1] else 0)\n')
    fake.chmod(0o700)
    env={**os.environ,'PYTHON':str(fake),'CALL_LOG':str(log),'FAIL_TARGET':fail,
         'WARP_GATE_DEVICE':'cuda:3'}
    result=subprocess.run(['bash',str(script),*flags],env=env,capture_output=True,text=True)
    calls=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result,calls

def test_gpu_gate_dispatches_both_current_memory_and_learning_checks(tmp_path):
    result,calls=invoke(tmp_path,['--gpu-gate'])
    assert result.returncode==0,result.stderr
    assert len(calls)==2
    assert all(c[0]=='scripts/maintenance/verify_lossless_replay_cuda_v421.py' for c in calls)
    assert [c[c.index('--algo')+1] for c in calls]==['matd3','masac']
    assert all(c[c.index('--device')+1]=='cuda:3' for c in calls)
    assert len({c[c.index('--output')+1] for c in calls})==2

def test_qa_checks_both_scenario_locks_and_manifests_before_one_full_suite(tmp_path):
    result,calls=invoke(tmp_path,['--qa','--test'])
    assert result.returncode==0,result.stderr
    scripts=[c[0] for c in calls]
    assert 'scripts/maintenance/verify_scenario_lock_v420.py' in scripts
    assert 'scripts/maintenance/verify_scenario_lock_v421.py' in scripts
    assert 'scripts/maintenance/verify_symbol_bindings_v421.py' in scripts
    assert 'scripts/maintenance/verify_source_manifests.py' in scripts
    assert scripts.count('scripts/maintenance/run_full_regression_v417.py')==1
    assert scripts.index('scripts/maintenance/verify_source_manifests.py')<scripts.index('scripts/maintenance/run_full_regression_v417.py')

def test_qa_aborts_before_full_suite_when_a_scenario_lock_fails(tmp_path):
    result,calls=invoke(tmp_path,['--qa'],fail='verify_scenario_lock_v421.py')
    assert result.returncode==23
    assert not any(c[0]=='scripts/maintenance/run_full_regression_v417.py' for c in calls)
