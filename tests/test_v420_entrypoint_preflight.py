"""Exercise the documented installation and training entrypoints as subprocesses."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def test_setup_check_validates_current_v420_baseline():
    env={**os.environ,'PYTHON':sys.executable,'PYTHONDONTWRITEBYTECODE':'1'}
    result=subprocess.run(['bash',str(ROOT/'setup.sh'),'--check-only'],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert 'V420 current baseline: PASS' in result.stdout
    assert 'targets=15 buildings=10 blackouts=3' in result.stdout
    assert 'V267 fixed-altitude' not in result.stdout


def test_train_preset_forwards_archive_configuration_without_changing_learning():
    result=subprocess.run([sys.executable,'scripts/v419_train_only_utd4.py',
        '--outer-steps','150','--dry-run','--compress-logs',
        '--hf-log-repo','owner/private-logs','--hf-upload-interval-s','900',
        '--log-archive-bytes','8192'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    payload=json.loads(result.stdout);command=payload['command']
    assert '--compress-logs' in command
    for key,value in (('--hf-log-repo','owner/private-logs'),('--hf-upload-interval-s','900.0'),
                      ('--log-archive-bytes','8192'),('--utd','4'),('--horizon','1000')):
        assert command[command.index(key)+1]==value
    assert payload['compressed_logging_enabled'] is True


def test_setup_gpu_extras_plan_survives_bash_env_changing_working_directory(tmp_path):
    startup=tmp_path/'startup.sh';startup.write_text('cd /\n')
    env={**os.environ,'BASH_ENV':str(startup)}
    result=subprocess.run(['bash',str(ROOT/'setup.sh'),'--gpu','--with-extras','--dry-run'],
        cwd=tmp_path,env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'requirements.txt' in result.stdout
    assert 'optional requirements/extras.txt requested=true' in result.stdout
