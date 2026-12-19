"""Exercise shell ordering and resume discovery without starting a long GPU job."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_runner_uses_current_session_checkpoint_and_validates_each_stage(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root/'scripts/run_after_matd3_eval_and_masac_h1.sh'
    assert script.is_file(), 'The retained release needs its portable pipeline runner'
    runs = tmp_path/'runs'
    mat = runs/'v424_h1_box_tanh_bn_ema_h400_s100/ckpt/actor_bank'
    mat.mkdir(parents=True)
    (mat/'manifest.json').write_text(json.dumps({'complete': True, 'final_step': 12}))
    mas = runs/'v424_h1_masac_box_tanh_bn_ema_h400_s100/ckpt'
    mas.mkdir(parents=True)
    (mas/'session.pt').write_bytes(b'existing checkpoint')
    log = tmp_path/'calls.jsonl'
    fake = tmp_path/'python'
    fake.write_text('#!'+sys.executable+'\n'+'''import json, os, pathlib, sys
if sys.argv[1] == '-':
    sys.argv = sys.argv[1:]
    exec(sys.stdin.read())
else:
    args = sys.argv[1:]
    with open(os.environ['AUDIT_CALLS'], 'a') as stream:
        stream.write(json.dumps(args)+'\\n')
    if 'train' in args:
        path = pathlib.Path(args[args.index('--checkpoint-dir')+1])/'actor_bank'
        path.mkdir(parents=True, exist_ok=True)
        (path/'manifest.json').write_text(json.dumps({'complete': True, 'final_step': 12}))
''')
    fake.chmod(0o755)
    env = {**os.environ, 'REPO': str(root), 'PY': str(fake), 'RUNS_ROOT': str(runs),
           'OUTER_STEPS': '12', 'MATD3_PID': '', 'AUDIT_CALLS': str(log)}
    result = subprocess.run(['bash', str(script)], env=env, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [next(x for x in row if x in ('train', 'evaluate')) for row in calls] == [
        'evaluate', 'train', 'evaluate']
    training = calls[1]
    assert training[training.index('--resume-from')+1] == str(mas/'session.pt')
    assert all('--compress-logs' in row for row in calls)
