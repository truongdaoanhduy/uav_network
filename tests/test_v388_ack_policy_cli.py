import json
import subprocess
import sys
from pathlib import Path


def test_ack_policy_opt_ins_reach_actual_world_and_manifest(tmp_path):
    path=tmp_path/'result.json'
    cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/gpu/train_one_hop_power_v365.py'),
        '--envs','1','--steps','2','--batch','2','--replay-capacity','16',
        '--updates-per-step','0','--power-mode','fixed_100mw','--hello-frame-bytes','82',
        '--neighbor82-v377','--dsdv-app-ack-priority-v388','--coalesce-queued-app-ack-v388','--output',str(path)]
    subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=50)
    out=json.loads(path.read_text())
    for key in ('dsdv_app_ack_priority_v388','coalesce_queued_app_ack_v388'):
        assert out['effective_config']['run_settings'][key] is True
        assert out['effective_config']['world_params_effective'][key] is True
