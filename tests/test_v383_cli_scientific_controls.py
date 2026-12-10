import json
from pathlib import Path
import subprocess
import sys

def test_cli_exposes_pruning_exploration_and_radio_energy_profile(tmp_path):
    root=Path(__file__).resolve().parents[1]
    out=tmp_path/'result.json'
    cmd=[sys.executable,str(root/'scripts/gpu/train_one_hop_power_v365.py'),
        '--envs','1','--steps','3','--batch','2','--learning-starts','1',
        '--replay-capacity','16','--hello-frame-bytes','82','--neighbor82-v377',
        '--actor-obs-mode','compact90','--power-mode','fixed_both_learn_route',
        '--prune-fixed-power-obs-v376','--epsilon','0.15','--idle-power-w','0.1',
        '--rx-power-w','0.2','--output',str(out)]
    p=subprocess.run(cmd,cwd=root,capture_output=True,text=True)
    assert p.returncode==0,p.stderr
    r=json.loads(out.read_text())
    assert r['actor_obs_dim']==88
    settings=r['effective_config']['run_settings']
    assert settings['epsilon']==.15
    assert settings['idle_power_w']==.1
    assert settings['rx_power_w']==.2
