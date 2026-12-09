"""V367 real CPU-network episodes train an actual CUDA learner (not synthetic replay)."""
import math
from dataclasses import replace
from pathlib import Path
import pytest
import torch

from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


def test_unrecognized_learner_device_fails_closed():
    with pytest.raises(ValueError, match='learner_device'):
        run_one_hop_cpu_v365(envs=2, steps=2, learner_device='unexpected')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real NVIDIA GPU')
def test_real_radio_replay_updates_hybrid_matd3_on_cuda():
    result=run_one_hop_cpu_v365(
        envs=2,steps=3,seed=44,batch_size=4,learning_starts=0,
        updates_per_step=1,epsilon=.3,learner_device='cuda:0',
    )
    assert result['world_device']=='cpu'
    assert result['learner_device']=='cuda:0'
    assert result['training_updates']==2  # first minibatch at step 1
    assert result['replay_transitions_generated']==6
    assert result['mac_overflow_worlds']==0
    assert result['cuda_parity_tested'] is False
    assert torch.cuda.max_memory_allocated(0)>0  # actual CUDA allocations
    assert all(math.isfinite(float(v)) for v in result['last_loss'].values() if v is not None and isinstance(v,(int,float)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real NVIDIA GPU')
def test_cli_gpu_learner_reports_cpu_world_and_real_updates(tmp_path):
    import json
    import subprocess
    import sys
    root=Path(__file__).resolve().parents[1]
    run=subprocess.run([
        sys.executable,'scripts/gpu/train_one_hop_power_v365.py',
        '--learner-device','cuda:0','--envs','2','--steps','3',
        '--batch','4','--learning-starts','0','--updates-per-step','1',
        '--output',str(tmp_path/'result.json'),
    ],cwd=root,capture_output=True,text=True,timeout=55)
    assert run.returncode==0,run.stderr[-1600:]
    metrics=json.loads((tmp_path/'result.json').read_text())
    assert metrics['learner_device']=='cuda:0'
    assert metrics['world_device']=='cpu'
    assert metrics['training_updates']==2


def test_full_cuda_world_radio_still_rejected_without_parity(monkeypatch):
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    p=make_world_params(envs=1,steps=12,seed=44)
    p=replace(p,device='cuda:0',hello_power_control_v337=True,
              data_power_control_v343=True,radio_listen_energy_v345=True,
              radio_idle_power_w_v345=.2,radio_rx_power_w_v345=.25)
    # An old scratch probe environment variable must not bypass production.
    monkeypatch.setenv('UAV_V367_CUDA_PROBE','1')
    with pytest.raises(ValueError,match='CPU'):
        p.validate()
