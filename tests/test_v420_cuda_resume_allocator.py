"""The production R1M restore must leave room for Warp's first launch."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires CUDA production R1M replay')
def test_both_algorithms_exact_cuda_resume_with_real_production_replay(tmp_path):
    output=Path(os.environ.get('UAV_RESUME_EVIDENCE_DIR',str(tmp_path/'resume')))
    command=[sys.executable,'scripts/maintenance/verify_cuda_resume_v420.py','--output',str(output)]
    result=subprocess.run(command,cwd=ROOT,env=os.environ.copy(),capture_output=True,text=True,timeout=900)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    rows=json.loads((output/'RESULT.json').read_text())
    assert [row['algo'] for row in rows]==['matd3','masac']
    for row in rows:
        assert row['worlds']==1024 and row['replay_capacity_allocated']==1000448
        assert row['horizon']==1000 and row['exact_agent_optimizer_rng']
        assert row['exact_environment_and_logical_replay'] and row['source_history_preserved']
