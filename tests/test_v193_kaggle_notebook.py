"""V193 Kaggle 2xT4 notebook preserves safety and explicit CPU side orchestration."""
import json
from pathlib import Path


def test_kaggle_v193_dual_pool_template():
    path=Path(__file__).resolve().parents[1]/'notebooks/UAV_V193_E4096_B8192_DUAL_GPU8192_EVAL_POOL.ipynb.json'
    notebook=json.loads(path.read_text())
    text='\n'.join(''.join(c.get('source',[])) for c in notebook['cells'])
    assert len(notebook['cells'])==7
    assert 'GIT_REF = "experiment/v193-dual-gpu-8192-checkpoint-pool-20261201"' in text
    assert 'SHARE_ACTOR_PARAMETERS = True' in text
    assert 'DUAL_GPU_POOLED_EVAL = True' in text
    assert 'if DUAL_GPU_POOLED_EVAL: cmd.append("--dual-gpu-pooled-eval")' in text
    assert 'RUN_FULL_FLOW = False' in text
    assert 'RUN_FULL_FLOW = True' not in text
    assert '--episode-observability' in text
    assert all(not c.get('outputs') for c in notebook['cells'])
    assert 'WANDB_API_KEY = "' not in text and 'HF_TOKEN = "' not in text
