"""Kaggle V190 fresh-run template must explicitly choose new logging branch safely."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'notebooks/UAV_V190_E4096_B8192_R500K_T4X2_LOSSLESS_EPISODES.ipynb.json'


def test_kaggle_template_fresh_only_and_explicit_logging_defaults():
    nb=json.loads(NOTEBOOK.read_text())
    source='\n'.join(''.join(c['source']) for c in nb['cells'])
    assert nb['nbformat']>=4 and len(nb['cells'])==7
    assert 'RUN_FULL_FLOW = False' in source
    assert 'ALGORITHM = "matd3"' in source
    assert 'GIT_REF = "experiment/v190-lossless-episode-logging-eval-audit-20261201"' in source
    assert '"--episode-observability","--episode-window-sizes",EPISODE_WINDOWS' in source
    assert 'EPISODE_WINDOWS = "32,64,128"' in source
    assert '/kaggle/working/uav_v190_runs' in source
    assert 'Val100' in source and 'Test1000' in source
    assert all(not c.get('outputs') for c in nb['cells'])
    assert 'WANDB_API_KEY = "' not in source and 'HF_TOKEN = "' not in source
    assert 'experiment/v183-kaggle-r500k-auto-memory' not in source
    assert 'WANDB_API_KEY' in source and 'HF_TOKEN' in source
