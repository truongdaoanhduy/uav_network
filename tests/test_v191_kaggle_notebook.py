"""V191 notebook is explicit raw-first, safe dry-run, no credentials included."""
import json
from pathlib import Path


def test_kaggle_v191_template():
    path=Path(__file__).resolve().parents[1]/'notebooks/UAV_V191_E4096_B8192_R500K_T4X2_RAW_FIRST_ALL_METRICS.ipynb.json'
    nb=json.loads(path.read_text())
    src='\n'.join(''.join(c['source']) for c in nb['cells'])
    assert nb['nbformat']==4 and len(nb['cells'])==7
    assert 'GIT_REF = "experiment/v191-raw-first-training-eval-telemetry-20261201"' in src
    assert 'RUN_FULL_FLOW = False' in src
    assert 'EPISODE_WINDOWS = "32,64,128"' in src
    assert '"--episode-observability","--episode-window-sizes",EPISODE_WINDOWS' in src
    assert 'v191_rebuild_all_plots.py' in src
    assert all(not c.get('outputs') for c in nb['cells'])
    assert 'WANDB_API_KEY = "' not in src and 'HF_TOKEN = "' not in src
