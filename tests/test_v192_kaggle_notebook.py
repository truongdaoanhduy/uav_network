"""V192 Kaggle clone is opt-in shared actor and safe by default."""
import json
from pathlib import Path


def test_shared_kaggle_notebook():
    root=Path(__file__).resolve().parents[1]
    nb=json.loads((root/'notebooks/UAV_V192_E4096_B8192_SHARED_ACTOR_T4X2.ipynb.json').read_text())
    assert nb['nbformat']==4
    content='\n'.join(''.join(c.get('source',[])) for c in nb['cells'])
    assert 'GIT_REF = "experiment/v192-parameter-sharing-ctde-20261201"' in content
    assert 'RUN_FULL_FLOW = False' in content
    assert 'SHARE_ACTOR_PARAMETERS = True' in content
    assert 'cmd.append("--parameter-sharing")' in content
    assert '--episode-observability' in content
    assert all(not c.get('outputs') for c in nb['cells'])
    assert 'WANDB_API_KEY = "' not in content and 'HF_TOKEN = "' not in content
