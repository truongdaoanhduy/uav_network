"""V208 20k default, exact FP32 vanilla code, BatchNorm-off, audited tanh chain rule."""
from pathlib import Path
import json
import nbformat
import pytest
import torch
from scripts.gpu.v208_20k_vanilla_plan import HARDWARE,build
from scripts.gpu.v208_build_kaggle_notebooks import build as make_notebook
from scripts.gpu.v208_run_job import check_source,run
from scripts.gpu.v208_verify_tanh_chainrule import examine
ROOT=Path(__file__).resolve().parents[1]




@pytest.mark.parametrize('algorithm',('matd3','masac'))
def test_two_notebooks_20k_default_no_bn(algorithm):
    model=make_notebook(algorithm)
    nb=nbformat.from_dict(model)
    nbformat.validate(nb)
    raw='\n'.join(''.join(c.source) for c in nb.cells if c.cell_type=='code')
    assert "RUN_MODE = 'preflight'" in raw
    assert 'EPISODES = 20000' in raw
    assert "PARAM_VARIANT = 'independent'" in raw
    assert f"ALGORITHM = '{algorithm}'" in raw
    assert '--v207-actor-batchnorm' not in raw
    assert 'v208_run_job.py' in raw
    for cell in nb.cells:
        if cell.cell_type=='code':compile(''.join(cell.source),'v208_'+algorithm+'.ipynb','exec')




def test_fp32_tanh_chainrule_cpu_exact_zero_at_large_logit():
    result=examine('cpu')
    assert result['dtype']=='torch.float32'
    assert all(x['autograd_equals_f32_chainrule'] for x in result['rows'])
    z0=next(x for x in result['rows'] if x['logit_z']==0.0)
    z10=next(x for x in result['rows'] if x['logit_z']==10.0)
    assert z0['autograd_dz_when_dL_da_1']==1.0
    assert z10['autograd_dz_when_dL_da_1']==0.0
    assert z10['action_tanh_z']==1.0




@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not present')
def test_fp32_tanh_chainrule_real_cuda():
    z=examine('cuda:0')
    assert z['rows'][6]['autograd_dz_when_dL_da_1']==0.0
