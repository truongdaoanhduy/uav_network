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


@pytest.mark.parametrize('hardware',('kaggle_2xt4','vast_24gb','vast_12gb'))
def test_v208_20k_fourway_fp32_unchanged_config(hardware,tmp_path):
    report=build(hardware=hardware,destination=tmp_path)
    assert report['episodes']==20000
    assert report['validation_episodes']==100 and report['test_episodes']==1000
    assert (report['envs'],report['batch'],report['updates_per_vector_step'])==(1024,2048,4)
    assert report['replay_ratio']==8
    assert report['storage']=='GPU FP32'
    assert report['compute']=='torch float32 highest no AMP no TF32'
    assert all(report[k] is False for k in ('batchnorm','layernorm','grad_clip','algorithm_changes'))
    assert report['replay_capacity']==HARDWARE[hardware]['replay']
    assert report['snapshot_stride_vector_steps']==2000
    assert len(report['runs'])==4
    assert {x['name'] for x in report['runs']}=={'matd3_independent','matd3_shared','masac_independent','masac_shared'}
    for item in report['runs']:
        training=item['worker_command_from_actual_parser']
        evaluation=item['deferred_validation_command']
        assert training[training.index('--episodes')+1]=='20000'
        assert training[training.index('--updates-per-step')+1]=='4'
        assert training[training.index('--batch-size')+1]=='2048'
        assert training[training.index('--replay-backend')+1]=='cuda_compact_fp32'
        assert training[training.index('--fp32-matmul-precision')+1]=='highest'
        assert evaluation[evaluation.index('--validation-episodes')+1]=='100'
        assert evaluation[evaluation.index('--test-episodes')+1]=='1000'
        assert '--v207-actor-batchnorm' not in training
        assert '--execute' not in training
        assert ('--share-actor-parameters' in training)==item['name'].endswith('_shared')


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


def test_frozen_v157_source_without_batchnorm_and_v208_source_no_bn_experiment():
    assert check_source() is True
    canonical=(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py').read_text()
    assert 'nn.BatchNorm1d(' not in canonical
    assert 'actor_batch_norm or hp.critic_batch_norm' in canonical
    assert 'torch.tanh(self.actors[i](obs[:, i]))' in canonical
    assert not (ROOT/'scripts/gpu/v207_actor_batchnorm.py').exists()
    assert not (ROOT/'scripts/gpu/v207_run_job.py').exists()
    assert not list(ROOT.glob('**/*.ipynb'))


def test_fp32_tanh_chainrule_cpu_exact_zero_at_large_logit():
    result=examine('cpu')
    assert result['dtype']=='torch.float32'
    assert all(x['autograd_equals_f32_chainrule'] for x in result['rows'])
    z0=next(x for x in result['rows'] if x['logit_z']==0.0)
    z10=next(x for x in result['rows'] if x['logit_z']==10.0)
    assert z0['autograd_dz_when_dL_da_1']==1.0
    assert z10['autograd_dz_when_dL_da_1']==0.0
    assert z10['action_tanh_z']==1.0


def test_v208_default_dry_plan_cannot_train_by_accident(tmp_path):
    result=run(hardware='kaggle_2xt4',algorithm='matd3',variant='independent',
               episodes=20000,mode='plan',output_dir=tmp_path)
    assert result['status']=='PLAN_ONLY'
    assert result['training_completed'] is False
    assert result['plan']['validation_episodes']==100
    assert result['plan']['replay_capacity']==524288
    assert result['episodes_requested']==20000


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not present')
def test_fp32_tanh_chainrule_real_cuda():
    z=examine('cuda:0')
    assert z['rows'][6]['autograd_dz_when_dL_da_1']==0.0
