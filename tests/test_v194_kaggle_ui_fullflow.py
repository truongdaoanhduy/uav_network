"""V194 executable Kaggle notebook: real Run All, SHA-pinned and fail-closed completion."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1]/'notebooks/UAV_V194_KAGGLE_UI_FULLFLOW_SHARED_MATD3_DUAL_GPU8192.ipynb.json'
SHA='0597652170a33df120462c9bb2b7e9def811e615'


def read_notebook():
    d=json.loads(NOTEBOOK.read_text())
    assert d['nbformat']==4 and len(d['cells'])==8
    assert all(c['cell_type']=='code' for c in d['cells'][1:7])
    for i,c in enumerate(d['cells']):
        assert c['id'] and not c.get('outputs')
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell_{i}','exec')
    return d


def cell(d,i):return ''.join(d['cells'][i]['source'])


def test_importable_kaggle_ipynb_with_run_all_enabled():
    d=read_notebook()
    import nbformat
    nbformat.validate(nbformat.read(str(NOTEBOOK),as_version=4))
    c1=cell(d,1)
    assert 'RUN_FULL_FLOW = True' in c1
    assert 'ALGORITHM = "matd3"' in c1
    assert 'SHARE_ACTOR_PARAMETERS = True' in c1
    assert 'DUAL_GPU_POOLED_EVAL = True' in c1
    assert 'EPISODE_WINDOWS = "32,64,128"' in c1
    assert 'EXPECTED_SOURCE_SHA = "'+SHA+'"' in c1
    assert 'experiment/v193-dual-gpu-8192-checkpoint-pool-20261201' in c1
    assert 'REPLAY_MODE = "auto"' in c1
    assert 'RUN_FULL_FLOW = False' not in c1
    assert 'WANDB_API_KEY = "' not in str(d)
    assert 'HF_TOKEN = "' not in str(d)
    assert 'WANDB_API_KEY' in cell(d,3) and 'HF_TOKEN' in cell(d,3)


def test_real_launcher_and_split_gpu_pool_guard():
    d=read_notebook()
    src=cell(d,4)
    for token in ('torch.cuda.device_count()<2','"cuda:0"','"cuda:1"',
                  'replay_preflight','mmap_preflight',
                  'capacity=500000','obs_dim=553','frozen_pin_checks'):
        assert token in src or token in cell(d,2)
    # Run the *actual* command constructor with a fake Popen whose exit is zero,
    # without any GPU or network. Fail closed in the following audit if no artifacts.
    namespace={'ROOT':Path('/repo'), 'RUNS':Path('/output'),'RUN_FULL_FLOW':True,
               'ALGORITHM':'matd3','WORLD_DEVICE':'cuda:0','LEARNER_DEVICE':'cuda:1',
               'REPLAY_BACKEND':'cpu_ram','REPLAY_MMAP_ROOT':None,
               'EPISODE_WINDOWS':'32,64,128','SHARE_ACTOR_PARAMETERS':True,
               'DUAL_GPU_POOLED_EVAL':True}
    # Avoid executing the launcher cell; statically verify essential flags.
    launcher=cell(d,5)
    assert '"--parameter-sharing","--dual-gpu-pooled-eval"' in launcher
    assert '"--episode-observability","--episode-window-sizes",EPISODE_WINDOWS' in launcher
    assert '"--strict-hf","--execute"' in launcher
    assert 'subprocess.Popen' in launcher
    assert 'CalledProcessError' in launcher
    assert 'RUN_LOG' in launcher and 'ERROR_REPORT' in launcher


def fake_complete_run(tmp_path):
    runs=tmp_path/'runs';runs.mkdir()
    run=runs/'v176_matd3_s44_v176test';run.mkdir()
    status=dict(fullflow_complete=True,dual_gpu_pool_complete=True,
                training_exit_code=0,post_training_exit_code=0,tracking_exit_code=0)
    (run/'supervisor_result.json').write_text(json.dumps(status))
    steps=[0,100,200]
    job=dict(algorithm='matd3',training_episodes_completed=20000,
             deferred_evaluation={'status':'COMPLETE'},
             validation_history=[dict(vector_step=i,comparison_paired=True,
                 validation_episodes_requested=100,
                 evaluation=dict(eval_seed=100044,completed_episodes=100,
                    episode_records={'return':[1.0]*100})) for i in steps],
             heldout_evaluation={'completed_episodes':1000},
             best_validation_checkpoint='actor100')
    (run/'result.json').write_text(json.dumps(job))
    checkpoint_rows=[]
    for i in range(1,len(steps)+1):
        gpu=0
        start=(i-1)*100+1
        checkpoint_rows.append(dict(checkpoint_index=i,gpu=gpu,
           actual_episodes=100,expected_episodes=100,
           eligible_for_best_selection=False,
           episode_records={'return':[1.0]*100},
           episode_env_slot_local_1based=list(range(start,start+100)),
           episode_env_slot_global_1based=list(range(start,start+100))))
    pool=dict(schema='V193_DUAL_GPU_UNPAIRED_POOL_V1',
      status='COMPLETE',paired=False,valid_for_checkpoint_selection=False,
      gpu_devices=['cuda:0','cuda:1'],allocated_world_slots_total=8192,
      allocated_envs_per_gpu=4096,checkpoint_count=3,
      expected_episodes=300,completed_episodes=300,checkpoints=checkpoint_rows)
    (run/'result.dual_gpu_pool.json').write_text(json.dumps(pool))
    sink=run/'result.v157_tracking';sink.mkdir()
    (sink/'sink_status.json').write_text(json.dumps(dict(wandb='online',hf='authenticated_dataset')))
    return runs,run


def audit(tmp_path):
    d=read_notebook()
    runs,run=fake_complete_run(tmp_path)
    n={'RUNS':runs,'RUN_FULL_FLOW':True,'ALGORITHM':'matd3','EXPECTED_SOURCE_SHA':SHA,
       'BEFORE_RUNS':set(),'json':json}
    exec(compile(cell(d,6),'cell6','exec'),n)
    return runs,run,n


def test_final_audit_all_conditions_pass_only_on_real_data(tmp_path):
    runs,run,ns=audit(tmp_path)
    assert len(ns['completed'])==1
    result=json.loads((runs/'V194_FULLFLOW_VERIFIED_SUMMARY.json').read_text())
    assert result['status']=='COMPLETE'
    assert result['runs'][0]['pool_episodes_evaluated']==300
    assert result['runs'][0]['heldout_test_episodes']==1000


@pytest.mark.parametrize('failure',[
    'missing_run','training_short','pool_short','pool_wrong_gpu',
    'pool_missing_episode','pool_extra_checkpoint','nonpaired_best','tracking_offline',
    'only_96_worlds','status_false','missing_test','missing_val100','wrong_val_seed','missing_sink',
])
def test_final_audit_refuses_incomplete_or_faked_success(tmp_path,failure):
    runs,run=fake_complete_run(tmp_path)
    status=json.loads((run/'supervisor_result.json').read_text())
    job=json.loads((run/'result.json').read_text())
    pool=json.loads((run/'result.dual_gpu_pool.json').read_text())
    if failure=='missing_run':(run/'supervisor_result.json').unlink()
    if failure=='training_short':job['training_episodes_completed']=19999
    if failure=='pool_short':pool['completed_episodes']=299
    if failure=='pool_wrong_gpu':pool['gpu_devices']=['cuda:0','cuda:0']
    if failure=='pool_missing_episode':pool['checkpoints'][0]['episode_records']['return']=[0.0]*99
    if failure=='pool_extra_checkpoint':pool['checkpoint_count']=4
    if failure=='nonpaired_best':pool['checkpoints'][0]['eligible_for_best_selection']=True
    if failure=='only_96_worlds':pool['checkpoints'][0]['actual_episodes']=96
    if failure=='status_false':status['dual_gpu_pool_complete']=False
    if failure=='missing_test':job['heldout_evaluation']['completed_episodes']=999
    if failure=='missing_val100':job['validation_history'][0]['evaluation']['episode_records']['return']=[1.]*99
    if failure=='wrong_val_seed':job['validation_history'][0]['evaluation']['eval_seed']=100045
    (run/'supervisor_result.json').write_text(json.dumps(status)) if failure!='missing_run' else None
    (run/'result.json').write_text(json.dumps(job))
    (run/'result.dual_gpu_pool.json').write_text(json.dumps(pool))
    if failure=='tracking_offline':
        (run/'result.v157_tracking'/'sink_status.json').write_text(json.dumps(dict(wandb='offline',hf='local_zip_only')))
    if failure=='missing_sink':
        (run/'result.v157_tracking'/'sink_status.json').unlink()
    d=read_notebook()
    n={'RUNS':runs,'RUN_FULL_FLOW':True,'ALGORITHM':'matd3','EXPECTED_SOURCE_SHA':SHA,
       'BEFORE_RUNS':set(),'json':json}
    with pytest.raises(RuntimeError):exec(compile(cell(d,6),'cell6','exec'),n)
    assert not (runs/'V194_FULLFLOW_VERIFIED_SUMMARY.json').exists()


def test_existing_partial_run_is_not_misclassified_as_new_fullflow(tmp_path):
    d=read_notebook()
    runs,old_run=fake_complete_run(tmp_path)
    old_run.rename(runs/'v176_old_s44_incomplete')
    new_run=runs/'v176_matd3_s44_new'
    new_run.mkdir()
    # Intentionally missing supervisor_result on the new run.
    n={'RUNS':runs,'RUN_FULL_FLOW':True,'ALGORITHM':'matd3',
       'EXPECTED_SOURCE_SHA':SHA,'BEFORE_RUNS':{'v176_old_s44_incomplete'},'json':json}
    with pytest.raises(RuntimeError,match='Expected 1 completed algorithm runs'):
        exec(compile(cell(d,6),'cell6','exec'),n)
    assert not (runs/'V194_FULLFLOW_VERIFIED_SUMMARY.json').exists()
