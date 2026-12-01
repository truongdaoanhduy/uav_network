"""V190 GUI selector is data-backed and opt-in to an existing personal view."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu.v190_episode_observability import start_for_training
from scripts.gpu.v176_deferred_launch import parse_args, plan
from scripts.maintenance.v190_wandb_episode_window_selector import change_spec,required_metrics,CORE


def workspace_spec():
    panels=[{'viewType':'Run History Line Plot','config':{
        'chartTitle':name, 'metrics':['train/episode_return_mean'],
        'xAxis':'time/train_episodes','smoothingType':'none'}}
        for _,name in CORE]
    return {'section':{
        'runSets':[{'runFeed':{'columnOrder':['run:displayName'],'columnVisible':{'run:displayName':True}}}],
        'panelBankConfig':{'sections':[
            {'name':'TRAINING | Episode metrics','panels':panels},
            {'name':'EVAL | Val100','panels':[{'name':'eval untouched'}]},
            {'name':'TEST | Test1000','panels':[{'name':'test untouched'}]},
        ]},'workspaceSettings':{'user':'original'},
    }}


@pytest.mark.parametrize('size',[32,64,128])
def test_window_selector_preserves_original_except_six_training_charts(size):
    old=workspace_spec()
    new=change_spec(old,window=size,run_id='v190newrun')
    assert old==workspace_spec()
    charts=new['section']['panelBankConfig']['sections'][0]['panels']
    assert [p['config']['metrics'][0] for p in charts]==required_metrics(size)
    assert all(p['config']['xAxis']=='time/train_episodes' for p in charts)
    assert all(p['config']['smoothingWeight']==21 for p in charts)
    restored=deepcopy(new)
    restored['section']['panelBankConfig']['sections'][0]['panels']=old['section']['panelBankConfig']['sections'][0]['panels']
    assert restored==old
    assert new['section']['panelBankConfig']['sections'][1:]==old['section']['panelBankConfig']['sections'][1:]


def test_unexpected_workspace_refuses_mutation():
    src=workspace_spec()
    src['section']['panelBankConfig']['sections'][0]['name']='Other'
    with pytest.raises(ValueError,match='TRAINING'):
        change_spec(src,window=32,run_id='new')
    assert len(set(required_metrics(32)))==6


def test_fresh_v176_launch_includes_lossless_episode_and_windows(tmp_path):
    args=parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok'])
    assert args.episode_observability is True
    info=plan(args,'matd3',tmp_path/'matd3-run','v190testcase')
    cmd=info['training_command']
    assert '--episode-raw-logging' in cmd
    assert cmd[cmd.index('--episode-window-sizes')+1]=='32,64,128'
    assert cmd[cmd.index('--deferred-actor-every-vector-steps')+1]=='100'
    assert info['post_training']['validation_episodes_per_checkpoint']==100
    assert info['post_training']['test_episodes_best_only']==1000
    args2=parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok','--no-episode-observability'])
    disabled=plan(args2,'matd3',tmp_path/'disabled','v190noep')
    assert '--episode-raw-logging' not in disabled['training_command']
    with pytest.raises(SystemExit):
        parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok',
                    '--episode-window-sizes','32,32'])


def test_start_for_training_metadata_only_and_no_resume_overwrites(tmp_path):
    result={}
    assert start_for_training(SimpleNamespace(episode_raw_logging=False),result) is None
    assert result=={}
    args=SimpleNamespace(episode_raw_logging=True,episode_window_sizes='32,64,128',
                         envs=4096,output=tmp_path/'result.json')
    journal=start_for_training(args,result)
    assert result['v190_episode_observability']['windows']==[32,64,128]
    journal.close()
    with pytest.raises(FileExistsError):start_for_training(args,{})
