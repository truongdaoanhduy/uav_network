"""V190 observer must preserve each completed episode and reproducible windows."""
from __future__ import annotations
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.gpu.v190_episode_observability import (
    EpisodeWindowJournal,aggregate,rebuild,windows_from_string,
)
from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
from scripts.gpu import v174_tracking
from scripts.gpu import v151_tracking


def fake_tracker(count:int,step:int,*,first:int=0):
    vals=[float(i+first+1) for i in range(count)]
    return SimpleNamespace(
        last_completed_env_ids=list(range(count)),
        records={
            'return':vals,
            'length':[float(step)]*count,
            'gcs_delivery_pct':[float(i%101) for i in range(count)],
            'team_coverage_pct':[float(i%93) for i in range(count)],
            'battery_pct':[50.0]*count,
            'full15_success':[float(i%2) for i in range(count)],
            'safety_failed':[0.0]*count,
            'local_targets_found':[float(i%16) for i in range(count)],
            'local_target_discovery_pct':[float(i%16)/15*100.0 for i in range(count)],
            'ds_uav_ignorance_legal_mean':[0.3]*count,
            'ds_gcs_ignorance_legal_mean':[0.5]*count,
        },
    )


def load_jsonl(path:Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_4096_simultaneous_completion_is_lossless_and_all_windows(tmp_path):
    tracker=fake_tracker(4096,step=1000)
    logger=EpisodeWindowJournal(tmp_path/'matd3.json',windows=(32,64,128),envs=4096)
    assert logger.capture(tracker,vector_step=1000,policy_version=800)==4096
    logger.close()
    raw=load_jsonl(logger.raw_path)
    windows=load_jsonl(logger.window_path)
    assert len(raw)==4096 and len(windows)==128+64+32
    assert [r['episode_index'] for r in raw]==list(range(1,4097))
    assert [r['env_id'] for r in raw]==list(range(4096))
    assert {r['vector_step'] for r in raw}=={1000}
    assert {r['policy_version'] for r in raw}=={800}
    assert {r['true_transition_count'] for r in raw}=={4096000}
    for size,expected in ((32,128),(64,64),(128,32)):
        group=[row for row in windows if row['window']==size]
        assert len(group)==expected and sum(row['count'] for row in group)==4096
        assert [row['episode_end'] for row in group]==list(range(size,4097,size))
    assert math.isclose(windows[0]['metrics']['return']['mean'],16.5)
    assert windows[0]['metrics']['return']['std']>0
    rebuilt=rebuild(logger.raw_path,windows=(32,64,128))
    assert sorted(windows,key=lambda r:(r['window'],r['episode_end']))==rebuilt
    assert v174_tracking.metrics('episodes',raw[0],4096)=={}
    row=v174_tracking.metrics('episode_windows',windows[0],4096)
    assert 'train/window32/return_mean' in row
    assert row['time/train_episodes']==32
    assert row['train/window32/episode_count']==32
    assert row['time/true_transitions']==4096000
    blob=v151_tracking.archive('episodes',logger.raw_path.read_bytes(),0,logger.raw_path.stat().st_size,version='V190')
    assert blob.startswith(b'PK')


def test_partial_windows_after_finish_and_offline_arbitrary_window(tmp_path):
    t=fake_tracker(129,step=1000)
    journal=EpisodeWindowJournal(tmp_path/'fresh.json',windows=(32,64,128),envs=256)
    assert journal.capture(t,vector_step=1000,policy_version=1)==129
    journal.close()
    windows=load_jsonl(journal.window_path)
    assert len(windows)==5+3+2
    for size in (32,64,128):
        group=[row for row in windows if row['window']==size]
        assert sum(row['count'] for row in group)==129
        assert group[-1]['count']==129%size
    assert len(rebuild(journal.raw_path,windows=(48,)))==3
    assert [w['count'] for w in rebuild(journal.raw_path,windows=(48,))]==[48,48,33]
    assert all(w['episode_end']<=129 for w in windows)


def test_exact_per_step_episode_ids_with_multiple_done_environments():
    t=CompletedEpisodeTracker(4,e_max_j=100.0,num_targets=15)
    c=t.record_step_np(
        reward=np.array([1,2,3,4],dtype=float),
        done=np.array([0,1,0,1],dtype=float),
        termination_reason=np.zeros(4,dtype=int),
        gcs_tp_counts=np.ones(4)*6,
        gcs_fp_counts=np.zeros(4),
        coverage_pct=np.ones(4)*50,
        battery_pct=np.ones(4)*90,
        team_legal_coverage_pct=np.ones(4)*50,
        gcs_legal_coverage_pct=np.ones(4)*40,
        gcs_coverage_pct=np.ones(4)*30,
    )
    assert c==2 and t.last_completed_env_ids==[1,3]
    assert t.records['return']==[2.0,4.0]
    c=t.record_step_np(
        reward=np.ones(4),done=np.zeros(4),termination_reason=np.zeros(4,dtype=int),
        gcs_tp_counts=np.ones(4)*6,gcs_fp_counts=np.zeros(4),
        coverage_pct=np.ones(4)*50,battery_pct=np.ones(4)*90,
    )
    assert c==0 and t.last_completed_env_ids==[]


def test_journal_rejects_missing_ids_duplicate_files_and_bad_metric(tmp_path):
    logger=EpisodeWindowJournal(tmp_path/'run.json',windows=(32,),envs=10)
    tracker=fake_tracker(3,step=100)
    tracker.last_completed_env_ids=[1,2]
    with pytest.raises(RuntimeError,match='count does not match'):
        logger.capture(tracker,vector_step=100,policy_version=0)
    tracker.last_completed_env_ids=[0,1,2]
    tracker.records['return'][0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        logger.capture(tracker,vector_step=100,policy_version=0)
    logger.close()
    with pytest.raises(FileExistsError):EpisodeWindowJournal(tmp_path/'run.json',windows=(32,),envs=10)


def test_window_size_validation_and_missing_episode_fail_closed(tmp_path):
    assert windows_from_string('32,64,128')==(32,64,128)
    for value in ('', '32,', '32,32', '0', '32,-1', 'nan', '100001'):
        with pytest.raises(ValueError):windows_from_string(value)
    root=tmp_path/'raw.jsonl'
    root.write_text(json.dumps({'schema':'V190_COMPLETED_EPISODE_V1','episode_index':1,
                                'vector_step':1,'true_transition_count':2,'return':1.0,
                                'policy_version':0})+'\n'+
                    json.dumps({'schema':'V190_COMPLETED_EPISODE_V1','episode_index':3,
                                'vector_step':1,'true_transition_count':2,'return':1.0,
                                'policy_version':0})+'\n')
    with pytest.raises(ValueError,match='Missing, duplicated'):
        rebuild(root,windows=(32,))
