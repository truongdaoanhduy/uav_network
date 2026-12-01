"""V191 invariant tests: raw-first, arbitrary windows, no missing data or fake eval."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

from scripts.gpu import v151_tracking
from scripts.gpu.v138_forensic_journal import StepRewardJournal,ForensicJournal
from scripts.gpu.v190_episode_observability import EpisodeWindowJournal
from scripts.gpu.v191_hf_raw_restore import restore_stream
from scripts.gpu.v191_rebuild_all_plots import parse,execute
from scripts.gpu.v191_telemetry_reducers import rows


def write_jsonl(path,records):
    path.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in records))


def evaluation(step,seed,returns,sha):
    metric_names={'return':returns,'gcs_delivery_pct':[30.,40.]}
    metrics={k:dict(mean=sum(v)/len(v),count=len(v),iqm=sum(v)/len(v),
                    median=sum(v)/len(v),std=abs(v[-1]-v[0])/2) for k,v in metric_names.items()}
    return {'vector_step':step,'true_transition_count':step*4,
            'model_snapshot_sha256':sha,'comparison_paired':True,'source':'TEST_SYNTH',
            'evaluation':{'eval_seed':seed,'completed_episodes':len(returns),
                          'deterministic':True,'episode_records':metric_names,
                          'metrics':metrics}}


def synthetic(tmp_path):
    root=tmp_path/'run';root.mkdir()
    j=EpisodeWindowJournal(root/'result.json',windows=(2,4),envs=4)
    all_records={'return':[],'length':[],'gcs_delivery_pct':[],
                 'team_coverage_pct':[],'battery_pct':[]}
    for step,n in ((1,3),(2,3),(3,3)):
        prev=len(all_records['return'])
        for i in range(n):
            all_records['return'].append(float(prev+i+1))
            all_records['length'].append(1.0)
            all_records['gcs_delivery_pct'].append(50.0)
            all_records['team_coverage_pct'].append(60.0)
            all_records['battery_pct'].append(80.0)
        tracker=SimpleNamespace(records=all_records,
            last_completed_env_ids=list(range(n)),last_completed_termination_masks=[8]*n)
        assert j.capture(tracker,vector_step=step,policy_version=step*2)==n
    j.close()
    rewards=StepRewardJournal(root/'result.reward.jsonl')
    for step in range(1,4):
        rewards.capture(step,4,torch.tensor([step,step+1,step+2,step+3],dtype=torch.float32))
    rewards.close()
    optim=ForensicJournal(root/'result.optimizer.jsonl')
    for update,step in ((1,1),(2,1),(3,2),(4,3)):
        values={'critic_loss':float(update)}
        if update%2==0:values['actor_loss']=float(update+10)
        optim.capture(step,4,update,values)
    optim.close()
    write_jsonl(root/'result.progress.jsonl',[dict(vector_step=i,
        training_episodes_completed=i*3,true_transition_count=i*4) for i in (1,2,3)])
    write_jsonl(root/'result.validation.jsonl',[
        evaluation(0,100044,[1.,3.],'a'*64),
        evaluation(2,100044,[3.,7.],'b'*64),
        evaluation(3,100044,[5.,9.],'c'*64)])
    write_jsonl(root/'result.test.jsonl',[evaluation(3,200044,[2.,6.],'b'*64)])
    (root/'result.json').write_text(json.dumps({'world_steps':3,
         'training_episodes_completed':9,'updates':4}))
    return root


def test_raw_first_rebuild_and_arbitrary_choices(tmp_path):
    original=synthetic(tmp_path)
    original_sha=hashlib.sha256((original/'result.episodes.jsonl').read_bytes()).hexdigest()
    out=tmp_path/'derived'
    args=parse(['--raw-dir',str(original),'--out',str(out),
        '--episode-windows','2,5','--episode-samples','1,3',
        '--step-windows','1,2','--optimizer-windows','1,3',
        '--eval-smoothing','1,2'])
    report=execute(args)
    assert (out/'COMPLETE.json').is_file()
    assert hashlib.sha256((original/'result.episodes.jsonl').read_bytes()).hexdigest()==original_sha
    assert report['counts']['training']['episodes']==9
    assert report['counts']['training']['episode_window_points']=={2:5,5:2}
    assert report['counts']['training']['episode_sample_points']=={1:9,3:4}
    samples=list(rows(out/'episode_samples.jsonl'))
    assert [r['episode_index'] for r in samples if r['sample_every']==3]==[1,3,6,9]
    assert all(x['termination_reason_mask']==8 for x in samples)
    assert all(x['episode_start_vector_step']==x['vector_step'] for x in samples)
    win=list(rows(out/'episode_windows.jsonl'))
    assert [r['metrics']['return']['mean'] for r in win if r['window']==5]==[3,7.5]
    rewards=list(rows(out/'reward_step_windows.jsonl'))
    assert [x['count_vector_steps'] for x in rewards if x['window']==2]==[2,1]
    assert [x['reward_mean'] for x in rewards if x['window']==1]==[2.5,3.5,4.5]
    actor=[r['metrics'].get('actor_loss') for r in rows(out/'optimizer_windows.jsonl') if r['window']==3]
    assert actor[0]['mean']==12.0 and actor[0]['valid_n']==1
    assert report['counts']['validation']['checkpoints']==3
    assert report['counts']['validation']['individual_evaluations']==6
    assert report['counts']['test']['checkpoints']==1
    smooth=list(rows(out/'validation_display_smoothing.jsonl'))
    assert [x['mean']['return'] for x in smooth if x['window']==2]==[2.,3.5,6.]
    assert all(x['method']=='DISPLAY_ONLY_TRAILING_MEAN_NOT_EVAL_DATA' for x in smooth)
    with pytest.raises(SystemExit):parse(['--raw-dir',str(original),'--out',str(out)])
    new=tmp_path/'another_derivation'
    args=parse(['--raw-dir',str(original),'--out',str(new),
                '--episode-windows','4','--episode-samples','2',
                '--step-windows','3','--optimizer-windows','4','--eval-smoothing','3'])
    altered=execute(args)
    assert altered['counts']['training']['episode_window_points']=={4:3}
    assert altered['counts']['training']['episode_sample_points']=={2:5}
    assert original_sha==hashlib.sha256((original/'result.episodes.jsonl').read_bytes()).hexdigest()


@pytest.mark.parametrize('bad',('drop_episode','drop_step','drop_optimizer','drop_eval'))
def test_bad_raw_data_fails_closed(tmp_path,bad):
    root=synthetic(tmp_path)
    name={'drop_episode':'episodes','drop_step':'reward','drop_optimizer':'optimizer','drop_eval':'validation'}[bad]
    p=root/('result.'+name+'.jsonl')
    data=p.read_text().splitlines()
    if name=='validation':
        d=json.loads(data[1]);d['evaluation']['metrics']['return']['mean']=999
        data[1]=json.dumps(d)
    else:data.pop(1)
    p.write_text('\n'.join(data)+'\n')
    output=tmp_path/'bad_outputs'
    with pytest.raises(ValueError):execute(parse(['--raw-dir',str(root),'--out',str(output)]))
    assert not (output/'COMPLETE.json').exists()


def test_generic_hf_sha_offset_integrity(tmp_path):
    root=synthetic(tmp_path)
    raw=(root/'result.reward.jsonl').read_bytes()
    lines=raw.splitlines(keepends=True)
    border=sum(map(len,lines[:2]))
    sources={}
    for start,end,blob in ((0,border,raw[:border]),(border,len(raw),raw[border:])):
        z=v151_tracking.archive('reward',blob,start,end,version='V191')
        path=tmp_path/f'reward_{start:012d}_{end:012d}_{hashlib.sha256(z).hexdigest()[:12]}.zip'
        path.write_bytes(z)
        sources[str(path)]=path
    target=tmp_path/'restored.jsonl'
    r=restore_stream('reward',list(sources)[::-1],lambda p:sources[p],target)
    assert r['rows']==3 and target.read_bytes()==raw
    with pytest.raises(FileExistsError):restore_stream('reward',list(sources),lambda p:sources[p],target)
    with pytest.raises(ValueError,match='Missing'):
        restore_stream('reward',list(sources)[1:],lambda p:sources[p],tmp_path/'missing.jsonl')
    Path(list(sources)[0]).write_bytes(Path(list(sources)[0]).read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        restore_stream('reward',list(sources),lambda p:sources[p],tmp_path/'corrupt.jsonl')


def test_step_reward_journal_refuses_missing_step(tmp_path):
    j=StepRewardJournal(tmp_path/'r.jsonl')
    j.capture(1,2,torch.tensor([1.,2.]))
    with pytest.raises(ValueError,match='missing/duplicate'):
        j.capture(3,2,torch.tensor([1.,2.]))
    j.close()
