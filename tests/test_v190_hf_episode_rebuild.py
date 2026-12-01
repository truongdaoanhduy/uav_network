"""Rebuild arbitrary V190 episode windows from shard-verified HF snapshots."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu import v151_tracking
from scripts.gpu.v190_episode_observability import EpisodeWindowJournal,rebuild
from scripts.gpu.v190_hf_episode_rebuild import restore


def make_shards(tmp_path:Path):
    journal=EpisodeWindowJournal(tmp_path/'test.json',windows=(2,),envs=10)
    tracker=SimpleNamespace(last_completed_env_ids=list(range(5)),records={
        'return':[1.,2.,3.,4.,5.], 'length':[10.]*5,
        'gcs_delivery_pct':[20.]*5,'team_coverage_pct':[30.]*5,
        'battery_pct':[80.]*5,
    })
    journal.capture(tracker,vector_step=100,policy_version=22)
    journal.close()
    original=journal.raw_path.read_bytes()
    raw_lines=original.splitlines(keepends=True)
    boundary=sum(map(len,raw_lines[:3]))
    parts=[(0,boundary,original[:boundary]),
           (boundary,len(original),original[boundary:])]
    paths=[]
    for start,end,raw in parts:
        data=v151_tracking.archive('episodes',raw,start,end,version='V190')
        name=f'episodes_{start:012d}_{end:012d}_{hashlib.sha256(data).hexdigest()[:12]}.zip'
        p=tmp_path/name
        p.write_bytes(data)
        paths.append(str(p))
    return paths,original


def test_lossless_rebuild_from_two_hf_archive_shards(tmp_path):
    paths,original=make_shards(tmp_path)
    output=tmp_path/'recovered.jsonl'
    assert restore(paths[::-1],lambda x:Path(x),output)==5
    assert output.read_bytes()==original
    assert [x['count'] for x in rebuild(output,windows=(2,3)) if x['window']==2]==[2,2,1]
    assert [x['count'] for x in rebuild(output,windows=(2,3)) if x['window']==3]==[3,2]
    with pytest.raises(FileExistsError):restore(paths,lambda x:Path(x),output)


def test_missing_shard_or_bad_digest_fails_closed(tmp_path):
    paths,_=make_shards(tmp_path)
    with pytest.raises(ValueError,match='Missing/overlapping'):
        restore(paths[1:],lambda x:Path(x),tmp_path/'missing.jsonl')
    assert not (tmp_path/'missing.jsonl').exists()
    Path(paths[0]).write_bytes(Path(paths[0]).read_bytes()+b'bad')
    with pytest.raises(ValueError,match='ZIP SHA'):
        restore(paths,lambda x:Path(x),tmp_path/'bad.jsonl')
    assert not (tmp_path/'bad.jsonl').exists()
